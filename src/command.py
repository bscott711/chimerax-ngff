"""The `ngff status` and `ngff trace start|stop` commands (W0b): what the playback machinery is
doing, and an optional timeline of it. The numbers come from `trace.snapshot`; this module only
formats and registers. chimerax is imported inside the functions, so the formatting is testable
outside ChimeraX."""

import json as _json

from . import trace

MIN_INTERVAL_MS = 50

NAMES = ("ngff status", "ngff trace start", "ngff trace stop")


def _error(message):
    from chimerax.core.errors import UserError

    return UserError(message)


def _ts(ranges):
    """[[a, b], ...] as "a-b,c" ("none" when empty)."""
    if not ranges:
        return "none"
    return ",".join(str(a) if a == b else f"{a}-{b}" for a, b in ranges)


def _by_level(by):
    """{"L0c1": 2, "L0c0": 1, "L2c0": 1} as "L0 3, L2 1"."""
    levels = {}
    for name, n in (by or {}).items():
        level = name.split("c")[0]
        levels[level] = levels.get(level, 0) + n
    return ", ".join(
        f"L{k[1:]} {v}" for k, v in sorted(levels.items(), key=lambda kv: int(kv[0][1:]))
    )


def _step(step):
    if isinstance(step, (list, tuple)):
        return str(step[0]) if len(set(step)) == 1 else "x".join(str(s) for s in step)
    return str(step)


def status_line(pf, gate=None, trace_path=None):
    """One human line for a prefetcher snapshot `pf` (the keys of W0b section 2a). The ready,
    shown and textured ranges need a heavy snapshot; without them the part is left out."""
    shown = pf.get("shown") or []
    level = f"L{shown[0][1]}/step{_step(shown[0][2])}" if shown else "no image"
    parts = [f"NGFF pf{pf['i']} t={pf['t']} dir={'+' if pf['dir'] >= 0 else '-'}1 {level}"]
    if "ready_ts" in pf:
        run = pf.get("ready_run_ahead")
        parts.append(
            f"ready {_ts(pf['ready_ts'])} (run {run}) shown {_ts(pf['have_shown_ts'])} "
            f"textured {_ts(pf['textured_ts'])}"
        )
    blocks = sum(n for n, _ in (pf.get("cached_by") or {}).values()) if "cached_by" in pf else None
    gib = 2**30
    parts.append(
        f"cache {pf['cache_used'] / gib:.1f}/{pf['cache_size'] / gib:.1f} GiB"
        + (f" {blocks} blk" if blocks is not None else "")
        + f", capacity {'?' if pf['capacity'] is None else pf['capacity']} tp (limit: {pf['limit_by']})"
    )
    by = _by_level(pf.get("inflight_by"))
    parts.append(f"inflight {pf['inflight_n']}/{pf['inflight_limit']}" + (f" ({by})" if by else ""))
    rereads = sum((pf.get("rereads_by") or {}).values())
    parts.append(f"read {pf['handed']} blk, rereads {rereads}, evict {pf['evict_n']}")
    if gate is not None:
        holds = sum(gate["holds"].values())
        state = "idle" if gate["waiting"] is None else f"waiting t={gate['waiting']}"
        parts.append(f"gate: {state}, holds {holds}")
    parts.append("player " + (pf["mode"] if pf.get("player_active") else "off"))
    parts.append("trace " + (trace_path or "off"))
    return " | ".join(parts)


def ngff_status(session, json=False, file=None):
    """Log what every open NGFF series is doing; return the snapshot dict."""
    snap = trace.snapshot(session, heavy=True)
    log = session.logger
    if not snap["pf"]:
        log.info("no NGFF series open" + (f"; trace {snap['trace']}" if snap["trace"] else ""))
    for pf in snap["pf"]:
        log.info(status_line(pf, snap["gate"], snap["trace"]))
    if json or file:
        text = _json.dumps(snap, separators=(",", ":"))
        if json:
            log.info(text)
        if file:
            try:
                with open(file, "w", encoding="utf-8") as f:
                    f.write(text + "\n")
            except OSError as e:
                raise _error(f"cannot write {file}: {e}") from None
            log.info(f"wrote {file}")
    return snap


def ngff_trace_start(session, path=None, interval=250, stall=100, events=True):
    """Start the trace; returns the file path."""
    if trace.active is not None:
        raise _error(f"an NGFF trace is already running: {trace.active.path}")
    if interval < MIN_INTERVAL_MS:
        raise _error(f"interval must be at least {MIN_INTERVAL_MS} ms")
    live = [p for p in getattr(session, "ngff_prefetchers", None) or [] if not p.closed]
    meta = trace.meta_for(live[0]) if live else {}
    try:
        tr = trace.start(path, interval, stall, meta, events)
    except OSError as e:
        raise _error(f"cannot start the trace: {e}") from None
    for p in live:
        tr.attach(p)
    if not live:
        session.logger.info("No NGFF series is open: the trace starts sampling when one is opened")
    session.logger.info(f"NGFF trace: {tr.path}")
    return tr.path


def digest(summary):
    """Five lines about a finished run (from its summary dict)."""
    f, t, c = summary["frames"], summary["tick"], summary["trace_cost"]
    blocks = summary.get("blocks") or {}
    nb = sum(b["n"] for b in blocks.values())
    gate = summary.get("gate") or {}
    return [
        f"{summary['duration_s']:.1f} s, {summary['samples']} samples, {summary['records']} records"
        f" ({summary['dropped']} dropped)",
        f"frames {f.get('n', 0)}: p95 {f.get('p95', 0)} ms, max {f.get('max', 0)} ms,"
        f" over 100 ms {f.get('over100', 0)}; tick p95 {t.get('p95', 0)} ms",
        f"blocks {nb}, rereads {sum((summary.get('rereads') or {}).values())},"
        f" evictions {sum((summary.get('evictions') or {}).values())},"
        f" sync reads {summary['sync']['n']} ({summary['sync']['main_n']} on the main thread)",
        f"gate holds {sum((gate.get('holds') or {}).values())}, timeouts {gate.get('timeouts', 0)},"
        f" play {summary.get('play_s', 0)} s",
        f"trace cost: light {c['light_mean_ms']} ms, heavy {c['heavy_mean_ms']} ms,"
        f" {c['mean_ms_per_sample']} ms per sample",
    ]


def ngff_trace_stop(session):
    """Stop the trace, flush it, log the file and a 5-line digest; returns the summary dict."""
    tr = trace.active
    if tr is None:
        raise _error("no NGFF trace is running")
    path = tr.path
    summary = trace.stop()
    log = session.logger
    log.info(f"NGFF trace written: {path}")
    for line in digest(summary):
        log.info("  " + line)
    return summary


def register(name, logger):
    """Register one of NAMES (called by the bundle for each command in pyproject.toml)."""
    from chimerax.core.commands import BoolArg, CmdDesc, IntArg, SaveFileNameArg, StringArg
    from chimerax.core.commands import register as register_command

    if name == "ngff status":
        desc = CmdDesc(
            keyword=[("json", BoolArg), ("file", SaveFileNameArg)],
            synopsis="Show what the NGFF series are doing (cache, reads, gate, player)",
        )
        func = ngff_status
    elif name == "ngff trace start":
        desc = CmdDesc(
            optional=[("path", StringArg)],
            keyword=[("interval", IntArg), ("stall", IntArg), ("events", BoolArg)],
            synopsis="Write a timeline of the NGFF playback machinery (a .jsonl file or a folder)",
        )
        func = ngff_trace_start
    elif name == "ngff trace stop":
        desc = CmdDesc(synopsis="Stop the NGFF trace and write its summary")
        func = ngff_trace_stop
    else:
        raise ValueError(f"no such command: {name}")
    register_command(name, desc, func, logger=logger)
