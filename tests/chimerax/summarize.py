"""Tables and named metrics of playback.py and scrub.py runs, with thresholds. Standard library only:
  python3 -I tests/chimerax/summarize.py <run.json>... [--check KEY<=VALUE ...]
  python3 -I tests/chimerax/summarize.py --w0a <W0a-raw folder>
A run is the JSON a script wrote (NGFF_PLAYBACK_OUT / NGFF_SCRUB_OUT) and, next to it, <name>.timeline.json
(NGFF_TIMELINE); either of the two names works. The exit_code in the run JSON is ignored (a progressive
pass sets it when a frame is never drawn at the requested level); GL errors are a metric.

Prints the tables, then one JSON line per run: {"file", "kind", "metrics"}. --check takes expressions
KEY<=VALUE (also >=, <, >, ==, !=) on those metrics (dotted names such as pass_fps.2 or
jump_ms_median.resident_textured); it prints each check with its value and exits 1 when one fails. A metric
that is null fails its check; a key that does not belong to a run's kind (a drag metric of a playback run)
is skipped for that run, and fails when no run has it. --w0a summarizes the wave-0 runs c1 c6 c9 s1 s3 and
checks the numbers the wave-0 findings quote for them.

Both kinds:
  max_main_gap_s (largest main-thread gap: the timeline's beats_over_20ms and consecutive 100 ms
    sampler times; a freeze of the main thread shows here)
  main_gaps_over_100ms ([start_s, gap_s] of every beats_over_20ms gap of 0.1 s or more),
    resize_stalls_over_100ms (those starting from 0.2 s before to 10 s after the timeline's `resize`
    call; null without a resize), resize_phase (the sampler's phase at the call)
Playback metrics:
  resize_recover_s (call to the first frame change after which the drawn frame changes at 15 per
    second or more for 1 s), fps_after_resize (frame changes per second from 5 s to 10 s after the
    resize call)
  pass1_fps, replay_fps_min (min over passes 2+), pass_fps.N (fps of pass N, 1-based)
  stalls_over_100ms (heartbeat gaps over 100 ms while the passes ran, all passes), gl_errors
  max_frame_gap_s (largest gap between consecutive first-ok draws in passes 2+)
  fast_leading (leading run of pass-1 frames whose first-ok draw is less than 0.2 s after the previous
    frame's, the first frame counted from the play request)
  gap_median_ms_from_press (median gap between consecutive drawn frames whose time point changed, any
    level, in pass 1, the first counted from the play request)
  evict_own, evict_total (fine and own blocks), evict_coarse (blocks coarser than the requested level and
    not own: reported only); runs from before the timeline marked them (no `own` field) count a block of
    a level other than the played one as own and nothing as coarse
  settled_pass (first pass in which every frame's first draw is at the requested level), settle_s (play
    request to the first draw of that pass), fine_replay_fps_min (min fps over later passes, counting
    frames drawn at the requested level), fine_pass1_fps (pass-1 frames drawn at the requested level per
    second of pass 1)
Scrub metrics (a drag metric is the median over the run's drags named drag-fwd-30hz-step1, the standard
30 values/s drag; a run has one or more):
  drag_sync_reads, drag_stalls_over_100ms, drag_draw_latency_median_ms (set to the end of the next
  completed draw that shows a time point other than the one before the set, or the value set),
  drag_target_latency_median_ms (set to the first draw showing the value with its own data), drag_fps
  (frames drawn with their own data per second of the drag, a redraw of one counted once),
  jump_ms_median.<class> for resident_textured, resident_untextured, first_after_pass (the first jump
  after the fill pass), gl_errors
"""

import argparse
import glob
import json
import operator
import os
import re
import statistics
import sys

DRAG_NAME = "drag-fwd-30hz-step1"
FAST_GAP_S = 0.2
JUMP_CLASSES = ("resident_textured", "resident_untextured", "first_after_pass")
PLAYBACK_KEYS = {
    "pass1_fps",
    "replay_fps_min",
    "stalls_over_100ms",
    "max_frame_gap_s",
    "evict_own",
    "evict_total",
    "evict_coarse",
    "fast_leading",
    "gl_errors",
    "gap_median_ms_from_press",
    "settled_pass",
    "settle_s",
    "fine_replay_fps_min",
    "fine_pass1_fps",
    "max_main_gap_s",
    "main_gaps_over_100ms",
    "resize_stalls_over_100ms",
    "resize_phase",
    "resize_recover_s",
    "fps_after_resize",
}
SCRUB_KEYS = {
    "drag_sync_reads",
    "drag_stalls_over_100ms",
    "drag_draw_latency_median_ms",
    "drag_target_latency_median_ms",
    "drag_fps",
    "gl_errors",
    "max_main_gap_s",
    "main_gaps_over_100ms",
    "resize_stalls_over_100ms",
    "resize_phase",
}


def belongs(kind, key):
    if kind == "playback":
        return key in PLAYBACK_KEYS or re.fullmatch(r"pass_fps\.\d+", key) is not None
    return key in SCRUB_KEYS or re.fullmatch(r"jump_ms_median\.\w+", key) is not None


def med(values):
    values = [v for v in values if v is not None]
    return statistics.median(values) if values else None


def upper_median(values):
    values = sorted(values)
    return values[len(values) // 2] if values else None


def load(path):
    """(name, run json or None, timeline json or None) for a run or its timeline file."""
    if path.endswith(".timeline.json"):
        run, tl = path[: -len(".timeline.json")] + ".json", path
    else:
        run, tl = path, path[: -len(".json")] + ".timeline.json"
    docs = []
    for p in (run, tl):
        if os.path.exists(p):
            with open(p) as f:
                docs.append(json.load(f))
        else:
            docs.append(None)
    if docs[0] is None and docs[1] is None:
        raise SystemExit(f"summarize: neither {run} nor {tl} exists")
    return os.path.basename(run)[: -len(".json")], docs[0], docs[1]


def max_main_gap_s(tl):
    """Longest time the main thread did not return to its event loop: the larger of the
    timeline's beats_over_20ms gaps and the gaps between consecutive sampler ticks; None
    without either."""
    if tl is None:
        return None
    gaps = [g for g, _ in tl.get("beats_over_20ms") or []]
    at = [s["at"] for s in tl.get("samples") or []]
    gaps += [at[i + 1] - at[i] for i in range(len(at) - 1)]
    return max(gaps) if gaps else None


def main_gaps_over(tl, limit=0.1):
    """[[start_s, gap_s]] of every beats_over_20ms gap of `limit` s or more, in time order
    (start = the beat's end time less the gap); [] if none; None without a timeline."""
    if tl is None:
        return None
    gaps = [[round(end - g, 3), g] for g, end in tl.get("beats_over_20ms") or [] if g >= limit]
    return sorted(gaps)


def resize_call_at(tl):
    """The resize call's time in the timeline's clock, or None."""
    rec = (tl or {}).get("resize")
    return None if not rec else rec.get("call_at")


def resize_stalls(tl, limit=0.1, before=0.2, after=10.0):
    """The main_gaps_over entries starting from `before` s before to `after` s after the resize call
    (edges included); None when the timeline has no resize call."""
    call_at = resize_call_at(tl)
    if call_at is None:
        return None
    eps = 1e-6
    return [
        gap
        for gap in main_gaps_over(tl, limit)
        if call_at - before - eps <= gap[0] <= call_at + after + eps
    ]


def resize_phase(tl):
    """The phase of the last sampler record at or before the resize call; None without either."""
    call_at = resize_call_at(tl)
    if call_at is None:
        return None
    phase = None
    for s in tl.get("samples") or []:
        if s["at"] <= call_at:
            phase = s.get("phase")
    return phase


def frame_changes(run, tl):
    """Times of the ok draws whose time point differs from the previous ok draw's; None without
    draws. Draw times are `at`, the clock of the timeline (both are seconds since the script's
    start)."""
    draws = (run or {}).get("draws") or (tl or {}).get("draws")
    if not draws:
        return None
    times, prev = [], None
    for d in sorted(draws, key=lambda d: d["at"]):
        if not d.get("ok"):
            continue
        if d["t"] != prev:
            times.append(d["at"])
        prev = d["t"]
    return times


def resize_recover_s(run, tl, fps=15.0, window=1.0):
    """Seconds from the resize call to the earliest frame change w0 (at or after the call) such that
    `fps * window` or more frame changes fall in [w0, w0 + window); None without a resize or such a
    window."""
    call_at = resize_call_at(tl)
    changes = frame_changes(run, tl)
    if call_at is None or changes is None:
        return None
    for w0 in (c for c in changes if c >= call_at):
        if sum(w0 <= c < w0 + window for c in changes) >= fps * window:
            return round(w0 - call_at, 3)
    return None


def fps_after_resize(run, tl, start=5.0, length=5.0):
    """Frame changes per second in [call_at + start, call_at + start + length); None without a
    resize or draws."""
    call_at = resize_call_at(tl)
    changes = frame_changes(run, tl)
    if call_at is None or changes is None:
        return None
    lo = call_at + start
    return sum(lo <= c < lo + length for c in changes) / length


def line_value(doc, key):
    for k, v in (doc or {}).get("lines") or []:
        if k == key:
            return v
    return None


def play_level(run, tl):
    for doc in (run, tl):
        if doc and doc.get("play_level") is not None:
            return int(doc["play_level"])
        v = line_value(doc, "play_level")
        if v is not None:
            return int(v)
    return None


def fast_leading(first_ok, anchor):
    """Leading frames whose first-ok draw follows the one before it (the first: the play request) by
    less than FAST_GAP_S."""
    n, prev = 0, anchor
    for at in first_ok:
        if prev is None or at - prev >= FAST_GAP_S:
            break
        n, prev = n + 1, at
    return n


def evictions(run, tl):
    """(records, own, total, coarse, by_level, by_caller) of the timeline's evictions, or None."""
    if tl is None:
        return None
    level = play_level(run, tl)
    own = total = coarse = 0
    by_level, by_caller, by_kind = {}, {}, {}
    for e in tl.get("evictions", []):
        if isinstance(e, dict):
            is_own, is_coarse = bool(e.get("own")), bool(e.get("coarse"))
            lv, caller = e.get("level"), e.get("caller")
        else:  # [time, c, t, level, caller, phase]: no key kind; own = any level but the played one
            lv, caller = e[3], e[4]
            is_own, is_coarse = level is not None and lv != level, False
        kind = "own" if is_own else ("coarse" if is_coarse else "fine")
        by_kind[kind] = by_kind.get(kind, 0) + 1
        by_level[lv] = by_level.get(lv, 0) + 1
        by_caller[caller] = by_caller.get(caller, 0) + 1
        own += is_own
        coarse += is_coarse and not is_own
        total += not is_coarse or is_own
    return {
        "own": own,
        "total": total,
        "coarse": coarse,
        "by_level": by_level,
        "by_caller": by_caller,
        "by_kind": by_kind,
    }


def playback_metrics(run, tl):
    passes = (run or {}).get("passes_summary") or (tl or {}).get("summary_passes") or []
    m = {}
    fps = [p["fps"] for p in passes]
    for i, v in enumerate(fps):
        m[f"pass_fps.{i + 1}"] = v
    m["pass1_fps"] = fps[0] if fps else None
    m["replay_fps_min"] = min(fps[1:]) if len(fps) > 1 else None
    m["stalls_over_100ms"] = sum(p["stall_over_100ms"] for p in passes) if passes else None
    if run is not None and "gl_errors" in run:
        m["gl_errors"] = len(run["gl_errors"])
    else:
        v = line_value(run or tl, "gl_errors")
        m["gl_errors"] = None if v is None else int(v)
    calls = [c for p in passes for c in p.get("frame_records", [])] or (tl or {}).get("calls") or []
    calls = sorted(calls, key=lambda c: c["k"])
    first_ok = lambda ps: sorted(
        c["first_ok"] for c in calls if c["pass"] in ps and "first_ok" in c
    )  # noqa: E731
    later = first_ok(range(1, 1 << 20))
    gaps = [b - a for a, b in zip(later, later[1:])]
    m["max_frame_gap_s"] = max(gaps) if gaps else None
    anchor = passes[0].get("anchor_s") if passes else None
    first = first_ok((0,))
    m["fast_leading"] = fast_leading(first, anchor) if first and anchor is not None else None
    # gap between the frames of pass 1 whose time point changed, any level
    draws = (run or {}).get("draws") or (tl or {}).get("draws") or []
    pass1 = [c for c in calls if c["pass"] == 0 and "drawn_at" in c]
    if draws and pass1 and anchor is not None:
        end = max(c["drawn_at"] for c in pass1)
        before = [d for d in draws if d["at"] < anchor]
        prev_t = before[-1]["t"] if before else None
        times = [anchor]
        for d in draws:
            if anchor <= d["at"] <= end and d["t"] != prev_t:
                times.append(d["at"])
                prev_t = d["t"]
        g = [b - a for a, b in zip(times, times[1:])]
        m["gap_median_ms_from_press"] = statistics.median(g) * 1000 if g else None
    else:
        m["gap_median_ms_from_press"] = None
    ev = evictions(run, tl)
    m["evict_own"] = None if ev is None else ev["own"]
    m["evict_total"] = None if ev is None else ev["total"]
    m["evict_coarse"] = None if ev is None else ev["coarse"]
    # settling: a pass settles when every frame's first draw already shows the requested level
    settled = None
    for p in passes:
        cs = p.get("frame_records", [])
        if (
            cs
            and len(cs) == p["frames"]
            and all("first_ok" in c and c["first_ok"] == c.get("drawn_at") for c in cs)
        ):
            settled = p["pass"]
            break
    m["settled_pass"] = settled
    m["settle_s"] = None
    m["fine_replay_fps_min"] = None
    if settled is not None:
        first_frame = next((c for c in passes[settled - 1]["frame_records"] if c["i"] == 0), None)
        if first_frame is not None and anchor is not None and "drawn_at" in first_frame:
            m["settle_s"] = first_frame["drawn_at"] - anchor
        after = [
            sum("first_ok" in c for c in p["frame_records"]) / p["wall_s"] for p in passes[settled:]
        ]
        m["fine_replay_fps_min"] = min(after) if after else None
    p1 = passes[0] if passes else None
    m["fine_pass1_fps"] = (
        sum("first_ok" in c for c in p1["frame_records"]) / p1["wall_s"]
        if p1 and p1.get("frame_records")
        else None
    )
    m["max_main_gap_s"] = max_main_gap_s(tl)
    m["main_gaps_over_100ms"] = main_gaps_over(tl)
    m["resize_stalls_over_100ms"] = resize_stalls(tl)
    m["resize_phase"] = resize_phase(tl)
    m["resize_recover_s"] = resize_recover_s(run, tl)
    m["fps_after_resize"] = fps_after_resize(run, tl)
    return m, passes, ev


def scrub_metrics(run, tl):
    doc = run if run is not None and "actions" in run else tl
    actions = doc.get("actions") or []
    drags = [d for d in doc.get("drags") or [] if d["name"].startswith(DRAG_NAME)]
    m = {}
    m["drag_sync_reads"] = med([len(d["sync_reads"]) for d in drags])
    m["drag_stalls_over_100ms"] = med([d["beat_gaps_over_100ms"] for d in drags])
    m["drag_target_latency_median_ms"] = med([d["latency_ms_median"] for d in drags])
    draw = []
    for d in drags:
        lat = [x["shown_s"] for x in d["per_value"] if x.get("shown_s") is not None]
        draw.append(None if not lat else upper_median(lat) * 1000)
    m["drag_draw_latency_median_ms"] = med(draw)
    m["drag_fps"] = med(
        [
            d["distinct_ok_draws"] / d["drag_s"]
            for d in drags
            if "distinct_ok_draws" in d and d["drag_s"]
        ]
    )
    classes = {name: [] for name in JUMP_CLASSES}
    for a in actions:
        if a.get("after_pass"):
            classes["first_after_pass"].append(a["own_draw_s"] * 1000)
        elif a.get("resident_before"):
            key = "resident_textured" if a.get("textured_before") else "resident_untextured"
            classes[key].append(a["own_draw_s"] * 1000)
    for name, v in classes.items():
        m[f"jump_ms_median.{name}"] = med(v)
    if run is not None and "gl_errors" in run:
        m["gl_errors"] = len(run["gl_errors"])
    else:
        v = line_value(run or tl, "gl_errors")
        m["gl_errors"] = None if v is None else int(v)
    m["max_main_gap_s"] = max_main_gap_s(tl)
    m["main_gaps_over_100ms"] = main_gaps_over(tl)
    m["resize_stalls_over_100ms"] = resize_stalls(tl)
    m["resize_phase"] = resize_phase(tl)
    return m, actions, doc.get("drags") or []


def fmt(v, digits=2):
    return "-" if v is None else (f"{v:.{digits}f}" if isinstance(v, float) else str(v))


def print_resize(m):
    for key in (
        "main_gaps_over_100ms",
        "resize_stalls_over_100ms",
        "resize_phase",
        "resize_recover_s",
        "fps_after_resize",
    ):
        if m.get(key) is not None:
            print(f"  {key}: {m[key]}")


def print_playback(name, passes, ev, m):
    print(f"== {name} (playback, {len(passes)} passes)")
    print("  pass frames  wall_s    fps  holds  stalls>100ms stall_max_ms gl_errors drawn_ok")
    for p in passes:
        ok = sum("first_ok" in c for c in p.get("frame_records", []))
        print(
            f"  {p['pass']:4d} {p['frames']:6d} {p['wall_s']:7.2f} {p['fps']:6.2f} {fmt(p['holds']):>6} "
            f"{p['stall_over_100ms']:13d} {p['stall_max_ms']:12.1f} {len(p.get('gl_errors', [])):9d} {ok:8d}"
        )
    if ev is not None:
        print(
            f"  evictions: total {ev['total']} (own {ev['own']}), coarse {ev['coarse']}; by level {ev['by_level']}; "
            f"by caller {ev['by_caller']}; by kind {ev['by_kind']}"
        )
    print(
        f"  fast leading frames {fmt(m['fast_leading'])}; settled pass {fmt(m['settled_pass'])} "
        f"(settle {fmt(m['settle_s'], 3)} s); gap median from press {fmt(m['gap_median_ms_from_press'], 0)} ms; "
        f"max frame gap after pass 1 {fmt(m['max_frame_gap_s'], 3)} s"
    )
    print_resize(m)


def print_scrub(name, actions, drags, m):
    print(f"== {name} (scrub, {len(actions)} jumps, {len(drags)} drags)")
    by = {}
    for a in actions:
        cls = a["class"]
        if cls.startswith("neighbour"):
            cls = "neighbour"
        key = (
            cls + (" [after pass]" if a.get("after_pass") else ""),
            "res" if a["resident_before"] else "NONres",
            "tex" if a["textured_before"] else "notex",
        )
        by.setdefault(key, []).append(a)
    for key, v in sorted(by.items()):
        own = [a["own_draw_s"] * 1000 for a in v]
        stall = [a["max_beat_gap_ms"] for a in v]
        sync = sum(len(a["sync_reads"]) for a in v)
        sr = [r[1] * 1000 for a in v for r in a["sync_reads"]]
        print(
            f"  {key[0]:34s} {key[1]:6s} {key[2]:5s} n={len(v):2d} own_draw ms median {statistics.median(own):6.0f} "
            f"min {min(own):5.0f} max {max(own):6.0f} | stall max median {statistics.median(stall):5.0f} | "
            f"sync reads {sync}" + (f" (median {statistics.median(sr):.0f} ms)" if sr else "")
        )
    for d in drags:
        lat = [x["shown_s"] for x in d["per_value"] if x.get("shown_s") is not None]
        draw = None if not lat else upper_median(lat) * 1000
        fps = (
            d["distinct_ok_draws"] / d["drag_s"]
            if "distinct_ok_draws" in d and d["drag_s"]
            else None
        )
        print(
            f"  DRAG {d['name']:22s} values {d['values']:3d} @ {d['period_ms']:3d} ms: drawn-own {d['values_drawn_own']:3d} "
            f"target latency med/p95/max {d['latency_ms_median']}/{d['latency_ms_p95']}/{d['latency_ms_max']} ms; "
            f"draw latency med {fmt(draw, 1)} ms; fps {fmt(fps)}; frame gap med/max {d['draw_gap_ms_median']}/"
            f"{d['draw_gap_ms_max']} ms; sync reads {len(d['sync_reads'])}; stalls>100ms {d['beat_gaps_over_100ms']} "
            f"(max {d['max_beat_gap_ms']} ms)"
        )
    print_resize(m)


def summarize(path):
    name, run, tl = load(path)
    scrub = (run is not None and "actions" in run) or (run is None and "actions" in tl)
    if scrub:
        m, actions, drags = scrub_metrics(run, tl)
        print_scrub(name, actions, drags, m)
        kind = "scrub"
    else:
        m, passes, ev = playback_metrics(run, tl)
        print_playback(name, passes, ev, m)
        kind = "playback"
    rounded = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in m.items()}
    print(json.dumps({"file": name, "kind": kind, "metrics": rounded}))
    return name, kind, rounded


OPS = {
    "<=": operator.le,
    ">=": operator.ge,
    "==": operator.eq,
    "!=": operator.ne,
    "<": operator.lt,
    ">": operator.gt,
}


def parse_check(text):
    mt = re.fullmatch(r"([\w.]+)(<=|>=|==|!=|<|>)(-?[\d.]+(?:e-?\d+)?)", text.strip())
    if mt is None:
        raise SystemExit(f"summarize: cannot read the check {text!r} (KEY<=VALUE)")
    return mt.group(1), mt.group(2), float(mt.group(3))


def run_checks(results, checks):
    """results: [(name, kind, metrics)]; True when every check passed."""
    ok = True
    for key, op, want in checks:
        seen = False
        for name, kind, m in results:
            if not belongs(kind, key):
                continue
            seen = True
            v = m.get(key)
            good = v is not None and OPS[op](v, want)
            ok = ok and good
            print(f"CHECK {'PASS' if good else 'FAIL'} {name} {key}{op}{want:g} value={v}")
        if not seen:
            ok = False
            print(f"CHECK FAIL {key}{op}{want:g}: no run has this metric")
    return ok


# the numbers the wave-0 findings quote: (run prefix, key, low, high)
W0A_EXPECTED = [
    ("c1", "pass1_fps", 1.82, 1.84),
    ("c1", "pass_fps.2", 16.11, 16.13),
    ("c1", "replay_fps_min", 16.11, 16.13),
    ("c6", "fast_leading", 34, 38),
    ("c9", "pass_fps.2", 6.70, 6.72),
    ("c9", "pass_fps.3", 4.15, 4.17),
    ("c9", "evict_total", 1385, 1385),
    ("c9", "evict_own", 1120, 1120),
    ("s3", "drag_target_latency_median_ms", 846, 848),
    ("s3", "drag_sync_reads", 256, 256),
    ("s3", "drag_stalls_over_100ms", 86, 86),
    ("s1", "drag_target_latency_median_ms", 109, 111),
    ("s1", "drag_stalls_over_100ms", 34, 34),
]


def w0a(folder):
    results = {}
    for prefix in ("c1", "c6", "c9", "s1", "s3"):
        found = sorted(
            p
            for p in glob.glob(os.path.join(folder, f"{prefix}-*.json"))
            if not p.endswith(".timeline.json")
        )
        if len(found) != 1:
            raise SystemExit(f"summarize: expected one {prefix}-*.json in {folder}, found {found}")
        results[prefix] = summarize(found[0])[2]
    ok = True
    for prefix, key, lo, hi in W0A_EXPECTED:
        v = results[prefix].get(key)
        good = v is not None and lo <= v <= hi
        ok = ok and good
        print(f"W0A {'PASS' if good else 'FAIL'} {prefix} {key}={v} (expected {lo:g}..{hi:g})")
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("runs", nargs="*", help="run JSON files (or their .timeline.json)")
    ap.add_argument("--check", nargs="+", default=[], metavar="KEY<=VALUE")
    ap.add_argument("--w0a", metavar="FOLDER", help="summarize and check the wave-0 runs in FOLDER")
    args = ap.parse_args()
    ok = True
    if args.w0a:
        ok = w0a(args.w0a)
    results = [summarize(p) for p in args.runs]
    if args.check:
        ok = run_checks(results, [parse_check(c) for c in args.check]) and ok
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
