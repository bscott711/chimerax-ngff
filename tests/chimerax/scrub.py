"""Scrubbing the time slider of a store in the ChimeraX GUI: how long a jump or a drag takes to show a
time point, main-thread stalls and reads on the main thread while it does.

Sibling of playback.py (it loads that file's definitions, everything above its "the run" marker, so the
two measure the same way: what is on screen, the draws, the heartbeat, the probes) and, like it, needs a
display (see run_gui.sh; NGFF_GUI_GL=dcv is the one that measures the GPU):
  NGFF_PLAYBACK_STORE=<store> NGFF_SCRUB_MODE=resident|cap|cold [NGFF_SCRUB_OUT=<file.json>] \\
  [NGFF_TIMELINE=<timeline.json>] [NGFF_SCRUB_WAIT=12] [NGFF_SCRUB_SEED=7] \\
  tests/chimerax/run_gui.sh --exit --script tests/chimerax/scrub.py
Environment (the playback.py ones that apply too, e.g. NGFF_PLAYBACK_PROFILE=1 for stage times):
  NGFF_PLAYBACK_STORE   the store (required)
  NGFF_SCRUB_MODE       resident: fill all time points with one played pass (as fast as the gate allows),
                        then random jumps, neighbour jumps and five drags
                        cap: the same fill, then jumps (to resident, page-cache-warm and cold-from-NFS
                        time points, the resident set read again before each) and one drag; meant with
                        CHIMERAX_NGFF_PREFETCH_GB set so that the cache holds only part of the store
                        cold: no fill; open, step 1, NGFF_SCRUB_WAIT seconds idle (the reader runs),
                        then jumps and a drag while it reads
  NGFF_SCRUB_OUT        JSON file: `actions` (one record per jump) and `drags` (one per drag, with per
                        set value: when it was set, the time point on screen before, the next completed
                        draw after it and the first one that shows it or a change) (default:
                        NGFF_PLAYBACK_OUT)
  NGFF_SCRUB_WAIT       cold mode: seconds idle before the first jump (default 12)
  NGFF_SCRUB_SEED       the random choice of time points (default 7)
  NGFF_TIMELINE         see timeline.py
A jump (`jump`): the series slider's set_slider(t), as a typed time or a click does; the time from the call
to the first frame drawn with t on screen and its own data at the requested level (`own_draw_s`). The first
jump after the fill pass is marked `after_pass`. A drag (`drag`): a precise timer sets one value per
period from a Qt timer; per value, `own_s` is the time to the first frame that shows it with its own data
(`shown_s`, the time to the first draw after it that shows a different time point than before the set, or
the value itself, whatever its level). Summaries: summarize.py.
"""

import os
import random

HERE = os.path.dirname(os.path.abspath(__file__))
_PLAYBACK = os.path.join(HERE, "playback.py")
with open(_PLAYBACK) as _f:
    _text = _f.read()
_cut = _text.index("# -- the run ---")
exec(compile(_text[:_cut], _PLAYBACK, "exec"), globals())  # noqa: S102 - the shared definitions

# -- scrubbing ---------------------------------------------------------------------------------------

mode = os.environ.get("NGFF_SCRUB_MODE", "resident")
if mode not in ("resident", "cap", "cold"):
    raise SystemExit(f"NGFF_SCRUB_MODE must be resident, cap or cold, not {mode!r}")
scrub_wait = float(os.environ.get("NGFF_SCRUB_WAIT", "12"))
seed = int(os.environ.get("NGFF_SCRUB_SEED", "7"))
scrub_out = os.environ.get("NGFF_SCRUB_OUT", "").strip() or out_path
rng = random.Random(seed)
actions = []  # one record per jump
drags = []  # one record per drag
keep = []
watcher = None
after_pass = [False]  # the next jump is the first after the fill pass
summary = {
    "store": store,
    "mode": mode,
    "wait": scrub_wait,
    "seed": seed,
    "epoch": time.time(),
    "gl": os.environ.get("NGFF_GUI_GL", ""),
}
exit_code = 0
timeline = None  # tests/chimerax/timeline.py, when NGFF_TIMELINE=<out.json> is set
if os.environ.get("NGFF_TIMELINE", "").strip():
    sys.path.insert(0, HERE)
    import timeline as timeline_module

    timeline = timeline_module.load(globals())


def the_slider():
    from chimerax.map_series.slider import MapSeriesSlider

    found = getattr(session, "_map_series_sliders", [])  # noqa: F821
    if found:
        return found[0], True
    s = MapSeriesSlider(session, series=series)  # noqa: F821
    keep.append(s)
    return s, False


def live_prefetcher():
    found = getattr(session, "ngff_prefetchers", [])  # noqa: F821
    live = [p for p in found if not getattr(p, "closed", False)]
    return live[-1] if live else None


def state_of(t):
    """(resident, textured) of time point t now, from the prefetcher."""
    p = live_prefetcher()
    if p is None:
        return None, None
    from chimerax.ngff.prefetch import has_texture

    res = p._state(t) == "ready"
    tex = all((v := p.series[c].maps[t]) is not None and has_texture(v) for c in p._requests)
    return res, tex


def stage_summary(lo, hi):
    by = {}
    for label, t1, dur in stages:
        if lo <= t1 <= hi:
            n, tot, mx = by.get(label, (0, 0.0, 0.0))
            by[label] = (n + 1, tot + dur, max(mx, dur))
    return {
        k: [n, round(tot * 1000, 1), round(mx * 1000, 1)]
        for k, (n, tot, mx) in sorted(by.items(), key=lambda kv: -kv[1][1])
        if tot >= 0.002
    }


def beats_gap(lo, hi):
    return max(
        [b - a for a, b in zip(beats, beats[1:], strict=False) if a < hi and b > lo] or [0.0]
    )


def jump(slider, t, cls, settle_s=1.0, extra=None):
    """Slider to time point t (a typed time or one click on the slider); seconds to the first drawn frame
    that shows t with its own data."""
    p = live_prefetcher()
    res, tex = state_of(t)
    built0 = p.built if p else None
    reads0 = len(sync_reads)
    n0 = len(draws)
    cur0 = shown_t()
    first_after_pass = after_pass[0]
    after_pass[0] = False
    t1 = time.perf_counter()
    slider.set_slider(t)
    t_ret = time.perf_counter()
    pump(
        lambda: any(d["t"] == t and d["ok"] for d in draws[n0:]), f"show t={t} ({cls})", timeout=90
    )
    t2 = next(d["at"] for d in draws[n0:] if d["t"] == t and d["ok"]) + T0
    first_draw = draws[n0]["at"] + T0 if len(draws) > n0 else None
    rec = {
        "t": t,
        "from": cur0,
        "class": cls,
        "after_pass": first_after_pass,
        "resident_before": res,
        "textured_before": tex,
        "call_return_s": round(t_ret - t1, 4),
        "first_draw_s": None if first_draw is None else round(first_draw - t1, 4),
        "own_draw_s": round(t2 - t1, 4),
        "draws": len(draws) - n0,
        "sync_reads": [
            [round(r[0] - t1, 3), round(r[1], 3), r[2], r[3]] for r in sync_reads[reads0:]
        ],
        "built_ahead_during": None if p is None else p.built - built0,
        "max_beat_gap_ms": round(beats_gap(t1, t2) * 1000, 1),
        "stages": stage_summary(t1, t2 + 0.001),
        "at": rel(t1),
    }
    if extra:
        rec.update(extra)
    actions.append(rec)
    line(
        "jump",
        f"t {cur0}->{t} [{cls}] res={res} tex={tex} own_draw {rec['own_draw_s'] * 1000:.0f} ms "
        f"(call {rec['call_return_s'] * 1000:.0f} ms, sync reads {len(rec['sync_reads'])}, "
        f"stall {rec['max_beat_gap_ms']:.0f} ms)",
    )
    sit(settle_s)
    return rec


def drag(slider, name, values, period_s):
    """Set the slider to each of `values` every period_s from a Qt timer (a steady drag); per value: time to
    the first frame drawn showing it (own data), or never (superseded before it was drawn)."""
    from Qt.QtCore import Qt, QTimer

    p = live_prefetcher()
    built0 = p.built if p else None
    n0 = len(draws)
    reads0 = len(sync_reads)
    sets = []  # (perf, value, time point on screen before the set)
    it = iter(values)
    state = {"done": False}

    def tick():
        try:
            v = next(it)
        except StopIteration:
            state["done"] = True
            tm.stop()
            return
        sets.append((time.perf_counter(), v, shown_t()))
        slider.set_slider(v)

    tm = QTimer()
    tm.setTimerType(Qt.TimerType.PreciseTimer)
    tm.timeout.connect(tick)
    cur0 = shown_t()
    t1 = time.perf_counter()
    tm.start(max(1, int(period_s * 1000)))
    pump(lambda: state["done"], f"drag {name}", timeout=120)
    t_last = time.perf_counter()
    sit(1.5)  # the last values get drawn
    per = []
    for i, (ts, v, before) in enumerate(sets):
        nxt = sets[i + 1][0] if i + 1 < len(sets) else float("inf")
        after = [d for d in draws[n0:] if d["at"] + T0 >= ts]
        own = next((d["at"] + T0 for d in after if d["t"] == v and d["ok"]), None)
        anyd = next((d["at"] + T0 for d in after if d["t"] == v), None)
        nxt_draw = after[0] if after else None  # the next completed draw after the set
        shown = next((d for d in after if d["t"] != before or d["t"] == v), None)
        per.append(
            {
                "v": v,
                "set_at": round(ts - t1, 4),
                "own_s": None if own is None else round(own - ts, 4),
                "any_s": None if anyd is None else round(anyd - ts, 4),
                "superseded": own is None or own > nxt,
                "before": before,
                "next_t": None if nxt_draw is None else nxt_draw["t"],
                "next_s": None if nxt_draw is None else round(nxt_draw["at"] + T0 - ts, 4),
                "shown_t": None if shown is None else shown["t"],
                "shown_s": None if shown is None else round(shown["at"] + T0 - ts, 4),
            }
        )
    drawn_own = [x for x in per if x["own_s"] is not None]
    lat = sorted(x["own_s"] for x in drawn_own)
    drawn_ts = sorted(d["at"] for d in draws[n0:] if d["ok"])
    gaps = [b - a for a, b in zip(drawn_ts, drawn_ts[1:], strict=False)]
    distinct = 0  # frames drawn with their own data during the drag, a redraw of one counted once
    prev_ok = cur0
    for d in draws[n0:]:
        if t1 <= d["at"] + T0 <= t_last and d["ok"] and d["t"] != prev_ok:
            distinct += 1
        if d["ok"]:
            prev_ok = d["t"]
    rec = {
        "name": name,
        "period_ms": round(period_s * 1000),
        "values": len(sets),
        "drag_s": round(t_last - t1, 3),
        "values_drawn_own": len(drawn_own),
        "values_drawn_in_time": sum(1 for x in per if not x["superseded"]),
        "draws": len(draws) - n0,
        "ok_draws": len(drawn_ts),
        "distinct_ok_draws": distinct,
        "latency_ms_median": None if not lat else round(lat[len(lat) // 2] * 1000, 1),
        "latency_ms_p95": None if not lat else round(lat[int(len(lat) * 0.95)] * 1000, 1),
        "latency_ms_max": None if not lat else round(lat[-1] * 1000, 1),
        "draw_gap_ms_median": None if not gaps else round(sorted(gaps)[len(gaps) // 2] * 1000, 1),
        "draw_gap_ms_max": None if not gaps else round(max(gaps) * 1000, 1),
        "sync_reads": [
            [round(r[0] - t1, 3), round(r[1], 3), r[2], r[3]] for r in sync_reads[reads0:]
        ],
        "built_ahead_during": None if p is None else p.built - built0,
        "max_beat_gap_ms": round(beats_gap(t1, t_last) * 1000, 1),
        "beat_gaps_over_100ms": sum(
            1
            for a, b in zip(beats, beats[1:], strict=False)
            if a >= t1 and b <= t_last and b - a > 0.1
        ),
        "stages": stage_summary(t1, t_last),
        "per_value": per,
        "at": rel(t1),
    }
    drags.append(rec)
    line(
        "drag",
        f"{name}: {len(sets)} values every {rec['period_ms']} ms; own-drawn {len(drawn_own)}, "
        f"in time {rec['values_drawn_in_time']}, latency median {rec['latency_ms_median']} / p95 "
        f"{rec['latency_ms_p95']} / max {rec['latency_ms_max']} ms, draw gap median "
        f"{rec['draw_gap_ms_median']} max {rec['draw_gap_ms_max']} ms, distinct own frames {distinct}, "
        f"sync reads {len(rec['sync_reads'])}, stall {rec['max_beat_gap_ms']} ms, "
        f">100ms {rec['beat_gaps_over_100ms']}",
    )
    sit(1.0)
    return rec


def fill_pass():
    """Play every time point once at FPS 60 (as fast as the gate allows), like the first pass of a replay run."""
    n = len(series[0].maps)
    cache = sum(s.number_of_times() for s in series)
    player = Play_Series(
        series,
        session,  # noqa: F821
        range=(0, n - 1, 1),
        start_time=0,
        loop=True,
        max_frame_rate=None,
        rendering_cache_size=cache,
    )
    player.current_time = 0
    t1 = time.perf_counter()
    n0 = len(draws)
    player.play()
    try:
        pump(
            lambda: len({d["t"] for d in draws[n0:] if d["ok"]}) >= n,
            "fill pass",
            timeout=120,
            progress=lambda: len(draws),
        )
    finally:
        player.stop()
    line("fill_pass_s", f"{time.perf_counter() - t1:.2f}")
    sit(1.0)
    after_pass[0] = True


def resident_set():
    p = live_prefetcher()
    return [t for t in range(p.nt) if p._state(t) == "ready"] if p else []


def evict_page_cache(ts):
    for t in ts:
        r = subprocess.run(
            [
                shutil.which("python3") or "python3",
                "-I",
                os.path.join(HERE, "evict.py"),
                store,
                "--level",
                "0",
                "--t",
                str(t),
            ],
            capture_output=True,
            text=True,
        )
        if r.returncode != 0:
            raise RuntimeError(r.stderr)


def main():
    global series
    from Qt.QtCore import Qt, QTimer

    install_probes()
    install_profile()
    session.triggers.add_handler("frame drawn", on_frame_drawn)  # noqa: F821
    session.update_loop.start_redraw_timer()  # noqa: F821
    beat_timer = QTimer()
    beat_timer.setTimerType(Qt.TimerType.PreciseTimer)
    beat_timer.timeout.connect(on_beat)
    beat_timer.start(HEARTBEAT_MS)
    keep.append(beat_timer)
    line(
        "config",
        f"mode={mode} wait={scrub_wait:g} seed={seed} "
        f"prefetch_gb={os.environ.get('CHIMERAX_NGFF_PREFETCH_GB', '-')}",
    )
    models = run(session, f'open "{store}" format ngff')  # noqa: F821
    m = models[0]
    series = [s for s in (m.map_series if isinstance(m, MultiChannelSeries) else [m])]
    n_times = len(series[0].maps)
    n0 = len(draws)
    pump(lambda: len(draws) > n0 and draws[-1]["ok"], "first image")
    if timeline is not None:
        timeline.install()
    calibrate()
    phase[0] = "step"
    n0 = len(draws)
    apply_step(1)
    calibrate()
    pump(lambda: len(draws) > n0 and draws[-1]["ok"], "draw at step 1")
    line("play_level", requested_level[0])
    summary["play_level"] = requested_level[0]
    slider, auto = the_slider()
    line(
        "slider",
        f"{'the one opened with the store' if auto else 'made here'}; "
        f"sliders={len(getattr(session, '_map_series_sliders', []))} pause_frames={slider.pause_frames}",  # noqa: F821
    )
    summary["slider_auto"] = auto
    phase[0] = "scrub"
    if mode in ("resident", "cap"):
        phase[0] = "fill"
        fill_pass()
        phase[0] = "scrub"
        res = resident_set()
        line("resident_after_fill", f"{len(res)} of {n_times}")
        summary["resident_after_fill"] = res
    else:
        phase[0] = "wait"
        sit(scrub_wait)
        phase[0] = "scrub"
        line("resident_after_wait", f"{len(resident_set())} of {n_times}")

    if mode == "resident":
        order = list(range(n_times))
        rng.shuffle(order)
        for t in order[:24]:
            if t != shown_t():
                jump(slider, t, "random-resident")
        base = 50
        jump(slider, base, "to-base")
        for d in (1, 2, 3, -1, -2, -3, 5, -5, 1, 1, 1, -1):
            base2 = shown_t()
            jump(slider, base2 + d, f"neighbour{d:+d}", settle_s=0.4)
        drag(slider, "drag-fwd-30hz-step1", list(range(0, n_times)), 1 / 30)
        drag(slider, "drag-back-30hz-step1", list(range(n_times - 1, -1, -1)), 1 / 30)
        drag(slider, "drag-fwd-60hz-step1", list(range(0, n_times)), 1 / 60)
        drag(slider, "drag-fwd-30hz-step3", list(range(0, n_times, 3)), 1 / 30)
        drag(slider, "drag-fwd-10hz-step1", list(range(0, 40)), 1 / 10)
    elif mode == "cap":
        sit(
            3.0
        )  # the prefetcher settles after the player stops (its plan changes, blocks are dropped)
        plan = [
            "resident",
            "warm",
            "cold",
            "resident",
            "warm",
            "cold",
            "warm",
            "cold",
            "resident",
            "warm",
            "cold",
            "warm",
        ]
        for cls in plan:
            res = set(resident_set())
            non = [t for t in range(n_times) if t not in res and t != shown_t()]
            line("cap_state", f"resident {len(res)} non-resident {len(non)} shown {shown_t()}")
            if cls == "resident":
                pool = [t for t in sorted(res) if t != shown_t()]
                label = "resident"
            else:
                pool = non
                label = "non-resident-pagecache-warm" if cls == "warm" else "non-resident-cold-nfs"
            if not pool:
                continue
            t = rng.choice(pool)
            if cls == "cold":
                evict_page_cache([t])
                sit(0.2)
            jump(slider, t, label, settle_s=3.0)
        # a drag across the range while only part of it is resident
        drag(slider, "drag-fwd-30hz-step1", list(range(0, n_times)), 1 / 30)
    else:
        res = sorted(resident_set())
        line("cold_resident", f"{res[:3]}..{res[-3:]} n={len(res)}")
        jump(slider, 3, "resident", settle_s=0.5)
        far = [t for t in range(60, 100) if t not in set(resident_set())]
        jump(slider, far[0], "non-resident-cold-nfs", settle_s=3.0)
        jump(slider, 20, "non-resident-or-near", settle_s=3.0)
        drag(slider, "drag-fwd-30hz-step1", list(range(0, n_times)), 1 / 30)
        line("resident_after_drag", f"{len(resident_set())} of {n_times}")
    summary["actions"] = actions
    summary["drags"] = drags


try:
    main()
except SystemExit as e:
    report(f"PLAYBACK error {e}")
    exit_code = 1
except BaseException as e:
    report(f"PLAYBACK error {type(e).__name__}: {e}")
    report(traceback.format_exc())
    exit_code = 1
summary["exit_code"] = exit_code
line("result", "OK" if exit_code == 0 else "FAIL")
summary["lines"] = lines
summary["draws_n"] = len(draws)
summary["gl_errors"] = [list(e) for e in gl_errors]
summary["actions"] = actions
summary["drags"] = drags
if timeline is not None:
    try:
        timeline.finish(extra={"actions": actions, "drags": drags})
    except BaseException as e:
        report(f"TIMELINE error {e!r}")
if scrub_out:
    try:
        with open(scrub_out, "w") as f:
            json.dump(summary, f, indent=1, default=str)
        report(f"PLAYBACK json {scrub_out}")
    except Exception as e:
        report(f"PLAYBACK error writing {scrub_out}: {e!r}")
sys.__stdout__.flush()
os._exit(exit_code)
