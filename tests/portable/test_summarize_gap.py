"""tests/chimerax/summarize.py: the metric max_main_gap_s (longest main-thread gap) and its --check.

Synthetic timelines only; standard library and pytest.
"""

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

SUMMARIZE = Path(__file__).resolve().parents[1] / "chimerax" / "summarize.py"
spec = importlib.util.spec_from_file_location("summarize", SUMMARIZE)
summarize = importlib.util.module_from_spec(spec)
spec.loader.exec_module(summarize)


def ticks(start, stop):
    """Sampler ticks every 0.1 s from start to stop (seconds)."""
    return [{"at": start + i * 0.1} for i in range(int(round((stop - start) / 0.1)) + 1)]


def freeze_timeline():
    """10 s of ticks, a 40 s hole, then 10 s more; the largest beat is only 0.3 s."""
    return {"samples": ticks(0, 10) + ticks(50, 60), "beats_over_20ms": [[0.3, 2.0]]}


def regular_timeline():
    """Regular ticks and a largest beat of 0.4 s."""
    return {"samples": ticks(0, 20), "beats_over_20ms": [[0.35, 2.0], [0.4, 9.0]]}


def test_gap_from_samples():
    assert summarize.max_main_gap_s(freeze_timeline()) == pytest.approx(40.0)


def test_gap_from_beats():
    tl = {"samples": ticks(0, 10), "beats_over_20ms": [[2.5, 7.0]]}
    assert summarize.max_main_gap_s(tl) == pytest.approx(2.5)


def test_gap_none():
    assert summarize.max_main_gap_s(None) is None
    assert summarize.max_main_gap_s({}) is None


def run_check(tmp_path, timeline):
    run = tmp_path / "run.json"
    run.write_text(json.dumps({"actions": [], "drags": [], "gl_errors": []}))
    (tmp_path / "run.timeline.json").write_text(json.dumps(timeline))
    return subprocess.run(
        [sys.executable, "-I", str(SUMMARIZE), str(run), "--check", "max_main_gap_s<1"],
        capture_output=True,
        text=True,
    )


def test_check_fails_on_freeze(tmp_path):
    r = run_check(tmp_path, freeze_timeline())
    assert r.returncode == 1, r.stdout + r.stderr
    assert "CHECK FAIL run max_main_gap_s<1" in r.stdout


def test_check_passes_without_freeze(tmp_path):
    r = run_check(tmp_path, regular_timeline())
    assert r.returncode == 0, r.stdout + r.stderr
    assert "CHECK PASS run max_main_gap_s<1" in r.stdout


def test_playback_has_key():
    assert summarize.belongs("playback", "max_main_gap_s")
    assert summarize.belongs("scrub", "max_main_gap_s")


def resize_timeline(beats, call_at=30.0):
    return {
        "samples": [
            {"at": 10.0, "phase": "fill"},
            {"at": 29.9, "phase": "play"},
            {"at": 30.0, "phase": "play2"},
            {"at": 30.1, "phase": "after"},
        ],
        "beats_over_20ms": beats,
        "resize": {"call_at": call_at},
    }


def test_main_gaps_over_limit_and_order():
    tl = {"beats_over_20ms": [[0.5, 20.0], [0.09, 9.0], [0.1, 5.1], [36.0, 3.0]]}
    assert summarize.main_gaps_over(tl) == [[-33.0, 36.0], [5.0, 0.1], [19.5, 0.5]]
    assert summarize.main_gaps_over(tl, limit=1.0) == [[-33.0, 36.0]]
    assert summarize.main_gaps_over({"beats_over_20ms": [[0.05, 1.0]]}) == []
    assert summarize.main_gaps_over(None) is None


def test_resize_stalls_window_edges():
    # starts (end - gap): 29.8 (lower edge), 29.79 (outside), 40.0 (upper edge), 40.1 (outside),
    # 30.5
    beats = [[0.2, 30.0], [0.2, 29.99], [0.5, 40.5], [0.5, 40.6], [1.0, 31.5], [0.05, 30.5]]
    got = summarize.resize_stalls(resize_timeline(beats))
    assert got == [[29.8, 0.2], [30.5, 1.0], [40.0, 0.5]]


def test_resize_stalls_none_without_resize():
    tl = {"beats_over_20ms": [[1.0, 5.0]], "samples": []}
    assert summarize.resize_stalls(tl) is None
    assert summarize.resize_stalls(None) is None
    assert summarize.resize_stalls({"resize": {"error": "x"}}) is None


def test_resize_phase_lookup():
    tl = resize_timeline([])
    assert summarize.resize_phase(tl) == "play2"
    tl["resize"]["call_at"] = 29.95
    assert summarize.resize_phase(tl) == "play"
    tl["resize"]["call_at"] = 5.0
    assert summarize.resize_phase(tl) is None
    assert summarize.resize_phase({"samples": []}) is None


def frames(start, stop, rate, t0=0):
    """Ok draws showing a new time point every 1/rate s from start to stop."""
    n = int(round((stop - start) * rate))
    return [{"at": start + i / rate, "t": t0 + i, "ok": True} for i in range(n)]


def test_resize_recover_after_gap():
    tl = resize_timeline([])
    draws = frames(20.0, 30.0, 20) + frames(33.0, 40.0, 20, t0=1000)
    # a redraw of the same frame and a not-ok draw must not count as frame changes
    draws += [{"at": 33.01, "t": 1000, "ok": True}, {"at": 33.02, "t": 5, "ok": False}]
    assert summarize.resize_recover_s({"draws": draws}, tl) == pytest.approx(3.0)
    assert summarize.resize_recover_s(None, dict(tl, draws=draws)) == pytest.approx(3.0)


def test_resize_recover_never():
    tl = resize_timeline([])
    slow = frames(30.0, 60.0, 5)  # 5 frame changes per second: never 15 in a second
    assert summarize.resize_recover_s({"draws": slow}, tl) is None
    assert summarize.resize_recover_s({"draws": []}, tl) is None
    assert summarize.resize_recover_s({"draws": frames(30, 40, 20)}, {"samples": []}) is None


def test_fps_after_resize_counts_frame_changes():
    tl = resize_timeline([])
    draws = frames(30.0, 35.0, 4) + frames(35.0, 40.0, 10, t0=100) + frames(40.0, 45.0, 50, t0=500)
    assert summarize.fps_after_resize({"draws": draws}, tl) == pytest.approx(10.0)
    assert summarize.fps_after_resize({"draws": draws}, {"samples": []}) is None


def test_resize_keys_belong():
    for key in ("main_gaps_over_100ms", "resize_stalls_over_100ms", "resize_phase"):
        assert summarize.belongs("playback", key)
        assert summarize.belongs("scrub", key)
    assert summarize.belongs("playback", "resize_recover_s")
    assert summarize.belongs("playback", "fps_after_resize")


def test_check_resize_recover_round_trip():
    tl = resize_timeline([])
    good = {"draws": frames(30.0, 40.0, 20)}
    slow = {"draws": frames(30.0, 40.0, 5)}
    for run, want in ((good, True), (slow, False)):
        m, _, _ = summarize.playback_metrics(run, tl)
        results = [("r", "playback", m)]
        assert summarize.run_checks(results, [("resize_recover_s", "<=", 5.0)]) is want
