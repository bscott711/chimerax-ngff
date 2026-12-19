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
