"""trace: the timeline writer core (no ChimeraX needed): records, segments, summary, off switch."""

import json
import os
import sys
import time

import pytest
from cxngff import trace

TYPES = [
    "sample", "block", "handed", "drop", "evict", "sync_read", "stats_now", "hold", "step", "scrub",
    "shown", "player", "stall", "gc", "tex_fill", "tex_install", "replan", "note",
]  # fmt: skip


@pytest.fixture(autouse=True)
def _trace_off():
    trace.stop()
    trace.COUNTS.reset()
    yield
    trace.stop()


def read(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def test_one_of_each_type_between_meta_and_summary(tmp_path):
    path = tmp_path / "t.jsonl"
    tr = trace.start(str(path), interval_ms=100, stall_ms=50, meta={"store": "x.zarr", "nt": 4})
    assert trace.active is tr
    for i, kind in enumerate(TYPES):
        tr.event(kind, i=i)
    summary = trace.stop()
    assert trace.active is None
    recs = read(path)
    kinds = [r["type"] for r in recs]
    # trace start/stop notes bracket the ones emitted here; meta first, summary last
    assert kinds == ["meta", "note"] + TYPES + ["note", "summary"]
    meta = recs[0]
    assert meta["schema"] == 1 and meta["store"] == "x.zarr" and meta["nt"] == 4
    assert meta["interval_ms"] == 100 and meta["stall_ms"] == 50 and meta["pid"] == os.getpid()
    assert all("ts" in r for r in recs)
    assert [r["ts"] for r in recs[1:-1]] == sorted(r["ts"] for r in recs[1:-1])
    assert recs[-1]["records"] == summary["records"] == len(TYPES) + 2
    assert summary["types"]["note"] == 3 and summary["types"]["sample"] == 1
    assert json.loads((tmp_path / "t.summary.json").read_text())["records"] == summary["records"]


def test_summary_aggregates_block_evict_hold_and_stall(tmp_path):
    tr = trace.start(str(tmp_path / "a.jsonl"))
    for ms in (10.0, 20.0, 40.0):
        tr.event("block", level=0, kind="shown", read_ms=ms, enc_bytes=100, dec_bytes=400)
    tr.event("evict", level=1, cause="reduce_use")
    tr.event("hold", cause="blocks", ms=30.0, outcome="timeout")
    tr.event("stall", ms=150.0)
    tr.event("stall", ms=90.0)
    tr.observe("frame", 8.0)
    s = trace.stop()
    b = s["blocks"]["L0/shown"]
    assert b["n"] == 3 and b["enc_bytes"] == 300 and b["dec_bytes"] == 1200
    assert 10 <= b["read_ms"]["p50"] <= 24 and b["read_ms"]["max"] == 40.0
    assert s["evictions"] == {"L1:reduce_use": 1}
    assert s["gate"]["holds"] == {"blocks": 1} and s["gate"]["timeouts"] == 1
    assert [x["ms"] for x in s["top_stalls"]] == [150.0, 90.0]
    assert s["hists"]["frame"]["n"] == 1


def test_rotation_keeps_two_segments_each_starting_with_meta(tmp_path, monkeypatch):
    monkeypatch.setattr(trace, "SEG_MB", 0.0005)  # 500 bytes
    monkeypatch.setattr(trace, "KEEP", 2)
    path = tmp_path / "r.jsonl"
    tr = trace.start(str(path))
    n = 60
    for i in range(n):
        tr.event("block", level=0, kind="own", read_ms=1.0, enc_bytes=10, pad="x" * 40, i=i)
    summary = trace.stop()
    segs = sorted(p.name for p in tmp_path.glob("r*.jsonl"))
    assert len(segs) == 2, segs
    for name in segs:
        assert read(tmp_path / name)[0]["type"] == "meta"
    assert summary["segments"] > 2  # more were written, the older ones were deleted
    # the totals cover the deleted segments too
    on_disk = json.loads((tmp_path / "r.summary.json").read_text())
    assert on_disk["records"] == n + 2 and on_disk["blocks"]["L0/own"]["n"] == n
    assert on_disk["blocks"]["L0/own"]["enc_bytes"] == 10 * n
    # the last segment ends with the summary record
    assert [os.path.basename(p) for p in tr.segments] == sorted(segs, key=lambda n: len(n))
    assert read(tr.segments[-1])[-1]["type"] == "summary"


def test_a_checkpoint_leaves_the_summary_for_a_run_that_never_stops(tmp_path, monkeypatch):
    """A harness that ends with os._exit runs neither atexit nor the quit handler: what is on disk
    then is the last checkpoint, a few seconds old at most (a 10 s run used to have none)."""
    monkeypatch.setattr(trace, "CHECKPOINT_S", 0.05)
    monkeypatch.setattr(trace, "WRITE_EVERY_S", 0.01)
    tr = trace.start(str(tmp_path / "c.jsonl"))
    tr.event("step", t=1)
    done = tmp_path / "c.summary.json"
    end = time.monotonic() + 5
    while not done.exists() and time.monotonic() < end:
        time.sleep(0.01)
    assert json.loads(done.read_text())["types"]["step"] == 1  # no stop() has been called
    assert trace.active is tr


def test_off_writes_nothing_and_a_hook_is_one_attribute_test(tmp_path):
    assert trace.active is None

    def hook():  # how a hook in the bundle is written
        tr = trace.active
        if tr is not None:
            tr.event("step", t=1)

    hook()
    trace.event("step", t=2)  # the module helper is a no-op too
    trace.maybe_sample(0.0)
    assert list(tmp_path.iterdir()) == []
    trace.start(str(tmp_path / "o.jsonl"))
    hook()
    trace.stop()
    assert trace.active is None
    hook()
    trace.event("step", t=3)
    assert [r["type"] for r in read(tmp_path / "o.jsonl")].count("step") == 1
    assert trace.stop() is None  # stopping with none running is harmless


def test_start_twice_is_an_error(tmp_path):
    trace.start(str(tmp_path / "a.jsonl"))
    with pytest.raises(RuntimeError):
        trace.start(str(tmp_path / "b.jsonl"))
    assert not (tmp_path / "b.jsonl").exists()


def test_a_value_that_cannot_be_serialised_becomes_a_counted_note(tmp_path):
    tr = trace.start(str(tmp_path / "n.jsonl"))
    tr.event("block", level=0, bad=object())
    tr.event("block", level=0, kind="own", read_ms=1.0)
    loop = []
    loop.append(loop)
    tr.event("sample", loop=loop)
    s = trace.stop()
    recs = read(tmp_path / "n.jsonl")
    drops = [r for r in recs if r["type"] == "note" and r["text"].startswith("drop ")]
    assert [d["text"].split(":")[0] for d in drops] == ["drop block", "drop sample"]
    assert s["unserialisable"] == 2
    assert [r["type"] for r in recs].count("block") == 1  # the good one still got through
    assert recs[-1]["type"] == "summary"


def test_the_queue_is_bounded_and_counts_what_it_drops(tmp_path, monkeypatch):
    monkeypatch.setattr(trace, "MAX_QUEUE", 10)
    monkeypatch.setattr(trace, "WRITE_EVERY_S", 3600)  # the writer sleeps: nothing drains
    tr = trace.start(str(tmp_path / "q.jsonl"))
    for i in range(25):
        tr.event("step", i=i)
    assert len(tr.queue) <= 10
    s = trace.stop()
    assert s["dropped"] >= 15


@pytest.mark.parametrize("arg", [None, 1, "1", True])
def test_path_resolution_default_folder(arg, tmp_path, monkeypatch):
    monkeypatch.setattr(trace, "DEFAULT_DIR", str(tmp_path / "def"))
    p = trace.resolve_path(arg, now=0, pid=7)
    assert os.path.dirname(p) == str(tmp_path / "def") and os.path.isdir(os.path.dirname(p))
    assert os.path.basename(p).startswith("ngff-trace-") and p.endswith("-7.jsonl")
    if sys.platform != "win32":
        assert (os.stat(tmp_path / "def").st_mode & 0o777) == 0o700


def test_path_resolution_file_and_folder(tmp_path):
    f = trace.resolve_path(str(tmp_path / "sub" / "x.jsonl"))
    assert f == str(tmp_path / "sub" / "x.jsonl") and (tmp_path / "sub").is_dir()
    d = trace.resolve_path(str(tmp_path / "newdir"), pid=3)
    assert os.path.dirname(d) == str(tmp_path / "newdir") and d.endswith("-3.jsonl")


def test_log_bucket_histogram_percentiles():
    h = trace.Hist()
    for ms in range(1, 101):
        h.add(float(ms))
    assert h.n == 100 and h.max == 100.0
    # 19% resolution: the bucket's upper edge is within one bucket above the true value
    assert 50 <= h.quantile(0.5) <= 50 * 1.2
    assert 95 <= h.quantile(0.95) <= 100.0
    assert trace.Hist().quantile(0.5) == 0.0
    h.add(0.0)
    h.add(1e9)  # below and above the buckets: clamped, the maximum still exact
    assert h.max == 1e9 and h.n == 102


def test_counts_are_process_wide_and_reported_as_a_delta(tmp_path):
    trace.COUNTS.sync_n += 5
    tr = trace.start(str(tmp_path / "c.jsonl"))
    trace.COUNTS.sync_n += 2
    trace.COUNTS.sync_s += 0.25
    trace.COUNTS.steps += 1
    s = trace.stop()
    assert s["counts"]["sync_n"] == 2 and s["counts"]["steps"] == 1
    assert s["counts"]["sync_s"] == pytest.approx(0.25)
    assert set(trace.COUNTS.snapshot()) >= {
        "sync_main_n", "scrubs", "stock_fill_n", "stock_fill_s", "offered_n",
        "stats_now_n", "stats_now_s", "stats_approx_n",
    }  # fmt: skip
    assert tr.counts0["sync_n"] == 5
