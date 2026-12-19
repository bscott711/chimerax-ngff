"""trace: the sampler, the `frame drawn` handler, tick timing and gc callback (W0b B5).

A fake prefetcher with nt = 100, nc = 2 and 400 cached blocks stands in for the real one; the
`_on_new_frame` hook is run on a bare Prefetcher whose `tick` is a stub. No ChimeraX needed."""

import gc
import json
import threading
import time
import types

import pytest
from cxngff import trace
from test_prefetch_reuse import prefetch  # noqa: F401  (a fixture)
from test_upload import block, gl, make, warmed  # noqa: F401  (fixtures and helpers)

NT, NC, NBLOCKS = 100, 2, 400


@pytest.fixture(autouse=True)
def _trace_off(monkeypatch):
    trace.stop()
    trace.COUNTS.reset()
    monkeypatch.setattr(trace, "_env_checked", False)
    for name in ("CHIMERAX_NGFF_TRACE", "CHIMERAX_NGFF_TRACE_MS", "CHIMERAX_NGFF_TRACE_STALL_MS"):
        monkeypatch.delenv(name, raising=False)
    yield
    trace.stop()


class Triggers:
    def __init__(self):
        self.handlers = {}

    def add_handler(self, name, callback):
        self.handlers.setdefault(name, []).append(callback)
        return (name, callback)

    def remove_handler(self, handler):
        self.handlers[handler[0]].remove(handler[1])

    def fire(self, name):
        for callback in list(self.handlers.get(name, [])):
            callback(name, None)

    def count(self, name):
        return len(self.handlers.get(name, []))


class Loop:
    """ChimeraX's update loop timers (seconds of the last frame)."""

    def __init__(self, **times):
        self.last_new_frame_time = 0.001
        self.last_atomic_check_for_changes_time = 0.0005
        self.last_clip_time = 0.0
        self.last_drawing_change_time = 0.001
        self.last_draw_time = 0.004
        for k, v in times.items():
            setattr(self, k, v)


class Session:
    def __init__(self):
        self.triggers = Triggers()
        self.update_loop = Loop()
        self.ngff_prefetchers = []


class FakePrefetcher:
    """What `state_groups` and the frame handler need of a prefetcher: `snapshot()` does a scan of
    nt x nc and a pass over 400 cache entries like the real heavy one, and repeats its last result
    when its change stamp is the same."""

    def __init__(self, session, nt=NT, nc=NC, blocks=NBLOCKS):
        self.session, self.nt, self.closed = session, nt, False
        self.series = [types.SimpleNamespace(last_shown_time=0) for _ in range(nc)]
        self.data = {(c, t): 4096 for c in range(nc) for t in range(nt) for _ in range(1)}
        self.data = dict(list(self.data.items())[:blocks])
        self.stamp, self.last, self.cur, self.player_active = 0, None, 0, False
        self.heavy_calls = 0
        session.ngff_prefetchers.append(self)

    def snapshot(self, heavy=False, now=None):
        out = {
            "t": self.cur, "dir": 1, "mode": "play" if self.player_active else "idle",
            "player_active": self.player_active, "loop": None, "wanted_n": 12, "todo_n": 3,
            "inflight_n": 4, "inflight_by": {"L0c0": 2, "L0c1": 2}, "cache_used": 1 << 30,
            "cache_size": 2 << 30, "handed": len(self.data), "evict_by": {}, "gpu": {"frames": 3},
            "up": {"entries": 1, "finished": 9}, "rereads_by": {}, "read_by": {"L0": [400, 1.0, 0.1, 5, 6]},
            "shown": [[0, 0, 1], [1, 0, 1]],
        }  # fmt: skip
        if heavy:
            self.heavy_calls += 1
            if self.last is not None and self.last[0] == self.stamp:
                return dict(out, **self.last[1], heavy_reused=True)
            ready = [t for t in range(self.nt) if all((c, t) in self.data for c in range(NC))]
            cached = {}
            for (c, _), size in self.data.items():
                row = cached.setdefault(f"L0c{c}", [0, 0])
                row[0] += 1
                row[1] += size
            fields = {"ready_ts": [[0, len(ready) - 1]] if ready else [], "ready_n": len(ready),
                      "ready_run_ahead": 5, "textured_n": 4, "cached_by": cached}  # fmt: skip
            self.last = (self.stamp, fields)
            return dict(out, **fields, heavy_reused=False)
        return out


def read(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def of(recs, kind):
    return [r for r in recs if r["type"] == kind]


@pytest.fixture
def run(tmp_path):
    """(session, prefetcher, tracer, finish) with a trace on a fake session."""
    session = Session()
    pf = FakePrefetcher(session)
    tr = trace.start(str(tmp_path / "t.jsonl"), interval_ms=250, stall_ms=100)
    tr.attach(pf)

    def finish():
        summary = trace.stop()
        return read(tmp_path / "t.jsonl"), summary

    return session, pf, tr, finish


# -- samples -------------------------------------------------------------------------------------


def test_light_and_heavy_samples_heavy_every_fourth(run):
    _, pf, tr, finish = run
    for i in range(9):
        tr.sample(now=100.0 + i * 0.25)
    recs, _ = finish()
    samples = of(recs, "sample")
    assert [s["kind"] for s in samples] == ["heavy", "light", "light", "light"] * 2 + ["heavy"]
    light, heavy = samples[1], samples[0]
    assert set(light) >= {"pf", "proc", "gate", "sync", "tex", "stats_now", "frame", "kind"}
    assert light["pf"][0]["i"] == 0 and "ready_ts" not in light["pf"][0]
    assert heavy["pf"][0]["ready_n"] == NT and heavy["pf"][0]["cached_by"]["L0c0"][0] == NT
    assert pf.heavy_calls == 3


def test_heavy_reused_is_true_only_when_nothing_changed(run):
    _, pf, tr, finish = run
    for i in range(9):
        tr.sample(now=i * 0.25)
        if i == 4:
            pf.stamp += 1  # something changed before the third heavy sample
    recs, summary = finish()
    heavy = [s["pf"][0]["heavy_reused"] for s in of(recs, "sample") if s["kind"] == "heavy"]
    assert heavy == [False, True, False] or heavy == [False, False, True]
    assert summary["trace_cost"]["heavy_reused"] == 1


def test_the_samples_are_json_serialisable_and_carry_the_process_fields(run):
    _, _, tr, finish = run
    rec = tr.sample(now=1.0)
    json.dumps(rec)
    proc = rec["proc"]
    assert isinstance(proc["io_bytes"], int) and isinstance(proc["io_chunks"], int)
    if hasattr(trace.os, "sysconf") and trace._read_file("/proc/self/statm"):
        assert proc["rss"] > 0 and proc["mem_avail"] > 0 and proc["mem_free"] > 0
        assert proc["rchar"] > 0 and "read_bytes" in proc and proc["loadavg1"] is not None
    assert rec["gate"]["holds"] == {"blocks": 0, "texture": 0}
    assert rec["sync"]["n"] == 0 and rec["tex"]["sync_upload_n"] == 0
    finish()


def test_the_measured_cost_of_a_light_and_a_heavy_sample(run):
    _, pf, tr, finish = run
    for i in range(200):
        pf.stamp += 1  # every heavy sample really scans
        tr.sample(now=i * 0.25)
    _, summary = finish()
    cost = summary["trace_cost"]
    print(f"\ntrace cost (nt={NT}, nc={NC}, {NBLOCKS} blocks): {cost}")
    assert cost["light_n"] == 150 and cost["heavy_n"] == 50
    assert cost["light_mean_ms"] < 1.0
    assert cost["heavy_mean_ms"] < 5.0
    assert cost["share_of_interval"] == pytest.approx(cost["mean_ms_per_sample"] / 250, rel=0.05)


def wait_for(predicate, seconds=5.0):
    end = time.monotonic() + seconds
    while not predicate() and time.monotonic() < end:
        time.sleep(0.005)
    return predicate()


def test_the_sampler_opens_no_file_on_the_calling_thread(run, monkeypatch):
    """The /proc fields come from the trace's own thread: a sample (light or heavy) on the main
    thread makes no system call for them, and still has every field of both kinds."""
    _, _, tr, finish = run
    assert wait_for(lambda: tr._files is not None)
    real = trace._read_file
    callers = []
    monkeypatch.setattr(trace, "_read_file", lambda path, size=-1: (
        callers.append(threading.current_thread().name), real(path, size))[1])  # fmt: skip
    mine = threading.current_thread().name
    recs = [tr.sample(now=100.0 + i * 0.25) for i in range(8)]
    assert mine not in callers
    for rec in recs:
        assert isinstance(rec["proc"]["io_bytes"], int) and "_at" not in rec["proc"]
        if hasattr(trace.os, "sysconf") and real("/proc/self/statm"):
            assert rec["proc"]["rss"] > 0 and rec["proc"]["mem_avail"] > 0
            heavy = rec["kind"] == "heavy"
            assert ("rchar" in rec["proc"]) is heavy and ("loadavg1" in rec["proc"]) is heavy
    finish()


def test_a_status_snapshot_reads_the_fields_now_and_a_trace_off_does_too(run, monkeypatch):
    session, _, tr, finish = run
    assert wait_for(lambda: tr._files is not None)
    seen = []
    real = trace._proc_files
    mine = threading.current_thread().name

    def spy(heavy, mount=None):
        if threading.current_thread().name == mine:  # the trace thread's own readings are not ours
            seen.append(heavy)
        return real(heavy, mount)

    monkeypatch.setattr(trace, "_proc_files", spy)
    trace.snapshot(session, heavy=True)
    assert seen == [True]  # `ngff status` is not a reading of up to an interval ago
    finish()
    assert trace.active is None
    trace._proc(False)
    assert seen == [True, False]  # with no trace running there is nothing to take it from


def test_the_rate_uses_the_time_of_the_reading_not_of_the_sample(run, monkeypatch):
    _, _, tr, finish = run
    tr.mount = "/mmfs1/scratch"
    reads = iter([(10.0, 1000), (12.0, 5000)])  # (when read, server bytes)
    current = {}

    def proc_files(heavy):
        return dict(current, _at=current["at"]) if heavy else None

    def step():
        at, srv = next(reads)
        current.update(
            at=at, srv_read=srv, mem_avail=1, mem_free=1, rss=1, rchar=1, read_bytes=1, loadavg1=0.1
        )

    monkeypatch.setattr(tr, "proc_files", proc_files)
    step()
    first = tr.sample(now=50.0)  # heavy, read at 10.0
    for i in range(1, 4):
        tr.sample(now=50.0 + i * 0.25)
    step()
    second = tr.sample(now=51.0)  # heavy, read at 12.0: 4000 bytes in 2 s, not in 1.0 s
    assert "srv_rate" not in first["proc"] and second["proc"]["srv_rate"] == 2000
    finish()


def test_a_sample_is_taken_only_when_due(run):
    _, _, tr, finish = run
    tr.maybe_sample(10.0)
    tr.maybe_sample(10.1)
    tr.maybe_sample(10.24)
    tr.maybe_sample(10.26)
    tr.maybe_sample(10.52)
    recs, _ = finish()
    assert len(of(recs, "sample")) == 3


def test_a_long_series_scans_every_sixteenth_sample(tmp_path):
    session = Session()
    pf = FakePrefetcher(session, nt=2500, nc=1, blocks=10)
    tr = trace.start(str(tmp_path / "t.jsonl"))
    tr.attach(pf)
    kinds = [tr.sample(now=i * 0.25)["kind"] for i in range(17)]
    assert [i for i, k in enumerate(kinds) if k == "heavy"] == [0, 16]


# -- frame handler ----------------------------------------------------------------------------------


def test_a_150_ms_frame_writes_one_stall_with_its_parts(run):
    session, pf, tr, finish = run
    session.update_loop = Loop()
    session.triggers.fire("frame drawn")  # a normal frame: no stall
    session.update_loop = Loop(last_new_frame_time=0.020, last_atomic_check_for_changes_time=0.010,
                               last_clip_time=0.005, last_drawing_change_time=0.015,
                               last_draw_time=0.100)  # fmt: skip
    session.triggers.fire("frame drawn")
    session.update_loop = Loop()
    session.triggers.fire("frame drawn")
    tr.sample(now=1.0)
    recs, summary = finish()
    (stall,) = of(recs, "stall")
    assert stall["ms"] == pytest.approx(150.0)
    assert (stall["new_frame_ms"], stall["check_ms"], stall["clip_ms"], stall["change_ms"],
            stall["draw_ms"]) == pytest.approx((20.0, 10.0, 5.0, 15.0, 100.0))  # fmt: skip
    assert stall["gap_ms"] is not None and stall["gc_ms"] == 0
    frame = of(recs, "sample")[0]["frame"]
    assert frame["frames"] == 3 and frame["drawn"] == 3 and frame["over100"] == 1
    assert frame["over50"] == 1 and frame["frame_ms_max"] == pytest.approx(150.0)
    assert summary["top_stalls"][0]["ms"] == pytest.approx(150.0)
    assert summary["frames"]["n"] == 3 and summary["frames"]["over100"] == 1


def test_the_frame_group_restarts_at_every_sample_and_heavy_ones_have_percentiles(run):
    session, _, tr, finish = run
    for _ in range(4):
        session.triggers.fire("frame drawn")
    first = tr.sample(now=1.0)  # heavy
    second = tr.sample(now=1.25)
    assert first["frame"]["frames"] == 4 and second["frame"]["frames"] == 0
    assert first["frame"]["frame_p95_ms"] > 0 and "frame_p95_ms" not in second["frame"]
    finish()


def test_a_missing_draw_timer_counts_frames_only(run):
    session, _, tr, finish = run
    session.update_loop = types.SimpleNamespace()  # ChimeraX-Core without the timers
    session.triggers.fire("frame drawn")
    rec = tr.sample(now=1.0)
    assert rec["frame"]["frames"] == 1 and rec["frame"]["frame_ms_max"] == 0
    recs, _ = finish()
    assert of(recs, "stall") == []


def test_the_tick_time_is_summed_and_a_hook_in_new_frame_feeds_it(run):
    _, _, tr, finish = run
    tr.tick_done(0.002)
    tr.tick_done(0.006)
    rec = tr.sample(now=1.0)
    assert rec["frame"]["ticks"] == 2 and rec["frame"]["tick_ms_sum"] == pytest.approx(8.0)
    assert rec["frame"]["tick_ms_max"] == pytest.approx(6.0)
    finish()


class Bare:
    """The part of a Prefetcher that `_on_new_frame` touches."""

    closed = False

    def __init__(self, session, nap=0.0):
        self.session, self.ticks, self.nap = session, 0, nap

    def tick(self):
        self.ticks += 1
        time.sleep(self.nap)


def test_on_new_frame_times_the_tick_and_samples_only_with_the_trace_on(
    run,
    prefetch,
    monkeypatch,  # noqa: F811
):
    session, _, tr, finish = run
    bare = Bare(session, nap=0.003)
    prefetch.Prefetcher._on_new_frame(bare)
    prefetch.Prefetcher._on_new_frame(bare)
    recs, summary = finish()
    assert bare.ticks == 2
    assert len(of(recs, "sample")) == 1  # the second call was not due
    assert of(recs, "sample")[0]["frame"]["ticks"] == 1  # a tick is counted in the sample after it
    assert summary["tick"]["n"] == 2 and summary["tick"]["max"] >= 3.0

    # off: ticks run, nothing is recorded, nothing is called on a tracer
    monkeypatch.setattr(trace, "active", None)
    prefetch.Prefetcher._on_new_frame(bare)
    assert bare.ticks == 3


def test_a_failing_sampler_notes_once_turns_the_trace_off_and_raises_nothing(
    run,
    prefetch,  # noqa: F811
):
    session, pf, tr, finish = run
    pf.snapshot = lambda **_: 1 / 0
    prefetch.Prefetcher._on_new_frame(Bare(session))  # sampler raises inside: swallowed
    assert trace.active is None
    notes = [r["text"] for r in read(tr.path) if r["type"] == "note"]
    assert any(t.startswith("trace disabled") for t in notes)
    assert trace.stop() is None


# -- gc, shown, player -----------------------------------------------------------------------------


def test_a_long_collection_is_a_gc_event_and_the_callback_is_removed_at_stop(run):
    _, _, tr, finish = run
    assert tr._gc_cb in gc.callbacks
    tr._gc_cb("start", {})
    time.sleep(0.012)
    tr._gc_cb("stop", {"generation": 2})
    tr._gc_cb("start", {})
    tr._gc_cb("stop", {"generation": 0})  # short: in the summary, not an event
    assert tr._gc_ms >= 12
    recs, summary = finish()
    assert tr._gc_cb not in gc.callbacks
    (event,) = of(recs, "gc")
    assert event["gen"] == 2 and event["ms"] >= 12
    assert summary["gc"]["n"] == 2 and summary["gc"]["logged"] == 1


def test_a_stall_carries_the_longest_collection_since_the_last_frame(run):
    session, _, tr, finish = run
    tr._gc_cb("start", {})
    time.sleep(0.01)
    tr._gc_cb("stop", {"generation": 1})
    session.update_loop = Loop(last_draw_time=0.2)
    session.triggers.fire("frame drawn")
    recs, _ = finish()
    assert of(recs, "stall")[0]["gc_ms"] >= 10


def test_shown_gets_the_latency_from_the_step_that_asked_for_it(run):
    session, pf, tr, finish = run
    session.triggers.fire("frame drawn")  # sets the first last_shown_time
    tr.event("step", t=1)
    time.sleep(0.01)
    pf.series[0].last_shown_time = 1
    session.triggers.fire("frame drawn")
    session.triggers.fire("frame drawn")  # nothing new shown
    pf.series[0].last_shown_time = 2  # shown with no step asking: no latency, no event noise
    session.triggers.fire("frame drawn")
    recs, summary = finish()
    shown = of(recs, "shown")
    assert shown[0]["t"] == 1 and shown[0]["latency_ms"] >= 10
    assert shown[1]["t"] == 2 and shown[1]["latency_ms"] is None
    assert summary["shown_latency_ms"]["n"] == 1


def test_the_player_stopping_is_noticed_by_the_sampler(run):
    _, pf, tr, finish = run
    pf.player_active = True
    tr.sample(now=1.0)
    pf.player_active = False
    tr.sample(now=1.25)
    recs, summary = finish()
    assert [r["state"] for r in of(recs, "player")] == ["stop"]
    assert summary["play_s"] == 0  # no sample was in play mode


def test_play_seconds_and_run_ahead_come_from_the_samples(run):
    _, pf, tr, finish = run
    pf.player_active = True
    for i in range(5):
        tr.sample(now=i * 0.25)
    pf.player_active = False
    _, summary = finish()
    # the fake says "idle" unless the player is active; its mode follows
    assert summary["ready"]["max_ready_n"] == NT
    assert summary["play_s"] >= 0


# -- process and wire ----------------------------------------------------------------------------


MOUNTINFO = (
    "20 1 8:1 / / rw - ext4 /dev/sda1 rw\n"
    "30 20 0:51 / /mmfs1/scratch rw - nfs4 host:/s rw\n"
    "31 30 0:52 / /mmfs1/scratch/my\\040dir rw - ext4 /dev/sdb rw\n"
)
MOUNTSTATS = (
    "device host:/c mounted on /mmfs1/cm with fstype nfs4 statvers=1.1\n"
    "\tbytes:\t1 2 3 4 111 6 7 8\n"
    "device host:/s mounted on /mmfs1/scratch with fstype nfs4 statvers=1.1\n"
    "\tbytes:\t10 20 30 40 5000 60 70 80\n"
)


def fake_files(monkeypatch, **files):
    real = trace._read_file
    monkeypatch.setattr(trace, "_read_file", lambda path, size=-1: (
        files[path].encode() if path in files else real(path, size)))  # fmt: skip


def test_the_mount_is_the_longest_nfs_prefix_and_none_for_local_disk(monkeypatch, tmp_path):
    fake_files(monkeypatch, **{"/proc/self/mountinfo": MOUNTINFO})
    nfs = tmp_path / "store"
    monkeypatch.setattr(trace.os.path, "realpath", lambda p: str(p))
    assert trace.find_mount("/mmfs1/scratch/x/y.zarr") == "/mmfs1/scratch"
    assert trace.find_mount("/mmfs1/scratch") == "/mmfs1/scratch"
    assert trace.find_mount("/mmfs1/scratchy/x") is None  # not a path prefix
    assert trace.find_mount("/mmfs1/scratch/my dir/x") is None  # the longer, local mount wins
    assert trace.find_mount(str(nfs)) is None


def test_the_server_bytes_of_the_mount_are_read_from_mountstats(monkeypatch):
    fake_files(monkeypatch, **{"/proc/self/mountstats": MOUNTSTATS})
    assert trace.mount_server_read("/mmfs1/scratch") == 5000
    assert trace.mount_server_read("/mmfs1/cm") == 111
    assert trace.mount_server_read("/mmfs1/none") is None
    assert trace.mount_server_read(None) is None


def test_the_wire_summary_flags_other_readers_and_the_rate_is_in_the_heavy_sample(run, monkeypatch):
    _, _, tr, finish = run
    tr.mount = "/mmfs1/scratch"
    stats = iter([5000, 9000, 20000])
    monkeypatch.setattr(trace, "mount_server_read", lambda mount: next(stats))
    ios = iter([1000, 3000, 4000])
    monkeypatch.setattr(trace, "_proc", lambda heavy, mount=None: (
        {"io_bytes": next(ios), "io_chunks": 1, "srv_read": trace.mount_server_read(mount)}
        if heavy else {"io_bytes": 0, "io_chunks": 0}))  # fmt: skip
    first = tr.sample(now=0.0)
    for i in range(1, 4):
        tr.sample(now=i * 0.25)
    second = tr.sample(now=1.0)
    assert "srv_rate" not in first["proc"] and second["proc"]["srv_rate"] == 4000
    recs, summary = finish()
    wire = summary["wire"]
    assert wire["srv_read"] == 4000 and wire["other_readers"] is True


# -- attach, snapshot, env -----------------------------------------------------------------------


def test_attach_hooks_the_session_once_and_stop_unhooks_it(tmp_path):
    session = Session()
    a, b = FakePrefetcher(session), FakePrefetcher(session)
    tr = trace.start(str(tmp_path / "t.jsonl"))
    trace.attach(a)
    trace.attach(a)
    trace.attach(b)
    assert session.triggers.count("frame drawn") == 1 and session.triggers.count("app quit") == 1
    assert [s["i"] for s in tr.sample(now=1.0)["pf"]] == [0, 1]
    b.closed = True
    assert [s["i"] for s in tr.sample(now=2.0)["pf"]] == [0]
    session.triggers.fire("app quit")  # ChimeraX quitting stops the trace
    assert trace.active is None and tr._summary is not None
    assert session.triggers.count("frame drawn") == 0


def test_the_snapshot_works_with_the_trace_off_with_none_and_with_several(tmp_path):
    session = Session()
    empty = trace.snapshot(session)
    assert empty["pf"] == [] and empty["trace"] is None
    json.dumps(empty)
    FakePrefetcher(session)
    FakePrefetcher(session)
    snap = trace.snapshot(session, heavy=True)
    assert [p["i"] for p in snap["pf"]] == [0, 1] and snap["pf"][0]["ready_n"] == NT
    json.dumps(snap)
    session.ngff_prefetchers[0].closed = True
    assert [p["i"] for p in trace.snapshot(session)["pf"]] == [1]


def test_the_env_var_starts_the_trace_at_the_first_prefetcher_only(tmp_path, monkeypatch):
    session = Session()
    pf = FakePrefetcher(session)
    trace.attach(pf)
    assert trace.active is None  # the variable is unset: nothing starts, no file
    monkeypatch.setattr(trace, "_env_checked", False)
    monkeypatch.setenv("CHIMERAX_NGFF_TRACE", str(tmp_path / "out"))
    monkeypatch.setenv("CHIMERAX_NGFF_TRACE_MS", "20")
    monkeypatch.setenv("CHIMERAX_NGFF_TRACE_STALL_MS", "75")
    trace.attach(pf)
    tr = trace.active
    assert tr is not None and tr.interval_ms == 50 and tr.stall_ms == 75  # 50 ms is the minimum
    assert tr.path.startswith(str(tmp_path / "out")) and tr.path.endswith(".jsonl")
    assert session.triggers.count("frame drawn") == 1
    trace.stop()
    trace.attach(FakePrefetcher(session))  # stopped by hand: not started again
    assert trace.active is None


def test_off_means_no_handler_no_gc_callback_and_no_file(tmp_path, prefetch):  # noqa: F811
    before = list(gc.callbacks)
    session = Session()
    trace.attach(FakePrefetcher(session))
    assert trace.active is None and gc.callbacks == before
    assert session.triggers.count("frame drawn") == 0 and list(tmp_path.iterdir()) == []
    prefetch.Prefetcher._on_new_frame(Bare(session))  # one `is None` test, no error


def test_the_meta_names_the_store_and_the_mount(tmp_path, monkeypatch):
    monkeypatch.setattr(trace, "find_mount", lambda path: "/mmfs1/scratch")
    tr = trace.start(str(tmp_path / "t.jsonl"), meta={"store": "/mmfs1/scratch/x.zarr", "nt": 5})
    trace.stop()
    meta = read(tmp_path / "t.jsonl")[0]
    assert meta["type"] == "meta" and meta["mount"] == "/mmfs1/scratch" and meta["nt"] == 5
    assert tr.mount == "/mmfs1/scratch"


# -- the sync-upload counter (CR-T17 hardening) ---------------------------------------------------


def test_a_texture_built_at_a_miss_counts_in_the_trace_counters(prefetch, gl):  # noqa: F811
    pf = make(prefetch, gl, pool=2)
    warmed(pf._uploader)
    volume = pf.series[1].maps[3]
    assert trace.COUNTS.sync_upload_n == 0
    assert pf.upload_now(volume._image, block(), True) is not None
    assert trace.COUNTS.sync_upload_n == 1 and pf.sync_uploads == 1
    assert pf.upload_now(types.SimpleNamespace(), block(), True) is None  # not of this series
    assert trace.COUNTS.sync_upload_n == 1


# -- `events false` and the command's text (T19) -----------------------------------------------------


def test_events_false_keeps_the_samples_and_notes_only(tmp_path):
    session = Session()
    pf = FakePrefetcher(session)
    tr = trace.start(str(tmp_path / "t.jsonl"), events=False)
    tr.attach(pf)
    tr.event("block", c=0, t=0)
    tr.event("step", t=1)
    tr.sample(now=1.0)
    trace.stop()
    kinds = [r["type"] for r in read(tmp_path / "t.jsonl")]
    assert kinds == ["meta", "note", "sample", "note", "summary"]


def test_the_status_line_and_the_digest(run):
    from cxngff import command

    session, pf, tr, finish = run
    snap = trace.snapshot(session, heavy=True)
    snap["pf"][0].update(capacity=112, limit_by="cap", inflight_limit=4, evict_n=0, mode="play",
                         have_shown_ts=[[36, 52]], textured_ts=[[36, 44]], ready_ts=[[36, 50]],
                         shown=[[0, 0, [1, 1, 1]]], player_active=True, t=37)  # fmt: skip
    line = command.status_line(snap["pf"][0], snap["gate"], None)
    assert line.startswith(
        "NGFF pf0 t=37 dir=+1 L0/step1 | ready 36-50 (run 5) shown 36-52 textured 36-44 |"
    )
    assert (
        "inflight 4/4 (L0 4)" in line and " | gate: idle, holds 0 | player play | trace off" in line
    )
    assert command._ts([[3, 3], [5, 6]]) == "3,5-6" and command._ts([]) == "none"
    tr.sample(now=1.0)
    _, summary = finish()
    lines = command.digest(summary)
    assert len(lines) == 5 and lines[-1].startswith("trace cost: light ")
