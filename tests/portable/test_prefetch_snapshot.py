"""prefetch: the counters and `Prefetcher.snapshot()` the trace and `ngff status` read (W0b B2).

They only read state and count: `status()` keeps its text and the playback logic is untouched."""

import json
import time
import types

import numpy as np
import pytest
from cxngff import trace, upload
from test_prefetch_reuse import (  # noqa: F401  (prefetch is a fixture)
    KB,
    Grid,
    add,
    gpu_prefetcher,
    prefetch,
    read_pipeline,
)

SIZES = {"r": (16, 16, 4), "own": (8, 8, 2)}  # the shown block (1 KB) and the volume's own one


def volume(textured):
    image = types.SimpleNamespace(_planes_3d=types.SimpleNamespace(texture=object()))
    return types.SimpleNamespace(_image=image if textured else None, display=False)


def snap_prefetcher(prefetch, monkeypatch, nt=4, textured=(1, 2)):
    """A one-channel prefetcher of `nt` time points whose blocks are read through `_read`."""
    pf = read_pipeline(prefetch, monkeypatch)
    pf.nt, pf._cur, pf._dir, pf._wanted = nt, 0, 1, list(range(nt))
    pf.cache.resize(100 * KB)
    grids = {t: Grid(t) for t in range(nt)}
    for g in grids.values():
        g.cache = pf.cache
    pf._grids = grids
    pf._key = lambda c, t, region: (grids[t], (0, 0, 0), SIZES[region], (1, 1, 1))
    pf._own_region = {0: "own"}
    pf._requests = {0: (0, 1, "r")}
    pf.series = [types.SimpleNamespace(maps=[volume(t in textured) for t in range(nt)])]
    pf.direction = types.SimpleNamespace(playing=False)
    pf._todo, pf._hint, pf._capacity = [], None, 3
    pf._in_flight, pf._frame_bytes, pf._gpu_frames, pf._gpu_cap = 4, KB, 2, 2**30
    pf.cap = 100 * KB
    pf.built = 0
    pf._signature = None
    pf.closed = False
    return pf


def read(pf, t, kind="r"):
    pf._read(pf._key(0, t, kind), None)
    pf._take_results()


def fill(pf):
    """t=0 and 1: shown and own blocks (ready), t=2: shown only, t=3: nothing."""
    for t, kind in ((0, "r"), (0, "own"), (1, "r"), (1, "own"), (2, "r")):
        read(pf, t, kind)


# -- snapshot ------------------------------------------------------------------------------------


def test_the_snapshot_is_json_serialisable_light_and_heavy(prefetch, monkeypatch):
    pf = snap_prefetcher(prefetch, monkeypatch)
    fill(pf)
    for heavy in (False, True):
        snap = pf.snapshot(heavy=heavy, now=time.monotonic())
        assert json.loads(json.dumps(snap)) == snap
    assert "ready_ts" not in pf.snapshot() and "ready_ts" in pf.snapshot(heavy=True)


def test_ready_have_shown_and_textured_ranges(prefetch, monkeypatch):
    pf = snap_prefetcher(prefetch, monkeypatch, textured=(1, 2))
    fill(pf)
    snap = pf.snapshot(heavy=True)
    assert snap["ready_ts"] == [[0, 1]] and snap["ready_n"] == 2  # own block too: 0 and 1
    assert snap["have_shown_ts"] == [[0, 2]] and snap["have_shown_n"] == 3  # shown blocks only
    assert snap["textured_ts"] == [[1, 2]] and snap["textured_n"] == 2
    assert snap["ready_run_ahead"] == 1  # 1 is ready, 2 lacks its own block
    assert snap["cached_by"] == {"L0c0": [5, 3 * KB + 2 * 128]}
    assert snap["cached_own_n"] == 2
    assert snap["handed"] == 5 and snap["shown"] == [[0, 0, 1]]


def test_the_ranges_join_runs_and_split_at_gaps(prefetch):
    assert prefetch._ranges([0, 1, 2, 5, 7, 8]) == [[0, 2], [5, 5], [7, 8]]
    assert prefetch._ranges([]) == []


def test_the_one_pass_scan_gives_what_state_and_is_own_give(prefetch, monkeypatch):
    """The heavy pass makes each key once; its ready list and own count are still what `_state`
    and `_is_own` say, with a block that is known to be empty among them."""
    pf = snap_prefetcher(prefetch, monkeypatch, nt=5)
    fill(pf)
    pf._empty[pf._key(0, 3, "r")] = time.monotonic()  # t=3: shown block empty, own one not read
    pf._empty[pf._key(0, 3, "own")] = time.monotonic()
    snap = pf.snapshot(heavy=True)
    states = [pf._state(t) for t in range(5)]
    assert states == ["ready", "ready", "wait", "empty", "wait"]
    assert snap["ready_ts"] == [[0, 1]]
    assert snap["ready_run_ahead"] == pf._run_ahead(dict(enumerate(states)))
    assert snap["cached_own_n"] == sum(bool(pf._is_own(e.key)) for e in pf.cache.data.values()) == 2


def test_a_repeated_heavy_pass_is_reused_until_something_changes(prefetch, monkeypatch):
    pf = snap_prefetcher(prefetch, monkeypatch)
    fill(pf)
    first = pf.snapshot(heavy=True)
    again = pf.snapshot(heavy=True)
    assert first["heavy_reused"] is False and again["heavy_reused"] is True
    assert again["ready_ts"] == first["ready_ts"]
    read(pf, 2, "own")  # t=2 is ready now
    after = pf.snapshot(heavy=True)
    assert after["heavy_reused"] is False and after["ready_ts"] == [[0, 2]]


def test_two_reads_of_one_block_are_one_reread(prefetch, monkeypatch):
    pf = snap_prefetcher(prefetch, monkeypatch)
    read(pf, 1)
    assert pf.rereads_by == {}
    read(pf, 1)  # again (the key is in the cache already: the duplicate is dropped)
    read(pf, 2)
    assert pf.rereads_by == {0: 1}
    assert pf.block_stats[0][0] == 3 and pf.block_stats[0][4] == 3 * KB
    snap = pf.snapshot()
    assert snap["rereads_by"] == {"L0": 1}
    n, read_s, hist_s, enc, dec = snap["read_by"]["L0"]
    assert (n, enc, dec) == (3, 0, 3 * KB) and read_s >= 0 and hist_s >= 0


def test_an_own_block_read_twice_is_not_a_reread_of_the_shown_one(prefetch, monkeypatch):
    pf = snap_prefetcher(prefetch, monkeypatch)
    read(pf, 0, "r")
    read(pf, 0, "own")
    assert pf.rereads_by == {}


def test_the_info_is_the_sixth_queue_element_and_an_error_puts_none(prefetch, monkeypatch):
    pf = snap_prefetcher(prefetch, monkeypatch)
    key = pf._key(0, 1, "r")
    pf._read(key, None)
    item = pf._done.get_nowait()
    assert len(item) == 6
    t0, read_s, hist_s, enc, thread = item[5]
    assert t0 > 0 and read_s >= 0 and hist_s >= 0 and enc is None and isinstance(thread, str)
    assert len(pf.timings) == 1 and len(pf.timings[0]) == 3  # the 3-tuple is as it was

    class Broken(Grid):
        def read_ahead(self, origin, size, step, out=None):
            raise OSError("gone")

    bad = Broken(2)
    bad.cache = pf.cache
    pf._read((bad, (0, 0, 0), SIZES["r"], (1, 1, 1)), None)
    item = pf._done.get_nowait()
    assert len(item) == 6 and item[3] is not None and item[5] is None


def test_an_old_five_element_queue_item_is_still_taken(prefetch, monkeypatch):
    pf = snap_prefetcher(prefetch, monkeypatch)
    key = pf._key(0, 1, "r")
    m = np.zeros((4, 16, 16), np.uint8)
    pf._done.put((key, m, None, None, None))
    pf._take_results()
    assert pf.reads == 1 and not pf.block_stats  # no info: not counted


# -- eviction counts ----------------------------------------------------------------------------


class Level:
    """A hashable stand-in for a grid: what a key's first element has for the eviction label."""

    def __init__(self, t, level=0):
        self.t, self.c, self.level = t, 0, level


def cached(prefetch, n=3):
    cache = prefetch.FrameCache(n * KB, score=lambda key: key[0].t)
    for t in range(1, n + 1):
        a = np.full((4, 16, 16), t, np.uint8)
        cache.cache_data((Level(t), 0), a, a.nbytes, "block")
        a = None
    return cache


def test_a_forced_eviction_counts_by_level_and_cause(prefetch):
    cache = cached(prefetch)
    assert cache.evict_by == {}
    cache.size = 2 * KB
    cache.reduce_use()
    assert cache.evict_by == {"L0:reduce_use": 1} and cache.evict_n == 1
    assert cache._evict_cause == "other"  # reset


def test_take_buffer_and_other_removals_have_their_own_cause(prefetch):
    cache = cached(prefetch)
    assert cache.take_buffer((4, 16, 16), np.uint8, urgency=0) is not None
    assert cache.evict_by == {"L0:take_buffer": 1}
    key = next(iter(cache.data))
    cache.remove_key(key)
    assert cache.evict_by == {"L0:take_buffer": 1, "L0:other": 1}


def test_an_eviction_is_counted_for_keys_that_are_not_grids(prefetch):
    cache = prefetch.FrameCache(3 * KB, score=lambda t: t)
    for t in (1, 2, 3):
        add(cache, t)
    cache.size = 2 * KB
    cache.reduce_use()
    assert cache.evict_by == {"L?:reduce_use": 1}


def test_the_eviction_counts_reach_the_snapshot(prefetch, monkeypatch):
    pf = snap_prefetcher(prefetch, monkeypatch)
    fill(pf)
    pf.cache.size = 1 * KB
    pf.cache.reduce_use()
    snap = pf.snapshot()
    assert snap["evict_n"] == sum(snap["evict_by"].values()) > 0
    assert set(snap["evict_by"]) == {"L0:reduce_use"}


# -- limit_by, capacity_mode ----------------------------------------------------------------------


def replanner(prefetch, monkeypatch, cap, avail):
    pf = snap_prefetcher(prefetch, monkeypatch)
    grid = types.SimpleNamespace(level=0, c=0, t=0, value_type=np.dtype(np.uint8))
    monkeypatch.setattr(
        prefetch, "block_request", lambda v, region: (grid, (0, 0, 0), SIZES["r"], (1, 1, 1))
    )
    monkeypatch.setattr(prefetch, "available_bytes", lambda: avail)
    from cxngff import schedule

    pf.direction = schedule.Direction(pf.nt)
    pf._explicit_budget, pf.cap = True, cap
    pf.on_view = None
    pf._loop = None
    pf._geometries = None
    pf._requests = {}
    pf._replan((0, ((0, True, "r"),)))
    return pf


def test_limit_by_is_cap_when_the_cap_is_the_smaller(prefetch, monkeypatch):
    pf = replanner(prefetch, monkeypatch, cap=64 * KB, avail=prefetch.RESERVE_BYTES + 2**30)
    assert pf._limit_by == "cap" and pf.cache.size == 64 * KB
    assert pf._avail == prefetch.RESERVE_BYTES + 2**30 and pf._cap_src == "env"
    snap = pf.snapshot()
    assert snap["limit_by"] == "cap" and snap["cap_src"] == "env"
    assert snap["avail_at_plan"] == pf._avail and snap["capacity_mode"] == "full"


def test_limit_by_is_reserve_when_the_free_memory_is_the_smaller(prefetch, monkeypatch):
    pf = replanner(prefetch, monkeypatch, cap=64 * KB, avail=prefetch.RESERVE_BYTES + 8 * KB)
    assert pf._limit_by == "reserve" and pf.cache.size == 8 * KB


def test_limit_by_is_frame_when_not_even_one_frame_fits(prefetch, monkeypatch):
    pf = replanner(prefetch, monkeypatch, cap=64 * KB, avail=prefetch.RESERVE_BYTES)
    assert pf._limit_by == "frame" and pf.cache.size == KB  # the floor: one frame
    assert pf._idle_capped is True and pf.snapshot()["capacity_mode"] == "idle_neighbourhood"


def test_the_cap_comes_from_a_fraction_of_the_free_memory_when_that_is_smaller(
    prefetch, monkeypatch
):
    pf = snap_prefetcher(prefetch, monkeypatch)
    pf._explicit_budget = False
    monkeypatch.setattr(prefetch, "available_bytes", lambda: 8 * 2**30)
    pf._requests = {}
    pf.direction = types.SimpleNamespace(update=lambda t, loop: 1, playing=False)
    pf._loop, pf.on_view, pf._geometries = None, None, None
    grid = types.SimpleNamespace(level=0, c=0, t=0, value_type=np.dtype(np.uint8))
    monkeypatch.setattr(
        prefetch, "block_request", lambda v, region: (grid, (0, 0, 0), SIZES["r"], (1, 1, 1))
    )
    pf._replan((0, ((0, True, "r"),)))
    assert pf._cap_src == "fraction" and pf.snapshot()["cap_src"] == "fraction"


def test_the_free_video_memory_is_kept_where_it_is_read(prefetch, monkeypatch):
    pf, state = gpu_prefetcher(prefetch, monkeypatch, free=60 * 2**30)
    assert pf._gpu_free is None
    pf._size_gpu_window()
    assert pf._gpu_free == 60 * 2**30
    state["free"] = None
    pf._size_gpu_window()
    assert pf._gpu_free is None


# -- why the gate said no ---------------------------------------------------------------------------


def test_ready_says_why_it_held(prefetch, monkeypatch):
    pf = snap_prefetcher(prefetch, monkeypatch)
    fill(pf)
    pf.ready_extra = [lambda t: False]
    assert pf._why is None
    assert pf.ready(3) is False and pf._why == "blocks"  # not read yet
    assert pf.ready(1) is False and pf._why == "texture"  # read, its texture is not up
    pf.ready_extra = [lambda t: True]
    assert pf.ready(1) is True


# -- wave-1 state ----------------------------------------------------------------------------------


def test_the_scrub_the_plan_and_the_decode_pool_are_in_the_snapshot(prefetch, monkeypatch):
    pf = snap_prefetcher(prefetch, monkeypatch)
    fill(pf)
    snap = pf.snapshot()
    assert snap["scrubbing"] is False and snap["scrub_target"] is None
    assert snap["plan_kind"] == "wanted" and snap["resident"] is None
    assert snap["decode"] == {"on": False, "procs": 0, "failures": 0}
    assert snap["sync_uploads"] == 0
    pf.scrub_stepped()
    pf.head_for(3)  # not in memory
    snap = pf.snapshot()
    assert snap["scrubbing"] is True and snap["scrub_target"] == 3
    pf.head_for(1)  # in memory: nothing is being waited for
    assert pf.snapshot()["scrub_target"] is None
    pf.sync_uploads = 4
    pf._decode = types.SimpleNamespace(n=8, ready=True, closed=False, failures=1)
    snap = pf.snapshot()
    assert snap["sync_uploads"] == 4
    assert snap["decode"] == {"on": True, "procs": 8, "failures": 1}
    pf._decode = types.SimpleNamespace(n=8, ready=False, closed=True, failures=3)
    assert pf.snapshot()["decode"] == {"on": False, "procs": 8, "failures": 3}


def test_a_resident_plan_gives_the_range_it_keeps(prefetch, monkeypatch):
    pf = snap_prefetcher(prefetch, monkeypatch, nt=100)
    pf._plan_kind, pf._capacity = "resident", 81
    assert pf.snapshot()["resident"] == [0, 71]  # capacity - stream (8) - the shown one
    pf._dir = -1
    assert pf.snapshot()["resident"] == [28, 99]
    pf._dir, pf._loop = 1, (10, 99)
    assert pf.snapshot()["resident"] == [10, 81]
    assert pf.snapshot()["plan_kind"] == "resident" and pf.snapshot()["loop"] == [10, 99]


def test_the_inflight_and_upload_groups(prefetch, monkeypatch):
    pf = snap_prefetcher(prefetch, monkeypatch)
    pf._inflight = {pf._key(0, 1, "r"): object(), pf._key(0, 2, "r"): object()}
    snap = pf.snapshot()
    assert snap["inflight_n"] == 2 and snap["inflight_by"] == {"L0c0": 2}
    assert snap["inflight_limit"] == 4 == snap["inflight_nominal"]
    assert snap["up"] is None and snap["gpu"]["free_bytes"] is None
    up = upload.Uploader(None)
    up._timed("advance", time.perf_counter() - 0.02)
    pf._uploader = up
    snap = pf.snapshot()
    assert snap["up"]["tick_max_ms"] >= 20 and snap["up"]["entries"] == 0
    assert json.loads(json.dumps(snap)) == snap


def test_the_status_text_is_unchanged(prefetch, monkeypatch):
    pf = snap_prefetcher(prefetch, monkeypatch)
    fill(pf)
    pf._decode = None
    assert pf.status() == (
        "t=0 dir=1 wanted=4 inflight=0 cached=5 blocks (0.0/0.0 GB, 0 spare, 0 reused) "
        "handed over=5 textures built ahead=0 gpu window=2 frame=0 MB closed=False "
        "decode=off upload=off"
    )


# -- the uploader's running maximum -------------------------------------------------------------------


def test_the_uploader_keeps_its_longest_call_without_scanning_the_timings():
    up = upload.Uploader(None)
    assert up.tick_max_s == 0.0
    up._timed("begin", time.perf_counter() - 0.05)
    up._timed("advance", time.perf_counter() - 0.01)
    assert 0.05 <= up.tick_max_s < 0.5
    assert up.max_tick_s() == up.tick_max_s  # the same number the scan gives
    assert upload.Uploader.tick_max_s == 0.0  # a class-level default


# -- stats_now counters -------------------------------------------------------------------------------


def test_stats_now_counts_calls_waits_and_estimates(prefetch, monkeypatch):
    pf = snap_prefetcher(prefetch, monkeypatch)
    pf._stats, pf._stats_pending = {}, {}
    monkeypatch.setattr(prefetch, "make_stats", lambda m, approx=False: "approx")
    before = trace.COUNTS.snapshot()
    m = np.zeros((4, 4, 4), np.uint8)
    assert pf.stats_now(m) == "approx"
    after = trace.COUNTS.snapshot()
    assert after["stats_now_n"] == before["stats_now_n"] + 1
    assert after["stats_approx_n"] == before["stats_approx_n"] + 1
    prefetch.Prefetcher._set_stats(pf, m, "exact")
    assert pf.stats_now(m) == "exact"
    assert trace.COUNTS.stats_now_n == before["stats_now_n"] + 2
    assert trace.COUNTS.stats_approx_n == before["stats_approx_n"] + 1


@pytest.mark.parametrize("heavy", [False, True])
def test_a_snapshot_changes_nothing(prefetch, monkeypatch, heavy):
    pf = snap_prefetcher(prefetch, monkeypatch)
    fill(pf)
    state = (
        pf._why,
        pf._hint,
        pf._signature,
        pf.reads,
        sorted(map(id, pf.cache.data.values())),
        pf.cache.used,
        pf.status(),
    )
    pf.snapshot(heavy=heavy)
    assert state == (
        pf._why,
        pf._hint,
        pf._signature,
        pf.reads,
        sorted(map(id, pf.cache.data.values())),
        pf.cache.used,
        pf.status(),
    )
