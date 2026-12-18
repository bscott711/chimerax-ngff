"""prefetch: evicted blocks are read into again (free list, statistics dropped), the free list
counts against the budget, and the video memory window follows the free memory."""

import sys
import types

import numpy as np
import pytest
from cxngff import schedule

KB = 1024


class DataCache:
    """ChimeraX's chimerax.map_data.datacache.Data_Cache, as far as FrameCache uses it."""

    def __init__(self, size):
        self.size = size
        self.used = 0
        self.time = 1
        self.data = {}
        self.groups = {}

    def cache_data(self, key, value, size, description, groups=()):
        self.remove_key(key)
        self.data[key] = types.SimpleNamespace(key=key, value=value, size=size, groups=[])
        self.used += size
        self.reduce_use()

    def remove_key(self, key):
        if key in self.data:
            self.remove_data(self.data[key])
        self.reduce_use()

    def resize(self, size):
        self.size = size
        self.reduce_use()

    def reduce_use(self):
        pass

    def remove_data(self, d):
        del self.data[d.key]
        self.used -= d.size
        d.value = None


@pytest.fixture
def prefetch(monkeypatch):
    for name in ("chimerax", "chimerax.map_data", "chimerax.map_data.datacache"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    sys.modules["chimerax.map_data.datacache"].Data_Cache = DataCache
    monkeypatch.delitem(sys.modules, "cxngff.prefetch", raising=False)
    import cxngff.prefetch as mod

    monkeypatch.setattr(mod, "SPARE_MIN_BYTES", 1 * KB)  # test blocks are small
    yield mod
    sys.modules.pop("cxngff.prefetch", None)


def block(fill, shape=(4, 16, 16)):
    return np.full(shape, fill, np.uint8)  # 1 KB


def add(cache, t, fill=None):
    a = block(t if fill is None else fill)
    cache.cache_data(t, a, a.nbytes, f"t={t}")
    return None


# -- FrameCache ------------------------------------------------------------------------------


def test_a_full_cache_gives_up_its_farthest_block_to_a_nearer_one(prefetch):
    cache = prefetch.FrameCache(3 * KB, score=lambda t: t)
    for t in (1, 2, 3):
        add(cache, t)
    ident = id(cache.data[3].value)
    out = cache.take_buffer((4, 16, 16), np.uint8, urgency=2)  # block 2 is wanted: 3 is farther
    assert out is not None and id(out) == ident
    assert 3 not in cache.data and cache.used == 2 * KB
    assert cache.reused == 1


def test_only_a_block_farther_than_the_new_one_is_given_up(prefetch):
    cache = prefetch.FrameCache(3 * KB, score=lambda t: t)
    for t in (1, 2, 3):
        add(cache, t)
    assert cache.take_buffer((4, 16, 16), np.uint8, urgency=9) is None  # all are nearer
    assert sorted(cache.data) == [1, 2, 3]


def test_no_buffer_is_taken_while_there_is_room(prefetch):
    cache = prefetch.FrameCache(4 * KB, score=lambda t: t)
    for t in (1, 2, 3):
        add(cache, t)
    assert cache.take_buffer((4, 16, 16), np.uint8, urgency=0) is None
    assert sorted(cache.data) == [1, 2, 3]


def test_a_block_something_else_holds_is_not_taken(prefetch):
    cache = prefetch.FrameCache(3 * KB, score=lambda t: t)
    for t in (1, 2, 3):
        add(cache, t)
    held = cache.data[3].value  # e.g. the volume's matrix or a texture being filled
    out = cache.take_buffer((4, 16, 16), np.uint8, urgency=0)
    assert out is not None and out is not held and 3 in cache.data and 2 not in cache.data
    assert held is cache.data[3].value


def test_shape_and_dtype_must_match(prefetch):
    cache = prefetch.FrameCache(3 * KB, score=lambda t: t)
    for t in (1, 2, 3):
        add(cache, t)
    assert cache.take_buffer((4, 16, 32), np.uint8, urgency=0) is None
    assert cache.take_buffer((4, 16, 16), np.uint16, urgency=0) is None
    assert sorted(cache.data) == [1, 2, 3]


def test_views_and_small_arrays_are_not_kept(prefetch):
    cache = prefetch.FrameCache(10 * KB, score=lambda t: t)
    cache.give_back(block(0)[:2])  # a view
    cache.give_back(np.zeros(100, np.uint8))  # too small to bother
    cache.give_back(None)
    assert cache.spare == [] and cache.spare_bytes == 0


def test_the_free_list_is_bounded_and_counts_against_the_budget(prefetch):
    cache = prefetch.FrameCache(10 * KB, score=lambda t: t)
    for i in range(prefetch.SPARE_MAX + 2):
        cache.give_back(block(i))
    assert len(cache.spare) == prefetch.SPARE_MAX
    assert cache.spare_bytes == prefetch.SPARE_MAX * KB
    # Blocks use the rest; once the budget is short the spares go first.
    for t in range(8):
        add(cache, t)
    assert cache.used + cache.spare_bytes <= cache.size
    cache.resize(2 * KB)
    assert cache.spare == [] and cache.spare_bytes == 0 and cache.used == 2 * KB


def test_an_array_that_does_not_fit_the_budget_is_dropped_not_kept(prefetch):
    cache = prefetch.FrameCache(2 * KB, score=lambda t: t)
    add(cache, 1)
    add(cache, 2)
    cache.give_back(block(9))  # used 2 KB of 2 KB: no room for a spare
    assert cache.spare == []


def test_taking_from_the_free_list_first(prefetch):
    cache = prefetch.FrameCache(6 * KB, score=lambda t: t)
    a = block(7)
    cache.give_back(a)
    add(cache, 1)
    assert cache.take_buffer((4, 16, 16), np.uint8, urgency=0) is a
    assert cache.spare == [] and cache.spare_bytes == 0


def test_eviction_keeps_the_block_for_reuse_when_it_fits(prefetch):
    class Cache(prefetch.FrameCache):
        pass

    cache = Cache(3 * KB, score=lambda t: t)
    for t in (1, 2, 3):
        add(cache, t)
    cache.size = 4 * KB
    add(cache, 4)  # used 4 of 4: nothing evicted
    cache.size = 2 * KB
    cache.reduce_use()  # evicts 4 and 3 (farthest first); only what fits is kept
    assert sorted(cache.data) == [1, 2]
    assert cache.used + cache.spare_bytes <= cache.size


# -- statistics of a recycled array -----------------------------------------------------------


def make_prefetcher(prefetch):
    pf = prefetch.Prefetcher.__new__(prefetch.Prefetcher)
    pf._stats = {}
    pf.cache = prefetch.FrameCache(3 * KB, score=lambda t: t, on_recycle=pf._drop_stats)
    return pf


def register(pf, a, stats):
    import weakref

    ident = id(a)
    pf._stats[ident] = (weakref.ref(a, lambda _, i=ident: pf._stats.pop(i, None)), stats)


def test_a_recycled_array_loses_its_statistics(prefetch):
    """stats_for finds statistics by the identity of the array: the array that now holds another
    time point must not answer with the histogram of the previous one."""
    pf = make_prefetcher(prefetch)
    for t in (1, 2, 3):
        add(pf.cache, t)
    ident = id(pf.cache.data[3].value)  # no reference kept: nothing else holds the block
    register(pf, pf.cache.data[3].value, "histogram of t=3")
    assert pf.stats_for(pf.cache.data[3].value) == "histogram of t=3"
    out = pf.cache.take_buffer((4, 16, 16), np.uint8, urgency=1)
    assert id(out) == ident
    assert ident not in pf._stats
    out[...] = 99  # the new time point is read into it
    assert pf.stats_for(out) is None


def test_a_spare_loses_its_statistics_when_it_is_kept_and_when_handed_out(prefetch):
    pf = make_prefetcher(prefetch)
    a = block(1)
    register(pf, a, "stale")
    pf.cache.give_back(a)
    assert pf.stats_for(a) is None
    register(pf, a, "stale again")  # e.g. registered by mistake while spare
    assert pf.cache.take_buffer((4, 16, 16), np.uint8, 0) is a
    assert pf.stats_for(a) is None


def test_stats_still_found_for_blocks_that_stay(prefetch):
    pf = make_prefetcher(prefetch)
    add(pf.cache, 1)
    kept = pf.cache.data[1].value
    register(pf, kept, "hist")
    assert pf.cache.take_buffer((4, 16, 16), np.uint8, 0) is None  # room: nothing recycled
    assert pf.stats_for(kept) == "hist"


# -- reading into a recycled array ---------------------------------------------------------------


class Grid:
    """What the prefetcher needs of an NGFFGrid; read_ahead takes out= as the real one will."""

    value_type = np.dtype(np.uint8)

    def __init__(self, t):
        self.t, self.c, self.level = t, 0, 0

    def read_ahead(self, origin, size, step, out=None):
        shape = [1 + (n - 1) // st for n, st in zip(size, step, strict=False)][::-1]
        m = np.empty(shape, np.uint8) if out is None else out
        m[...] = self.t
        return m, True

    def cache_data(self, m, origin, size, step):
        self.cache.cache_data((self, origin, size, step), m, m.nbytes, "block")


class OldGrid(Grid):
    """A grid whose read_ahead has no out= (the prefetcher then never asks for a buffer)."""

    def read_ahead(self, origin, size, step):
        return Grid.read_ahead(self, origin, size, step)


def read_pipeline(prefetch, monkeypatch):
    monkeypatch.setattr(prefetch, "make_stats", lambda m: "stats of the block")
    pf = prefetch.Prefetcher.__new__(prefetch.Prefetcher)
    pf.cache = prefetch.FrameCache(3 * KB, pf_urgency, pf._drop_stats)
    pf._stats = {}
    pf._outs, pf._can_out = {}, {}
    pf._inflight, pf._empty = {}, {}
    pf._done = __import__("queue").SimpleQueue()
    pf._failed = False
    pf._requests = {0: (0, 1, "r")}
    pf._cur, pf._dir, pf.nt = 3, 1, 10  # time point 3 is shown: 0 is farthest
    pf._wanted = list(range(10))
    pf.timings = []
    pf.reads = 0
    pf._urgency = lambda key: schedule.score(key[0].t, pf._cur, pf._dir, pf.nt)
    pf.cache.score = pf._urgency
    pf.session = types.SimpleNamespace(logger=types.SimpleNamespace(warning=print))
    return pf


def pf_urgency(key):
    return 0.0


def make_key(grid, cache):
    grid.cache = cache
    return (grid, (0, 0, 0), (16, 16, 4), (1, 1, 1))


def run_read(pf, key, out):
    pf._read(key, out)
    pf._take_results()


def test_the_read_goes_into_the_evicted_array_and_the_cache_gets_it(prefetch, monkeypatch):
    pf = read_pipeline(prefetch, monkeypatch)
    keys = [make_key(Grid(t), pf.cache) for t in (0, 1, 2)]
    for k in keys:
        run_read(pf, k, None)
    assert pf.reads == 3 and pf.cache.used == 3 * KB
    ident = id(pf.cache.data[keys[0]].value)
    register(pf, pf.cache.data[keys[0]].value, "stats of t=0")
    new = make_key(Grid(3), pf.cache)
    out = pf._take_out(new)
    assert id(out) == ident and keys[0] not in pf.cache.data
    assert pf.stats_for(out) is None  # not the histogram of t=0
    run_read(pf, new, out)
    farthest = pf.cache.data[new].value
    assert id(farthest) == ident  # read in place, no new allocation
    assert (farthest == 3).all()
    assert pf.stats_for(farthest) == "stats of the block"  # the new block's own, not t=0's
    assert pf.cache.used == 3 * KB


def test_a_grid_that_cannot_read_into_an_array_gets_none(prefetch, monkeypatch):
    pf = read_pipeline(prefetch, monkeypatch)
    keys = [make_key(OldGrid(t), pf.cache) for t in (0, 1, 2)]
    for k in keys:
        run_read(pf, k, None)
    assert pf._take_out(make_key(OldGrid(3), pf.cache)) is None
    assert sorted(k[0].t for k in pf.cache.data) == [0, 1, 2]  # nothing evicted early


def test_a_read_that_found_no_data_returns_the_array(prefetch, monkeypatch):
    class Empty(Grid):
        def read_ahead(self, origin, size, step, out=None):
            return out, False

    pf = read_pipeline(prefetch, monkeypatch)
    for t in (0, 1, 2):
        run_read(pf, make_key(Grid(t), pf.cache), None)
    out = pf._take_out(make_key(Grid(3), pf.cache))
    assert out is not None
    key = make_key(Empty(3), pf.cache)
    run_read(pf, key, out)
    assert key not in pf.cache.data and pf._empty
    assert pf.cache.spare == [out] or pf.cache.spare_bytes == 0  # kept if it fits the budget


# -- video memory window ----------------------------------------------------------------------


GIB = 2**30


def gpu_prefetcher(prefetch, monkeypatch, free, cap=48 * GIB, textured=0, frame=906 * 2**20):
    pf = prefetch.Prefetcher.__new__(prefetch.Prefetcher)
    pf._gpu_cap = cap
    pf._frame_bytes = frame
    pf._requests = {0: (0, 1, "r")}
    pf._textured_bytes = lambda: textured
    pf.session = types.SimpleNamespace(main_view=types.SimpleNamespace(render=object()))
    state = {"free": free}
    monkeypatch.setattr(prefetch, "free_video_memory", lambda render: state["free"])
    return pf, state


def test_the_window_follows_the_free_video_memory(prefetch, monkeypatch):
    pf, state = gpu_prefetcher(prefetch, monkeypatch, free=60 * GIB)
    pf._size_gpu_window()
    assert pf._gpu_frames == int((60 - 24) * GIB // pf._frame_bytes)  # 24 GB stay free
    wide = pf._gpu_frames
    state["free"] = 40 * GIB  # another program took video memory
    pf._size_gpu_window()
    assert pf._gpu_frames == int((40 - 24) * GIB // pf._frame_bytes) < wide
    state["free"] = 10 * GIB  # below the reserve: the one on screen only
    pf._size_gpu_window()
    assert pf._gpu_frames == 1


def test_the_window_counts_the_textures_already_there(prefetch, monkeypatch):
    pf, _ = gpu_prefetcher(prefetch, monkeypatch, free=30 * GIB, textured=20 * GIB)
    pf._size_gpu_window()
    assert pf._gpu_frames == int(26 * GIB // pf._frame_bytes)


def test_the_cap_bounds_the_window_and_a_small_one_still_gives_frames(prefetch, monkeypatch):
    pf, _ = gpu_prefetcher(prefetch, monkeypatch, free=90 * GIB, cap=48 * GIB)
    pf._size_gpu_window()
    assert pf._gpu_frames == int(48 * GIB // pf._frame_bytes)
    pf._gpu_cap = 2 * GIB  # CHIMERAX_NGFF_GPU_GB=2
    pf._size_gpu_window()
    assert pf._gpu_frames == 2
    pf._gpu_cap = 0.5 * GIB
    pf._size_gpu_window()
    assert pf._gpu_frames == 1  # always at least the frame on screen


def test_unreadable_free_memory_gives_a_modest_window(prefetch, monkeypatch):
    pf, _ = gpu_prefetcher(prefetch, monkeypatch, free=None)
    pf._size_gpu_window()
    assert pf._gpu_frames == int(prefetch.GPU_UNKNOWN_BYTES // pf._frame_bytes)


# -- what a time point takes in the cache ----------------------------------------------------------


def test_the_volumes_own_region_blocks_count_in_the_size_of_a_time_point(prefetch):
    """Else a budget that holds N frames to the byte evicts a wanted one to make room for the
    small blocks read for the volumes' own regions, reads it again, and so on."""
    pf = prefetch.Prefetcher.__new__(prefetch.Prefetcher)
    pf.series = [types.SimpleNamespace(maps=[object()] * 3) for _ in range(2)]
    pf._requests = {0: (0, 1, "shown"), 1: (0, 1, "shown")}
    pf._own_region = {0: "own", 1: "own"}
    grid = types.SimpleNamespace(value_type=np.dtype(np.uint16))
    sizes = {"shown": (16, 16, 4), "own": (8, 8, 3)}
    pf._key = lambda c, t, region: (grid, (0, 0, 0), sizes[region], (1, 1, 1))
    assert pf._own_bytes(1) == 2 * (8 * 8 * 3 * 2)  # two channels, uint16
    sizes["own"] = sizes["shown"]  # the same block: nothing extra
    assert pf._own_bytes(1) == 0
    pf._requests = {}
    assert pf._own_bytes(1) == 0
