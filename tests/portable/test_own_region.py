"""prefetch: the own-region blocks `_state` needs are evicted last and read in slots of their own."""

import collections
import sys
import types

import numpy as np
import pytest

KB = 1024
NT = 10
Grid = collections.namedtuple("Grid", "c t level")


@pytest.fixture
def prefetch(monkeypatch):
    """cxngff.prefetch with ChimeraX's data cache stubbed (it is not importable here)."""
    for name in ("chimerax", "chimerax.map_data", "chimerax.map_data.datacache"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))

    class Data_Cache:
        def __init__(self, size):
            self.size, self.used, self.data = size, 0, {}

        def remove_data(self, d):
            del self.data[d.key]
            self.used -= d.value.nbytes

    sys.modules["chimerax.map_data.datacache"].Data_Cache = Data_Cache
    monkeypatch.delitem(sys.modules, "cxngff.prefetch", raising=False)
    import cxngff.prefetch as mod

    monkeypatch.setattr(mod, "block_shape", lambda v, region: (0, region, (1, 1, 1), (1, 1, 1)))
    yield mod
    sys.modules.pop("cxngff.prefetch", None)


def make(prefetch, shown_t=3, direction=1):
    pf = prefetch.Prefetcher.__new__(prefetch.Prefetcher)
    pf.series = [
        types.SimpleNamespace(
            maps=[
                types.SimpleNamespace(
                    data=types.SimpleNamespace(available_subsamplings=[Grid(0, t, 0)])
                )
                for t in range(NT)
            ]
        )
    ]
    pf._requests = {0: (0, 1, "shown")}
    pf._own_region = {0: "own"}
    pf._shapes = {}
    pf._cur, pf._dir, pf.nt, pf._loop, pf._hint = shown_t, direction, NT, None, None
    pf._inflight, pf._todo, pf.started = {}, [], []
    pf._in_flight_limit = lambda: 4
    pf._start = lambda key: (pf._inflight.__setitem__(key, None), pf.started.append(key))
    pf.cache = prefetch.FrameCache(0, pf._urgency)
    return pf


def key(pf, t, region):
    return pf._key(0, t, region)


def test_is_own_only_for_the_own_region_block_that_is_not_shown(prefetch):
    pf = make(prefetch)
    assert pf._is_own(key(pf, 5, "own"))
    assert not pf._is_own(key(pf, 5, "shown"))
    pf._own_region = {0: "shown"}  # the shown region is the own one: one block, shown
    assert not pf._is_own(key(pf, 5, "shown"))
    pf._requests = {}  # channel not shown
    assert not pf._is_own(key(pf, 5, "own"))


def test_own_urgency_is_below_every_shown_block_at_the_level_one_setup(prefetch):
    pf = make(prefetch)
    pf._requests = {0: (1, 1, "shown")}  # level 1 shown: level-0 blocks would be stale
    shown = [pf._urgency(key(pf, t, "shown")) for t in range(NT)]
    own = [pf._urgency(key(pf, t, "own")) for t in range(NT)]
    assert max(own) < min(shown)
    assert max(own) < 0


def test_reduce_use_evicts_every_far_shown_block_before_any_own_block(prefetch):
    pf = make(prefetch)
    cache = pf.cache
    cache.size = 100 * KB
    for t in range(NT):
        for region in ("shown", "own"):
            k = key(pf, t, region)
            value = np.zeros(KB, np.uint8)
            cache.data[k] = types.SimpleNamespace(key=k, value=value)
            cache.used += value.nbytes
            del value
    cache.size = (NT + 3) * KB  # over capacity: 7 blocks must go
    cache.reduce_use()
    assert cache.used <= cache.size
    kept_own = [t for t in range(NT) if key(pf, t, "own") in cache.data]
    kept_shown = [t for t in range(NT) if key(pf, t, "shown") in cache.data]
    assert kept_own == list(range(NT))  # every own block stays
    assert len(kept_shown) == 3 and 3 in kept_shown  # the shown time point is among the kept


def test_submit_starts_up_to_two_own_keys_beside_four_shown_in_flight(prefetch):
    pf = make(prefetch)
    for t in range(4):
        pf._inflight[key(pf, t, "shown")] = None
    own = [key(pf, t, "own") for t in range(4, 8)]
    shown = key(pf, 8, "shown")
    pf._todo = [shown] + own[::-1]  # own[0] is the most urgent
    pf._submit()
    assert pf.started == own[:2]
    assert pf._todo == [shown] + own[:1:-1]  # the rest wait, in order
    pf._submit()
    assert pf.started == own[:2]  # both own slots and every shown slot are taken


def test_submit_keeps_shown_slots_when_own_keys_are_in_flight(prefetch):
    pf = make(prefetch)
    pf._inflight[key(pf, 0, "own")] = None
    pf._inflight[key(pf, 1, "own")] = None
    for t in range(3):
        pf._inflight[key(pf, t, "shown")] = None
    shown = [key(pf, t, "shown") for t in (4, 5)]
    pf._todo = shown[::-1]
    pf._submit()
    assert pf.started == shown[:1]  # own keys do not count: 3 shown + 1 = 4
    assert pf._todo == shown[1:]


def test_submit_hint_starts_hint_keys_but_no_third_own_key(prefetch):
    pf = make(prefetch)
    pf._hint = 6
    pf._inflight[key(pf, 4, "own")] = None
    hint = [key(pf, 6, "shown"), key(pf, 6, "own")]
    pf._todo = [key(pf, 7, "shown")] + hint[::-1]
    pf._submit_hint()
    assert pf.started == hint
    assert len(pf._inflight) == 3
    pf._inflight[key(pf, 5, "own")] = None
    pf._inflight.pop(key(pf, 6, "own"))
    pf._todo = [key(pf, 6, "own")]
    pf._submit_hint()  # two own in flight: the third waits
    assert pf._todo == [key(pf, 6, "own")]


def test_small_shown_blocks_get_as_many_own_slots_as_shown_slots(prefetch):
    """Level 1 and up: own blocks cost about what shown ones do, so two own slots set the pace
    (level 1 cold first pass 6.8 frames/s against 13.3)."""
    pf = make(prefetch)
    pf._big_blocks = False
    own = [key(pf, t, "own") for t in range(1, 7)]
    shown = [key(pf, t, "shown") for t in range(1, 7)]
    pf._todo = (shown + own)[::-1]  # shown first, then own: own[0] is the most urgent of its kind
    pf._submit()  # limit 4: four shown, and as many own
    assert pf.started == shown[:4] + own[:4]
    assert len(pf._inflight) == 8
    pf._submit()
    assert len(pf.started) == 8  # every slot of both kinds is taken


def test_big_shown_blocks_keep_two_own_slots(prefetch):
    pf = make(prefetch)
    pf._big_blocks = True
    own = [key(pf, t, "own") for t in range(1, 7)]
    shown = [key(pf, t, "shown") for t in range(1, 7)]
    pf._todo = (shown + own)[::-1]
    pf._submit()
    assert pf.started == shown[:4] + own[:2]


def test_small_blocks_hint_may_start_every_own_key_of_the_time_point_up_to_the_slots(prefetch):
    pf = make(prefetch)
    pf._big_blocks = False
    for t in (4, 5):
        pf._inflight[key(pf, t, "own")] = None
    pf._hint = 6
    hint = [key(pf, 6, "shown"), key(pf, 6, "own")]
    pf._todo = hint[::-1]
    pf._submit_hint()  # two own in flight, four slots: the hint's own key starts
    assert pf.started == hint
