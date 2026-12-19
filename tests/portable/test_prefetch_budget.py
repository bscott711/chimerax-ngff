"""prefetch: a window's default share of video memory and RAM (Argus is shared)."""

import sys
import time
import types

import pytest

GIB = 2**30


@pytest.fixture
def prefetch(monkeypatch):
    """cxngff.prefetch with ChimeraX's data cache stubbed (it is not importable here)."""
    for name in ("chimerax", "chimerax.map_data", "chimerax.map_data.datacache"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    sys.modules["chimerax.map_data.datacache"].Data_Cache = type("Data_Cache", (), {})
    monkeypatch.delitem(sys.modules, "cxngff.prefetch", raising=False)
    import cxngff.prefetch as mod

    monkeypatch.delenv("CHIMERAX_NGFF_GPU_GB", raising=False)
    monkeypatch.delenv("CHIMERAX_NGFF_PREFETCH_GB", raising=False)
    yield mod
    sys.modules.pop("cxngff.prefetch", None)


def test_gpu_cap_defaults_to_48_gb(prefetch):
    assert prefetch.gpu_cap_bytes() == 48 * GIB


def test_gpu_cap_env_overrides(prefetch, monkeypatch):
    monkeypatch.setenv("CHIMERAX_NGFF_GPU_GB", "16")
    assert prefetch.gpu_cap_bytes() == 16 * GIB
    monkeypatch.setenv("CHIMERAX_NGFF_GPU_GB", "0")
    assert prefetch.gpu_cap_bytes() == 0  # drawing ahead off
    monkeypatch.setenv("CHIMERAX_NGFF_GPU_GB", "lots")
    assert prefetch.gpu_cap_bytes() == 48 * GIB  # unparsable: the default
    monkeypatch.setenv("CHIMERAX_NGFF_GPU_GB", "2")
    assert prefetch.gpu_cap_bytes() == 2 * GIB  # a forced small budget


def test_cache_default_is_a_share_of_available_but_capped_at_96_gb(prefetch, monkeypatch):
    monkeypatch.setattr(prefetch, "available_bytes", lambda: 1000 * GIB)
    assert prefetch.budget_bytes() == 96 * GIB
    monkeypatch.setattr(prefetch, "available_bytes", lambda: 8 * GIB)
    assert prefetch.budget_bytes() == 6 * GIB  # 75 % of what is there
    monkeypatch.setattr(prefetch, "available_bytes", lambda: 100 * GIB)
    assert prefetch.budget_bytes() == 75 * GIB  # still bounded by the share of what is free
    monkeypatch.setattr(prefetch, "available_bytes", lambda: None)
    assert prefetch.budget_bytes() == 96 * GIB


def test_cache_env_overrides_the_cap(prefetch, monkeypatch):
    monkeypatch.setattr(prefetch, "available_bytes", lambda: 1000 * GIB)
    monkeypatch.setenv("CHIMERAX_NGFF_PREFETCH_GB", "64")
    assert prefetch.budget_bytes() == 64 * GIB
    monkeypatch.setenv("CHIMERAX_NGFF_PREFETCH_GB", "0")
    assert prefetch.budget_bytes() == 0  # prefetch off


def test_per_step_resize_keeps_the_cap(prefetch):
    """The Prefetcher re-reads the budget every step; it must not climb back to 75 %."""
    assert prefetch.default_cache_bytes(400 * GIB + 3 * GIB) == 96 * GIB


def test_reserves_are_unchanged(prefetch):
    assert prefetch.DEFAULT_FRACTION == 0.75
    assert prefetch.RESERVE_BYTES == 48 * GIB  # RAM left available to others
    assert prefetch.GPU_RESERVE_BYTES == 24 * GIB  # video memory left free


def test_in_flight_big_default_and_override(prefetch, monkeypatch):
    monkeypatch.delenv("CHIMERAX_NGFF_IN_FLIGHT_BIG", raising=False)
    assert prefetch.in_flight_big() == prefetch.IN_FLIGHT_BIG == 4
    monkeypatch.setenv("CHIMERAX_NGFF_IN_FLIGHT_BIG", "8")
    assert prefetch.in_flight_big() == 8
    monkeypatch.setenv("CHIMERAX_NGFF_IN_FLIGHT_BIG", "0")
    assert prefetch.in_flight_big() == 1  # at least one
    monkeypatch.setenv("CHIMERAX_NGFF_IN_FLIGHT_BIG", "many")
    assert prefetch.in_flight_big() == 4  # unparsable: the default


# -- the plan of _replan and the urgency under it ---------------------------------------------

NT = 100


def schedule_score(t, cur):
    from cxngff import schedule

    return schedule.score(t, cur, 1, NT)


def make_planner(prefetch, monkeypatch, capacity, cur=50, active=True, loop=None, playing=None):
    """A Prefetcher with just what _replan needs; one channel whose time point takes 1 MiB."""
    from cxngff import schedule

    grid = types.SimpleNamespace(level=0, value_type=types.SimpleNamespace(itemsize=1), c=0)
    monkeypatch.setattr(
        prefetch, "block_request", lambda v, region: (grid, (0, 0, 0), (1024, 1024, 1), (1, 1, 1))
    )
    monkeypatch.setattr(prefetch, "available_bytes", lambda: None)
    pf = prefetch.Prefetcher.__new__(prefetch.Prefetcher)
    pf.series = [types.SimpleNamespace(maps=[object()] * NT)]
    pf.nt = NT
    pf.direction = schedule.Direction(NT)
    pf._loop = loop
    pf._requests, pf._geometries = {}, {}
    pf._hint = None
    pf._drop_stale = lambda: None
    pf.on_view = None
    pf._in_flight_big = pf._in_flight = 4
    pf.cache = types.SimpleNamespace(
        used=0, spare_bytes=0, size=capacity * 2**20, resize=lambda n: None
    )
    pf.cap = 10**12
    pf._explicit_budget = True
    pf._own_bytes = lambda t: 0
    pf._player_at = time.monotonic() if active else -1e9
    if playing is not None:
        pf._is_playing = lambda now: playing
    pf.direction.update(cur - 2)
    pf.direction.update(cur - 1)
    pf.direction.update(cur)
    return pf, (cur, ((0, True, None),))


def test_replan_uses_the_resident_plan_for_a_loop_longer_than_the_cache(prefetch, monkeypatch):
    pf, sig = make_planner(prefetch, monkeypatch, capacity=81)
    pf._replan(sig)
    assert pf._plan_kind == "resident"
    assert pf._wanted[0] == 50 and pf._wanted[1:9] == list(range(72, 80))
    assert len(pf._wanted) == 80 and set(range(72)) <= set(pf._wanted)


def test_replan_uses_wanted_when_the_loop_fits_or_nothing_plays(prefetch, monkeypatch):
    pf, sig = make_planner(prefetch, monkeypatch, capacity=100)
    pf._replan(sig)
    assert pf._plan_kind == "wanted" and len(pf._wanted) == 100
    pf, sig = make_planner(prefetch, monkeypatch, capacity=81, active=False)
    pf._replan(sig)
    assert pf._plan_kind == "wanted"
    assert len(pf._wanted) <= prefetch.IDLE_FRAMES


def test_replan_idle_read_ahead_of_a_series_that_fits_goes_forward(prefetch, monkeypatch):
    pf, sig = make_planner(prefetch, monkeypatch, capacity=100, active=False, playing=False)
    pf._replan(sig)
    assert pf._plan_kind == "wanted"
    assert pf._wanted == list(range(50, 100)) + list(range(50))


def test_urgency_under_a_resident_plan_is_the_index_in_it(prefetch, monkeypatch):
    pf, sig = make_planner(prefetch, monkeypatch, capacity=81)
    pf._replan(sig)
    pf._own_region = {0: "own"}
    pf._shapes = {}
    pf._key = lambda c, t, region: (
        types.SimpleNamespace(c=c, t=t, level=0),
        region,
        (1, 1, 1),
        (1, 1, 1),
    )
    ranks = {t: i for i, t in enumerate(pf._wanted)}
    for t in (50, 75, 51, 10, 0):
        assert pf._urgency(pf._key(0, t, None)) == ranks[t]
    outside = [t for t in range(NT) if t not in ranks]
    assert outside and all(pf._urgency(pf._key(0, t, None)) > 80 for t in outside)
    # own keys keep their rule, relative to the same ranking
    own = pf._key(0, 10, "own")
    assert pf._urgency(own) == ranks[10] - 2 * NT
    pf._plan_kind = "wanted"  # the other plan: the steps ahead
    assert pf._urgency(pf._key(0, 10, None)) == schedule_score(10, 50)


def test_the_player_reaches_the_next_time_points_in_order_under_a_resident_plan(
    prefetch, monkeypatch
):
    pf, sig = make_planner(prefetch, monkeypatch, capacity=81)
    pf._replan(sig)
    pf._gpu_frames = 12
    assert pf._ahead_order()[:5] == [50, 51, 52, 53, 54]
    assert pf._gpu_wanted() == list(range(50, 62))
    pf._plan_kind = "wanted"
    pf._wanted = [1, 2, 3]
    assert pf._ahead_order() == [1, 2, 3]


def test_the_time_point_just_passed_is_the_first_to_go_under_a_resident_plan(prefetch, monkeypatch):
    pf, sig = make_planner(prefetch, monkeypatch, capacity=81, cur=73)
    pf._replan(sig)
    pf._key = lambda c, t, region: (
        types.SimpleNamespace(c=c, t=t, level=0),
        region,
        (1, 1, 1),
        (1, 1, 1),
    )
    assert 72 not in pf._wanted and 90 not in pf._wanted
    assert pf._urgency(pf._key(0, 72, None)) > pf._urgency(pf._key(0, 90, None))
