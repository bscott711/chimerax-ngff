"""level_grids, block_shape and block_request for single-level (bare grid) and pyramid data."""

import sys
import types
from types import SimpleNamespace

import pytest


@pytest.fixture
def prefetch(monkeypatch):
    """cxngff.prefetch with ChimeraX's data cache stubbed (it is not importable here)."""
    for name in ("chimerax", "chimerax.map_data", "chimerax.map_data.datacache"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    sys.modules["chimerax.map_data.datacache"].Data_Cache = object
    monkeypatch.delitem(sys.modules, "cxngff.prefetch", raising=False)
    import cxngff.prefetch as mod

    yield mod
    sys.modules.pop("cxngff.prefetch", None)


def _volume(data, origin, size, step):
    return SimpleNamespace(data=data, step_aligned_region=lambda region: (origin, size, step))


def test_level_grids_bare_grid(prefetch):
    grid = SimpleNamespace()
    assert prefetch.level_grids(grid) == {(1, 1, 1): grid}


def test_level_grids_returns_available_subsamplings_itself(prefetch):
    levels = {(1, 1, 1): object(), (2, 2, 2): object()}
    data = SimpleNamespace(available_subsamplings=levels)
    assert prefetch.level_grids(data) is levels


def test_block_shape_bare_grid(prefetch):
    vol = _volume(SimpleNamespace(), (2, 4, 6), (10, 20, 30), (2, 2, 1))
    assert prefetch.block_shape(vol, None) == ((1, 1, 1), (2, 4, 6), (10, 20, 30), (2, 2, 1))


def test_block_request_bare_grid(prefetch):
    grid = SimpleNamespace()
    vol = _volume(grid, (2, 4, 6), (10, 20, 30), (2, 2, 1))
    got = prefetch.block_request(vol, None)
    assert got[0] is grid
    assert got[1:] == ((2, 4, 6), (10, 20, 30), (2, 2, 1))


def test_block_request_pyramid_unchanged(prefetch):
    g0, g1 = object(), object()
    data = SimpleNamespace(
        choose_subsampling=lambda step: ((2, 2, 2), None),
        available_subsamplings={(1, 1, 1): g0, (2, 2, 2): g1},
    )
    vol = _volume(data, (2, 4, 6), (10, 20, 30), (2, 2, 2))
    got = prefetch.block_request(vol, None)
    assert got[0] is g1
    assert got[1:] == ((1, 2, 3), (5, 10, 15), (1, 1, 1))
