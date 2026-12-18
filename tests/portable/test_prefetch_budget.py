"""prefetch: a window's default share of video memory and RAM (Argus is shared)."""

import sys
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
