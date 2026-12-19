"""prefetch: reads of a local store through the decode pool (decision D03).

With a written store and real decodeworker.py children: Prefetcher._read through the pool gives
the same block bytes and the same histogram as the in-process read; a pool that raises
PoolUnavailable falls back to the in-process read; decode_procs() parses its variable; the reads
in flight with the pool serving and without it.
"""

import os
import queue
import sys
import time
import types
from types import SimpleNamespace

import numpy as np
import pytest
from cxngff import decodepool, stats
from cxngff.decodepool import DecodePool, PoolUnavailable
from cxngff.ngff import open_image
from test_ngff import flat_scales, make_store
from test_playback_fixes import in_memory, make_playing
from test_prefetch_budget import make_planner

SIZE = (16, 16, 8)
pytestmark = pytest.mark.skipif(not os.path.isdir("/dev/shm"), reason="needs /dev/shm")


class MatrixValueStatistics:
    """ChimeraX's, as far as make_stats_from fills it."""


@pytest.fixture
def prefetch(monkeypatch):
    for name in ("chimerax", "chimerax.map_data", "chimerax.map_data.datacache"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    sys.modules["chimerax.map_data.datacache"].Data_Cache = type("Data_Cache", (), {})
    sys.modules["chimerax.map_data"].MatrixValueStatistics = MatrixValueStatistics
    monkeypatch.delitem(sys.modules, "cxngff.prefetch", raising=False)
    import cxngff.prefetch as mod

    monkeypatch.delenv("CHIMERAX_NGFF_DECODE_PROCS", raising=False)
    yield mod
    sys.modules.pop("cxngff.prefetch", None)


@pytest.fixture(scope="module")
def store(tmp_path_factory):
    root = str(tmp_path_factory.mktemp("pfdec") / "pf.ome.zarr")
    rng = np.random.default_rng(11)
    data = rng.integers(0, 3000, (2, 2, 8, 16, 16)).astype("u2")
    make_store(root, data, ["0"], flat_scales(1), chunks=(1, 1, 4, 8, 8))
    return root


class StubGrid:
    """What the prefetcher needs of an NGFFGrid, reading the written store as NGFFGrid does."""

    def __init__(self, image, t, c, vmax=4095):
        self.image, self.level, self.t, self.c, self.vmax = image, 0, t, c, vmax
        self.value_type = np.dtype(np.uint8 if vmax is not None else np.uint16)
        self.in_process = 0

    def read_ahead(self, origin, size, step, out=None):
        self.in_process += 1
        report = {}
        m = self.image.read_block(
            self.level,
            self.t,
            self.c,
            origin,
            size,
            step,
            background=True,
            report=report,
            vmax=self.vmax,
            out=out,
        )
        return m, report.get("missing", 0) < report.get("chunks", 1)


def reader(prefetch, pool):
    pf = prefetch.Prefetcher.__new__(prefetch.Prefetcher)
    pf._decode = pool
    pf._done = queue.SimpleQueue()
    pf.timings = []
    return pf


def run_read(pf, grid, out=None, step=(1, 1, 1)):
    key = (grid, (0, 0, 0), SIZE, step)
    pf._read(key, out)
    got_key, m, st, error, got_out, *_ = pf._done.get_nowait()
    assert got_key == key and error is None and got_out is out
    return m, st


@pytest.fixture
def pool(store):
    made = DecodePool(2, python=sys.executable)
    made.start(store, None)
    end = time.monotonic() + 30
    while made._live < 2:
        assert time.monotonic() < end and not made.closed, "the children did not start"
        time.sleep(0.01)
    yield made
    made.close()


def test_read_through_the_pool_equals_the_in_process_read(prefetch, store, pool):
    image = open_image(store)
    for vmax, step in ((4095, (1, 1, 1)), (None, (2, 2, 2))):
        grid = StubGrid(image, 1, 0, vmax)
        m, st = run_read(reader(prefetch, pool), grid, step=step)
        assert grid.in_process == 0  # the children read it
        want, st_want = run_read(reader(prefetch, None), StubGrid(image, 1, 0, vmax), step=step)
        assert m.dtype == want.dtype and m.shape == want.shape
        np.testing.assert_array_equal(m, want)
        assert (st.minimum, st.maximum, st.bins) == (st_want.minimum, st_want.maximum, 10000)
        np.testing.assert_array_equal(st.counts, st_want.counts)
        assert st.ccounts is None and st.cmass is None
        counts = stats.value_counts(want, 10000)[2]
        np.testing.assert_array_equal(st.counts, counts)


def test_the_block_is_read_into_out_and_the_timings_are_the_childs(prefetch, store, pool):
    image = open_image(store)
    pf = reader(prefetch, pool)
    out = np.empty((8, 16, 16), np.uint8)
    m, _ = run_read(pf, StubGrid(image, 0, 1), out=out)
    assert m is out
    assert len(pf.timings) == 1 and pf.timings[0][0] == 0
    assert pf.timings[0][1] > 0 and pf.timings[0][2] > 0
    assert [n for n in os.listdir("/dev/shm") if n.startswith(f"ngffdec_{os.getpid()}_")] == []


class Unavailable:
    ready = True
    closed = False

    def __init__(self):
        self.calls = 0

    def read(self, *args, **kw):
        self.calls += 1
        raise PoolUnavailable("test")


def test_a_pool_raising_pool_unavailable_falls_back_to_the_in_process_read(prefetch, store):
    image = open_image(store)
    grid = StubGrid(image, 0, 0)
    pf = reader(prefetch, Unavailable())
    m, st = run_read(pf, grid)
    assert pf._decode.calls == 1 and grid.in_process == 1
    want, st_want = run_read(reader(prefetch, None), StubGrid(image, 0, 0))
    np.testing.assert_array_equal(m, want)
    np.testing.assert_array_equal(st.counts, st_want.counts)
    assert len(pf.timings) == 1


def test_a_pool_that_is_not_ready_or_closed_is_not_asked(prefetch, store):
    image = open_image(store)
    for ready, closed in ((False, False), (True, True)):
        pool = Unavailable()
        pool.ready = ready and not closed
        pool.closed = closed
        grid = StubGrid(image, 0, 0)
        run_read(reader(prefetch, pool), grid)
        assert pool.calls == 0 and grid.in_process == 1


def test_a_block_with_no_chunk_in_the_store_is_not_handed_over(prefetch, tmp_path):
    root = str(tmp_path / "absent.ome.zarr")
    data = np.ones((1, 1, 8, 16, 16), "u2")
    make_store(root, data, ["0"], flat_scales(1), chunks=(1, 1, 4, 8, 8))
    for p in (tmp_path / "absent.ome.zarr" / "0").rglob("*"):
        if p.is_file() and p.name[0].isdigit():
            p.unlink()
    absent = DecodePool(1, python=sys.executable)
    absent.start(root, None)
    end = time.monotonic() + 30
    while absent._live < 1:
        assert time.monotonic() < end and not absent.closed
        time.sleep(0.01)
    try:
        m, st = run_read(reader(prefetch, absent), StubGrid(open_image(root), 0, 0))
        assert m is None and st is None
    finally:
        absent.close()


@pytest.mark.parametrize(
    ("value", "cpus", "want"),
    [
        (None, 96, 0),
        (None, 300, 0),
        (None, 12, 0),
        (None, None, 0),
        ("8", 96, 8),
        ("8", None, 8),
        (" 6 ", 96, 6),
        ("0", 96, 0),
        ("-3", 96, 0),
        ("100", 96, 100),
        ("many", 96, 0),
        ("", 12, 0),
    ],
)
def test_decode_procs_parsing(prefetch, monkeypatch, value, cpus, want):
    if value is None:
        monkeypatch.delenv("CHIMERAX_NGFF_DECODE_PROCS", raising=False)
    else:
        monkeypatch.setenv("CHIMERAX_NGFF_DECODE_PROCS", value)
    monkeypatch.setattr(os, "cpu_count", lambda: cpus)
    assert prefetch.decode_procs() == want


def test_unset_decodes_in_this_process_and_starts_no_pool(prefetch, monkeypatch):
    monkeypatch.delenv("CHIMERAX_NGFF_DECODE_PROCS", raising=False)
    monkeypatch.setattr(os, "cpu_count", lambda: 96)
    started = []
    monkeypatch.setattr(prefetch, "DecodePool", lambda *a, **kw: started.append(a), raising=False)
    pf = prefetch.Prefetcher.__new__(prefetch.Prefetcher)
    assert prefetch.decode_procs() == 0
    assert pf._make_decode() is None and started == []


def test_decode_in_flight_is_the_procs_up_to_16(prefetch):
    assert prefetch.decode_in_flight(32, True) == prefetch.decode_in_flight(32, False) == 16
    assert prefetch.decode_in_flight(4, True) == 4
    assert prefetch.decode_in_flight(12, False) == 12


class FakePool:
    def __init__(self, n=32, ready=True):
        self.n, self.ready, self.closed, self.failures = n, ready, False, 0


def test_replan_sets_the_pool_limit_and_leaves_the_in_process_one(prefetch, monkeypatch):
    pf, sig = make_planner(prefetch, monkeypatch, capacity=100)
    pf._decode = FakePool(32)
    pf._replan(sig)
    assert (
        pf._decode_flight == 16 and pf._in_flight == prefetch.IN_FLIGHT_MAX
    )  # 1 MiB blocks, as before
    pf, sig = make_planner(prefetch, monkeypatch, capacity=100)
    pf._decode = FakePool(6)
    pf._replan(sig)
    assert pf._decode_flight == 6


def test_in_flight_with_the_pool_has_the_quiet_cap_under_the_same_condition_as_without_it(prefetch):
    ahead = range(3, 3 + prefetch.AHEAD_FRAMES + 1)
    pf = in_memory(prefetch, ahead, cur=2)
    make_playing(pf)
    assert pf._in_flight_limit() == prefetch.IN_FLIGHT_QUIET  # no pool: the quiet cap
    assert pf._flight() == prefetch.IN_FLIGHT_MAX
    pf._decode = FakePool(32)
    pf._decode_flight = 16
    assert pf._flight() == 16  # the pool serves
    assert pf._in_flight_limit() == prefetch.IN_FLIGHT_QUIET  # the player waits for nothing
    pf._decode.ready = False  # starting: reads are in this process
    assert pf._in_flight_limit() == prefetch.IN_FLIGHT_QUIET
    pf._decode.ready, pf._decode.closed = False, True  # stopped
    pf._decode_noted = True
    assert pf._in_flight_limit() == prefetch.IN_FLIGHT_QUIET


def test_in_flight_with_the_pool_is_its_limit_when_the_player_waits_or_nothing_plays(prefetch):
    ahead = range(3, 3 + prefetch.AHEAD_FRAMES + 1)
    pf = in_memory(prefetch, ahead, cur=2)
    pf._decode = FakePool(32)
    pf._decode_flight = 16
    assert pf._in_flight_limit() == 16  # not playing
    make_playing(pf)
    assert pf._in_flight_limit() == prefetch.IN_FLIGHT_QUIET
    pf2 = in_memory(prefetch, [3, 4, 5], cur=2)  # the next time points are not all in memory
    pf2._decode = FakePool(32)
    pf2._decode_flight = 16
    make_playing(pf2)
    assert pf2._in_flight_limit() == 16


def test_a_pool_that_stopped_is_logged_once(prefetch):
    pf = in_memory(prefetch, range(3, 12), cur=2)
    lines = []
    pf.session = SimpleNamespace(logger=SimpleNamespace(info=lines.append))
    pf._decode = FakePool(32, ready=False)
    pf._decode.closed = True
    pf._in_flight_limit()
    pf._in_flight_limit()
    assert len(lines) == 1 and lines[0].startswith("NGFF: decoding in this process: ")
    pf2 = in_memory(prefetch, range(3, 12), cur=2)
    pf2.session = pf.session
    pf2._decode = FakePool(32, ready=False)
    pf2._decode.closed, pf2._decode.failures = True, decodepool.MAX_FAILURES
    pf2._in_flight_limit()
    assert "failed" in lines[-1]
