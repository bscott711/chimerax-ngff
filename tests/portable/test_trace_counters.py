"""The always-on counters of the scrub count, the grid, the texture fill and the store (W0b B3; the
gate's are in test_player_gate.py):
they count what happens and change nothing (no ChimeraX needed)."""

import os
import sys
import threading
import types

import numcodecs
import numpy as np
import pytest
from cxngff import render, store, trace
from cxngff.ngff import open_image
from cxngff.store import ZarrArray
from helpers import chunk_files, write_v2
from test_read_path import grid_module, make_data, make_store  # noqa: F401 (a fixture)
from test_scrub_gate import change, setup

BLOSC = numcodecs.Blosc(cname="lz4", clevel=5, shuffle=numcodecs.Blosc.SHUFFLE)


@pytest.fixture(autouse=True)
def _fresh_counts():
    trace.COUNTS.reset()
    yield
    trace.COUNTS.reset()


# -- store: encoded bytes ------------------------------------------------------------------------


@pytest.fixture
def array(tmp_path):
    data = np.random.default_rng(3).integers(0, 50, (1, 1, 12, 20, 20)).astype("u2")
    path = str(tmp_path / "a")
    write_v2(path, data, (1, 1, 4, 10, 10), BLOSC, sep="/")
    store.CHUNK_CACHE.clear()
    return ZarrArray(path), path


def file_bytes(path, chunk_indexes):
    sizes = {c: os.path.getsize(os.path.join(path, c)) for c in chunk_files(path)}
    return sum(sizes["/".join(map(str, i))] for i in chunk_indexes)


@pytest.mark.parametrize("background", [False, True])
def test_read_report_bytes_are_the_chunk_file_sizes_and_io_agrees(array, background):
    arr, path = array
    io0, n0 = store.IO.bytes, store.IO.chunks
    r = {}
    arr.read(background=background, report=r)
    every = [(0, 0, z, y, x) for z in range(3) for y in range(2) for x in range(2)]
    assert r["chunks"] == len(every) and r["missing"] == 0
    assert r["bytes"] == file_bytes(path, every) > 0
    assert store.IO.bytes - io0 == r["bytes"] and store.IO.chunks - n0 == len(every)


def test_a_region_counts_only_the_chunks_it_touches(array):
    arr, path = array
    r = {}
    io0 = store.IO.bytes
    arr.read([(0, 1, 1), (0, 1, 1), (4, 8, 1), (0, 10, 1), (0, 10, 1)], background=True, report=r)
    assert r["chunks"] == 1
    assert r["bytes"] == file_bytes(path, [(0, 0, 1, 0, 0)])
    assert store.IO.bytes - io0 == r["bytes"]


def test_missing_chunks_add_no_bytes(array):
    arr, path = array
    os.remove(os.path.join(path, "0/0/0/0/0"))
    r = {}
    arr.read(background=True, report=r)
    assert r["missing"] == 1 and r["chunks"] == 12
    every = [(0, 0, z, y, x) for z in range(3) for y in range(2) for x in range(2)][1:]
    assert r["bytes"] == file_bytes(path, every)


def test_a_chunk_from_the_chunk_cache_is_not_read_again(array):
    arr, _ = array
    arr.read(report={})
    io0 = store.IO.bytes
    r = {}
    arr.read(report=r)
    assert r["bytes"] == 0 and store.IO.bytes == io0


def test_no_report_no_tally_but_io_counts(array):
    arr, path = array
    io0 = store.IO.bytes
    arr.read(background=True)
    assert store.IO.bytes - io0 == file_bytes(
        path, [(0, 0, z, y, x) for z in range(3) for y in range(2) for x in range(2)]
    )


def test_io_adds_from_many_threads_without_loss():
    io = store._IO()
    threads = [threading.Thread(target=lambda: [io.add(3) for _ in range(2000)]) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert (io.bytes, io.chunks) == (24000, 8000)


# -- grid: synchronous reads and read_ahead's report -------------------------------------------------


@pytest.fixture
def grid(tmp_path, grid_module):  # noqa: F811
    im = open_image(make_store(tmp_path / "s.zarr", make_data(), "v2-blosc"))
    store.CHUNK_CACHE.clear()
    return grid_module.NGFFGrid(im, 0, 0, 0, "n", (1, 1, 1, 1), 2)


BLOCK = ((0, 0, 0), (37, 40, 13), (1, 1, 1))


def test_a_read_matrix_on_the_main_thread_counts_sync_and_sync_main(grid):
    grid.read_matrix(*BLOCK, None)
    grid.read_matrix(*BLOCK, None)
    c = trace.COUNTS
    assert (c.sync_n, c.sync_main_n) == (2, 2)
    assert c.sync_s > 0


def test_a_read_matrix_on_a_thread_counts_sync_only(grid):
    t = threading.Thread(target=lambda: grid.read_matrix(*BLOCK, None), name="worker")
    t.start()
    t.join()
    assert (trace.COUNTS.sync_n, trace.COUNTS.sync_main_n) == (1, 0)


def test_a_read_matrix_that_fails_is_counted_and_raises(grid, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("no")

    monkeypatch.setattr(grid.image, "read_block", boom)
    with pytest.raises(RuntimeError):
        grid.read_matrix(*BLOCK, None)
    assert trace.COUNTS.sync_n == 1


def test_read_ahead_hands_back_the_report_and_returns_the_same(grid):
    plain = grid.read_ahead(*BLOCK)
    extra = {}
    got = grid.read_ahead(*BLOCK, extra=extra)
    assert got[1] == plain[1] is True
    np.testing.assert_array_equal(got[0], plain[0])
    assert set(extra) == {"chunks", "missing", "bytes"} and extra["bytes"] > 0
    assert trace.COUNTS.sync_n == 0  # the prefetcher's reads are not the main thread's


# -- steps and scrubs ------------------------------------------------------------------------------


def test_scrub_steps_are_counted_and_a_slider_step_is_not():
    slider, pf, _ = setup(have={2, 5})
    change(slider, 5)
    change(slider, 3)
    assert trace.COUNTS.scrubs == 2
    slider._player.__dict__["_ngff_stepping"] = (
        True  # Play's own step: the play gate's, not a scrub
    )
    change(slider, 4)
    assert trace.COUNTS.scrubs == 2


def test_a_series_without_a_prefetcher_counts_no_scrub():
    slider, _, _ = setup()
    slider.session.ngff_prefetchers = []
    change(slider, 5)
    assert trace.COUNTS.scrubs == 0


# -- texture fill --------------------------------------------------------------------------------------


@pytest.fixture
def planes(monkeypatch):
    """render.install on a stand-in for chimerax.map.image3d: Texture3dPlanes with a stock fill."""

    class Texture3dPlanes:
        stock = 0

        def _texture_3d_data(self):
            return None

        def _fill_textures(self):
            Texture3dPlanes.stock += 1

    image3d = types.ModuleType("chimerax.map.image3d")
    image3d.Texture3dPlanes = Texture3dPlanes
    pkg = types.ModuleType("chimerax.map")
    pkg.image3d = image3d
    top = types.ModuleType("chimerax")
    top.map = pkg
    for name, mod in (("chimerax", top), ("chimerax.map", pkg), ("chimerax.map.image3d", image3d)):
        monkeypatch.setitem(sys.modules, name, mod)
    monkeypatch.setattr(render, "_installed", False)
    render.install()
    return Texture3dPlanes


def test_the_stock_fill_is_timed_and_counted(planes, monkeypatch):
    monkeypatch.setattr(render, "take_offered", lambda p, m: False)
    monkeypatch.setattr(render, "upload_now", lambda p, m: False)
    planes()._fill_textures()
    c = trace.COUNTS
    assert (planes.stock, c.stock_fill_n, c.offered_n) == (1, 1, 0) and c.stock_fill_s >= 0


def test_an_offered_texture_is_counted_and_the_stock_fill_is_not_run(planes, monkeypatch):
    monkeypatch.setattr(render, "take_offered", lambda p, m: True)
    monkeypatch.setattr(render, "upload_now", lambda p, m: pytest.fail("not asked"))
    planes()._fill_textures()
    c = trace.COUNTS
    assert (planes.stock, c.stock_fill_n, c.offered_n) == (0, 0, 1)


def test_a_sync_upload_is_neither_a_stock_fill_nor_an_offer(planes, monkeypatch):
    monkeypatch.setattr(render, "take_offered", lambda p, m: False)
    monkeypatch.setattr(render, "upload_now", lambda p, m: True)
    planes()._fill_textures()
    c = trace.COUNTS
    assert (planes.stock, c.stock_fill_n, c.offered_n) == (0, 0, 0)
