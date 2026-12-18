"""The prefetch read path: 8-bit chunks converted straight into the block, out= buffers, scratch
decoding. Every result is compared with the old route, a 16-bit read_block then opym's
to_8bit_linear on the whole block."""

import os

import numcodecs
import numpy as np
import pytest
from cxngff import store
from cxngff.ngff import open_image
from cxngff.store import ZarrArray
from helpers import (
    axes_04,
    group_v2,
    group_v3,
    multiscales,
    raw_v2,
    raw_v3,
    requires_zarr3,
    write_v2,
    write_v3,
)
from opym.display import to_8bit_linear

RNG = np.random.default_rng(11)
BLOSC = numcodecs.Blosc(cname="lz4", clevel=5, shuffle=numcodecs.Blosc.SHUFFLE)
SHAPE = (1, 2, 13, 40, 37)  # t c z y x: z, y, x do not divide the chunks
CHUNKS = (1, 1, 4, 16, 16)

# (origin, size, step) in ChimeraX x, y, z order
REGIONS = [
    ((0, 0, 0), (37, 40, 13), (1, 1, 1)),  # everything
    ((5, 3, 2), (20, 30, 9), (1, 1, 1)),  # a crop inside
    ((5, 3, 2), (30, 36, 10), (2, 3, 4)),  # steps
    ((0, 0, 0), (37, 40, 13), (3, 2, 5)),
    ((30, 35, 10), (20, 20, 20), (1, 1, 1)),  # runs past every edge: padded with fill
    ((36, 39, 12), (1, 1, 1), (1, 1, 1)),  # the last voxel
    ((50, 0, 0), (5, 40, 13), (1, 1, 1)),  # beyond the x edge: all fill
    ((0, 0, 0), (37, 40, 13), (8, 8, 8)),
]


def make_data(dtype="u2"):
    """Values that span the 8-bit range for shifts 0..9 (and clip), with dark and saturated runs."""
    data = RNG.integers(0, 65536, SHAPE).astype("u4")
    data = (data * RNG.random(SHAPE) ** 3).astype("u2")  # many small values, some large
    data[..., :2, :, :] = 0  # whole dark planes
    return data.astype(dtype)


def scales():
    return [[1, 1] + [0.2] * 3]


def make_store(root, data, kind, fill_value=0):
    """Image store with one level, as a v2 or v3 zarr with the named codec."""
    root = str(root)
    attrs = {"multiscales": multiscales(["0"], scales(), axes_04("tczyx"))}
    if kind.startswith("v2"):
        group_v2(root, attrs)
        path = os.path.join(root, "0")
        if kind == "v2-raw":
            raw_v2(path, data, CHUNKS)
        else:
            write_v2(path, data, CHUNKS, BLOSC, sep="/", fill_value=fill_value)
    else:
        group_v3(root, attrs)
        path = os.path.join(root, "0")
        if kind == "v3-raw":
            raw_v3(path, data, CHUNKS)
        else:
            from zarr.codecs import BloscCodec

            write_v3(path, data, CHUNKS, compressors=[BloscCodec()], fill_value=fill_value)
    return root


KINDS = ["v2-raw", "v2-blosc", "v3-raw", pytest.param("v3-blosc", marks=requires_zarr3)]


def reference(im, c, origin, size, step, shift):
    """The old route."""
    return to_8bit_linear(im.read_block(0, 0, c, origin, size, step), shift)


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("shift", [0, 2, 5, 9])
@pytest.mark.parametrize("background", [False, True])
def test_eight_bit_read_equals_convert_after_read(tmp_path, kind, shift, background):
    im = open_image(make_store(tmp_path / "s.zarr", make_data(), kind))
    for c in (0, 1):
        for origin, size, step in REGIONS:
            want = reference(im, c, origin, size, step, shift)
            got = im.read_block(0, 0, c, origin, size, step, background=background, shift=shift)
            assert got.dtype == np.uint8 and got.flags.c_contiguous
            np.testing.assert_array_equal(got, want, err_msg=f"{c} {origin} {size} {step}")


@pytest.mark.parametrize("kind", ["v2-blosc", pytest.param("v3-blosc", marks=requires_zarr3)])
@pytest.mark.parametrize("shift", [1, 3])
def test_missing_chunks_and_fill_value_convert_like_data(tmp_path, kind, shift):
    data = make_data()
    data[0, 0, 4:8, 16:32, :16] = 300  # equal to the fill value: the writer may skip it
    root = make_store(tmp_path / "s.zarr", data, kind, fill_value=300)
    im = open_image(root)
    arr = im.levels[0].array
    # remove a few chunk files whatever this zarr names them
    removed = 0
    for dirpath, _, files in os.walk(os.path.join(root, "0")):
        for f in files:
            if f.startswith(".") or f == "zarr.json":
                continue
            rel = os.path.relpath(os.path.join(dirpath, f), root)
            if removed % 4 == 1:
                os.remove(os.path.join(root, rel))
            removed += 1
    assert removed > 8
    for background in (False, True):
        for origin, size, step in REGIONS:
            want = reference(im, 0, origin, size, step, shift)
            report = {}
            got = im.read_block(
                0, 0, 0, origin, size, step, background=background, report=report, shift=shift
            )
            np.testing.assert_array_equal(got, want, err_msg=f"{origin} {size} {step}")
    # a block made only of fill: the value shown is the fill, converted
    got = im.read_block(0, 0, 0, (50, 0, 0), (5, 5, 5), (1, 1, 1), shift=shift)
    assert (got == min(300 >> shift, 255)).all()
    assert arr.fill_value == 300


def test_big_endian_chunks_convert_to_the_same_values(tmp_path):
    data = make_data()
    root = make_store(tmp_path / "s.zarr", data.astype(">u2"), "v2-blosc")
    im = open_image(root)
    assert im.levels[0].array.dtype == np.dtype(">u2")
    for origin, size, step in REGIONS:
        for background in (False, True):
            got = im.read_block(0, 0, 1, origin, size, step, background=background, shift=3)
            np.testing.assert_array_equal(got, reference(im, 1, origin, size, step, 3))


@pytest.mark.parametrize("shift", [0, 3])
@pytest.mark.parametrize("dtype", ["<u2", ">u2"])
def test_the_converter_of_a_read_goes_through_eight_bit_into(monkeypatch, dtype, shift):
    """Whatever ZarrArray.read hands the converter (a read-only chunk view, byte-swapped when the
    store is big-endian) is converted by store.eight_bit_into, into the block."""
    from cxngff import ngff

    seen = []
    real = ngff.eight_bit_into
    monkeypatch.setattr(
        ngff, "eight_bit_into", lambda s, d, sh: (seen.append((s.dtype, sh)), real(s, d, sh))
    )
    src = make_data()[0, 1, :5, :6, :7].astype(dtype)
    src.flags.writeable = False
    dst = np.zeros(src.shape, np.uint8)
    ngff._eight_bit_converter(shift)(src, dst)
    assert seen == [(np.dtype(dtype), shift)]
    np.testing.assert_array_equal(dst, to_8bit_linear(src.astype(np.uint16), shift))


@pytest.mark.parametrize("shift", [None, 2])
def test_out_is_filled_and_returned(tmp_path, shift):
    im = open_image(make_store(tmp_path / "s.zarr", make_data(), "v2-blosc"))
    dtype = np.uint8 if shift is not None else np.uint16
    for origin, size, step in REGIONS:
        for background in (False, True):
            fresh = im.read_block(0, 0, 0, origin, size, step, background=background, shift=shift)
            out = np.full(fresh.shape, 77, dtype)  # stale contents of an evicted block
            got = im.read_block(
                0, 0, 0, origin, size, step, background=background, shift=shift, out=out
            )
            assert got is out
            np.testing.assert_array_equal(out, fresh)


def test_out_must_match_shape_dtype_and_layout(tmp_path):
    im = open_image(make_store(tmp_path / "s.zarr", make_data(), "v2-raw"))
    args = (0, 0, 0, (0, 0, 0), (10, 8, 6), (1, 1, 1))
    with pytest.raises(ValueError, match="out must be"):
        im.read_block(*args, out=np.empty((6, 8, 9), np.uint16))
    with pytest.raises(ValueError, match="out must be"):
        im.read_block(*args, out=np.empty((6, 8, 10), np.uint8))  # wrong dtype for 16-bit
    with pytest.raises(ValueError, match="out must be"):
        im.read_block(*args, shift=2, out=np.empty((6, 8, 10), np.uint16))
    with pytest.raises(ValueError, match="out must be"):
        im.read_block(*args, out=np.empty((10, 8, 6), np.uint16).transpose(2, 1, 0))  # not C order
    with pytest.raises(ValueError, match="unsigned 16-bit"):
        open_image(make_store(tmp_path / "f.zarr", make_data().astype("f4"), "v2-raw")).read_block(
            *args, shift=2
        )


def test_background_reads_decode_into_thread_scratch_and_keep_the_cache_alone(tmp_path):
    im = open_image(make_store(tmp_path / "s.zarr", make_data(), "v2-blosc"))
    arr = im.levels[0].array
    assert arr._decode_into
    store.CHUNK_CACHE.clear()
    first = im.read_block(0, 0, 0, (0, 0, 0), (37, 40, 13), (1, 1, 1))  # cached, own memory
    cached = {k: v.copy() for k, v in store.CHUNK_CACHE._items.items()}
    assert cached
    for _ in range(5):  # background reads reuse the scratch buffers many times
        bg = im.read_block(0, 0, 0, (0, 0, 0), (37, 40, 13), (1, 1, 1), background=True, shift=2)
        np.testing.assert_array_equal(bg, to_8bit_linear(first, 2))
    for k, v in cached.items():  # the cached chunks were not decoded into
        np.testing.assert_array_equal(store.CHUNK_CACHE._items[k], v)
    store.CHUNK_CACHE.clear()
    bg = im.read_block(0, 0, 0, (0, 0, 0), (37, 40, 13), (1, 1, 1), background=True)
    assert len(store.CHUNK_CACHE) == 0
    np.testing.assert_array_equal(bg, first)


def test_scratch_chunk_is_a_view_of_the_thread_buffer(tmp_path):
    arr = ZarrArray(os.path.join(make_store(tmp_path / "s.zarr", make_data(), "v2-blosc"), "0"))
    store.CHUNK_CACHE.clear()
    a = arr.read_chunk((0, 0, 0, 0, 0), cache=False, scratch=True)
    snap = a.copy()
    b = arr.read_chunk((0, 0, 0, 0, 1), cache=False, scratch=True)
    assert np.shares_memory(a, b) and not np.array_equal(a, snap)  # reused, as documented
    own = arr.read_chunk((0, 0, 0, 0, 0), cache=False)  # no scratch: own memory
    assert not np.shares_memory(own, b)
    kept = arr.read_chunk((0, 0, 0, 0, 0), cache=True, scratch=True)  # caching never uses scratch
    assert not np.shares_memory(kept, b) and len(store.CHUNK_CACHE) == 1
    np.testing.assert_array_equal(kept, snap)


def test_concurrent_background_reads_do_not_share_scratch(tmp_path):
    from concurrent.futures import ThreadPoolExecutor

    data = make_data()
    im = open_image(make_store(tmp_path / "s.zarr", data, "v2-blosc"))
    want = [
        to_8bit_linear(im.read_block(0, 0, c, (0, 0, 0), (37, 40, 13), (1, 1, 1)), 2)
        for c in (0, 1)
    ]

    def job(i):
        return i % 2, im.read_block(
            0, 0, i % 2, (0, 0, 0), (37, 40, 13), (1, 1, 1), background=True, shift=2
        )

    with ThreadPoolExecutor(8) as pool:
        for c, got in pool.map(job, range(24)):
            np.testing.assert_array_equal(got, want[c])


def test_zarr_array_read_convert_and_fill(tmp_path):
    data = RNG.integers(0, 1000, (7, 9, 11)).astype("u2")
    write_v2(tmp_path / "a", data, (3, 4, 5), BLOSC, sep="/", fill_value=50)
    os.remove(tmp_path / "a" / "0" / "1" / "1")
    arr = ZarrArray(tmp_path / "a")
    calls = []

    def convert(src, dst):
        assert src.shape == dst.shape and not src.flags.writeable
        calls.append(src.shape)
        dst[...] = src // 4

    out = np.zeros(data.shape, np.uint8)
    arr.read(out=out, convert=convert, fill=12)
    ref = data // 4
    ref[0:3, 4:8, 5:10] = 12  # the removed chunk (0, 1, 1)
    np.testing.assert_array_equal(out, ref)
    assert len(calls) == 3 * 3 * 3 - 1


@pytest.fixture
def grid_module(monkeypatch):
    """cxngff.grid with a stand-in for chimerax.map_data.GridData (no ChimeraX here)."""
    import importlib
    import sys
    import types

    class GridData:
        def __init__(self, *args, **kw):
            pass

    stub = types.ModuleType("chimerax.map_data")
    stub.GridData = GridData
    monkeypatch.setitem(sys.modules, "chimerax", types.ModuleType("chimerax"))
    monkeypatch.setitem(sys.modules, "chimerax.map_data", stub)
    monkeypatch.delitem(sys.modules, "cxngff.grid", raising=False)
    mod = importlib.import_module("cxngff.grid")
    yield mod
    sys.modules.pop("cxngff.grid", None)


def spy_read_block(monkeypatch, im):
    """Record the shift= each Image.read_block call is given."""
    from cxngff import ngff

    shifts = []
    real = ngff.Image.read_block

    def read_block(self, *args, **kw):
        shifts.append(kw.get("shift"))
        return real(self, *args, **kw)

    monkeypatch.setattr(ngff.Image, "read_block", read_block)
    return shifts


def voxels(size, step):
    n = 1
    for s, st in zip(size, step, strict=True):
        n *= 1 + (s - 1) // st
    return n


@pytest.mark.parametrize("shift", [0, 2, 5])
def test_small_blocks_are_read_whole_and_converted_once(tmp_path, monkeypatch, grid_module, shift):
    im = open_image(make_store(tmp_path / "s.zarr", make_data(), "v2-blosc"))
    for c in (0, 1):
        g = grid_module.NGFFGrid(im, 0, 0, c, "n", (1, 1, 1, 1), shift)
        for origin, size, step in REGIONS:
            want = reference(im, c, origin, size, step, shift)
            # the threshold is the block itself: a block of exactly that size is still small
            monkeypatch.setattr(grid_module, "_WHOLE_BLOCK_VOXELS", voxels(size, step))
            shifts = spy_read_block(monkeypatch, im)
            got = g.read_matrix(origin, size, step, None)
            assert shifts == [None], f"{c} {origin} {size} {step}: read 16-bit, then converted"
            assert got.dtype == np.uint8
            np.testing.assert_array_equal(got, want, err_msg=f"{c} {origin} {size} {step}")


@pytest.mark.parametrize("shift", [0, 2, 5])
def test_big_blocks_are_converted_chunk_by_chunk(tmp_path, monkeypatch, grid_module, shift):
    im = open_image(make_store(tmp_path / "s.zarr", make_data(), "v2-blosc"))
    for c in (0, 1):
        g = grid_module.NGFFGrid(im, 0, 0, c, "n", (1, 1, 1, 1), shift)
        for origin, size, step in REGIONS:
            want = reference(im, c, origin, size, step, shift)
            monkeypatch.setattr(grid_module, "_WHOLE_BLOCK_VOXELS", voxels(size, step) - 1)
            shifts = spy_read_block(monkeypatch, im)
            got = g.read_matrix(origin, size, step, None)
            assert shifts == [shift], f"{c} {origin} {size} {step}: converted while reading"
            assert got.dtype == np.uint8
            np.testing.assert_array_equal(got, want, err_msg=f"{c} {origin} {size} {step}")


def test_blocks_shown_as_stored_are_never_converted(tmp_path, monkeypatch, grid_module):
    im = open_image(make_store(tmp_path / "s.zarr", make_data(), "v2-blosc"))
    g = grid_module.NGFFGrid(im, 0, 0, 1, "n", (1, 1, 1, 1), None)
    origin, size, step = REGIONS[0]
    for limit in (0, 10**9):
        monkeypatch.setattr(grid_module, "_WHOLE_BLOCK_VOXELS", limit)
        shifts = spy_read_block(monkeypatch, im)
        got = g.read_matrix(origin, size, step, None)
        assert shifts == [None] and got.dtype == np.uint16
        np.testing.assert_array_equal(got, im.read_block(0, 0, 1, origin, size, step))


def test_the_default_threshold_is_the_chimerax_voxel_limit(grid_module):
    # blocks at ChimeraX's default step (at most its 16 Mvoxel limit) are the small ones
    assert grid_module._WHOLE_BLOCK_VOXELS == 16 * 2**20
