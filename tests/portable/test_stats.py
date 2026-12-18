"""stats.value_counts: the histogram ChimeraX's MatrixValueStatistics defines, faster."""

import numpy as np
import pytest
from cxngff import stats

RNG = np.random.default_rng(5)


def reference(m, bins=10000):
    """The definition: bins centred on min and max, one count per voxel."""
    lo, hi = float(m.min()), float(m.max())
    first, last = (lo, hi) if hi > lo else (lo - 1, hi + 1)
    bsize = (last - first) / (bins - 1)
    start = first - 0.5 * bsize
    idx = np.clip(np.floor((m.astype(np.float64) - start) / bsize), 0, bins - 1).astype(int)
    return int(lo), int(hi), np.bincount(idx.ravel(), minlength=bins).astype(np.float64)


@pytest.mark.parametrize("dtype", ["u1", "u2", "i2", "i1"])
def test_exact_for_small_blocks(dtype):
    info = np.iinfo(dtype)
    m = RNG.integers(max(info.min, -500), min(info.max, 900), (7, 30, 40)).astype(dtype)
    lo, hi, counts = stats.value_counts(m)
    rlo, rhi, rcounts = reference(m)
    assert (lo, hi) == (rlo, rhi)
    np.testing.assert_array_equal(counts, rcounts)
    assert counts.sum() == m.size


def test_constant_block_gets_a_range_round_it():
    m = np.full((4, 5, 6), 7, "u2")
    lo, hi, counts = stats.value_counts(m)
    rlo, rhi, rcounts = reference(m)
    assert (lo, hi) == (7, 7)
    np.testing.assert_array_equal(counts, rcounts)


def test_large_blocks_are_sampled_and_scaled_back(monkeypatch):
    monkeypatch.setattr(stats, "SAMPLE_VOXELS", 20000)
    m = RNG.gamma(2.0, 30.0, (60, 70, 80)).clip(0, 65535).astype("u2")
    assert stats.sample_stride(m.shape) > 1
    lo, hi, counts = stats.value_counts(m)
    rlo, rhi, rcounts = reference(m)
    assert (lo, hi) == (rlo, rhi)  # extremes stay exact
    assert counts.sum() == pytest.approx(m.size, rel=1e-6)
    assert np.abs(counts - rcounts).sum() / m.size < 0.1  # same histogram within sampling noise


def test_can_count_only_small_integers():
    assert stats.can_count(np.zeros((2, 2, 2), "u2"))
    assert not stats.can_count(np.zeros((2, 2, 2), "f4"))
    assert not stats.can_count(np.zeros((2, 2, 2), "u4"))
    assert not stats.can_count(np.zeros((0, 2, 2), "u2"))


# -- extent, byte counting and the row sample -------------------------------------------


@pytest.mark.parametrize("dtype", ["u1", "i1", "u2", "i2"])
def test_extent_is_exact_wherever_the_extremes_sit(dtype, monkeypatch):
    monkeypatch.setattr(stats, "_EXTENT_SLAB", 100)  # many slabs, an odd length
    info = np.iinfo(dtype)
    for where in (0, 1, 99, 100, 101, 997, 998):
        m = RNG.integers(info.min // 2 + 1, info.max // 2, 999).astype(dtype)
        m[where] = info.max - 1
        m[(where + 500) % 999] = info.min + 1
        assert stats.extent(m.reshape(9, 111, 1)) == (info.min + 1, info.max - 1)
    # the limits themselves, seen early (the scan of that end stops) or last
    m = RNG.integers(info.min + 1, info.max, 999).astype(dtype)
    m[3], m[-1] = info.min, info.max
    assert stats.extent(m) == (info.min, info.max)
    m[3], m[-1] = info.min, info.min + 5
    assert stats.extent(m)[0] == info.min and stats.extent(m)[1] == int(m.max())


def test_extent_of_a_view_and_a_constant():
    m = RNG.integers(5, 900, (6, 20, 30)).astype("u2")
    v = m.transpose(2, 0, 1)  # not C-contiguous
    assert stats.extent(v) == (int(m.min()), int(m.max()))
    assert stats.extent(np.full((3, 3, 3), 9, "u1")) == (9, 9)


@pytest.mark.parametrize("dtype", ["u1", "i1"])
@pytest.mark.parametrize("shape", [(5, 7, 9), (1, 1, 1), (3, 5, 11), (7, 31, 17)])
def test_byte_counts_are_exact_for_odd_sizes_and_slab_edges(dtype, shape, monkeypatch):
    monkeypatch.setattr(stats, "_SLAB", 50)  # slab edges everywhere, odd sizes included
    info = np.iinfo(dtype)
    m = RNG.integers(info.min, info.max + 1, shape).astype(dtype)
    lo, hi, counts = stats.value_counts(m)
    rlo, rhi, rcounts = reference(m)
    assert (lo, hi) == (rlo, rhi)
    np.testing.assert_array_equal(counts, rcounts)


def test_counts_of_a_non_contiguous_block_are_exact():
    for dtype in ("u1", "u2"):
        m = RNG.integers(0, 200, (9, 30, 20)).astype(dtype)
        v = m.transpose(2, 0, 1)
        lo, hi, counts = stats.value_counts(v)
        rlo, rhi, rcounts = reference(v)
        assert (lo, hi) == (rlo, rhi)
        np.testing.assert_array_equal(counts, rcounts)


def test_sample_is_whole_rows_and_as_big_as_the_stride_allows(monkeypatch):
    monkeypatch.setattr(stats, "SAMPLE_VOXELS", 20000)
    m = np.zeros((60, 70, 80), "u1")
    s = stats.sample_stride(m.shape)
    assert s > 1
    sample = stats.sample_of(m)
    assert sample.shape[2] == 80  # whole rows
    assert sample.shape == (-(-60 // s), -(-70 // (s * s)), 80)
    assert sample.size <= 1.5 * 20000  # a stride in every axis gives the same count
    assert stats.sample_of(m[:4, :4, :4]) is not None and stats.sample_stride((4, 4, 4)) == 1


@pytest.mark.parametrize("dtype", ["u1", "u2"])
def test_sampled_counts_keep_exact_extremes_and_total(dtype, monkeypatch):
    monkeypatch.setattr(stats, "SAMPLE_VOXELS", 20000)
    m = RNG.gamma(2.0, 20.0, (60, 70, 80)).clip(0, 250).astype(dtype)
    m[59, 69, 79], m[17, 3, 5] = 250, 1  # extremes away from the sample
    lo, hi, counts = stats.value_counts(m)
    rlo, rhi, rcounts = reference(m)
    assert (lo, hi) == (rlo, rhi) and hi == 250 and lo <= 1
    assert counts.sum() == pytest.approx(m.size, rel=1e-9)
    assert np.abs(counts - rcounts).sum() / m.size < 0.1


@pytest.mark.parametrize("dtype", ["u1", "i1"])
def test_byte_counts_of_skewed_blocks_counted_on_many_threads_at_once(dtype, monkeypatch):
    """What the prefetcher does: several blocks counted at once. The counts of each stay its own,
    for the skew of real images (a wall of background, a few bright values), every byte present
    and absent, and a sample that is a strided view."""
    from concurrent.futures import ThreadPoolExecutor

    monkeypatch.setattr(stats, "_SLAB", 4096)
    info = np.iinfo(dtype)
    blocks = []
    for i in range(8):
        m = np.full((9, 40, 33), info.min + i, dtype)
        m[::3, 5:20, 4:9] = RNG.integers(info.min, info.max + 1, (3, 15, 5)).astype(dtype)
        m[0, 0, :2] = [info.min, info.max]  # both ends of the type present
        blocks.append(m)
    views = [b[:, ::2] for b in blocks]

    def counts(v):
        return stats._count_bytes(v)

    with ThreadPoolExecutor(8) as ex:
        got = list(ex.map(counts, views * 3))
    for g, v in zip(got, views * 3, strict=True):
        ref = np.bincount(v.view(np.uint8).reshape(-1), minlength=256)
        np.testing.assert_array_equal(g, ref)
