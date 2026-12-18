"""Value histogram of a time point, fast enough to compute for every frame.

This module must not import chimerax: the portable tests run it outside ChimeraX.

ChimeraX's MatrixValueStatistics walks every voxel twice in single-threaded C++ (about
1.5 s for one 882 MB channel at full resolution), on the user interface thread, each time
a new time point is shown with the Volume Viewer open. Here the minimum and maximum are
exact (numpy, no GIL) and the 10000-bin histogram is counted on a strided sample of at
most SAMPLE_VOXELS voxels, scaled back up, so it can be computed on a prefetch thread.
Blocks up to SAMPLE_VOXELS are counted exactly.

For the one histogram that has to be had at once on the main thread (a block ChimeraX read itself,
that no thread has counted yet) a cheaper estimate is made: APPROX_VOXELS of sample, and the
minimum and maximum of that sample (value_counts(..., limit=APPROX_VOXELS, exact_extent=False)).
"""

import numpy as np

SAMPLE_VOXELS = 32 * 2**20
APPROX_VOXELS = 2 * 2**20  # the cheap estimate: about 10 ms for a full-resolution block
# Elements handled per numpy call. Each call turns into a release and a re-take of the GIL, and
# the prefetcher counts several blocks at once next to threads that hold it for stretches: with
# slabs of 64K elements, 8 blocks at once took twice as long as the old 2M-element slabs, from the
# waiting alone. A million keeps most of the cache benefit (bincount converts its input to a
# slab-sized int64 array first, so huge slabs thrash the cache) for a few hundred calls a block.
_SLAB = 2**20
_EXTENT_SLAB = 2**22  # min and max of a slab are taken while it is still cached


def can_count(m):
    """Whether value_counts handles this array's type (small integers)."""
    return m.dtype.kind in "iu" and m.dtype.itemsize <= 2 and m.size > 0


def sample_stride(shape, limit=None):
    """Per-axis stride that brings a block under `limit` voxels (SAMPLE_VOXELS; 1 for small
    blocks)."""
    limit = SAMPLE_VOXELS if limit is None else limit
    s = 1
    while np.prod([-(-n // s) for n in shape], dtype=np.int64) > limit:
        s += 1
    return s


def sample_of(m, limit=None):
    """The strided sample the counts come from: m itself, or for a large (z, y, x) block every
    stride-th plane and stride**2-th row, whole rows, so the sample is as big as a stride in
    every axis would give but is read in long runs (the rows are contiguous)."""
    stride = sample_stride(m.shape, limit)
    if stride == 1:
        return m
    if m.ndim == 3:
        return m[::stride, ::stride * stride]
    return m[(slice(None, None, stride),) * m.ndim]


def extent(m):
    """(minimum, maximum) of an integer array, exact.

    numpy has no fused min/max, so two passes over a big array would read it from memory twice;
    here each slab is taken twice while it is in the cache, one pass over memory. A pass for one
    end stops once the type's own limit has been seen (nothing can go beyond it).
    """
    if m.dtype.kind not in "iu" or not m.flags.c_contiguous:
        return int(m.min()), int(m.max())
    info = np.iinfo(m.dtype)
    lo, hi = info.max, info.min
    flat = m.reshape(-1)
    for i in range(0, flat.size, _EXTENT_SLAB):
        part = flat[i:i + _EXTENT_SLAB]
        if lo > info.min:
            lo = min(lo, int(part.min()))
        if hi < info.max:
            hi = max(hi, int(part.max()))
        if lo == info.min and hi == info.max:
            break
    return int(lo), int(hi)


def bin_range(minimum, maximum, bins):
    """Centres of the first and last bin and the bin size (as ChimeraX's bin_range)."""
    if maximum > minimum:
        first, last = minimum, maximum
    else:
        first, last = minimum - 1, maximum + 1
    return first, last, (last - first) / (bins - 1)


def _slabs(sample):
    """Contiguous 1-D slabs of about _SLAB elements covering sample, in order."""
    if sample.ndim == 0 or sample.size <= _SLAB:
        yield np.ascontiguousarray(sample).reshape(-1)
        return
    if sample.flags.c_contiguous:
        flat = sample.reshape(-1)
        for i in range(0, flat.size, _SLAB):
            yield flat[i:i + _SLAB]
        return
    plane = max(1, sample[0].size)
    step = max(1, _SLAB // plane)
    for k in range(0, sample.shape[0], step):
        yield np.ascontiguousarray(sample[k:k + step]).reshape(-1)


_BYTE_VALUES = np.arange(256, dtype=np.uint8)


def _count_bytes(sample):
    """Counts of each byte value 0..255 in a 1-byte array.

    Each slab is sorted and the counts are read off it with a binary search per value. numpy
    sorts 1-byte integers with a radix sort (one pass, as fast as counting them) and, unlike
    np.bincount, releases the GIL while it does: counting 8 blocks on 8 threads at once is 5
    times faster than counting one, where bincount's is 2.5 times, and the half-resolution first
    pass of a series, which counts every block it reads, was limited by that.
    """
    counts = np.zeros(256, np.int64)
    edges = np.empty(257, np.int64)  # where each value starts in the sorted slab; the end
    for slab in _slabs(sample):
        ordered = np.sort(slab.view(np.uint8), kind="stable")
        edges[:256] = np.searchsorted(ordered, _BYTE_VALUES)
        edges[256] = ordered.size
        counts += np.diff(edges)
    return counts


def value_counts(m, bins=10000, limit=None, exact_extent=True):
    """(minimum, maximum, counts) of an integer array, as MatrixValueStatistics defines them.

    counts has `bins` float64 entries over [minimum, maximum] with the first and last bin
    centred on the extremes. The counts come from a strided sample of at most `limit` voxels when
    the block is large; the extremes are exact unless exact_extent is False (then those of the
    sample).
    """
    sample = sample_of(m, limit)
    minimum, maximum = extent(m) if exact_extent else extent(sample)
    first, last, bsize = bin_range(minimum, maximum, bins)
    start = first - 0.5 * bsize
    values = np.arange(minimum, maximum + 1, dtype=np.float64)
    bin_of_value = np.clip(np.floor((values - start) / bsize), 0, bins - 1).astype(np.intp)

    by_value = np.zeros(maximum - minimum + 1, np.float64)
    if m.dtype.itemsize == 1:
        by_byte = _count_bytes(sample)
        # the value each byte stands for (a signed type's bytes 128..255 are negative)
        value_of_byte = np.arange(256, dtype=np.uint8).view(m.dtype).astype(np.int64)
        i = value_of_byte - minimum
        ok = (i >= 0) & (i < by_value.size)
        by_value[i[ok]] += by_byte[ok]
    else:
        for slab in _slabs(sample):
            part = slab.astype(np.intp)
            if minimum:
                part -= minimum
            by_value += np.bincount(part, minlength=by_value.size)
    if sample is not m:
        by_value *= m.size / sample.size
    counts = np.zeros(bins, np.float64)
    np.add.at(counts, bin_of_value, by_value)
    return minimum, maximum, counts
