"""store.py and ngff.py read the same bytes from s3:// URLs as from local folders.

Every test serves a folder through the local S3 stand-in (tests/portable/s3standin.py) and
compares what a URL gives with what the same folder gives as a local path. Nothing here
reaches beyond 127.0.0.1 and the keys are fake.
"""

import json
import math
import os
import socket
import time

import numcodecs
import numpy as np
import pytest
from cxngff import s3, storage, store
from cxngff.ngff import NGFFError, open_image
from cxngff.store import ZarrArray, ZarrError
from helpers import (
    ZARR3,
    axes_04,
    group_v2,
    group_v3,
    multiscales,
    pyramid,
    raw_v2,
    raw_v3,
    requires_zarr3,
    write_v2,
    write_v3,
)
from opym.store import LAYOUT_KEY
from s3standin import S3StandIn

BUCKET = "bkt"
ACCESS = "TESTACCESSKEY"
SECRET = "TESTSECRET/0123456789abcdefghijklmnopqrstuv"
WRONG_SECRET = "WRONGSECRET/zyxwvutsrqponmlkjihgfedcba9876543210"
RNG = np.random.default_rng(20261216)

V3_NAMES = {"u1": "uint8", "u2": "uint16", "i2": "int16", "f4": "float32"}


# ---------------------------------------------------------------------------
# Fixtures


def _reset():
    s3.clear_clients()
    storage.clear_stores()
    store.CHUNK_CACHE.clear()


@pytest.fixture(autouse=True)
def isolated(monkeypatch, tmp_path):
    """No ambient AWS settings, fresh client/store/chunk caches before and after each test."""
    for name in (
        "AWS_ENDPOINT_URL_S3",
        "AWS_SESSION_TOKEN",
        "AWS_PROFILE",
        "AWS_REGION",
        "AWS_DEFAULT_REGION",
        "CHIMERAX_NGFF_S3_TIMEOUT",
        "CHIMERAX_NGFF_S3_CONNECTIONS",
        "CHIMERAX_NGFF_S3_CA_BUNDLE",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("AWS_CONFIG_FILE", str(tmp_path / "no-aws-config"))
    monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", str(tmp_path / "no-aws-credentials"))
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", ACCESS)
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", SECRET)
    _reset()
    yield
    _reset()


@pytest.fixture
def bucket(tmp_path):
    root = tmp_path / "bucket"
    root.mkdir()
    return root


@pytest.fixture
def server(bucket, monkeypatch):
    srv = S3StandIn(bucket, bucket=BUCKET, access_key=ACCESS, secret_key=SECRET).start()
    monkeypatch.setenv("AWS_ENDPOINT_URL", srv.endpoint)
    yield srv
    srv.stop()


def both(bucket, name):
    """(local path, s3 URL) of the same folder below the bucket."""
    return str(bucket / name), f"s3://{BUCKET}/{name}"


def sample(shape=(7, 13, 11), dtype="u2"):
    return RNG.integers(1, 60000, shape).astype(dtype)


# ---------------------------------------------------------------------------
# A raw (zarr-free) writer for sharded zarr v3 arrays, so these tests run under zarr 2 too


def raw_v3_sharded(path, data, shard_chunks, inner, location="end", skip=()):
    """Uncompressed sharded zarr v3 array. skip: inner chunk indices left out of their shard."""
    shard_chunks, inner = tuple(shard_chunks), tuple(inner)
    per = tuple(s // i for s, i in zip(shard_chunks, inner, strict=True))
    os.makedirs(path, exist_ok=True)
    little = {"name": "bytes", "configuration": {"endian": "little"}}
    meta = {
        "zarr_format": 3,
        "node_type": "array",
        "shape": list(data.shape),
        "data_type": V3_NAMES[data.dtype.str[1:]],
        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": list(shard_chunks)}},
        "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
        "fill_value": 0,
        "codecs": [
            {
                "name": "sharding_indexed",
                "configuration": {
                    "chunk_shape": list(inner),
                    "codecs": [little],
                    "index_codecs": [little, {"name": "crc32c"}],
                    "index_location": location,
                },
            }
        ],
        "attributes": {},
    }
    with open(os.path.join(path, "zarr.json"), "w") as f:
        json.dump(meta, f)
    n_index = math.prod(per) * 16 + 4
    for sidx in np.ndindex(
        *[math.ceil(n / c) for n, c in zip(data.shape, shard_chunks, strict=True)]
    ):
        block = np.zeros(shard_chunks, data.dtype)
        sl = tuple(
            slice(i * c, min((i + 1) * c, n))
            for i, c, n in zip(sidx, shard_chunks, data.shape, strict=True)
        )
        block[tuple(slice(0, s.stop - s.start) for s in sl)] = data[sl]
        index = np.full(per + (2,), 2**64 - 1, "<u8")
        body = b""
        base = n_index if location == "start" else 0
        for iidx in np.ndindex(*per):
            glob = tuple(s * p + i for s, p, i in zip(sidx, per, iidx, strict=True))
            if glob in skip:
                continue
            piece = block[
                tuple(slice(i * c, (i + 1) * c) for i, c in zip(iidx, inner, strict=True))
            ]
            raw = piece.astype(piece.dtype.newbyteorder("<")).tobytes()
            index[iidx] = (base + len(body), len(raw))
            body += raw
        if not body:
            continue  # zarr writers do not write an all-missing shard
        packed = index.tobytes() + b"\0\0\0\0"  # the checksum is stripped, not verified
        p = os.path.join(path, "c", *map(str, sidx))
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "wb") as f:
            f.write(packed + body if location == "start" else body + packed)


# ---------------------------------------------------------------------------
# Array parity

REGIONS = [
    None,  # everything
    [(1, 6, 1), (2, 13, 3), (3, 10, 2)],  # strided, offset
    [(6, 7, 1), (0, 13, 5), (10, 11, 1)],  # partial, last chunk of each axis
    [(0, 7, 4), (12, 13, 1), (0, 11, 7)],
    [(2, 5, 1), (4, 9, 1), (3, 8, 1)],  # inside one or two chunks
]


def assert_parity(local, url, server, truth=None):
    """Same metadata and, for every region, the same values and the same missing count."""
    a, b = ZarrArray(local), ZarrArray(url)
    assert b.path == url and a.path == os.path.abspath(local)
    assert (a.shape, a.dtype, a.chunks, a.zarr_format) == (
        b.shape,
        b.dtype,
        b.chunks,
        b.zarr_format,
    )
    assert b.chunk_path((0,) * b.ndim).startswith(url + "/")
    server.reset_counters()
    for region in REGIONS:
        ra, rb = {}, {}
        got_local = a.read(region, report=ra)
        got_url = b.read(region, report=rb)
        np.testing.assert_array_equal(got_url, got_local)
        assert ra == rb
        if truth is not None:
            sl = tuple(slice(None) if r is None else slice(*r) for r in (region or [None] * a.ndim))
            np.testing.assert_array_equal(got_url, truth[sl])
    assert any(method == "GET" for method, _ in server.requests)  # it really went to S3


V2_KINDS = [("none", "/"), ("none", "."), ("blosc", "/"), ("blosc", ".")]


@pytest.mark.parametrize("compressor,sep", V2_KINDS)
def test_v2_parity(bucket, server, compressor, sep):
    comp = numcodecs.Blosc(cname="zstd", clevel=3) if compressor == "blosc" else None
    data = sample()
    write_v2(bucket / "a", data, (3, 5, 4), compressor=comp, sep=sep)
    assert_parity(*both(bucket, "a"), server, truth=data)


@pytest.mark.parametrize("compressor,sep", V2_KINDS)
def test_v2_missing_chunks_are_fill_value(bucket, server, compressor, sep):
    comp = numcodecs.Blosc(cname="lz4", clevel=5) if compressor == "blosc" else None
    data = sample()
    write_v2(bucket / "a", data, (3, 5, 4), compressor=comp, sep=sep)
    local, url = both(bucket, "a")
    probe = ZarrArray(local)
    truth = data.copy()
    for index in [(0, 0, 0), (1, 1, 1), (2, 2, 2)]:
        os.remove(probe.chunk_path(index))
        z, y, x = (slice(i * c, (i + 1) * c) for i, c in zip(index, probe.chunks, strict=True))
        truth[z, y, x] = 0
    store.CHUNK_CACHE.clear()
    assert_parity(local, url, server, truth=truth)
    report = {}
    ZarrArray(url).read(report=report)
    assert report["missing"] == 3


def test_v2_unaligned_edges_and_other_dtypes(bucket, server):
    for name, dtype in (("f", "f4"), ("i", "i2"), ("b", "u1")):
        data = sample((5, 9, 7), dtype)
        write_v2(bucket / name, data, (2, 4, 3), compressor=numcodecs.Blosc(), sep="/")
        a, b = (ZarrArray(p) for p in both(bucket, name))
        np.testing.assert_array_equal(b.read(), a.read())
        np.testing.assert_array_equal(b.read(), data)


def test_v3_unsharded_parity(bucket, server):
    data = sample()
    raw_v3(str(bucket / "a"), data, (3, 5, 4))
    assert_parity(*both(bucket, "a"), server, truth=data)


@pytest.mark.parametrize("location", ["end", "start"])
def test_v3_sharded_parity(bucket, server, location):
    data = sample()
    raw_v3_sharded(str(bucket / "a"), data, (6, 10, 8), (3, 5, 4), location)
    local, url = both(bucket, "a")
    assert ZarrArray(url).chunks == (3, 5, 4)
    assert_parity(local, url, server, truth=data)


@pytest.mark.parametrize("location", ["end", "start"])
def test_v3_sharded_missing_inner_chunks_and_shards(bucket, server, location):
    data = sample()
    skip = {(0, 0, 0), (1, 2, 1), (3, 1, 0)}
    raw_v3_sharded(str(bucket / "a"), data, (6, 10, 8), (3, 5, 4), location, skip=skip)
    local, url = both(bucket, "a")
    truth = data.copy()
    for index in skip:
        z, y, x = (slice(i * c, (i + 1) * c) for i, c in zip(index, (3, 5, 4), strict=True))
        truth[z, y, x] = 0
    assert_parity(local, url, server, truth=truth)
    # A whole shard missing: z 6.., y 10.., x 8..
    os.remove(ZarrArray(local).chunk_path((1, 1, 1)))
    store.CHUNK_CACHE.clear()
    truth[6:, 10:, 8:] = 0
    assert_parity(local, url, server, truth=truth)


@requires_zarr3
@pytest.mark.parametrize("location", ["end", "start"])
def test_v3_sharded_blosc_written_by_zarr_parity(bucket, server, location):
    from zarr.codecs import BloscCodec, BytesCodec, ShardingCodec

    data = sample()
    write_v3(
        bucket / "a",
        data,
        (6, 10, 8),
        compressors=None,
        serializer=ShardingCodec(
            chunk_shape=(3, 5, 4), codecs=[BytesCodec(), BloscCodec()], index_location=location
        ),
    )
    assert_parity(*both(bucket, "a"), server, truth=data)


def test_s3_array_reads_are_ranges_for_shards(bucket, server):
    data = sample()
    raw_v3_sharded(str(bucket / "a"), data, (6, 10, 8), (3, 5, 4), "end")
    arr = ZarrArray(both(bucket, "a")[1])
    server.reset_counters()
    arr.read([(0, 3, 1), (0, 5, 1), (0, 4, 1)])  # exactly one inner chunk
    gets = [p for m, p in server.requests if m == "GET"]
    # The metadata came with open; the read is the shard index and the one inner chunk.
    assert gets == ["/bkt/a/c/0/0/0", "/bkt/a/c/0/0/0"]


def test_truncated_inner_chunk_is_zarr_error_on_both(bucket, server):
    data = sample()
    raw_v3_sharded(str(bucket / "a"), data, (6, 10, 8), (3, 5, 4), "start")
    local, url = both(bucket, "a")
    shard = ZarrArray(local).chunk_path((0, 0, 0))
    size = os.path.getsize(shard)
    store.CHUNK_CACHE.clear()
    a = ZarrArray(local)
    b = ZarrArray(url)
    a._shard_index(a.chunk_path((0, 0, 0)))  # index read before the file is cut
    b._shard_index(b.chunk_path((0, 0, 0)))
    with open(shard, "r+b") as f:
        f.truncate(size - 10)
    for arr in (a, b):
        with pytest.raises(ZarrError, match="truncated"):  # the last inner chunk is cut short
            arr.read([(0, 6, 1), (0, 10, 1), (0, 8, 1)])


# ---------------------------------------------------------------------------
# The local hot path: one open+read per chunk and nothing else


def test_local_chunk_read_is_one_store_read(bucket, monkeypatch):
    data = sample()
    raw_v2(str(bucket / "a"), data, (3, 5, 4))
    arr = ZarrArray(str(bucket / "a"))
    calls = []
    real = arr._store.read

    def counting_read(key):
        calls.append(key)
        return real(key)

    def forbidden(*args, **kw):
        raise AssertionError("not on the chunk path")

    monkeypatch.setattr(arr._store, "read", counting_read)
    for name in ("exists", "read_range", "read_suffix", "list"):
        monkeypatch.setattr(arr._store, name, forbidden)
    monkeypatch.setattr(storage, "resolve", forbidden)
    monkeypatch.setattr(storage, "normalize", forbidden)
    got = arr.read()
    np.testing.assert_array_equal(got, data)
    assert len(calls) == math.ceil(7 / 3) * math.ceil(13 / 5) * math.ceil(11 / 4)


def test_array_path_forms(bucket, server):
    data = sample()
    raw_v2(str(bucket / "a"), data, (3, 5, 4))
    arr = ZarrArray(f"s3://{BUCKET}/a/")  # trailing slash
    assert arr.path == f"s3://{BUCKET}/a"
    np.testing.assert_array_equal(arr.read(), data)
    assert isinstance(arr.chunk_path((0, 0, 0)), str)
    assert arr.chunk_path((1, 2, 0)) == f"s3://{BUCKET}/a/1/2/0"
    local = ZarrArray(str(bucket / "a") + "/")
    assert local.path == str(bucket / "a")
    assert local.chunk_path((1, 2, 0)) == os.path.join(str(bucket / "a"), "1/2/0")


def test_s3_node_info_and_attributes(bucket, server):
    group_v2(str(bucket / "g"), {"x": 1})
    raw_v2(str(bucket / "g" / "arr"), sample(), (3, 5, 4), attrs={"y": 2})
    group_v3(str(bucket / "g3"), {"z": 3})
    local, url = both(bucket, "g")
    for node in ("", "arr"):
        p, u = (os.path.join(local, node), url + "/" + node if node else url)
        assert store.node_info(u)[:2] == store.node_info(p)[:2]
        assert store.read_attributes(u) == store.read_attributes(p)
    assert store.node_info(f"s3://{BUCKET}/g3")[:2] == (3, "group")
    assert store.read_attributes(f"s3://{BUCKET}/g3") == {"z": 3}
    assert store.node_info(f"s3://{BUCKET}/nothing") == (None, None, None)
    assert store.load_json(f"s3://{BUCKET}/g/.zgroup") == {"zarr_format": 2}
    assert store.load_json(f"s3://{BUCKET}/g/.nope") is None


# ---------------------------------------------------------------------------
# Image parity


def tczyx(shape=(3, 2, 9, 20, 17)):
    return RNG.integers(1, 3000, shape).astype("u2")


OMERO = {
    "omero": {
        "channels": [
            {"label": "GFP 488", "color": "00FF00", "window": {"start": 0, "end": 300}},
            {"label": "mScarlet 561", "color": "FF00FF", "window": {"start": 10, "end": 200}},
        ]
    }
}
SCALES = [[5.0, 1.0] + [0.136 * 2**k] * 3 for k in range(3)]
BLOCKS = [  # (level, t, c, origin xyz, size xyz, step xyz)
    (0, 0, 0, (0, 0, 0), (17, 20, 9), (1, 1, 1)),
    (0, 2, 1, (1, 2, 0), (15, 17, 9), (2, 3, 1)),
    (1, 1, 0, (0, 0, 0), (9, 10, 5), (1, 1, 1)),
    (2, 1, 1, (0, 0, 0), (5, 6, 3), (1, 1, 1)),
    (0, 1, 1, (10, 12, 4), (12, 12, 8), (1, 1, 1)),  # runs past the end: padded
]


def assert_same_image(local, url, server=None):
    a = open_image(local)
    b = open_image(url)
    assert b.root == url and a.root == os.path.abspath(local)
    assert (a.name, a.version, a.series, a.axes) == (b.name, b.version, b.series, b.axes)
    assert a.warnings == b.warnings
    assert [lv.path for lv in a.levels] == [lv.path for lv in b.levels]
    for la, lb in zip(a.levels, b.levels, strict=True):
        assert la.array.shape == lb.array.shape and la.array.dtype == lb.array.dtype
        assert la.scale == lb.scale and la.translation == lb.translation
        assert la.explicit_scale == lb.explicit_scale
    assert [(c.label, c.rgba, c.window, c.active) for c in a.channels] == [
        (c.label, c.rgba, c.window, c.active) for c in b.channels
    ]
    assert (a.nt, a.nc, a.unit, a.time_unit, a.time_step) == (
        b.nt,
        b.nc,
        b.unit,
        b.time_unit,
        b.time_step,
    )
    assert a.subsample_levels() == b.subsample_levels()
    if server is not None:
        server.reset_counters()
    for k, t, c, origin, size, step in BLOCKS:
        if k >= len(a.levels):
            continue
        got_a = a.read_block(k, t, c, origin, size, step)
        got_b = b.read_block(k, t, c, origin, size, step)
        assert got_a.dtype == got_b.dtype
        np.testing.assert_array_equal(got_b, got_a)
    for k, t, c, origin, size, step in BLOCKS[:2]:  # the prefetch path
        np.testing.assert_array_equal(
            b.read_block(k, t, c, origin, size, step, background=True),
            a.read_block(k, t, c, origin, size, step, background=True),
        )
    if server is not None:
        assert any(m == "GET" for m, _ in server.requests)
    return a, b


def test_ngff_04_zarr_v2_image_parity(bucket, server):
    data = tczyx()
    root = bucket / "img.ome.zarr"
    levels = pyramid(data, 3, [2, 3, 4])
    attrs = {"multiscales": multiscales(["0", "1", "2"], SCALES, axes_04("tczyx")), **OMERO}
    group_v2(str(root), attrs)
    write_v2(root / "0", levels[0], (1, 1, 3, 5, 4), compressor=numcodecs.Blosc(), sep="/")
    write_v2(root / "1", levels[1], (1, 1, 3, 5, 4), compressor=numcodecs.Blosc(), sep=".")
    raw_v2(str(root / "2"), levels[2], (1, 1, 3, 5, 4))
    a, b = assert_same_image(*both(bucket, "img.ome.zarr"), server)
    assert b.version == "0.4" and b.nt == 3 and b.nc == 2 and len(b.levels) == 3
    assert b.name == "img"
    np.testing.assert_array_equal(
        b.read_block(0, 1, 1, (1, 2, 0), (7, 8, 6), (2, 3, 1)), data[1, 1, 0:6, 2:10:3, 1:8:2]
    )


def test_ngff_05_zarr_v3_sharded_image_parity(bucket, server):
    data = tczyx()
    root = bucket / "v05.ome.zarr"
    ms = multiscales(["s0", "s1", "s2"], SCALES, axes_04("tczyx", "nanometer"))
    del ms[0]["version"]
    group_v3(str(root), {"ome": {"version": "0.5", "multiscales": ms, **OMERO}})
    levels = pyramid(data, 3, [2, 3, 4])
    raw_v3_sharded(
        str(root / "s0"),
        levels[0],
        (1, 1, 6, 10, 8),
        (1, 1, 3, 5, 4),
        "end",
        skip={(1, 0, 0, 0, 0)},
    )
    raw_v3_sharded(str(root / "s1"), levels[1], (1, 1, 6, 10, 8), (1, 1, 3, 5, 4), "start")
    raw_v3(str(root / "s2"), levels[2], (1, 1, 3, 5, 4))
    a, b = assert_same_image(*both(bucket, "v05.ome.zarr"), server)
    assert b.version == "0.5" and b.unit == "nanometer"
    assert [c.label for c in b.channels] == ["GFP 488", "mScarlet 561"]
    assert b.levels[0].array.zarr_format == 3 and b.levels[0].array.chunks == (1, 1, 3, 5, 4)


def test_bioformats2raw_image_parity_and_series(bucket, server):
    data = tczyx((3, 2, 9, 20, 17))
    root = bucket / "bf.zarr"
    group_v2(str(root), {LAYOUT_KEY: 3})
    group_v2(str(root / "OME"), {"series": ["0", "1"]})
    scales = SCALES[:2]
    levels = pyramid(data, 2, [2, 3, 4])
    group_v2(
        str(root / "0"), {"multiscales": multiscales(["0", "1"], scales, axes_04("tczyx")), **OMERO}
    )
    for k in range(2):
        raw_v2(str(root / "0" / str(k)), levels[k], (1, 1, 3, 5, 4))
    mip = data.max(axis=2, keepdims=True)
    group_v2(str(root / "1"), {"multiscales": multiscales(["0"], scales[:1], axes_04("tczyx"))})
    raw_v2(str(root / "1" / "0"), mip, (1, 1, 1, 5, 4))
    local, url = both(bucket, "bf.zarr")

    a, b = assert_same_image(local, url, server)
    assert b.series == "0" and [lv.path for lv in b.levels] == ["0/0", "0/1"]

    a1, b1 = open_image(local, series="1"), open_image(url, series="1")
    assert b1.series == "1" and [lv.path for lv in b1.levels] == ["1/0"]
    assert b1.level_size(0) == a1.level_size(0) == (17, 20, 1)
    np.testing.assert_array_equal(
        b1.read_block(0, 1, 0, (0, 0, 0), (17, 20, 1), (1, 1, 1)), mip[1, 0]
    )
    np.testing.assert_array_equal(
        b1.read_block(0, 1, 0, (0, 0, 0), (17, 20, 1), (1, 1, 1)),
        a1.read_block(0, 1, 0, (0, 0, 0), (17, 20, 1), (1, 1, 1)),
    )
    with pytest.raises(NGFFError, match="series: 0, 1"):
        open_image(url, series="7")
    with pytest.raises(NGFFError, match="series: 0, 1"):
        open_image(local, series="7")


def test_bare_array_and_url_spellings(bucket, server):
    data = sample((4, 9, 7))
    raw_v2(str(bucket / "bare.zarr"), data, (2, 4, 3))
    local, url = both(bucket, "bare.zarr")
    a, b = assert_same_image_bare(local, url)
    assert b.name == "bare.zarr" and b.root == url
    for spelling in (url + "/", "S3://" + url[len("s3://") :], url + "//"):
        im = open_image(spelling)
        assert im.root == url


def assert_same_image_bare(local, url):
    a, b = open_image(local), open_image(url)
    assert (a.name, a.axes, a.warnings, a.shape) == (b.name, b.axes, b.warnings, b.shape)
    np.testing.assert_array_equal(
        b.read_block(0, 0, 0, (0, 0, 0), (7, 9, 4), (1, 1, 1)),
        a.read_block(0, 0, 0, (0, 0, 0), (7, 9, 4), (1, 1, 1)),
    )
    with pytest.raises(NGFFError, match="no series"):
        open_image(url, series="0")
    return a, b


def test_image_in_a_subfolder_of_the_bucket(bucket, server):
    # The store is not at the bucket root: names and keys carry the prefix.
    data = tczyx((1, 1, 4, 6, 5))
    inner = bucket / "run1" / "deep" / "cell.ome.zarr"
    group_v2(
        str(inner), {"multiscales": multiscales(["0"], SCALES[:1], axes_04("tczyx"), name=None)}
    )
    raw_v2(str(inner / "0"), data, (1, 1, 2, 3, 2))
    url = f"s3://{BUCKET}/run1/deep/cell.ome.zarr"
    im = open_image(url)
    assert im.name == "cell.ome.zarr" and im.root == url
    np.testing.assert_array_equal(
        im.read_block(0, 0, 0, (0, 0, 0), (5, 6, 4), (1, 1, 1)), data[0, 0]
    )


# ---------------------------------------------------------------------------
# Failures come out of open_image as NGFFError


def clean(text):
    assert SECRET not in text and WRONG_SECRET not in text and "TESTSECRET" not in text
    assert "Authorization" not in text and "Signature=" not in text


def test_missing_store_prefix_is_not_a_zarr_store(bucket, server):
    with pytest.raises(NGFFError, match="not a zarr store") as info:
        open_image(f"s3://{BUCKET}/nothing/here.ome.zarr")
    assert str(info.value).startswith(f"s3://{BUCKET}/nothing/here.ome.zarr: not a zarr store")
    assert "no zarr.json, .zgroup, .zattrs or .zarray" in str(info.value)


def test_missing_bucket(bucket, server):
    with pytest.raises(NGFFError, match="no such bucket"):
        open_image("s3://elsewhere/a.zarr")


def test_bad_url(bucket, server):
    with pytest.raises(NGFFError):
        open_image("s3://")


def test_bad_secret_mentions_credentials(bucket, server, monkeypatch):
    raw_v2(str(bucket / "a"), sample((4, 9, 7)), (2, 4, 3))
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", WRONG_SECRET)
    _reset()
    with pytest.raises(NGFFError, match="credentials") as info:
        open_image(f"s3://{BUCKET}/a")
    clean(str(info.value))


def test_bad_access_key_mentions_credentials(bucket, server, monkeypatch):
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "NOTTHEKEY")
    _reset()
    with pytest.raises(NGFFError, match="credentials") as info:
        open_image(f"s3://{BUCKET}/a")
    clean(str(info.value))


def test_no_credentials(bucket, server, monkeypatch):
    monkeypatch.delenv("AWS_ACCESS_KEY_ID")
    monkeypatch.delenv("AWS_SECRET_ACCESS_KEY")
    _reset()
    with pytest.raises(NGFFError) as info:
        open_image(f"s3://{BUCKET}/a")
    assert "credentials" in str(info.value).lower()
    clean(str(info.value))


def free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def test_unreachable_endpoint_fails_fast(bucket, monkeypatch):
    monkeypatch.setenv("AWS_ENDPOINT_URL", f"http://127.0.0.1:{free_port()}")
    monkeypatch.setenv("CHIMERAX_NGFF_S3_TIMEOUT", "1")
    _reset()
    t0 = time.monotonic()
    with pytest.raises(NGFFError) as info:
        open_image(f"s3://{BUCKET}/a.zarr")
    assert time.monotonic() - t0 < 8
    clean(str(info.value))


def test_hanging_server_times_out(bucket, server, monkeypatch):
    raw_v2(str(bucket / "a"), sample((4, 9, 7)), (2, 4, 3))
    monkeypatch.setenv("CHIMERAX_NGFF_S3_TIMEOUT", "1")
    _reset()
    server.hang = True
    t0 = time.monotonic()
    with pytest.raises(NGFFError) as info:
        open_image(f"s3://{BUCKET}/a")
    assert time.monotonic() - t0 < 8  # three attempts of 1 s each, not the server's 30 s
    clean(str(info.value))


def test_failure_while_reading_a_chunk_is_a_storage_error_not_missing(bucket, server, monkeypatch):
    # A chunk read that fails remotely must surface, not turn into fill values.
    raw_v2(str(bucket / "a"), sample((4, 9, 7)), (2, 4, 3))
    monkeypatch.setenv("CHIMERAX_NGFF_S3_TIMEOUT", "1")
    _reset()
    arr = ZarrArray(f"s3://{BUCKET}/a")
    server.hang = True
    with pytest.raises(s3.StorageError):
        arr.read()
    server.hang = False
    server._release.set()


def test_local_errors_keep_their_texts(tmp_path):
    with pytest.raises(NGFFError, match="no such folder"):
        open_image(str(tmp_path / "missing.zarr"))
    with pytest.raises(NGFFError, match="not a zarr store"):
        open_image(str(tmp_path))
    f = tmp_path / "file.zarr"
    f.write_text("x")
    with pytest.raises(NGFFError, match="not a folder"):
        open_image(str(f))


def test_zarr3_marker():
    assert isinstance(ZARR3, bool)
