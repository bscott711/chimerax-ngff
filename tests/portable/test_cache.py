"""The scratch mirror (cache.py) and its fill planner (fill.py).

Every test serves a folder through the local S3 stand-in (tests/portable/s3standin.py) on
127.0.0.1 with fake keys, mirrors it into a folder under tmp_path, and compares what comes back
with the source folder. The stand-in counts GETs per key, so "no request" and "one request" are
asserted exactly. Every test that waits has a wall-clock bound.
"""

import os
import re
import threading
import time

import numpy as np
import pytest
from cachekit import ACCESS, BUCKET, SECRET, WRONG_SECRET, _reset
from cxngff import cache, fill, storage, store
from cxngff.ngff import open_image
from cxngff.storage import S3Store, StorageError
from helpers import axes_04, group_v2, multiscales, pyramid, raw_v2

pytestmark = pytest.mark.usefixtures("isolated")  # conftest.py: fake AWS keys, no cache variables

RNG = np.random.default_rng(20261217)
IMG = "img.ome.zarr"
SCALES = [[5.0, 1.0] + [0.136 * 2**k] * 3 for k in range(3)]


# ---------------------------------------------------------------------------
# Fixtures


def make_image(bucket, name=IMG, nt=4):
    """A small t,c,z,y,x image with 3 levels (4 x 2 x 4 x 8 x 8 voxels at level 0). The chunks
    give 8 objects per time point at level 0 and 2 per time point at levels 1 and 2."""
    data = RNG.integers(1, 3000, (nt, 2, 4, 8, 8)).astype("u2")
    levels = pyramid(data, 3, [2, 3, 4])
    root = bucket / name
    attrs = {"multiscales": multiscales(["0", "1", "2"], SCALES, axes_04("tczyx"))}
    group_v2(str(root), attrs)
    for k, lv in enumerate(levels):
        raw_v2(str(root / str(k)), lv, (1, 1, 4, 4, 4))
    return data, levels


def tree(path):
    """{relative path: bytes} of every file below path."""
    out = {}
    for dirpath, _dirs, files in os.walk(path):
        for name in files:
            full = os.path.join(dirpath, name)
            with open(full, "rb") as f:
                out[os.path.relpath(full, path).replace(os.sep, "/")] = f.read()
    return out


def mdir(cdir, server):
    """The mirror directory of the stand-in's bucket."""
    return cdir / cache.host_dir(server.endpoint) / BUCKET


def open_mirror(url, planner=None, wait=True):
    st, key = storage.resolve(url)
    m = cache.start_mirror(st, key, planner)
    if wait:
        assert m.wait_listed(10)
    return st, m


def wait_for(cond, timeout, what="condition"):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if cond():
            return
        time.sleep(0.005)
    raise AssertionError(f"timed out waiting for {what}")


def gets_order(server):
    return list(server.get_order)


def source_keys(bucket, prefix=""):
    out = []
    for dirpath, _dirs, files in os.walk(bucket):
        for name in files:
            rel = os.path.relpath(os.path.join(dirpath, name), bucket).replace(os.sep, "/")
            if rel.startswith(prefix):
                out.append(rel)
    return sorted(out)


def plain_image(url, monkeypatch):
    """The image opened with the mirror off, so nothing is cached yet (and its arrays carry the
    bucket keys the planner needs)."""
    monkeypatch.delenv("NGFF_CACHE_DIR")
    im = open_image(url)
    return im


def url_of(name=IMG):
    return f"s3://{BUCKET}/{name}"


# ---------------------------------------------------------------------------
# Turn-on, layout and names


def test_off_resolve_is_plain_s3store(bucket, server, tmp_path, monkeypatch):
    make_image(bucket)
    before = sorted(os.listdir(tmp_path))
    for value in (None, "", "   "):  # not set: the default folder, which does not exist here
        if value is None:
            monkeypatch.delenv("NGFF_CACHE_DIR", raising=False)
        else:
            monkeypatch.setenv("NGFF_CACHE_DIR", value)
        _reset()
        st, key = storage.resolve(url_of())
        assert type(st) is S3Store and key == IMG
        assert cache.start_mirror(url_of()) is None
        im = open_image(url_of())
        assert im.read_block(0, 0, 0, (0, 0, 0), (8, 8, 4), (1, 1, 1)).shape == (4, 8, 8)
    assert sorted(os.listdir(tmp_path)) == before  # nothing was written anywhere


def test_cache_dir_lookup(tmp_path, monkeypatch):
    assert cache.cache_dir({"NGFF_CACHE_DIR": ""}) is None
    (tmp_path / "afile").write_text("x")
    assert cache.cache_dir({"NGFF_CACHE_DIR": str(tmp_path / "afile" / "sub")}) is None
    here = tmp_path / "c"
    assert cache.cache_dir({"NGFF_CACHE_DIR": str(here)}) == str(here)
    assert here.is_dir()  # an explicit folder that is missing is made
    monkeypatch.chdir(tmp_path)
    assert cache.cache_dir({"NGFF_CACHE_DIR": "rel"}) == str(tmp_path / "rel")


def test_host_directory_names():
    assert cache.host_dir("https://endor.sdstate.edu:9000") == "endor.sdstate.edu_9000"
    assert cache.host_dir("https://s3.example.com") == "s3.example.com"
    assert cache.host_dir("https://s3.example.com:443") == "s3.example.com"
    assert cache.host_dir("http://h:80") == "h"
    assert cache.host_dir("http://127.0.0.1:8123") == "127.0.0.1_8123"
    assert "/" not in cache.host_dir("https://[::1]:9000")


def test_settings(monkeypatch):
    assert cache.fill_connections({}) == 32
    assert cache.fill_connections({"NGFF_CACHE_FILL_CONNECTIONS": "12"}) == 12
    assert cache.fill_connections({"NGFF_CACHE_FILL_CONNECTIONS": "junk"}) == 32
    assert cache.max_bytes({}) == 2000 * 10**9
    assert cache.max_bytes({"NGFF_CACHE_MAX_GB": "2"}) == 2 * 10**9
    assert cache.max_days({}) == 14
    assert cache.max_days({"NGFF_CACHE_MAX_DAYS": "3"}) == 3


@pytest.mark.parametrize(
    "bad", ["../x", "a/../b", "a//b", "/a", "a\\b", "a/./b", "", "a/", "a/b.ngfftmp.1.1"]
)
def test_unsafe_keys_are_refused_before_anything_happens(bucket, server, cdir, tmp_path, bad):
    make_image(bucket)
    st, _key = storage.resolve(url_of())
    before = sorted(os.listdir(tmp_path))
    for call in (
        lambda: st.read(bad),
        lambda: st.read_range(bad, 0, 4),
        lambda: st.read_suffix(bad, 4),
        lambda: st.exists(bad),
    ):
        with pytest.raises(StorageError, match="unsafe|reserved"):
            call()
    assert server.requests == []
    # nothing in the cache folder but its (empty) book-keeping folder, made when it was taken
    assert sorted(os.listdir(tmp_path)) == before and os.listdir(cdir) == [cache.BOOK]
    assert not os.listdir(cdir / cache.BOOK)


# ---------------------------------------------------------------------------
# Read through


def test_miss_then_hit_makes_one_get(bucket, server, cdir):
    make_image(bucket)
    st, _ = storage.resolve(url_of())
    key = f"{IMG}/0/1/0/0/1/0"
    want = (bucket / key).read_bytes()
    t0 = time.perf_counter()
    assert st.read(key) == want
    assert st.read(key) == want
    assert time.perf_counter() - t0 < 5
    assert server.gets == {key: 1}
    assert st.wait_writes(5)
    assert (mdir(cdir, server) / key).read_bytes() == want  # byte for byte, as on S3
    assert not [f for f in tree(cdir) if cache.TMP_MARK in f]


def test_ranges_are_served_from_the_cached_file(bucket, server, cdir):
    make_image(bucket)
    st, _ = storage.resolve(url_of())
    key = f"{IMG}/0/0/0/0/0/0"
    raw = (bucket / key).read_bytes()
    assert st.read_range(key, 10, 20) == raw[10:30]  # a miss: a direct ranged read
    assert st.read_suffix(key, 7) == raw[-7:]
    assert server.ranges == {key: 2} and server.gets == {}
    assert st.read(key) == raw  # now the whole object is cached
    assert st.wait_writes(5)
    server.reset_counters()
    assert st.read_range(key, 10, 20) == raw[10:30]
    assert st.read_range(key, len(raw) - 5, 100) == raw[-5:]
    assert st.read_suffix(key, 7) == raw[-7:] and st.read_suffix(key, 10**6) == raw
    with pytest.raises(StorageError, match="not satisfiable"):
        st.read_range(key, len(raw), 4)
    assert server.requests == []


def test_missing_key_is_none_and_not_cached(bucket, server, cdir):
    make_image(bucket)
    st, _ = storage.resolve(url_of())
    assert st.read(f"{IMG}/0/9/9/9/9/9") is None
    assert not (mdir(cdir, server) / IMG / "0" / "9").exists()


def test_metadata_is_written_to_the_mirror_and_kept_in_memory(bucket, server, cdir):
    make_image(bucket)
    st, _ = storage.resolve(url_of())
    a = st.read(f"{IMG}/.zattrs")
    assert st.read(f"{IMG}/.zattrs") is a  # the session's memory cache
    assert st.wait_writes(5)
    assert (mdir(cdir, server) / IMG / ".zattrs").read_bytes() == a
    assert server.gets == {f"{IMG}/.zattrs": 1}


def test_open_image_through_the_mirror_matches_the_source(bucket, server, cdir):
    data, levels = make_image(bucket)
    im = open_image(url_of())
    for k, lv in enumerate(levels):
        got = im.levels[k].array.read(None)
        np.testing.assert_array_equal(got, lv)
    gets = dict(server.gets)
    store.CHUNK_CACHE.clear()
    for k, lv in enumerate(levels):  # again: everything is on disk now
        np.testing.assert_array_equal(im.levels[k].array.read(None), lv)
    assert server.gets == gets


def test_warm_store_reopens_with_zero_gets(bucket, server, cdir, engine):
    data, levels = make_image(bucket)
    keys = source_keys(bucket, IMG + "/")
    _st, m = open_mirror(url_of())
    assert m.wait(30) and m.state == "done" and m.error is None
    assert m.progress().objects_done == len(keys)
    _reset()  # a fresh process state: no clients, stores or manifests in memory
    server.reset_counters()
    t0 = time.perf_counter()
    st2, m2 = open_mirror(url_of())
    for key in keys:
        assert st2.read(key) == (bucket / key).read_bytes()
    im = open_image(url_of())
    for k, lv in enumerate(levels):
        np.testing.assert_array_equal(im.levels[k].array.read(None), lv)
    assert m2.wait(30) and m2.state == "done"
    assert time.perf_counter() - t0 < 10
    assert server.gets == {} and server.ranges == {}
    listings = [r for r in server.requests if "list-type" in r[1]]
    assert len(listings) <= 1 and len(server.requests) == len(listings)
    assert m2.progress() == m.progress()


def test_complete_manifest_answers_without_requests(bucket, server, cdir):
    make_image(bucket)
    st, m = open_mirror(url_of())
    assert m.wait(30)  # listed and filled: what is left to ask the server is nothing
    server.reset_counters()
    assert st.list(f"{IMG}/0/") == source_keys(bucket, IMG + "/0/")
    assert st.list(f"{IMG}/1/") == source_keys(bucket, IMG + "/1/")
    assert st.exists(f"{IMG}/0/0/0/0/0/0") and not st.exists(f"{IMG}/0/0/0/0/0/9")
    assert st.read(f"{IMG}/0/0/0/0/0/9") is None
    assert st.read_range(f"{IMG}/0/0/0/0/0/9", 0, 4) is None
    assert server.requests == []


def test_incomplete_manifest_falls_back_to_s3(bucket, server, cdir):
    make_image(bucket)
    st, _ = storage.resolve(url_of())  # no mirror started: no manifest
    assert st.list(f"{IMG}/1/") == source_keys(bucket, IMG + "/1/")
    assert st.exists(f"{IMG}/1/0/0/0/0/0") and not st.exists(f"{IMG}/1/0/0/0/0/9")
    assert len(server.requests) >= 3


# ---------------------------------------------------------------------------
# Atomic writes, corruption, validation


def test_a_write_killed_midway_is_never_served(bucket, server, cdir, monkeypatch):
    make_image(bucket)
    st, _ = storage.resolve(url_of())
    key = f"{IMG}/0/0/0/0/0/0"
    want = (bucket / key).read_bytes()
    path = mdir(cdir, server) / key

    def killed(p, data):  # half the bytes in a temp file, then the process "dies"
        with open(p + cache.TMP_MARK + "7.7", "wb") as f:
            f.write(data[: len(data) // 2])
        raise OSError("simulated kill")

    with monkeypatch.context() as mp:
        mp.setattr(cache, "write_atomic", killed)
        assert st.read(key) == want  # the caller still gets the right bytes
        assert st.wait_writes(5)
    assert not path.exists()  # nothing at the final name
    leftovers = [f for f in tree(cdir) if cache.TMP_MARK in f]
    assert len(leftovers) == 1  # the temp file is never read
    assert st.read(key) == want  # the next read refetches
    assert server.gets[key] == 2
    assert st.wait_writes(5)
    assert path.read_bytes() == want
    assert st.read(key) == want and server.gets[key] == 2


def test_stray_partial_temp_file_is_not_served(bucket, server, cdir):
    make_image(bucket)
    st, _ = storage.resolve(url_of())
    key = f"{IMG}/0/0/0/0/0/0"
    path = mdir(cdir, server) / key
    path.parent.mkdir(parents=True)
    (path.parent / (path.name + cache.TMP_MARK + "1.1")).write_bytes(b"partial")
    assert st.read(key) == (bucket / key).read_bytes()
    assert server.gets[key] == 1


def test_a_write_that_cannot_happen_still_returns_the_bytes(bucket, server, cdir):
    make_image(bucket)
    st, _ = storage.resolve(url_of())
    key = f"{IMG}/0/0/0/0/0/0"
    mdir(cdir, server).mkdir(parents=True)
    (mdir(cdir, server) / IMG).write_text("a file where the directory must go")
    assert st.read(key) == (bucket / key).read_bytes()
    assert st.wait_writes(5)
    assert st.write_errors == 1


def test_a_truncated_or_extended_cache_file_is_refetched(bucket, server, cdir):
    make_image(bucket)
    st, m = open_mirror(url_of())
    assert m.wait(30)
    for i, damage in enumerate(
        (lambda b: b[:-3], lambda b: b + b"junk", lambda b: b"", lambda b: b[:5] + b[6:])
    ):
        key = f"{IMG}/0/0/{i % 2}/0/{i // 2}/0"
        path = mdir(cdir, server) / key
        want = (bucket / key).read_bytes()
        path.write_bytes(damage(want))
        server.reset_counters()
        assert st.read(key) == want
        assert server.gets == {key: 1}
        assert st.wait_writes(5)
        assert path.read_bytes() == want  # overwritten with the good copy
        assert st.read(key) == want and server.gets == {key: 1}


def test_md5_mismatch_is_never_committed_and_the_entry_stays_a_miss(bucket, server, cdir):
    """The foreground read returns its bytes after the Content-Length check (the MD5 moved to the
    deferred writer, T15); a body whose MD5 differs from the ETag is not written, the entry stays
    a miss, and the next read fetches it again. (Before T15 the read itself refetched.)"""
    make_image(bucket)
    st, _ = storage.resolve(url_of())
    k1, k2 = f"{IMG}/0/0/0/0/0/0", f"{IMG}/0/1/0/0/0/0"
    good1, good2 = (bucket / k1).read_bytes(), (bucket / k2).read_bytes()
    server.corrupt = 1  # one bad download, then good ones
    got = st.read(k1)
    assert len(got) == len(good1) and got != good1  # what the wire gave
    assert server.gets[k1] == 1  # no refetch on the read path
    assert st.wait_writes(5)
    assert st.rejected_bodies == 1 and st.write_errors == 0
    assert not (mdir(cdir, server) / k1).exists()  # not written
    assert not [f for f in tree(cdir) if cache.TMP_MARK in f]
    assert st.read(k1) == good1 and server.gets[k1] == 2  # a miss again: fetched again
    assert st.wait_writes(5)
    assert (mdir(cdir, server) / k1).read_bytes() == good1
    assert st.rejected_bodies == 1
    server.corrupt = 5  # every download bad
    for _try in range(2):
        assert st.read(k2) != good2
        assert st.wait_writes(5)
        assert not (mdir(cdir, server) / k2).exists()
    assert st.rejected_bodies == 3 and server.gets[k2] == 2
    server.corrupt = 0
    assert st.read(k2) == good2
    assert st.wait_writes(5)
    assert (mdir(cdir, server) / k2).read_bytes() == good2


def test_multipart_etag_is_not_an_md5_and_is_not_checked(bucket, server, cdir):
    make_image(bucket)
    st, _ = storage.resolve(url_of())
    server.multipart_etag = True
    key = f"{IMG}/0/0/0/0/0/0"
    assert st.read(key) == (bucket / key).read_bytes()
    assert server.gets[key] == 1


def test_size_that_disagrees_with_the_listing_is_refused(bucket, server, cdir):
    make_image(bucket)
    st, m = open_mirror(url_of())
    assert m.wait(30)
    key = f"{IMG}/0/0/0/0/0/0"
    os.unlink(mdir(cdir, server) / key)
    (bucket / key).write_bytes((bucket / key).read_bytes() + b"x")  # changed after the listing
    server.reset_counters()
    with pytest.raises(StorageError, match="bad download"):
        st.read(key)
    assert server.gets == {key: 2}
    assert not (mdir(cdir, server) / key).exists()


def test_an_object_changed_upstream_is_fetched_again_on_the_next_open(bucket, server, cdir):
    make_image(bucket)
    _st, m = open_mirror(url_of())
    assert m.wait(30)
    key = f"{IMG}/0/0/1/0/0/0"
    raw = (bucket / key).read_bytes()
    changed = bytes([raw[0] ^ 0xFF]) + raw[1:]  # same size, other content
    (bucket / key).write_bytes(changed)
    _reset()
    st2, m2 = open_mirror(url_of())  # the listing sees the new ETag
    assert st2.read(key) == changed
    assert m2.wait(30)
    assert (mdir(cdir, server) / key).read_bytes() == changed


# ---------------------------------------------------------------------------
# In-flight sharing


def test_many_readers_of_one_missing_key_make_one_get(bucket, server, cdir):
    make_image(bucket)
    st, _ = storage.resolve(url_of())
    key = f"{IMG}/0/0/0/0/0/0"
    want = (bucket / key).read_bytes()
    server.delay = 0.3
    n = 16
    barrier = threading.Barrier(n)
    results = [None] * n

    def reader(i):
        barrier.wait()
        results[i] = st.read(key)

    threads = [threading.Thread(target=reader, args=(i,)) for i in range(n)]
    t0 = time.perf_counter()
    for t in threads:
        t.start()
    for t in threads:
        t.join(10)
    assert time.perf_counter() - t0 < 3
    assert all(r == want for r in results)
    assert server.gets == {key: 1}


def test_an_error_in_the_shared_fetch_reaches_every_waiter(bucket, server, cdir):
    make_image(bucket)
    st, _ = storage.resolve(url_of())
    key = f"{IMG}/0/0/0/0/0/0"
    server.fail_503 = 10**6
    n = 8
    barrier = threading.Barrier(n)
    errors = []

    def reader():
        barrier.wait()
        try:
            st.read(key)
        except StorageError as e:
            errors.append(str(e))

    threads = [threading.Thread(target=reader) for _ in range(n)]
    t0 = time.perf_counter()
    for t in threads:
        t.start()
    for t in threads:
        t.join(15)
    assert time.perf_counter() - t0 < 10
    assert len(errors) == n and all("503" in e for e in errors)
    assert len(server.requests) <= 3  # one leader: the first try and its two retries
    server.fail_503 = 0
    assert st.read(key) == (bucket / key).read_bytes()  # a failure is not remembered


def test_foreground_and_filler_share_one_fetch(bucket, server, cdir, monkeypatch, engine):
    monkeypatch.setenv("NGFF_CACHE_FILL_CONNECTIONS", "4")
    make_image(bucket)
    server.delay = 0.05
    st, m = open_mirror(url_of())
    keys = source_keys(bucket, IMG + "/")
    got = {k: st.read(k) for k in keys}  # foreground reads everything while the fill runs
    assert m.wait(30)
    assert all(got[k] == (bucket / k).read_bytes() for k in keys)
    if engine == "inproc":  # one engine, one fetch per object, whoever asks first
        assert server.gets == {k: 1 for k in keys}  # nothing fetched twice
    else:  # a child and the reader do not know of each other's fetch in flight: an object is
        # fetched by one of them, or by both when they meet; never more, never wrong bytes
        # (a child skips what the reader has already written)
        assert set(server.gets) == set(keys) and max(server.gets.values()) <= 2
        assert tree(mdir(cdir, server) / IMG) == tree(bucket / IMG)


# ---------------------------------------------------------------------------
# Fill


def test_fill_equals_the_source_byte_for_byte(bucket, server, cdir, engine):
    data, levels = make_image(bucket)
    make_image(bucket, "other.zarr")  # outside the root: must not be mirrored
    (bucket / IMG / "extra").mkdir()
    (bucket / IMG / "extra" / "readme.bin").write_bytes(b"stray")
    t0 = time.perf_counter()
    _st, m = open_mirror(url_of())
    assert m.wait(30) and m.state == "done" and m.error is None and m.failed == 0
    assert time.perf_counter() - t0 < 20
    mirror = tree(mdir(cdir, server) / IMG)
    assert mirror == tree(bucket / IMG)
    assert not (mdir(cdir, server) / "other.zarr").exists()
    assert not [f for f in tree(cdir) if cache.TMP_MARK in f]
    n, size = len(mirror), sum(len(v) for v in mirror.values())
    assert m.progress() == cache.Progress(n, n, size, size)
    a = open_image(str(mdir(cdir, server) / IMG))  # a filled store directory is a zarr store
    b = open_image(str(bucket / IMG))
    for la, lb in zip(a.levels, b.levels, strict=True):
        np.testing.assert_array_equal(la.array.read(None), lb.array.read(None))
    assert a.nt == b.nt == 4 and len(a.levels) == 3
    for k, lv in enumerate(levels):
        np.testing.assert_array_equal(a.levels[k].array.read(None), lv)


def test_listing_is_paginated_and_runs_off_the_callers_thread(bucket, server, cdir, engine):
    make_image(bucket)
    server.max_page = 7
    t0 = time.perf_counter()
    st, key = storage.resolve(url_of())
    m = cache.start_mirror(st, key)
    assert time.perf_counter() - t0 < 0.5  # start_mirror returns at once
    assert m.wait(30)
    pages = [r for r in server.requests if "list-type" in r[1]]
    assert len(pages) >= 2
    keys = source_keys(bucket, IMG + "/")
    assert m.progress().objects_total == len(keys)


def test_fill_order_follows_the_planner(bucket, server, cdir, monkeypatch, engine):
    make_image(bucket)
    (bucket / IMG / "extra").mkdir()
    (bucket / IMG / "extra" / "readme.bin").write_bytes(b"stray")
    im = plain_image(url_of(), monkeypatch)
    planner = fill.NGFFPlanner(im, root_key=IMG)
    planner.set_view(1, 2)
    _reset()
    monkeypatch.setenv("NGFF_CACHE_DIR", str(cdir))
    monkeypatch.setenv("NGFF_CACHE_FILL_CONNECTIONS", "1")
    server.reset_counters()
    _st, m = open_mirror(url_of(), planner)
    assert m.wait(30) and m.state == "done"
    order = gets_order(server)
    assert sorted(order) == source_keys(bucket, IMG + "/")  # everything, once
    seq = []
    for key in order:
        g = planner.group(key)
        if not seq or seq[-1] != g:
            seq.append(g)
    meta = fill.META
    expected = [
        meta,
        (1, 2),
        (1, 3),
        (1, 0),
        (1, 1),  # on screen, then the playhead onwards
        (2, 2),
        (2, 3),
        (2, 0),
        (2, 1),  # the other levels, coarsest first
        (0, 2),
        (0, 3),
        (0, 0),
        (0, 1),
        None,
    ]  # what cannot be placed
    assert seq == expected
    first = order[: len([k for k in order if planner.group(k) == meta])]
    assert all(planner.group(k) == meta for k in first)


def test_set_view_mid_fill_reorders_what_is_queued(bucket, server, cdir, monkeypatch, engine):
    make_image(bucket)
    im = plain_image(url_of(), monkeypatch)
    planner = fill.NGFFPlanner(im, root_key=IMG)  # the view starts at level 0, t 0
    _reset()
    monkeypatch.setenv("NGFF_CACHE_DIR", str(cdir))
    monkeypatch.setenv("NGFF_CACHE_FILL_CONNECTIONS", "1")
    server.reset_counters()
    server.delay = 0.03
    _st, m = open_mirror(url_of(), planner)
    wait_for(lambda: len(server.get_order) >= 15, 10, "the fill to get going")
    n0 = len(server.get_order)
    assert all(planner.group(k)[0] in ("meta", 0) for k in gets_order(server) if planner.group(k))
    planner.set_view(2, 3)
    assert m.wait(30) and m.state == "done"
    order = gets_order(server)
    assert len(order) == len(set(order)) == len(source_keys(bucket, IMG + "/"))  # none twice
    after = order[n0:]
    wanted = [i for i, k in enumerate(after) if planner.group(k) == (2, 3)]
    assert len(wanted) == 2 and wanted[0] <= 3 and wanted[1] == wanted[0] + 1
    nxt = [planner.group(k) for k in after[wanted[1] + 1 : wanted[1] + 3]]
    assert nxt == [(2, 0)] * 2  # then level 2 from the playhead onwards


def test_planner_groups_and_ranks(bucket, server, cdir, monkeypatch):
    make_image(bucket)
    im = plain_image(url_of(), monkeypatch)
    p = fill.NGFFPlanner(im, root_key=IMG, level=1, t=1)
    assert p.group(f"{IMG}/.zattrs") == fill.META and p.group(f"{IMG}/0/.zarray") == fill.META
    assert p.group(f"{IMG}/0/3/1/0/1/1") == (0, 3)
    assert p.group(f"{IMG}/2/0/0/0/0/0") == (2, 0)
    assert p.group(f"{IMG}/9/0/0/0/0/0") is None and p.group("elsewhere/0") is None
    assert p.group(f"{IMG}/0/3/1") is None  # not a chunk key of a 5-d array
    ranks = {g: p.rank(g) for g in [fill.META, (1, 1), (1, 2), (1, 0), (2, 1), (0, 1)]}
    assert ranks[fill.META] < ranks[(1, 1)] < ranks[(1, 2)] < ranks[(1, 0)] < ranks[(2, 1)]
    assert ranks[(2, 1)] < ranks[(0, 1)]  # coarsest first
    seen = []
    p.subscribe(lambda: seen.append(p.view))
    p.set_view(0, 3)
    assert seen == [(0, 3)] and p.rank((0, 3)) < p.rank((0, 0)) < p.rank((1, 3))


def test_engine_works_without_a_planner_in_manifest_order(
    bucket, server, cdir, monkeypatch, engine
):
    monkeypatch.setenv("NGFF_CACHE_FILL_CONNECTIONS", "1")
    make_image(bucket)
    _st, m = open_mirror(url_of())
    assert m.wait(30)
    assert gets_order(server) == source_keys(bucket, IMG + "/")


def test_foreground_read_jumps_the_fill_queue(bucket, server, cdir, engine):
    make_image(bucket)
    keys = source_keys(bucket, IMG + "/")
    server.delay = 0.25
    _st, m = open_mirror(url_of())
    st, _ = storage.resolve(url_of())
    wait_for(lambda: len(server.get_order) >= 4, 10, "the fill to get going")
    last = keys[-1]  # the very end of the manifest-order queue
    assert last not in server.get_order
    t0 = time.perf_counter()
    assert st.read(last) == (bucket / last).read_bytes()
    took = time.perf_counter() - t0
    queue_time = len(keys) * 0.25 / 8
    assert took < 0.8 and took < queue_time / 1.5, (took, queue_time)
    m.stop()
    assert server.gets[last] == 1


def test_a_ranged_miss_moves_the_whole_object_to_the_top_of_the_queue(
    bucket, server, cdir, monkeypatch, engine
):
    monkeypatch.setenv("NGFF_CACHE_FILL_CONNECTIONS", "1")
    make_image(bucket)
    keys = source_keys(bucket, IMG + "/")
    server.delay = 0.03
    st, m = open_mirror(url_of())
    wait_for(lambda: len(server.get_order) >= 3, 10, "the fill to get going")
    last = keys[-1]
    n0 = len(server.get_order)
    raw = (bucket / last).read_bytes()
    assert st.read_range(last, 1, 9) == raw[1:10]
    assert server.ranges[last] == 1
    wait_for(lambda: last in server.get_order, 5, "the boosted object")
    assert server.get_order.index(last) - n0 <= 2
    path = mdir(cdir, server) / last
    wait_for(lambda: path.exists() and path.stat().st_size == len(raw), 5, "its write")
    assert st.read_range(last, 1, 9) == raw[1:10] and server.ranges[last] == 1
    m.stop()


def test_stop_returns_quickly_and_no_get_follows(bucket, server, cdir, engine):
    make_image(bucket)
    server.delay = 0.1
    st, m = open_mirror(url_of())
    wait_for(lambda: len(server.get_order) >= 4, 10, "the fill to get going")
    t0 = time.perf_counter()
    m.stop()
    assert time.perf_counter() - t0 < 1.5 and m.done and m.state == "stopped"
    time.sleep(0.4)
    seen = len(server.get_order)
    time.sleep(0.5)
    assert len(server.get_order) == seen < len(source_keys(bucket, IMG + "/"))
    files = tree(mdir(cdir, server))
    assert not [f for f in files if cache.TMP_MARK in f]
    assert all(v == (bucket / f).read_bytes() for f, v in files.items())  # only whole files
    m.stop()  # twice is fine


def test_stop_does_not_wait_for_a_hung_server(bucket, server, cdir, engine):
    make_image(bucket)
    server.delay = 0.05
    st, m = open_mirror(url_of())
    wait_for(lambda: len(server.get_order) >= 3, 10, "the fill to get going")
    server.hang = True
    time.sleep(0.3)  # the workers are now stuck in requests the server never answers
    t0 = time.perf_counter()
    m.stop(timeout=1.0)
    assert time.perf_counter() - t0 < 2.0 and m.done


def test_listing_failure_leaves_reads_working(bucket, server, cdir, monkeypatch, engine):
    make_image(bucket)
    server.fail_503 = 10**6
    st, key = storage.resolve(url_of())
    m = cache.start_mirror(st, key)
    assert m.wait(15) and m.state == "failed" and isinstance(m.error, StorageError)
    server.fail_503 = 0
    k = f"{IMG}/0/0/0/0/0/0"
    assert st.read(k) == (bucket / k).read_bytes()


def test_fill_throughput_is_bounded(bucket, server, cdir, monkeypatch, engine):
    monkeypatch.setenv("NGFF_CACHE_FILL_CONNECTIONS", "32")
    root = bucket / "many.zarr"
    root.mkdir()
    n = 400
    for i in range(n):
        (root / f"c{i:04d}").write_bytes(os.urandom(16 * 1024))
    t0 = time.perf_counter()
    _st, m = open_mirror("s3://bkt/many.zarr")
    assert m.wait(60) and m.state == "done" and m.failed == 0
    took = time.perf_counter() - t0
    assert took < 30, took
    assert tree(mdir(cdir, server) / "many.zarr") == tree(root)
    assert m.progress().objects_done == n


# ---------------------------------------------------------------------------
# Disposal


def fill_store(bucket, server, name, nt=2, keep_open=False):
    make_image(bucket, name, nt=nt)
    _st, m = open_mirror(url_of(name))
    assert m.wait(30) and m.state == "done"
    if not keep_open:
        m.stop()
    return m


def stamp(cdir, server, name, age_days):
    book = cache.book_dir(str(cdir), cache.host_dir(server.endpoint), BUCKET, name)
    t = time.time() - age_days * 86400
    os.utime(os.path.join(book, "used"), (t, t))


def have(cdir, server, name):
    return (mdir(cdir, server) / name).exists()


def dir_bytes(path):
    """Real disk usage (st_blocks * 512) of every file below path, as the cap counts it."""
    total = 0
    for dirpath, _dirs, files in os.walk(path):
        for name in files:
            total += cache.usage(os.lstat(os.path.join(dirpath, name)))
    return total


def test_eviction_by_size_is_least_recently_used_first(bucket, server, cdir):
    for name, age in (("a.zarr", 3), ("b.zarr", 2), ("c.zarr", 1)):
        fill_store(bucket, server, name)
        stamp(cdir, server, name, age)
    sizes = {n: dir_bytes(mdir(cdir, server) / n) for n in ("a.zarr", "b.zarr", "c.zarr")}
    report = cache.evict(str(cdir), limit_bytes=sizes["c.zarr"] + 1, limit_days=14)
    host = cache.host_dir(server.endpoint)
    assert report["stores"] == [f"{host}/{BUCKET}/a.zarr", f"{host}/{BUCKET}/b.zarr"]
    assert not have(cdir, server, "a.zarr") and not have(cdir, server, "b.zarr")
    assert tree(mdir(cdir, server) / "c.zarr") == tree(bucket / "c.zarr")
    assert report["bytes_left"] == sizes["c.zarr"]
    book = cdir / cache.BOOK / "stores" / host / BUCKET
    assert len(list(book.iterdir())) == 1  # the bookkeeping of the two went too


def test_eviction_by_age(bucket, server, cdir):
    fill_store(bucket, server, "a.zarr")
    fill_store(bucket, server, "b.zarr")
    stamp(cdir, server, "a.zarr", 30)
    stamp(cdir, server, "b.zarr", 1)
    report = cache.evict(str(cdir), limit_bytes=10**12, limit_days=14)
    assert len(report["stores"]) == 1 and report["stores"][0].endswith("a.zarr")
    assert not have(cdir, server, "a.zarr") and have(cdir, server, "b.zarr")


def test_an_open_store_is_never_evicted(bucket, server, cdir):
    fill_store(bucket, server, "a.zarr")
    m = fill_store(bucket, server, "b.zarr", keep_open=True)  # still open in this process
    stamp(cdir, server, "a.zarr", 100)
    stamp(cdir, server, "b.zarr", 100)
    report = cache.evict(str(cdir), limit_bytes=0, limit_days=1)
    assert len(report["stores"]) == 1 and report["stores"][0].endswith("a.zarr")
    assert tree(mdir(cdir, server) / "b.zarr") == tree(bucket / "b.zarr")
    m.stop()
    report = cache.evict(str(cdir), limit_bytes=0, limit_days=1)
    assert len(report["stores"]) == 1 and not have(cdir, server, "b.zarr")


def test_the_mirror_evicts_at_start_and_after_the_fill(bucket, server, cdir, monkeypatch):
    fill_store(bucket, server, "old.zarr")
    stamp(cdir, server, "old.zarr", 40)
    monkeypatch.setenv("NGFF_CACHE_MAX_DAYS", "14")
    fill_store(bucket, server, "new.zarr")
    assert not have(cdir, server, "old.zarr") and have(cdir, server, "new.zarr")


def own(cdir, server):
    """The book-keeping folder the cache makes when it first writes in <host>/<bucket>: what
    marks that folder as the cache's own (eviction touches nothing else)."""
    book = cdir / cache.BOOK / "stores" / cache.host_dir(server.endpoint) / BUCKET
    book.mkdir(parents=True, exist_ok=True)


def test_orphans_and_stale_temp_files_go_by_their_own_age(bucket, server, cdir):
    host = cache.host_dir(server.endpoint)
    base = cdir / host / BUCKET / "orphan"
    base.mkdir(parents=True)
    own(cdir, server)
    now = time.time()
    files = {
        "old.bin": now - 30 * 86400,
        "new.bin": now - 60,
        "old.bin" + cache.TMP_MARK + "1.1": now - 7200,
        "new.bin" + cache.TMP_MARK + "1.2": now - 60,
    }
    for name, mtime in files.items():
        (base / name).write_bytes(b"x" * 10)
        os.utime(base / name, (mtime, mtime))
    report = cache.evict(str(cdir), limit_bytes=10**12, limit_days=14)
    left = sorted(os.listdir(base))
    assert left == ["new.bin", "new.bin" + cache.TMP_MARK + "1.2"]
    assert report["orphans"] == 1 and report["temps"] == 1
    cache.evict(str(cdir), limit_bytes=10**12, limit_days=14, now=now + 90 * 86400)
    assert not base.exists()  # everything went, and the empty folders with it


def test_nothing_outside_the_cache_dir_is_touched_and_no_symlink_is_followed(
    bucket, server, cdir, tmp_path
):
    fill_store(bucket, server, "a.zarr")
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "keep.txt").write_text("keep")
    (outside / "sub").mkdir()
    (outside / "sub" / "deep.txt").write_text("deep")
    sibling = tmp_path / "cache-sibling"
    sibling.mkdir()
    (sibling / "keep.txt").write_text("keep")
    host = cdir / cache.host_dir(server.endpoint)
    os.symlink(outside, host / BUCKET / "link_dir")
    os.symlink(outside / "keep.txt", host / BUCKET / "link_file")
    os.symlink(outside, host / "link_host")
    victim = mdir(cdir, server) / "a.zarr" / "0" / "0" / "0" / "0" / "0" / "0"
    os.unlink(victim)  # a chunk file replaced by a link to a file outside
    os.symlink(outside / "keep.txt", victim)
    stamp(cdir, server, "a.zarr", 100)
    cache.evict(str(cdir), limit_bytes=0, limit_days=1)
    cache.evict(str(cdir), limit_bytes=0, limit_days=1, now=time.time() + 400 * 86400)
    assert (outside / "keep.txt").read_text() == "keep"
    assert (outside / "sub" / "deep.txt").read_text() == "deep"
    assert (sibling / "keep.txt").read_text() == "keep"
    assert os.path.islink(host / BUCKET / "link_dir") and os.path.islink(host / "link_host")
    assert sorted(os.listdir(outside)) == ["keep.txt", "sub"]


def test_a_write_cannot_leave_the_cache_dir_through_a_symlink(bucket, server, cdir, tmp_path):
    make_image(bucket)
    outside = tmp_path / "outside"
    outside.mkdir()
    st, _ = storage.resolve(url_of())
    mdir(cdir, server).mkdir(parents=True)
    os.symlink(outside, mdir(cdir, server) / IMG)  # the store's folder is a link out
    key = f"{IMG}/0/0/0/0/0/0"
    assert st.read(key) == (bucket / key).read_bytes()
    assert st.wait_writes(5)
    assert os.listdir(outside) == [] and st.write_errors == 1


def old_file(path, days=30, data=b"x" * 10):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    when = time.time() - days * 86400
    os.utime(path, (when, when))
    return path


def test_eviction_deletes_only_what_the_cache_owns(bucket, server, cdir):
    fill_store(bucket, server, "a.zarr")
    stamp(cdir, server, "a.zarr", 100)
    host = cache.host_dir(server.endpoint)
    foreign = [
        old_file(cdir / "top.txt"),
        old_file(cdir / "x" / "y.txt"),
        old_file(cdir / "x" / "y" / "z.bin"),  # looks like <host>/<bucket>/<key>
        old_file(cdir / "x" / "y" / ("z.bin" + cache.TMP_MARK + "1.1")),  # a stale temp name
        old_file(cdir / "20261101-exp" / "Cell_001" / "raw.tif"),
        old_file(cdir / "20261101-exp" / "Cell_001" / "viewer" / "a.ome.zarr" / "0" / "0.0"),
        old_file(cdir / host / "otherbucket" / "k" / "v.bin"),  # a host of ours, no book-keeping
    ]
    owned_orphan = old_file(cdir / host / BUCKET / "orph" / "old.bin")
    for now in (None, time.time() + 400 * 86400):
        report = cache.evict(str(cdir), limit_bytes=10**12, limit_days=14, now=now)
        assert all(p.read_bytes() == b"x" * 10 for p in foreign), report
    assert not owned_orphan.exists() and not have(cdir, server, "a.zarr")  # its own, gone
    assert (cdir / host / "otherbucket" / "k" / "v.bin").exists()


def test_a_folder_that_is_not_a_cache_is_not_used(bucket, server, tmp_path, monkeypatch):
    lab = tmp_path / "lab"
    old_file(lab / "20261101-exp" / "Cell_001" / "raw.tif")
    old_file(lab / "20261101-exp" / "Cell_001" / "viewer" / "a.ome.zarr" / "0" / "0.0")
    old_file(lab / "notes.txt")
    before = tree(lab)
    status = cache.cache_status({"NGFF_CACHE_DIR": str(lab)})
    assert status.mode == "off" and status.path is None
    assert f"{lab} is not empty and is not an ngff cache folder" in status.reason
    assert "NGFF_CACHE_DIR must name a dedicated folder" in status.reason
    make_image(bucket)
    monkeypatch.setenv("NGFF_CACHE_DIR", str(lab))
    st, key = storage.resolve(url_of())
    assert type(st) is S3Store  # plain S3: nothing is read from or written to the folder
    assert cache.start_mirror(url_of()) is None
    assert st.read(f"{IMG}/0/0/0/0/0/0") == (bucket / f"{IMG}/0/0/0/0/0/0").read_bytes()
    assert tree(lab) == before and not (lab / cache.BOOK).exists()
    assert os.stat(lab / "notes.txt").st_mtime < time.time() - 29 * 86400


def test_an_empty_folder_or_an_existing_cache_folder_is_used(tmp_path):
    empty = tmp_path / "empty"
    empty.mkdir()
    os.chmod(empty, 0o755)
    status = cache.cache_status({"NGFF_CACHE_DIR": str(empty)})
    assert status == cache.CacheStatus(str(empty), "rw", "")
    assert (empty / cache.BOOK).is_dir()  # taken: marked as a cache folder
    assert os.stat(empty).st_mode & 0o7777 == 0o755  # the folder itself is not changed
    (empty / "somehost").mkdir()  # now it holds more, but it is a cache folder
    assert cache.cache_status({"NGFF_CACHE_DIR": str(empty)}).mode == "rw"
    fresh = tmp_path / "fresh"  # made by the bundle
    assert cache.cache_status({"NGFF_CACHE_DIR": str(fresh)}).mode == "rw"
    assert (fresh / cache.BOOK).is_dir()


def test_the_default_folder_follows_the_same_rule(tmp_path, monkeypatch):
    lab = tmp_path / "default"
    lab.mkdir()
    monkeypatch.setattr(cache, "DEFAULT_CACHE_DIR", str(lab))
    assert cache.cache_status({}).mode == "rw" and (lab / cache.BOOK).is_dir()
    other = tmp_path / "default2"
    old_file(other / "data" / "a" / "b.bin")
    monkeypatch.setattr(cache, "DEFAULT_CACHE_DIR", str(other))
    status = cache.cache_status({})
    assert status.mode == "off" and "not an ngff cache folder" in status.reason
    assert (other / "data" / "a" / "b.bin").exists() and not (other / cache.BOOK).exists()


# ---------------------------------------------------------------------------
# Secrets


def test_no_secret_in_any_file_name_file_repr_or_error(bucket, server, cdir, monkeypatch):
    make_image(bucket)
    st, m = open_mirror(url_of())
    assert m.wait(30)
    texts = [repr(st), repr(m), str(m.error), str(m.last_error), repr(st.client)]
    with pytest.raises(StorageError) as e:
        st.read("../x")
    texts.append(str(e.value))
    key = f"{IMG}/0/0/0/0/0/0"
    raw = (bucket / key).read_bytes()
    os.unlink(mdir(cdir, server) / key)
    (bucket / key).write_bytes(raw + b"x")  # changed after the listing: its size is refused
    with pytest.raises(StorageError, match="bad download") as e:
        st.read(key)
    texts.append(str(e.value))
    (bucket / key).write_bytes(raw)
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", WRONG_SECRET)
    _reset()
    st2, key = storage.resolve(url_of())
    with pytest.raises(StorageError) as e:
        st2.read(f"{IMG}/0/9/9/9/9/9")  # not on disk: goes to S3 with the wrong secret
    texts.append(str(e.value))
    m2 = cache.start_mirror(st2, key)
    assert m2.wait(15) and m2.state == "failed"
    texts += [repr(m2), str(m2.error)]
    secrets = [SECRET, WRONG_SECRET, SECRET.split("/")[0], ACCESS]
    for text in texts:
        assert not any(s in text for s in secrets[:3]), text  # the access key id is shown by design
        assert not re.search(r"[0-9a-f]{64}", text) and "Signature=" not in text
    names = []
    for dirpath, dirs, files in os.walk(cdir):
        names += [os.path.join(dirpath, n) for n in dirs + files]
    bad = [s.encode() for s in secrets] + [b"Authorization", b"Signature", b"x-amz-"]
    for path in names:
        assert not any(s in path for s in ("TESTSECRET", "WRONGSECRET", ACCESS, "Signature"))
        if os.path.isfile(path):
            with open(path, "rb") as f:
                blob = f.read()
            assert not any(b in blob for b in bad), path
            assert not re.search(rb"[0-9a-f]{64}", blob), path
