"""The shared cache (cache.py): one folder for every user and process, and its fill speed.

What is tested here, each with a wall-clock bound on anything that waits:
  - several processes filling one store into one folder at once;
  - file and folder modes whatever the umask;
  - eviction while a reader is active, the 30-minute and 1-hour protections;
  - a read-only folder, a missing or unreadable one, and the line the opener logs;
  - the writer pool (reads do not wait for the disk, one GET per object, bounded backlog, MD5
    checked before commit);
  - a fill that starts before the listing is complete, in the planner's order.
Everything runs against the stand-in S3 server on 127.0.0.1 (tests/portable/s3standin.py) with
fake keys, in folders under tmp_path.
"""

import json
import os
import stat
import subprocess
import sys
import threading
import time
from pathlib import Path
from urllib.parse import parse_qsl

import numpy as np
import pytest
from cachekit import BUCKET, _reset
from cxngff import cache, fill, s3, storage
from cxngff.storage import S3Store, StorageError
from helpers import group_v2, raw_v2
from test_cache import (
    IMG,
    dir_bytes,
    fill_store,
    make_image,
    mdir,
    open_mirror,
    own,
    plain_image,
    source_keys,
    stamp,
    tree,
    url_of,
    wait_for,
)

pytestmark = pytest.mark.usefixtures("isolated")  # conftest.py: fake AWS keys, no cache variables

SRC = Path(__file__).resolve().parents[2] / "src"

CHILD = r"""
import json, os, sys, threading, time, types
pkg = types.ModuleType("cxngff")
pkg.__path__ = [os.environ["CHILD_SRC"]]
sys.modules["cxngff"] = pkg
from cxngff import cache, storage
st, key = storage.resolve(os.environ["CHILD_URL"])
m = cache.start_mirror(st, key)
ok = m.wait(50)
st.wait_writes(20)
end = time.monotonic() + 10
while time.monotonic() < end and any(t.name == "ngff-evict" for t in threading.enumerate()):
    time.sleep(0.02)
print(json.dumps({"ok": ok, "state": m.state, "failed": m.failed, "error": str(m.error),
                  "write_errors": st.write_errors, "fetched": m.fetched_bytes}))
storage.clear_stores()
"""


def settle_evict(timeout=10):
    """Wait for the mirrors' background eviction threads (they write to the cache folder too)."""
    end = time.monotonic() + timeout
    while time.monotonic() < end and any(t.name == "ngff-evict" for t in threading.enumerate()):
        time.sleep(0.02)


def modes(path):
    """{relative path: (is_dir, permission bits)} for everything below path (and path itself)."""
    out = {".": (True, stat.S_IMODE(os.stat(path).st_mode))}
    for dirpath, dirs, files in os.walk(path):
        for name in dirs + files:
            full = os.path.join(dirpath, name)
            st = os.lstat(full)
            out[os.path.relpath(full, path)] = (stat.S_ISDIR(st.st_mode), stat.S_IMODE(st.st_mode))
    return out


def snapshot(path):
    """{relative path: (size, mtime_ns)} of every file below path."""
    out = {}
    for dirpath, _dirs, files in os.walk(path):
        for name in files:
            full = os.path.join(dirpath, name)
            st = os.lstat(full)
            out[os.path.relpath(full, path)] = (st.st_size, st.st_mtime_ns)
    return out


# ---------------------------------------------------------------------------
# Several processes, one folder


def test_two_processes_fill_the_same_store_into_one_folder(bucket, server, cdir, monkeypatch):
    make_image(bucket, nt=6)
    server.delay = 0.01  # long enough for the two fills to overlap
    env = dict(
        os.environ,
        CHILD_SRC=str(SRC),
        CHILD_URL=url_of(),
        NGFF_CACHE_DIR=str(cdir),
        NGFF_CACHE_FILL_CONNECTIONS="8",
    )
    procs = []
    for mask in (0o077, 0o022):  # the two users' umasks differ; the result must not
        procs.append(
            subprocess.Popen(
                [sys.executable, "-c", CHILD],
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                preexec_fn=lambda mask=mask: os.umask(mask),
            )
        )
    t0 = time.perf_counter()
    reports = []
    for p in procs:
        out, err = p.communicate(timeout=90)
        assert p.returncode == 0 and err.strip() == "", err
        reports.append(json.loads(out.strip().splitlines()[-1]))
    assert time.perf_counter() - t0 < 90
    for r in reports:
        assert r["ok"] and r["state"] == "done" and r["failed"] == 0 and r["error"] == "None"
        assert r["write_errors"] == 0
    assert tree(mdir(cdir, server) / IMG) == tree(bucket / IMG)  # byte for byte
    assert not [f for f in tree(cdir) if cache.TMP_MARK in f]
    for rel, (is_dir, mode) in modes(cdir).items():
        assert mode == (0o2770 if is_dir else 0o660), (rel, oct(mode))
    assert any(name == "manifest.json" for name in (os.path.basename(f) for f in tree(cdir)))


# ---------------------------------------------------------------------------
# Modes


@pytest.mark.parametrize("mask", [0o077, 0o022])
def test_files_are_0660_and_folders_2770_whatever_the_umask(bucket, server, cdir, mask, engine):
    make_image(bucket)
    old = os.umask(mask)
    try:
        _st, m = open_mirror(url_of())
        assert m.wait(30) and m.state == "done" and m.failed == 0
        st, _ = storage.resolve(url_of())
        assert st.read(f"{IMG}/0/0/0/0/0/0")
        assert st.wait_writes(5)
        settle_evict()
    finally:
        os.umask(old)
    seen = modes(cdir)
    assert len(seen) > 20
    for rel, (is_dir, mode) in seen.items():
        assert mode == (0o2770 if is_dir else 0o660), (rel, oct(mode))
    names = {os.path.basename(r) for r in seen}
    assert {"manifest.json", "used", "evicted"} <= names  # the markers too


def test_an_existing_default_folder_is_used_and_its_own_mode_is_left_alone(
    bucket, server, tmp_path, monkeypatch
):
    root = tmp_path / "lab-cache"
    root.mkdir(mode=0o755)
    os.chmod(root, 0o755)
    monkeypatch.delenv("NGFF_CACHE_DIR", raising=False)
    monkeypatch.setattr(cache, "DEFAULT_CACHE_DIR", str(root))
    status = cache.cache_status()
    assert status.mode == "rw" and status.path == str(root) and status.reason == ""
    make_image(bucket)
    _reset()
    _st, m = open_mirror(url_of())
    assert m.wait(30) and m.state == "done"
    settle_evict()
    assert tree(root / cache.host_dir(server.endpoint) / BUCKET / IMG) == tree(bucket / IMG)
    assert stat.S_IMODE(os.stat(root).st_mode) == 0o755  # the root itself is not ours to chmod


def test_the_cache_default_is_2000_gb_and_14_days():
    assert cache.max_bytes({}) == 2000 * 10**9 and cache.max_days({}) == 14
    # (the conftest points DEFAULT_CACHE_DIR at a folder that does not exist: read the source)
    assert (
        'DEFAULT_CACHE_DIR = "/mmfs1/scratch/jacks.local/microscopy/ngff-cache"'
        in (SRC / "cache.py").read_text()
    )


# ---------------------------------------------------------------------------
# Eviction by someone else while we read


def test_a_reader_gets_the_right_bytes_while_the_store_is_evicted_under_it(bucket, server, cdir):
    make_image(bucket, "a.zarr", nt=2)
    fill_store(bucket, server, "a.zarr")
    st, _ = storage.resolve(url_of("a.zarr"))
    keys = source_keys(bucket, "a.zarr/")
    want = {k: (bucket / k).read_bytes() for k in keys}
    stop = threading.Event()
    swept = threading.Event()  # set once a sweep has removed the store (its report says so)
    errors = []
    reads = [0]

    def reader():
        try:
            for round_ in range(25):
                if round_ == 3:  # the first rounds race the sweeps; the rest start after one has
                    assert swept.wait(30), "no sweep removed the store"  # removed it: real GETs
                for k in keys:
                    got = st.read(k)
                    reads[0] += 1
                    if got != want[k]:
                        errors.append(f"wrong bytes for {k}")
                        return
        except Exception as e:  # an eviction must never reach a reader as an error
            errors.append(f"{type(e).__name__}: {e}")
        finally:
            stop.set()

    t = threading.Thread(target=reader)
    server.reset_counters()
    t0 = time.perf_counter()
    t.start()
    far = time.time() + 60 * 86400
    while not stop.is_set() and time.perf_counter() - t0 < 60:
        report = cache.evict(str(cdir), limit_bytes=0, limit_days=1, now=far)  # another process
        if report["stores"]:
            swept.set()
        time.sleep(0.002)
    t.join(30)
    assert not t.is_alive() and errors == [] and reads[0] == 25 * len(keys)
    assert sum(server.gets.values()) > 0  # it really was refetched
    assert time.perf_counter() - t0 < 60


def test_a_store_used_in_the_last_30_minutes_is_not_evicted(bucket, server, cdir):
    fill_store(bucket, server, "a.zarr")
    sizes = dir_bytes(mdir(cdir, server) / "a.zarr")
    stamp(cdir, server, "a.zarr", 0)  # marker: now
    report = cache.evict(str(cdir), limit_bytes=0, limit_days=0.0)
    assert report["stores"] == [] and report["bytes_left"] == sizes
    assert tree(mdir(cdir, server) / "a.zarr") == tree(bucket / "a.zarr")
    book = cache.book_dir(str(cdir), cache.host_dir(server.endpoint), BUCKET, "a.zarr")
    t = time.time() - 29 * 60  # still inside the window
    os.utime(os.path.join(book, "used"), (t, t))
    assert cache.evict(str(cdir), limit_bytes=0, limit_days=0.0)["stores"] == []
    t = time.time() - 31 * 60  # outside it: now it goes (the positive control)
    os.utime(os.path.join(book, "used"), (t, t))
    report = cache.evict(str(cdir), limit_bytes=0, limit_days=0.0)
    assert len(report["stores"]) == 1 and not (mdir(cdir, server) / "a.zarr").exists()


def test_the_cap_and_the_report_count_real_disk_usage_not_apparent_size(bucket, server, cdir):
    fill_store(bucket, server, "a.zarr")
    stamp(cdir, server, "a.zarr", 3)
    key = next(k for k in source_keys(bucket, "a.zarr/0/") if "/.z" not in k)
    path = mdir(cdir, server) / key
    with open(path, "r+b") as f:
        f.truncate(200 * 10**6)  # a hole: 200 MB apparent size, no blocks of its own
    if cache.usage(os.lstat(path)) > 10**6:
        pytest.skip("this folder's file system does not make sparse files")
    used = dir_bytes(mdir(cdir, server) / "a.zarr")
    apparent = sum(
        os.lstat(os.path.join(d, n)).st_size
        for d, _dirs, files in os.walk(mdir(cdir, server) / "a.zarr")
        for n in files
    )
    assert apparent > used + 100 * 10**6
    report = cache.evict(str(cdir), limit_bytes=used, limit_days=14)  # fits: real usage <= cap
    assert report["stores"] == [] and report["bytes_left"] == used
    report = cache.evict(str(cdir), limit_bytes=used - 1, limit_days=14)
    assert len(report["stores"]) == 1 and report["bytes_freed"] == used
    assert report["bytes_left"] == 0


def test_the_owner_of_a_file_is_the_longest_store_root_above_it():
    class S:
        def __init__(self, root):
            self.root = root

    for roots in (
        ["a.zarr", "b.zarr", "a.zarr/inner", "c/d/e.zarr"],
        ["", "x", "x/y"],
        ["x/y"],
        [],
    ):
        table = {r: S(r) for r in roots}
        for key in (
            "a.zarr/0/1",
            "a.zarr/inner/0",
            "a.zarr",
            "b.zarr/.zgroup",
            "c/d/e.zarr/0/0",
            "c/d/f",
            "x/y/z",
            "x/q",
            "top",
            "a.zarrx/0",
            "x/y",
        ):
            brute = [r for r in roots if r == "" or key.startswith(r + "/")]
            want = table[max(brute, key=len)] if brute else None
            assert cache._owner(table, key) is want, (roots, key)


def test_the_marker_is_what_counts_not_the_files_mtime(bucket, server, cdir):
    fill_store(bucket, server, "a.zarr")
    old = time.time() - 40 * 86400
    for dirpath, _dirs, files in os.walk(mdir(cdir, server) / "a.zarr"):
        for name in files:
            os.utime(os.path.join(dirpath, name), (old, old))  # atime and mtime of the objects
    assert cache.evict(str(cdir), limit_bytes=10**12, limit_days=14)["stores"] == []
    stamp(cdir, server, "a.zarr", 40)
    assert len(cache.evict(str(cdir), limit_bytes=10**12, limit_days=14)["stores"]) == 1


def test_temp_files_younger_than_an_hour_are_kept(bucket, server, cdir):
    base = cdir / cache.host_dir(server.endpoint) / BUCKET / "x"
    base.mkdir(parents=True)
    own(cdir, server)
    now = time.time()
    ages = {"a": 600, "b": 3000, "c": 3590, "d": 3700, "e": 90000}
    for name, age in ages.items():
        f = base / f"{name}{cache.TMP_MARK}host.1.abcd"
        f.write_bytes(b"partial")
        os.utime(f, (now - age, now - age))
    report = cache.evict(str(cdir), limit_bytes=10**12, limit_days=1000)
    left = sorted(p.name[0] for p in base.iterdir())
    assert left == ["a", "b", "c"] and report["temps"] == 2


# ---------------------------------------------------------------------------
# Read-only, missing and unreadable folders


needs_perms = pytest.mark.skipif(os.geteuid() == 0, reason="root ignores folder permissions")


@needs_perms
def test_a_read_only_folder_serves_hits_and_writes_nothing(bucket, server, cdir):
    make_image(bucket)
    st, _ = storage.resolve(url_of())
    hit, miss = f"{IMG}/0/0/0/0/0/0", f"{IMG}/0/1/0/0/0/0"
    want_hit, want_miss = (bucket / hit).read_bytes(), (bucket / miss).read_bytes()
    assert st.read(hit) == want_hit
    assert st.wait_writes(5)
    _reset()
    before = snapshot(cdir)
    os.chmod(cdir, 0o550)
    try:
        status = cache.cache_status()
        assert status.mode == "ro" and status.path == str(cdir) and status.reason
        ro, key = storage.resolve(url_of())
        assert isinstance(ro, cache.MirrorStore) and ro.readonly
        server.reset_counters()
        assert ro.read(hit) == want_hit and server.gets == {}  # served from the folder
        assert ro.read(miss) == want_miss and server.gets == {miss: 1}
        assert ro.read(miss) == want_miss and server.gets == {miss: 2}  # not written, so again
        assert ro.read_range(miss, 2, 8) == want_miss[2:10]
        assert cache.start_mirror(url_of()) is None and cache.start_mirror(ro, key) is None
        assert ro.wait_writes(5)
        assert snapshot(cdir) == before  # no file made, none touched (not even a marker)
        assert not (mdir(cdir, server) / miss).exists()
        im = storage.resolve(url_of())[0]
        assert im is ro
    finally:
        os.chmod(cdir, 0o2770)


@needs_perms
def test_a_read_only_folder_still_opens_an_image(bucket, server, cdir, monkeypatch):
    from cxngff.ngff import open_image

    data, levels = make_image(bucket)
    _st, m = open_mirror(url_of())
    assert m.wait(30)
    _reset()
    os.chmod(cdir, 0o550)
    try:
        server.reset_counters()
        im = open_image(url_of())
        for k, lv in enumerate(levels):
            np.testing.assert_array_equal(im.levels[k].array.read(None), lv)
        assert server.gets == {}  # everything came from the filled folder
    finally:
        os.chmod(cdir, 0o2770)


def test_a_missing_default_folder_means_plain_s3_and_one_reason(
    bucket, server, tmp_path, monkeypatch
):
    make_image(bucket)
    monkeypatch.delenv("NGFF_CACHE_DIR", raising=False)
    nope = tmp_path / "nope"
    monkeypatch.setattr(cache, "DEFAULT_CACHE_DIR", str(nope))
    status = cache.cache_status()
    assert status.mode == "off" and status.path is None
    assert str(nope) in status.reason and "does not exist" in status.reason
    st, _ = storage.resolve(url_of())
    assert type(st) is S3Store
    key = f"{IMG}/0/0/0/0/0/0"
    assert st.read(key) == (bucket / key).read_bytes()
    assert cache.start_mirror(url_of()) is None
    assert not nope.exists()  # the default folder is never created, and nothing else was


@needs_perms
def test_an_unreadable_folder_means_plain_s3_and_says_so(bucket, server, tmp_path, monkeypatch):
    make_image(bucket)
    root = tmp_path / "locked"
    root.mkdir()
    os.chmod(root, 0)
    try:
        monkeypatch.setenv("NGFF_CACHE_DIR", str(root))
        status = cache.cache_status()
        assert status.mode == "off" and "not readable" in status.reason
        st, _ = storage.resolve(url_of())
        assert type(st) is S3Store
    finally:
        os.chmod(root, 0o700)
    assert os.listdir(root) == []


class _Log:
    def __init__(self):
        self.lines = []

    def info(self, text):
        self.lines.append(("info", text))

    def warning(self, text):
        self.lines.append(("warning", text))


class _Session:
    def __init__(self):
        self.logger = _Log()


def test_the_opener_logs_exactly_one_line_when_the_cache_is_off(
    bucket, server, tmp_path, monkeypatch
):
    from cxngff import open as opener

    monkeypatch.delenv("NGFF_CACHE_DIR", raising=False)
    monkeypatch.setattr(cache, "DEFAULT_CACHE_DIR", str(tmp_path / "nope"))
    session = _Session()
    assert opener._start_mirror(session, url_of(), None, [], "img.zarr") is None
    assert len(session.logger.lines) == 1
    level, text = session.logger.lines[0]
    assert level == "info" and "img.zarr" in text and "scratch cache is off" in text
    assert str(tmp_path / "nope") in text and "straight from S3" in text
    monkeypatch.setenv("NGFF_CACHE_DIR", "")
    session = _Session()
    assert opener._start_mirror(session, url_of(), None, [], "img.zarr") is None
    assert (
        len(session.logger.lines) == 1 and "NGFF_CACHE_DIR is empty" in session.logger.lines[0][1]
    )


@needs_perms
def test_the_opener_logs_exactly_one_line_for_a_read_only_folder(bucket, server, cdir):
    from cxngff import open as opener

    cdir.mkdir()
    os.chmod(cdir, 0o550)
    try:
        session = _Session()
        assert opener._start_mirror(session, url_of(), None, [], "img.zarr") is None
        assert len(session.logger.lines) == 1
        level, text = session.logger.lines[0]
        assert level == "info" and "read-only" in text and str(cdir) in text
    finally:
        os.chmod(cdir, 0o2770)


# ---------------------------------------------------------------------------
# The writer pool


@pytest.fixture
def slow_disk(monkeypatch):
    """Every object write takes `delay` seconds (set it on the returned list's first item)."""
    real = cache.write_atomic
    box = [0.6]

    def slow(path, data, *args):
        if cache.TMP_MARK not in path and "/.ngff-cache/" not in path:
            time.sleep(box[0])
        return real(path, data, *args)

    monkeypatch.setattr(cache, "write_atomic", slow)
    return box


def test_a_foreground_read_returns_before_its_write_is_done(bucket, server, cdir, slow_disk):
    make_image(bucket)
    st, _ = storage.resolve(url_of())
    key = f"{IMG}/0/0/0/0/0/0"
    want = (bucket / key).read_bytes()
    path = mdir(cdir, server) / key
    t0 = time.perf_counter()
    assert st.read(key) == want
    took = time.perf_counter() - t0
    assert took < 0.3, took  # the write takes 0.6 s and is not waited for
    assert not path.exists()
    got = []
    t1 = time.perf_counter()
    reader = threading.Thread(target=lambda: got.append(st.read(key)))  # arrives during the write
    reader.start()
    reader.join(5)
    assert got == [want] and time.perf_counter() - t1 < 0.3
    assert server.gets == {key: 1}  # no second GET
    assert st.wait_writes(10)
    assert path.read_bytes() == want and server.gets == {key: 1}
    assert st.read(key) == want and server.gets == {key: 1}  # and now from disk


def test_foreground_reads_do_not_wait_for_a_fill_that_is_held_back_by_the_disk(
    bucket, server, cdir, slow_disk, monkeypatch
):
    root = bucket / "many.zarr"
    root.mkdir()
    for i in range(40):
        (root / f"c{i:04d}").write_bytes(os.urandom(16 * 1024))
    slow_disk[0] = 0.05
    st, key = storage.resolve("s3://bkt/many.zarr")
    st._nwriters = 1  # one slow writer: the backlog fills up at once
    st.write_limit = 48 * 1024  # three objects
    # the in-process engine: its fetched objects wait for the bounded writer pool (a child writes
    # its own files and has no such backlog)
    m = cache.start_mirror(st, key, None, connections=8, procs=0)
    t0 = time.perf_counter()
    wait_for(lambda: st._wbytes >= 32 * 1024, 10, "the backlog")
    assert st.peak_wbytes <= st.write_limit  # the fill alone never goes past the bound
    late = "many.zarr/c0039"  # the fill is nowhere near this one
    t1 = time.perf_counter()
    assert st.read(late) == (root / "c0039").read_bytes()
    assert time.perf_counter() - t1 < 0.5  # a foreground read is never held back by the backlog
    assert m.wait(60) and m.state == "done" and m.failed == 0
    assert st.wait_writes(10)
    assert tree(mdir(cdir, server) / "many.zarr") == tree(root)
    assert st.peak_wbytes <= st.write_limit + 16 * 1024, st.peak_wbytes  # plus the one read
    assert time.perf_counter() - t0 < 60
    assert st._wbytes == 0 and st._wjobs == 0


def test_the_md5_is_checked_in_the_writer_before_anything_is_committed(bucket, server, cdir):
    make_image(bucket)
    keys = source_keys(bucket, IMG + "/")
    server.corrupt = 1  # the first object the fill gets is damaged on the wire
    st, m = open_mirror(url_of())
    assert m.wait(30) and m.state == "done" and m.failed == 0
    assert st.wait_writes(5)
    assert sum(server.gets.values()) == len(keys) + 1  # refetched once, nothing else
    assert tree(mdir(cdir, server) / IMG) == tree(bucket / IMG)
    assert not [f for f in tree(cdir) if cache.TMP_MARK in f]


def test_a_fill_object_that_never_downloads_clean_is_not_committed(bucket, server, cdir):
    make_image(bucket)
    server.corrupt = 10**6
    st, m = open_mirror(url_of())
    assert m.wait(30)
    assert st.wait_writes(5)
    n = len(source_keys(bucket, IMG + "/"))
    assert m.failed == n and "bad download" in m.last_error
    files = tree(mdir(cdir, server))
    assert not [f for f in files if f.startswith(IMG + "/0/")]  # no object was committed
    assert not [f for f in tree(cdir) if cache.TMP_MARK in f]


def test_a_reader_takes_the_fill_fetch_in_flight_and_checks_it_itself(bucket, server, cdir):
    make_image(bucket)
    st, _ = storage.resolve(url_of())
    key = f"{IMG}/0/0/0/0/0/0"
    flight = st._join(key)[0]  # the fill's flight, as fetch_fill leaves it: bytes not checked yet
    body = (bucket / key).read_bytes()
    flight.data, flight.etag, flight.size, flight.verified = (
        body[:-1] + b"X",
        "0" * 32,
        len(body),
        False,
    )
    flight.event.set()
    server.reset_counters()
    assert st.read(key) == body  # the damaged bytes of the flight are not used: its own download
    assert server.gets == {key: 1}


# ---------------------------------------------------------------------------
# The fill does not wait for the listing


def planner_and_reset(url, monkeypatch, cdir, connections="1"):
    im = plain_image(url, monkeypatch)
    planner = fill.NGFFPlanner(im, root_key=IMG)
    _reset()
    monkeypatch.setenv("NGFF_CACHE_DIR", str(cdir))
    monkeypatch.setenv("NGFF_CACHE_FILL_CONNECTIONS", connections)
    return planner


def rank_key(planner, key):
    g = planner.group(key)
    return (9,) if g is None else planner.rank(g)


def test_the_fill_begins_before_the_listing_is_complete_and_in_the_planners_order(
    bucket, server, cdir, monkeypatch, engine
):
    make_image(bucket)
    monkeypatch.setattr(cache.Mirror, "GATE_TIMEOUT", 0.3)
    planner = planner_and_reset(url_of(), monkeypatch, cdir)
    planner.set_view(0, 2)
    server.reset_counters()
    server.list_delay = {IMG + "/": 0.0, IMG + "/0/": 0.1, IMG + "/1/": 1.5, IMG + "/2/": 1.5}
    t0 = time.monotonic()
    st, m = open_mirror(url_of(), planner, wait=False)
    assert m.wait(30) and m.state == "done" and m.failed == 0
    order = list(server.get_order)
    last_list = max(t for t, _prefix in server.list_times)
    assert last_list - t0 >= 1.4  # the listing of the two small levels really was slow
    assert server.get_times[0] < last_list - 0.5, (server.get_times[0] - t0, last_list - t0)
    early = [k for k, t in zip(order, server.get_times, strict=True) if t < last_list - 0.3]
    assert len(early) >= 30  # the whole of level 0 and the metadata went before the end
    assert all(planner.group(k) in (fill.META, (0, 0), (0, 1), (0, 2), (0, 3)) for k in early)
    ranks = [rank_key(planner, k) for k in order]
    assert ranks[:2] == [(0,), (0,)]  # the folder's metadata first
    # (a level's own metadata comes when it is listed; levels 1 and 2 are listed at the same
    # moment, so their relative order is not fixed, but level 0 is wholly first and in order)
    chunks = [(planner.group(k), r) for k, r in zip(order, ranks, strict=True) if r != (0,)]
    level0 = [r for g, r in chunks if g is not None and g[0] == 0]
    assert len(level0) == 32 and [r for _g, r in chunks[:32]] == level0 == sorted(level0)
    assert sorted(order) == source_keys(bucket, IMG + "/")  # everything, once
    assert m.listed_at is not None and m.first_fetch_at < m.listed_at
    assert tree(mdir(cdir, server) / IMG) == tree(bucket / IMG)


def test_a_key_not_listed_yet_is_not_absent(bucket, server, cdir, monkeypatch):
    make_image(bucket)
    planner = planner_and_reset(url_of(), monkeypatch, cdir, "2")
    server.list_delay = {IMG + "/": 0.0, IMG + "/0/": 0.0, IMG + "/1/": 0.0, IMG + "/2/": 1.5}
    st, m = open_mirror(url_of(), planner, wait=False)
    late = f"{IMG}/2/0/0/0/0/0"
    time.sleep(0.4)
    assert not m.wait_listed(0)  # level 2 is still being listed
    assert st.read(late) == (bucket / late).read_bytes()  # listed or not, it is there
    assert st.exists(late)
    assert st.read(f"{IMG}/2/0/9/9/9/9") is None  # really absent: S3 says so
    assert m.wait_listed(15) and m.wait(30) and m.state == "done"
    server.reset_counters()
    assert st.read(f"{IMG}/2/0/9/9/9/9") is None and not st.exists(f"{IMG}/2/0/9/9/9/9")
    assert server.requests == []  # a complete manifest answers on its own


def test_a_warm_open_starts_from_the_persisted_manifest_while_a_fresh_listing_runs(
    bucket, server, cdir, monkeypatch, engine
):
    make_image(bucket)
    _st, m = open_mirror(url_of())
    assert m.wait(30) and m.state == "done"
    m.stop()
    gone = [k for k in source_keys(bucket, IMG + "/0/") if k.endswith("/0/0/0")][:6]
    assert gone
    for k in gone:
        os.unlink(mdir(cdir, server) / k)
    settle_evict()
    _reset()
    server.reset_counters()
    server.list_delay = 1.2
    t0 = time.monotonic()
    _st2, m2 = open_mirror(url_of(), wait=False)
    wait_for(lambda: len(server.get_order) >= len(gone), 5, "the fill from the persisted manifest")
    assert time.monotonic() - t0 < 1.0  # well before the (slow) listing is done
    assert not m2.wait_listed(0)
    assert m2.wait(30) and m2.state == "done" and m2.failed == 0
    assert sorted(server.get_order) == sorted(gone)  # exactly what was missing
    assert min(server.get_times) < max(t for t, _p in server.list_times)
    assert tree(mdir(cdir, server) / IMG) == tree(bucket / IMG)


def warm_then_add_a_key(bucket, server, cdir, fresh_process):
    """A store filled and listed once, then a key added upstream: the state of a warm open (the
    manifest is on disk, and in memory too unless fresh_process). Returns the new key."""
    make_image(bucket)
    _st, m = open_mirror(url_of())
    assert m.wait(30) and m.state == "done"
    m.stop()
    settle_evict()
    new = f"{IMG}/0/0/0/0/0/9"
    assert new not in source_keys(bucket, IMG + "/")
    (bucket / new).write_bytes(NEW_BYTES)
    if fresh_process:
        _reset()
    server.reset_counters()
    return new


NEW_BYTES = b"added upstream"


@pytest.mark.parametrize("fresh_process", [True, False])
def test_a_key_added_upstream_is_read_while_a_warm_open_is_still_listing(
    bucket, server, cdir, fresh_process, engine
):
    new = warm_then_add_a_key(bucket, server, cdir, fresh_process)
    server.list_delay = 1.2
    st, m = open_mirror(url_of(), wait=False)
    wait_for(lambda: st._roots[IMG].manifest is not None, 5, "the old manifest")
    assert not m.wait_listed(0)  # the fresh listing is still running
    assert st.read(new) == NEW_BYTES  # not in the old listing, so S3 has the say
    assert st.read_range(new, 2, 4) == NEW_BYTES[2:6]
    assert st.read_suffix(new, 3) == NEW_BYTES[-3:]
    assert st.exists(new)
    assert new in st.list(f"{IMG}/0/0/0/0/0/")
    assert server.gets.get(new, 0) >= 1 and server.ranges.get(new, 0) >= 1
    other = f"{IMG}/0/0/0/0/0/0"  # a key the old listing had still comes from the cache
    assert st.read(other) == (bucket / other).read_bytes()
    assert m.wait_listed(15) and m.wait(30) and m.state == "done" and m.failed == 0
    assert tree(mdir(cdir, server) / IMG) == tree(bucket / IMG)
    server.reset_counters()
    assert st.read(new) == NEW_BYTES and server.gets == {}  # now cached, listed, complete


@pytest.mark.parametrize("fresh_process", [True, False])
def test_a_failed_listing_never_leaves_the_old_manifest_saying_absent(
    bucket, server, cdir, monkeypatch, fresh_process, engine
):
    new = warm_then_add_a_key(bucket, server, cdir, fresh_process)

    def failing(self, *args, **kwargs):
        raise StorageError("simulated listing failure")

    with monkeypatch.context() as mp:
        if engine == "inproc":
            mp.setattr(s3.S3Client, "list_pages", failing)
        else:  # the listing runs in a child: the server fails it (three tries per task)
            server.fail_503 = 10_000
        st, m = open_mirror(url_of(), wait=False)
        assert m.wait(15) and m.state == "failed"
        assert "simulated" in str(m.error) or "server error" in str(m.error), m.error
        server.fail_503 = 0
    assert st.read(new) == NEW_BYTES
    assert st.read_range(new, 0, 5) == NEW_BYTES[:5]
    assert st.read_suffix(new, 3) == NEW_BYTES[-3:]
    assert st.exists(new)
    assert new in st.list(f"{IMG}/0/0/0/0/0/")
    assert server.gets.get(new, 0) >= 1
    missing = f"{IMG}/0/9/9/9/9/9"
    server.reset_counters()
    assert st.read(missing) is None and not st.exists(missing)
    assert server.requests  # asked S3: a manifest that is not a finished listing never answers


class SeriesPlanner:
    """Knows the arrays of a store whose levels sit below a series folder (0/0, 0/1, 0/2)."""

    def __init__(self, root):
        self.root = root

    def group(self, key):
        return None

    def rank(self, group):
        return (0,)

    def subscribe(self, callback):
        pass

    def list_prefixes(self):
        return [f"{self.root}/0/{k}" for k in range(3)]


def test_a_series_folder_above_the_arrays_is_listed_with_the_delimiter_only(
    bucket, server, cdir, engine
):
    root = bucket / "series.zarr"
    group_v2(str(root), {"multiscales": []})
    group_v2(str(root / "0"), {})
    for k in range(3):
        raw_v2(str(root / "0" / str(k)), np.full((2, 2), k + 1, "u2"), (1, 1))
    want = source_keys(bucket, "series.zarr/")
    st, m = open_mirror("s3://bkt/series.zarr", SeriesPlanner("series.zarr"), wait=False)
    assert m.wait(30) and m.state == "done" and m.failed == 0
    listed = {}
    for _method, path in server.requests:
        query = dict(parse_qsl(path.partition("?")[2], keep_blank_values=True))
        if "list-type" in query:
            listed.setdefault(query["prefix"], []).append(query.get("delimiter", ""))
    assert set(listed) == {
        "series.zarr/",
        "series.zarr/0/",
        *(f"series.zarr/0/{k}/" for k in range(3)),
    }
    assert listed["series.zarr/0/"] == ["/"]  # no flat listing of the folder above the arrays
    assert tree(mdir(cdir, server) / "series.zarr") == tree(root)
    assert m.progress().objects_total == len(want)  # every key once


def test_without_a_planner_the_whole_root_is_listed_as_one_and_still_streams(
    bucket, server, cdir, monkeypatch, engine
):
    make_image(bucket)
    server.max_page = 9
    server.list_delay = 0.15
    monkeypatch.setenv("NGFF_CACHE_FILL_CONNECTIONS", "2")
    t0 = time.monotonic()
    st, m = open_mirror(url_of(), wait=False)
    assert m.wait(30) and m.state == "done" and m.failed == 0
    pages = [t for t, _p in server.list_times]
    assert len(pages) >= 5
    assert server.get_times[0] < pages[-1]  # fetching began before the last page
    assert tree(mdir(cdir, server) / IMG) == tree(bucket / IMG)
    assert time.monotonic() - t0 < 30
