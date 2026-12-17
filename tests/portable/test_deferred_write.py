"""The foreground miss path (T15): the bytes go to the reader after the Content-Length check, and
the MD5 and the file write wait in a bounded buffer for the viewer to be idle. Also: eviction
(a walk of the whole shared folder) never runs on the caller of open, resolve or start_mirror.

Every test uses the local S3 stand-in (tests/portable/s3standin.py) and has a wall-clock bound on
anything that waits.
"""

import os
import threading
import time

import pytest
from cachekit import BUCKET, _reset
from cxngff import cache, storage
from cxngff.ngff import open_image
from test_cache import IMG, fill_store, make_image, mdir, open_mirror, source_keys, url_of, wait_for

pytestmark = pytest.mark.usefixtures("isolated")  # conftest.py: fake AWS keys, no cache variables


def chunk_keys(bucket, n=8, name=IMG):
    return [k for k in source_keys(bucket, f"{name}/0/") if "/.z" not in k][:n]


def busy_store():
    """The mirror store of the image, with the viewer 'reading' (a read in progress that does not
    end until the test says so)."""
    st, _key = storage.resolve(url_of())
    st._enter_fg()
    return st


# ---------------------------------------------------------------------------
# Deferred MD5 and write


def test_a_miss_is_written_only_after_the_viewer_has_been_idle_for_the_hold_off(
    bucket, server, cdir, monkeypatch
):
    make_image(bucket)
    monkeypatch.setattr(cache, "FILL_HOLD_OFF", 0.4)
    st = busy_store()
    k = chunk_keys(bucket)[0]
    assert st.read(k) == (bucket / k).read_bytes()  # the reader has its bytes at once
    assert server.gets[k] == 1
    time.sleep(0.3)  # a read is still in progress (the viewer's): nothing is written
    assert not (mdir(cdir, server) / k).exists() and st._wjobs == 1
    t0 = time.monotonic()
    st._leave_fg()  # the viewer is idle from now on
    time.sleep(0.2)  # inside the hold-off: still nothing
    assert not (mdir(cdir, server) / k).exists()
    assert st.wait_writes(5)
    assert time.monotonic() - t0 >= 0.4 - 0.02  # not before the hold-off
    assert (mdir(cdir, server) / k).read_bytes() == (bucket / k).read_bytes()
    assert st.read(k) == (bucket / k).read_bytes() and server.gets[k] == 1  # now a hit


def test_a_viewer_that_reads_again_holds_the_writes_back_again(bucket, server, cdir, monkeypatch):
    make_image(bucket)
    monkeypatch.setattr(cache, "FILL_HOLD_OFF", 0.05)
    st = busy_store()
    ks = chunk_keys(bucket, 3)
    for k in ks:
        st.read(k)
    st._leave_fg()
    assert st.wait_writes(5)
    assert all((mdir(cdir, server) / k).exists() for k in ks)
    st._enter_fg()  # busy again
    k2 = chunk_keys(bucket, 4)[3]
    st.read(k2)
    time.sleep(0.3)
    assert not (mdir(cdir, server) / k2).exists()
    st._leave_fg()
    assert st.wait_writes(5) and (mdir(cdir, server) / k2).exists()


def test_the_md5_never_runs_on_the_reading_thread(bucket, server, cdir, monkeypatch):
    make_image(bucket)
    callers = []
    real = cache.hashlib

    class Spy:
        @staticmethod
        def md5(data=b""):
            callers.append(threading.current_thread().name)
            return real.md5(data)

        def __getattr__(self, name):
            return getattr(real, name)

    monkeypatch.setattr(cache, "hashlib", Spy())
    st, _key = storage.resolve(url_of())
    for k in chunk_keys(bucket, 6):
        assert st.read(k) == (bucket / k).read_bytes()
    assert callers == [] or all(n.startswith("ngff-write") for n in callers), callers
    assert st.wait_writes(5)
    assert len(callers) == 6 and all(n.startswith("ngff-write") for n in callers), callers


def test_the_buffer_is_bounded_and_an_overflowing_write_is_dropped(
    bucket, server, cdir, monkeypatch
):
    make_image(bucket)
    st = busy_store()
    ks = chunk_keys(bucket, 8)
    st.defer_limit = int(2.5 * max(len((bucket / k).read_bytes()) for k in ks))
    for k in ks:
        assert st.read(k) == (bucket / k).read_bytes()  # every reader gets its bytes
        assert st._dbytes <= st.defer_limit
    queued = st._wjobs
    assert 1 <= queued <= 3 and st.dropped_writes == len(ks) - queued
    assert not st._inflight or len(st._inflight) == queued  # a dropped write leaves no entry
    st._leave_fg()
    assert st.wait_writes(5) and st._dbytes == 0 and not st._inflight
    written = [k for k in ks if (mdir(cdir, server) / k).exists()]
    assert len(written) == queued
    # the fill fetches what was dropped, and the folder ends equal to the source
    m = cache.start_mirror(st, IMG)
    assert m.wait(30) and m.state == "done" and m.failed == 0
    for k in ks:
        assert (mdir(cdir, server) / k).read_bytes() == (bucket / k).read_bytes()


def test_the_defer_buffer_setting():
    assert cache.defer_bytes({}) == 512 * 1024 * 1024
    assert cache.defer_bytes({"NGFF_CACHE_DEFER_MB": "64"}) == 64 * 1024 * 1024
    assert cache.defer_bytes({"NGFF_CACHE_DEFER_MB": "0.5"}) == 512 * 1024
    assert cache.defer_bytes({"NGFF_CACHE_DEFER_MB": "junk"}) == 512 * 1024 * 1024
    assert cache.defer_bytes({"NGFF_CACHE_DEFER_MB": "-1"}) == 512 * 1024 * 1024


def test_a_second_reader_takes_the_bytes_waiting_to_be_written_and_checks_them_once(
    bucket, server, cdir
):
    make_image(bucket)
    st = busy_store()
    k = chunk_keys(bucket)[0]
    want = (bucket / k).read_bytes()
    assert st.read(k) == want
    flight = next(iter(st._inflight.values()))
    assert flight.verified is False  # the first reader did not check the MD5
    assert st.read(k) == want  # the bytes in flight: no second GET
    assert server.gets[k] == 1
    assert flight.verified is True  # the second one did, once
    st._leave_fg()
    assert st.wait_writes(5) and (mdir(cdir, server) / k).read_bytes() == want


def test_a_second_reader_never_gets_a_body_that_fails_the_md5(bucket, server, cdir):
    make_image(bucket)
    st = busy_store()
    k = chunk_keys(bucket)[0]
    want = (bucket / k).read_bytes()
    server.corrupt = 1
    assert st.read(k) != want  # the first reader's body is what the wire gave
    assert st.read(k) == want  # the second one checks it, finds it bad, and fetches again
    assert server.gets[k] == 2
    st._leave_fg()
    assert st.wait_writes(5)
    assert st.rejected_bodies == 1 and not (mdir(cdir, server) / k).exists()  # not committed


def test_a_cache_file_that_vanished_is_a_miss_and_a_read_only_cache_writes_nothing(
    bucket, server, cdir
):
    make_image(bucket)
    fill_store(bucket, server, IMG)
    st, _key = storage.resolve(url_of())
    k = chunk_keys(bucket)[0]
    os.unlink(mdir(cdir, server) / k)
    server.reset_counters()
    assert st.read(k) == (bucket / k).read_bytes() and server.gets == {k: 1}
    assert st.wait_writes(5) and (mdir(cdir, server) / k).exists()
    os.unlink(mdir(cdir, server) / k)
    os.chmod(cdir, 0o555)  # the cache folder is read-only for this user
    try:
        _reset()
        ro, _key = storage.resolve(url_of())
        assert ro.readonly
        server.reset_counters()
        assert ro.read(k) == (bucket / k).read_bytes() and server.gets == {k: 1}
        assert ro._wjobs == 0 and not ro._inflight
        assert not (mdir(cdir, server) / k).exists()  # a miss, and nothing is written
    finally:
        os.chmod(cdir, 0o2770)


# ---------------------------------------------------------------------------
# Eviction stays off the caller's thread (the walk runs in a child process; these two tests pin
# the thread fallback with NGFF_CACHE_FILL_PROCS=0, the child cases are below and in
# test_parent_quiet.py)


class HeldWalk:
    """A _walk_files that blocks on an Event (a slow walk of a big cache) and records which
    threads called it. A watchdog releases it after `limit` seconds so that a test that finds
    the walk on its own thread fails instead of hanging."""

    def __init__(self, monkeypatch, limit=3.0):
        self.real = cache._walk_files
        self.threads = []
        self.entered = threading.Event()
        self.release = threading.Event()
        self.limit = limit
        monkeypatch.setattr(cache, "_walk_files", self)
        self.watchdog = threading.Timer(limit, self.release.set)
        self.watchdog.daemon = True

    def arm(self):
        self.watchdog.start()

    def __call__(self, top):
        self.threads.append(threading.current_thread())
        self.entered.set()
        self.release.wait(30)
        return self.real(top)

    def done(self):
        self.watchdog.cancel()
        self.release.set()


def test_open_resolve_and_start_mirror_return_while_an_eviction_walk_is_held(
    bucket, server, cdir, monkeypatch
):
    monkeypatch.setenv("NGFF_CACHE_FILL_PROCS", "0")  # no child: the walk is on a thread
    make_image(bucket, "a.zarr")
    make_image(bucket, "b.zarr")
    fill_store(bucket, server, "a.zarr")  # the cache now has book-keeping to walk
    os.unlink(cdir / cache.BOOK / "evicted")  # the next mirror start is due a walk
    _reset()
    walk = HeldWalk(monkeypatch)
    me = threading.current_thread()
    walk.arm()
    try:
        t0 = time.monotonic()
        st, key = storage.resolve(url_of("b.zarr"))
        m = cache.start_mirror(st, key)
        assert walk.entered.wait(10), "no eviction walk started"  # it is held now
        im = open_image(url_of("b.zarr"))
        assert im.read_block(0, 0, 0, (0, 0, 0), (8, 8, 4), (1, 1, 1)).shape == (4, 8, 8)
        key_b = chunk_keys(bucket, 1, "b.zarr")[0]
        assert st.read(key_b) == (bucket / key_b).read_bytes()
        assert m.wait_listed(10)  # the listing does not wait for the walk either
        assert not walk.release.is_set(), "the watchdog had to release the walk"
        assert time.monotonic() - t0 < walk.limit - 0.5
        t1 = time.monotonic()
        m.stop()
        assert time.monotonic() - t1 < 2.5  # stop() does not wait for the walk
    finally:
        walk.done()
    assert walk.threads and all(t is not me for t in walk.threads), walk.threads
    assert all(t.name.startswith(("ngff-evict", "ngff-mirror")) for t in walk.threads)


def test_eviction_never_runs_on_the_main_thread(bucket, server, cdir, monkeypatch):
    monkeypatch.setenv("NGFF_CACHE_FILL_PROCS", "0")  # no child: the walk is on a thread
    make_image(bucket, "a.zarr")
    make_image(bucket, "b.zarr")
    fill_store(bucket, server, "a.zarr")
    os.unlink(cdir / cache.BOOK / "evicted")
    _reset()
    seen = []
    real_evict = cache.evict

    def spy(*args, **kwargs):
        seen.append(threading.current_thread())
        return real_evict(*args, **kwargs)

    monkeypatch.setattr(cache, "evict", spy)
    _st, m = open_mirror(url_of("b.zarr"))
    assert m.wait(30) and m.state == "done"
    wait_for(lambda: not any(t.name == "ngff-evict" for t in threading.enumerate()), 10, "evict")
    assert len(seen) >= 2  # at the start of the mirror and when its fill ended
    assert all(t is not threading.main_thread() and t.daemon for t in seen), seen
    assert {t.name for t in seen} <= {"ngff-evict", "ngff-mirror"}
    assert m.evicted is not None


# ---------------------------------------------------------------------------
# The walk in a child process


def hold_the_next_sweep(cdir, server):
    """Make the walk of a sweep block until the test says so: a store's book-keeping whose
    manifest.json is a FIFO, which the walk opens first (and blocks on, with no writer). Returns
    a function that lets every sweep go (it writes an empty document to the FIFO until no sweep
    is left)."""
    book = cdir / cache.BOOK / "stores" / cache.host_dir(server.endpoint) / BUCKET / "held"
    book.mkdir(parents=True)
    fifo = book / "manifest.json"
    os.mkfifo(fifo)

    def release():
        end = time.monotonic() + 20
        while time.monotonic() < end:
            with cache._registry_lock:
                left = bool(cache._sweeps)
            if not left and not any(t.name == "ngff-evict" for t in threading.enumerate()):
                return
            try:
                fd = os.open(fifo, os.O_WRONLY | os.O_NONBLOCK)
            except OSError:  # no reader yet
                time.sleep(0.02)
                continue
            os.write(fd, b"{}")
            os.close(fd)
            time.sleep(0.05)

    return release


def running_sweeps():
    with cache._registry_lock:
        return list(cache._sweeps)


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="needs a FIFO to hold the child")
def test_open_resolve_and_start_mirror_return_while_an_eviction_child_is_walking(
    bucket, server, cdir, monkeypatch
):
    make_image(bucket, "a.zarr")
    make_image(bucket, "b.zarr")
    fill_store(bucket, server, "a.zarr")
    os.unlink(cdir / cache.BOOK / "evicted")  # the next mirror start is due a walk
    release = hold_the_next_sweep(cdir, server)
    _reset()
    try:
        t0 = time.monotonic()
        st, key = storage.resolve(url_of("b.zarr"))
        m = cache.start_mirror(st, key)
        wait_for(running_sweeps, 10, "the eviction child")  # it is held now
        sweep = running_sweeps()[0]
        assert sweep.proc.pid != os.getpid() and sweep.proc.poll() is None
        im = open_image(url_of("b.zarr"))
        assert im.read_block(0, 0, 0, (0, 0, 0), (8, 8, 4), (1, 1, 1)).shape == (4, 8, 8)
        key_b = chunk_keys(bucket, 1, "b.zarr")[0]
        assert st.read(key_b) == (bucket / key_b).read_bytes()
        assert m.wait_listed(10)  # the listing does not wait for the walk either
        assert time.monotonic() - t0 < 8
        assert running_sweeps(), "the walk ended on its own"
        t1 = time.monotonic()
        m.stop()
        assert time.monotonic() - t1 < 2.5  # stop() does not wait for the walk
    finally:
        release()
    wait_for(lambda: m.evicted is not None, 10, "the report of the sweep")
    assert "seconds" in m.evicted and not m.evicted.get("cancelled")


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="needs a FIFO to hold the child")
def test_the_end_of_fill_sweep_holds_neither_done_nor_stop(bucket, server, cdir, monkeypatch):
    """The 'mirror complete' line and its rate come from finished_at and wait_fill(); stop() runs
    on the main thread at app quit: none of them waits for the walk that follows the fill."""
    make_image(bucket, "a.zarr")
    make_image(bucket, "b.zarr")
    fill_store(bucket, server, "a.zarr")  # the cache now has book-keeping to walk
    release = hold_the_next_sweep(cdir, server)
    _reset()
    try:
        _st, m = open_mirror(url_of("b.zarr"))
        assert m.wait_fill(10), "the end of the fill waited for the sweep"
        assert m.state == "done" and m.fetched_objects > 0 and m.seconds < 10
        wait_for(running_sweeps, 10, "the sweep at the end of the fill")  # it is held now
        assert m.evicted is None and not m.wait(0.2)  # the mirror is over when the sweep is
        t1 = time.monotonic()
        m.stop()
        assert time.monotonic() - t1 < 1.0, "stop() waited for the sweep"
        assert m.state == "done" and running_sweeps()
    finally:
        release()
    wait_for(lambda: m.evicted is not None, 10, "the report of the sweep")


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="needs a FIFO to hold the child")
def test_a_root_opened_while_the_sweep_starts_follows_the_header_line(tmp_path, monkeypatch):
    """The child parses its first line as the header: an "A" line (a root opened meanwhile) may
    not come before it. The open happens exactly between the sweep's registration and the write
    of its header."""
    record = tmp_path / "stdin.txt"
    fake = tmp_path / "fake-python"
    fake.write_text(f"#!/bin/sh\nhead -n 2 > {record}\n")
    fake.chmod(0o755)
    monkeypatch.setattr(cache, "_fill_python", lambda: str(fake))
    key = (str(tmp_path / "c"), "host", "bkt", "root")
    real_json = cache.json
    opened = []

    class Json:
        def __getattr__(self, name):
            return getattr(real_json, name)

        def dumps(self, obj, *a, **k):
            if isinstance(obj, dict) and "cache_root" in obj and not opened:
                t = threading.Thread(target=cache._open_add, args=(key,))
                t.start()  # the sweep is in _sweeps now, its header is not written yet
                t.join(10)
                opened.append(t)
            return real_json.dumps(obj, *a, **k)

    monkeypatch.setattr(cache, "json", Json())
    try:
        assert cache._Sweep(str(tmp_path / "c"), 10**12, 14.0).run() is None  # no hello
    finally:
        cache._open_remove(key)
    assert opened
    first, second = record.read_text().splitlines()
    assert "cache_root" in real_json.loads(first), first
    assert second.startswith("A ") and real_json.loads(second[2:]) == list(key), second


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="needs a FIFO to hold the child")
def test_the_walk_of_the_eviction_child_is_not_run_by_this_process(
    bucket, server, cdir, monkeypatch
):
    make_image(bucket, "a.zarr")
    make_image(bucket, "b.zarr")
    fill_store(bucket, server, "a.zarr")
    os.unlink(cdir / cache.BOOK / "evicted")
    _reset()
    seen = []
    real_evict, real_sweep = cache.evict, cache.run_sweep

    def spy(real):
        def inner(*args, **kwargs):
            seen.append(threading.current_thread())
            return real(*args, **kwargs)

        return inner

    monkeypatch.setattr(cache, "evict", spy(real_evict))
    monkeypatch.setattr(cache, "run_sweep", spy(real_sweep))
    _st, m = open_mirror(url_of("b.zarr"))
    assert m.wait(30) and m.state == "done"
    wait_for(lambda: not any(t.name == "ngff-evict" for t in threading.enumerate()), 10, "evict")
    assert seen == []  # not one walk (or recorded sweep) in this process: the children did them
    assert m.evicted is not None and "seconds" in m.evicted and m.evicted["stores"] == []


# ---------------------------------------------------------------------------
# The log line for a foreground body that failed its MD5


class _Session:
    """What open._MirrorWatch asks of a ChimeraX session: a logger, ui.thread_safe, triggers."""

    def __init__(self):
        self.lines = []
        outer = self

        class Logger:
            def info(self, text):
                outer.lines.append(("info", text))

            def warning(self, text):
                outer.lines.append(("warning", text))

        class UI:
            def thread_safe(self, fn, *args):
                fn(*args)

        class Triggers:
            def add_handler(self, *a):
                return object()

            def remove_handler(self, h):
                pass

        self.logger, self.ui, self.triggers = Logger(), UI(), Triggers()


def test_a_body_that_failed_its_md5_at_write_time_is_logged_once(bucket, server, cdir):
    from cxngff import open as ngff_open

    make_image(bucket)
    st = busy_store()
    k = chunk_keys(bucket)[0]
    server.corrupt = 1
    st.read(k)
    st.read(k)  # the second reader checks the body in flight and finds it bad
    st._leave_fg()
    assert st.wait_writes(5) and st.rejected_bodies == 1
    _st, m = open_mirror(url_of())
    assert m.wait(30) and m.state == "done"
    session = _Session()
    ngff_open._MirrorWatch(session, m, [], "img")
    wait_for(lambda: any("mirror" in t for _lvl, t in session.lines[1:]), 10, "the log")
    time.sleep(0.2)
    rejected = [t for lvl, t in session.lines if "MD5" in t]
    assert len(rejected) == 1 and rejected[0].startswith("img: 1 objects"), session.lines
    text = rejected[0]
    assert "TESTSECRET" not in text and k not in text and "Authorization" not in text
    m.stop()
