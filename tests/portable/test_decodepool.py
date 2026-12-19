"""The decode pool (src/decodepool.py): the parent's side of process decode.

Against a zarr v2 store written here (uint16, 2 time points, 2 channels, several chunks, one
chunk absent, one whole time point and channel absent), with real decodeworker.py children:
  - 8 blocks read from 4 threads at once equal the in-process read_block and value_counts, as
    do the report and the triple; no ngffdec_<pid>_* name is left after a read or after close();
  - a block of absent chunks is not complete and has no triple;
  - a killed child fails its own job with PoolUnavailable and the other child keeps serving;
    3 failures close the pool; a failed job is PoolUnavailable and the child serves on;
  - too little /dev/shm space, or a pool not started, is PoolUnavailable and not a failure;
  - start() removes ngffdec_<deadpid>_<n> and nothing else;
  - close() ends every child within 3 s, twice in a row too.
"""

import mmap
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from cxngff import decodepool, stats
from cxngff.decodepool import DecodePool, PoolUnavailable
from cxngff.ngff import open_image
from test_ngff import flat_scales, make_store

SHM = "/dev/shm"
BINS = 10000
SIZE = (16, 16, 8)
pytestmark = pytest.mark.skipif(not os.path.isdir(SHM), reason="needs /dev/shm")


def mine():
    """The ngffdec_<this pid>_* names in /dev/shm."""
    prefix = f"ngffdec_{os.getpid()}_"
    return sorted(n for n in os.listdir(SHM) if n.startswith(prefix))


@pytest.fixture(scope="module")
def store(tmp_path_factory):
    root = str(tmp_path_factory.mktemp("pool") / "pool.ome.zarr")
    rng = np.random.default_rng(5)
    data = rng.integers(0, 3000, (2, 2, 8, 16, 16)).astype("u2")
    make_store(root, data, ["0"], flat_scales(1), chunks=(1, 1, 4, 8, 8))
    level = Path(root) / "0"
    (level / "0" / "0" / "1" / "1" / "0").unlink()  # one chunk absent among others
    for p in (level / "1" / "1").rglob("*"):  # t=1, c=1: every chunk absent
        if p.is_file():
            p.unlink()
    return root


@pytest.fixture
def pools():
    made = []

    def make(n, root, **kw):
        pool = DecodePool(n, python=sys.executable, **kw)
        made.append(pool)
        pool.start(root, None)
        end = time.monotonic() + 30
        while pool._live < n:
            assert time.monotonic() < end and not pool.closed, "the children did not start"
            time.sleep(0.01)
        return pool

    yield make
    for pool in made:
        pool.close()


def grid(t=0, c=0, vmax=4095, level=0):
    return SimpleNamespace(level=level, t=t, c=c, vmax=vmax, value_type=np.dtype(np.uint16))


def want_block(root, g, step=(1, 1, 1)):
    report = {}
    m = open_image(root).read_block(
        g.level, g.t, g.c, (0, 0, 0), SIZE, step, background=True, report=report, vmax=g.vmax
    )
    return m, report


def check_equal(root, g, got, step=(1, 1, 1)):
    m, complete, triple, read_s, hist_s = got
    want, report = want_block(root, g, step)
    assert m.dtype == want.dtype and m.shape == want.shape
    np.testing.assert_array_equal(m, want)
    assert complete is True and read_s > 0 and hist_s > 0
    mn, mx, counts = stats.value_counts(want, BINS)
    assert (triple[0], triple[1]) == (mn, mx)
    np.testing.assert_array_equal(triple[2], counts)
    assert triple[2].flags.owndata and triple[2].dtype == np.float64
    return report


def test_eight_blocks_from_four_threads_equal_the_in_process_read(store, pools):
    pool = pools(2, store)
    jobs = [
        (0, 0, 4095, (1, 1, 1)),
        (0, 0, None, (2, 2, 2)),
        (1, 0, 4095, (1, 1, 1)),
        (1, 0, None, (2, 2, 2)),
        (0, 1, 4095, (1, 1, 1)),
        (0, 1, None, (2, 2, 2)),
        (0, 0, 4095, (2, 1, 1)),
        (1, 0, 4095, (2, 1, 1)),
    ]  # (0, 0) has the absent chunk
    results, errors = {}, []
    todo = iter(enumerate(jobs))
    lock = threading.Lock()

    def worker():
        while True:
            with lock:
                item = next(todo, None)
            if item is None:
                return
            i, (t, c, vmax, step) = item
            try:
                report = {}
                results[i] = (
                    pool.read(grid(t, c, vmax), (0, 0, 0), SIZE, step, None, report),
                    report,
                )
            except Exception as e:  # reported below
                errors.append(e)

    threads = [threading.Thread(target=worker) for _ in range(4)]
    for th in threads:
        th.start()
    for th in threads:
        th.join(60)
    assert not errors and len(results) == 8
    for i, (t, c, vmax, step) in enumerate(jobs):
        got, report = results[i]
        want_report = check_equal(store, grid(t, c, vmax), got, step)
        assert report == want_report
    assert mine() == []
    assert pool.failures == 0 and not pool.closed


def test_no_segment_is_left_after_each_read_and_out_is_returned(store, pools):
    pool = pools(1, store)
    for t in (0, 1):
        g = grid(t, 0)
        out = np.empty((8, 16, 16), np.uint8)
        got = pool.read(g, (0, 0, 0), SIZE, (1, 1, 1), out)
        assert got[0] is out  # the copy goes into the caller's array
        check_equal(store, g, got)
        assert mine() == []
    assert pool._segments == {}


def test_the_parent_reads_a_segment_without_mapping_it(store, pools, monkeypatch):
    """mmap and munmap of a 450 MB segment hold the interpreter lock for up to 90 ms while other
    threads fault pages in (the probe's worst lateness 34 to 77 ms): the parent preads it."""
    pool = pools(1, store)  # the child maps its own segment (another process)

    def no_mmap(*args, **kw):
        raise AssertionError("the parent mapped a segment")

    monkeypatch.setattr(mmap, "mmap", no_mmap)
    assert not hasattr(decodepool, "mmap")
    for out in (None, np.empty((8, 16, 16), np.uint8)):
        g = grid(0, 0)
        check_equal(store, g, pool.read(g, (0, 0, 0), SIZE, (1, 1, 1), out))
    assert mine() == [] and pool._segments == {}


def test_an_out_that_is_not_a_plain_buffer_of_the_block_is_filled_all_the_same(store, pools):
    pool = pools(1, store)
    g = grid(0, 0)
    wide = np.zeros((8, 16, 32), np.uint8)
    out = wide[:, :, ::2]  # not contiguous
    got = pool.read(g, (0, 0, 0), SIZE, (1, 1, 1), out)
    assert got[0] is out
    check_equal(store, g, got)


def test_a_block_of_absent_chunks_is_not_complete(store, pools):
    pool = pools(1, store)
    report = {}
    m, complete, triple, read_s, hist_s = pool.read(
        grid(1, 1), (0, 0, 0), SIZE, (1, 1, 1), None, report
    )
    assert complete is False and triple is None and hist_s == 0.0 and read_s > 0
    assert m.shape == (8, 16, 16) and m.dtype == np.uint8
    assert report == {"chunks": 8, "missing": 8, "bytes": 0}
    assert mine() == []


def test_a_failed_job_is_pool_unavailable_and_the_child_serves_on(store, pools):
    pool = pools(1, store)
    with pytest.raises(PoolUnavailable, match="decode process"):
        pool.read(grid(level=7), (0, 0, 0), SIZE, (1, 1, 1))
    assert pool.failures == 1 and not pool.closed and mine() == []
    check_equal(store, grid(), pool.read(grid(), (0, 0, 0), SIZE, (1, 1, 1)))


def stopped_with_jobs(pool, reads):
    """SIGSTOP every child, start the reads on threads and wait until each child holds one."""
    kids = list(pool.children)
    for c in kids:
        c.proc.send_signal(signal.SIGSTOP)
    outcome = [None] * len(reads)

    def run(i, args):
        try:
            outcome[i] = pool.read(*args)
        except PoolUnavailable as e:
            outcome[i] = e

    threads = [threading.Thread(target=run, args=(i, a)) for i, a in enumerate(reads)]
    for th in threads:
        th.start()
    end = time.monotonic() + 20
    while sum(c.job is not None for c in kids) < len(reads):
        assert time.monotonic() < end, "the jobs were not handed out"
        time.sleep(0.005)
    return kids, threads, outcome


def test_a_killed_child_fails_its_job_and_the_other_keeps_serving(store, pools):
    pool = pools(2, store)
    args = (grid(), (0, 0, 0), SIZE, (1, 1, 1))
    kids, threads, outcome = stopped_with_jobs(pool, [args, args])
    victim, survivor = kids
    victim.proc.kill()
    end = time.monotonic() + 10
    while sum(o is not None for o in outcome) < 1:
        assert time.monotonic() < end
        time.sleep(0.005)
    assert sum(isinstance(o, PoolUnavailable) for o in outcome) == 1
    survivor.proc.send_signal(signal.SIGCONT)
    for th in threads:
        th.join(20)
    assert sum(isinstance(o, PoolUnavailable) for o in outcome) == 1
    ok = [o for o in outcome if not isinstance(o, PoolUnavailable)]
    assert len(ok) == 1
    check_equal(store, grid(), ok[0])
    assert pool.failures == 1 and not pool.closed and pool.ready
    check_equal(store, grid(0, 1), pool.read(grid(0, 1), (0, 0, 0), SIZE, (1, 1, 1)))
    assert mine() == []


def test_three_failures_close_the_pool(store, pools):
    pool = pools(3, store)
    args = (grid(), (0, 0, 0), SIZE, (1, 1, 1))
    kids, threads, outcome = stopped_with_jobs(pool, [args] * 3)
    for c in kids:
        c.proc.kill()
    for th in threads:
        th.join(20)
    assert all(isinstance(o, PoolUnavailable) for o in outcome)
    assert pool.closed and not pool.ready and pool.failures >= 3
    with pytest.raises(PoolUnavailable):
        pool.read(*args)
    assert all(c.proc.wait(5) is not None for c in kids)
    assert mine() == []


def test_low_space_and_a_pool_not_started_are_not_failures(store, pools, monkeypatch):
    args = (grid(), (0, 0, 0), SIZE, (1, 1, 1))
    cold = DecodePool(1, python=sys.executable)
    with pytest.raises(PoolUnavailable):
        cold.read(*args)
    assert cold.failures == 0 and not cold.closed
    pool = pools(1, store)
    need = 8 * 16 * 16 + BINS * 8
    seen = []

    def small(path):
        seen.append(path)
        return SimpleNamespace(f_bavail=2 * need - 1, f_frsize=1)

    monkeypatch.setattr(os, "statvfs", small)
    with pytest.raises(PoolUnavailable, match="/dev/shm"):
        pool.read(*args)
    monkeypatch.undo()
    assert seen == [SHM] and pool.failures == 0 and not pool.closed and mine() == []
    check_equal(store, grid(), pool.read(*args))


def test_start_removes_stale_segments_of_dead_processes_only(store, pools):
    proc = subprocess.Popen([sys.executable, "-c", "pass"])
    proc.wait()
    dead = proc.pid
    names = {
        f"ngffdec_{dead}_1": True,  # a dead process's segment: removed
        f"ngffdec_{dead}_77": True,
        f"ngffdec_{os.getpid()}_900001": False,  # this process: kept
        f"ngffdec_{os.getppid()}_5": False,  # a live process: kept
        "ngffdec_notapid_1": False,  # not the form: kept
        f"ngffdec_{dead}_x": False,
        f"other_{dead}_1": False,
    }
    for n in names:
        (Path(SHM) / n).write_bytes(b"x")
    try:
        pools(1, store)
        for n, removed in names.items():
            assert (not (Path(SHM) / n).exists()) == removed, n
    finally:
        for n in names:
            try:
                os.unlink(f"{SHM}/{n}")
            except FileNotFoundError:
                pass


def test_close_ends_every_child_within_three_seconds(store, pools):
    pool = pools(3, store)
    pids = [c.proc for c in pool.children]
    t0 = time.monotonic()
    pool.close()
    assert time.monotonic() - t0 < 3.0
    assert all(p.poll() is not None for p in pids)
    pool.close()  # idempotent
    assert pool.closed and not pool.ready and mine() == []
    with pytest.raises(PoolUnavailable):
        pool.read(grid(), (0, 0, 0), SIZE, (1, 1, 1))


def test_close_ends_children_busy_with_a_job_and_fails_the_waiters(store, pools):
    pool = pools(2, store)
    args = (grid(), (0, 0, 0), SIZE, (1, 1, 1))
    kids, threads, outcome = stopped_with_jobs(pool, [args, args])  # stopped: they cannot answer
    t0 = time.monotonic()
    pool.close()
    assert time.monotonic() - t0 < 3.0
    for th in threads:
        th.join(5)
    assert all(isinstance(o, PoolUnavailable) for o in outcome)
    assert all(c.proc.poll() is not None for c in kids) and mine() == []


def test_a_store_that_does_not_open_closes_the_pool(tmp_path):
    pool = DecodePool(2, python=sys.executable)
    pool.start(str(tmp_path / "nothing-here.ome.zarr"), None)
    end = time.monotonic() + 20
    while not pool.closed:
        assert time.monotonic() < end
        time.sleep(0.01)
    assert not pool.ready
    with pytest.raises(PoolUnavailable):
        pool.read(grid(), (0, 0, 0), SIZE, (1, 1, 1))
    pool.close()
