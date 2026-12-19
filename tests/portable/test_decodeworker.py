"""The decode child (src/decodeworker.py, started by the prefetcher's decode pool).

Driven by hand over its pipes against a zarr v2 store written here (uint16, 2 time points, 2
channels, several chunks, one chunk absent, one whole time point and channel absent):
  - the block in the segment and the (min, max, counts) after it equal the in-process
    Image.read_block and stats.value_counts, with and without the 8-bit sqrt codes;
  - a block whose chunks are all absent is not complete and has no counts;
  - a failed job or a bad line is an F line and the child serves the next job;
  - an image that does not open is an F line with a null id, then exit 0;
  - Q, EOF and SIGTERM end the child within 2 s with exit code 0.
"""

import json
import mmap
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest
from cxngff import stats
from cxngff.ngff import open_image
from test_ngff import flat_scales, make_store

SCRIPT = Path(__file__).resolve().parents[2] / "src" / "decodeworker.py"
SHM = "/dev/shm"
BINS = 10000
pytestmark = pytest.mark.skipif(not os.path.isdir(SHM), reason="needs /dev/shm")


class Child:
    """A decodeworker.py process driven by hand: its stdout lines are collected as they come."""

    def __init__(self, root, series=None):
        self.proc = subprocess.Popen(
            [sys.executable, "-I", str(SCRIPT)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )
        self.lines = []
        self._cond = threading.Condition()
        threading.Thread(target=self._read, daemon=True).start()
        self.send(json.dumps({"root": str(root), "series": series}))

    def _read(self):
        for raw in self.proc.stdout:
            with self._cond:
                self.lines.append(raw.decode().rstrip("\n"))
                self._cond.notify_all()
        with self._cond:
            self.lines.append("EOF")
            self._cond.notify_all()

    def send(self, text):
        self.proc.stdin.write((text + "\n").encode())
        self.proc.stdin.flush()

    def wait_line(self, n, timeout=20):
        """The n-th (from 0) collected line."""
        end = time.monotonic() + timeout
        with self._cond:
            while len(self.lines) <= n:
                left = end - time.monotonic()
                if left <= 0:
                    raise AssertionError(f"no line {n} in {self.lines}")
                self._cond.wait(left)
            return self.lines[n]

    def hello(self):
        assert self.wait_line(0) == "H"
        self.next = 1

    def reply(self):
        line = self.wait_line(self.next)
        self.next += 1
        return line[0], json.loads(line[2:])

    def ends_within(self, seconds=2.0):
        t0 = time.monotonic()
        try:
            code = self.proc.wait(seconds)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            raise AssertionError("the child did not stop in time")
        assert code == 0
        return time.monotonic() - t0

    def close(self):
        if self.proc.poll() is None:
            self.proc.kill()
        self.proc.wait()
        self.proc.stdin.close()
        self.proc.stdout.close()


class Segment:
    """A /dev/shm segment the way the parent makes it: created, sized, mapped, later unlinked."""

    count = 0

    def __init__(self, nbytes):
        Segment.count += 1
        self.name = f"ngffdec_test_{os.getpid()}_{Segment.count}"
        fd = os.open(f"{SHM}/{self.name}", os.O_RDWR | os.O_CREAT | os.O_EXCL, 0o600)
        try:
            os.ftruncate(fd, nbytes)
            self.map = mmap.mmap(fd, nbytes)
        finally:
            os.close(fd)

    def close(self):
        self.map.close()
        os.unlink(f"{SHM}/{self.name}")


@pytest.fixture
def segments():
    made = []

    def make(nbytes):
        made.append(Segment(nbytes))
        return made[-1]

    yield make
    for seg in made:
        seg.close()


@pytest.fixture
def children():
    made = []

    def make(root, series=None):
        made.append(Child(root, series))
        return made[-1]

    yield make
    for child in made:
        child.close()


@pytest.fixture(scope="module")
def store(tmp_path_factory):
    """(root, data): tczyx uint16, 2 x 2 x 8 x 16 x 16 in 4 x 8 x 8 chunks (16 per plane of t, c)."""
    root = str(tmp_path_factory.mktemp("decode") / "dec.ome.zarr")
    rng = np.random.default_rng(3)
    data = rng.integers(0, 3000, (2, 2, 8, 16, 16)).astype("u2")
    make_store(root, data, ["0"], flat_scales(1), chunks=(1, 1, 4, 8, 8))
    level = Path(root) / "0"
    (level / "0" / "0" / "1" / "1" / "0").unlink()  # one chunk absent among others
    for p in (level / "1" / "1").rglob("*"):  # t=1, c=1: every chunk absent
        if p.is_file():
            p.unlink()
    return root, data


def job(job_id, seg_name, shape, dtype, vmax, level=0, t=0, c=0, size=(16, 16, 8), step=(1, 1, 1)):
    return {
        "id": job_id,
        "level": level,
        "t": t,
        "c": c,
        "origin": [0, 0, 0],
        "size": list(size),
        "step": list(step),
        "conv": {"vmax": vmax},
        "shm": seg_name,
        "shape": list(shape),
        "dtype": np.dtype(dtype).str,
    }


def block_shape(size, step):
    return tuple(1 + (s - 1) // st for s, st in zip(size, step))[::-1]


@pytest.mark.parametrize("vmax", [4095, None])
@pytest.mark.parametrize("step", [(1, 1, 1), (2, 2, 2)])
def test_block_and_counts_equal_in_process(store, children, segments, vmax, step):
    root, _ = store
    image = open_image(root)
    child = children(root)
    child.hello()
    dtype = np.uint8 if vmax is not None else np.uint16
    shape = block_shape((16, 16, 8), step)
    nbytes = int(np.prod(shape)) * np.dtype(dtype).itemsize
    for n, (t, c) in enumerate([(0, 0), (1, 0), (0, 1)]):  # (0, 0) has the absent chunk
        seg = segments(nbytes + BINS * 8)
        child.send("J " + json.dumps(job(n, seg.name, shape, dtype, vmax, t=t, c=c, step=step)))
        tag, reply = child.reply()
        assert tag == "D" and reply["id"] == n
        report = {}
        want = image.read_block(
            0, t, c, (0, 0, 0), (16, 16, 8), step, background=True, report=report, vmax=vmax
        )
        assert want.dtype == dtype and want.shape == shape
        assert reply["complete"] is True and reply["report"] == report
        assert report["missing"] == (1 if (t, c) == (0, 0) else 0)
        assert reply["read_s"] > 0 and reply["counts"] is True
        got = np.frombuffer(seg.map, dtype, want.size, 0).reshape(shape)
        np.testing.assert_array_equal(got, want)
        mn, mx, counts = stats.value_counts(want, BINS)
        assert (reply["min"], reply["max"]) == (mn, mx)
        got_counts = np.frombuffer(seg.map, np.float64, BINS, nbytes)
        np.testing.assert_array_equal(got_counts, counts)
        assert reply["hist_s"] > 0
        del got, got_counts
    child.send("Q")
    child.ends_within()


def test_absent_chunk_is_still_complete(store, children, segments):
    root, _ = store
    child = children(root)
    child.hello()
    seg = segments(8 * 16 * 16 * 2 + BINS * 8)
    child.send("J " + json.dumps(job(5, seg.name, (8, 16, 16), np.uint16, None)))
    tag, reply = child.reply()
    assert tag == "D" and reply["complete"] is True
    assert reply["report"] == {"chunks": 8, "missing": 1, "bytes": 3584}


def test_all_chunks_absent_is_not_complete(store, children, segments):
    root, _ = store
    child = children(root)
    child.hello()
    seg = segments(8 * 16 * 16 + BINS * 8)
    child.send("J " + json.dumps(job(9, seg.name, (8, 16, 16), np.uint8, 4095, t=1, c=1)))
    tag, reply = child.reply()
    assert tag == "D" and reply["id"] == 9
    assert reply["complete"] is False and reply["counts"] is False
    assert reply["report"] == {"chunks": 8, "missing": 8, "bytes": 0}
    assert reply["min"] is None and reply["max"] is None


def test_a_bad_request_is_an_f_line_and_the_child_serves_on(store, children, segments):
    root, _ = store
    image = open_image(root)
    child = children(root)
    child.hello()
    seg = segments(8 * 16 * 16 + BINS * 8)
    small = segments(10)
    good = job(3, seg.name, (8, 16, 16), np.uint8, 4095)

    bad_level = dict(good, id=1, level=7)
    wrong_shape = dict(good, id=2, shape=[8, 16, 8])  # not the block's shape
    no_segment = dict(good, id=4, shm="ngffdec_test_no_such_segment")
    too_small = dict(good, id=5, shm=small.name)
    no_vmax = dict(good, id=6, conv={"vmax": None})  # uint8 out for a uint16 block
    for n, bad in enumerate([bad_level, wrong_shape, no_segment, too_small, no_vmax]):
        child.send("J " + json.dumps(bad))
        tag, (job_id, text) = child.reply()
        assert tag == "F" and job_id == bad["id"], (n, text)
        assert ":" in text and "\n" not in text
    child.send("J {not json")
    tag, (job_id, text) = child.reply()
    assert tag == "F" and job_id is None and "JSONDecodeError" in text

    child.send("J " + json.dumps(good))
    tag, reply = child.reply()
    assert tag == "D" and reply["id"] == 3 and reply["complete"] is True
    want = image.read_block(0, 0, 0, (0, 0, 0), (16, 16, 8), (1, 1, 1), vmax=4095)
    np.testing.assert_array_equal(
        np.frombuffer(seg.map, np.uint8, want.size).reshape(want.shape), want
    )
    child.send("Q")
    child.ends_within()


def test_an_image_that_does_not_open_is_an_f_line_and_exit_0(tmp_path, children):
    child = children(tmp_path / "nothing-here.ome.zarr")
    line = child.wait_line(0)
    assert line.startswith("F ")
    job_id, text = json.loads(line[2:])
    assert job_id is None and ":" in text
    child.ends_within()


@pytest.mark.parametrize("how", ["Q", "EOF", "SIGTERM", "SIGINT"])
def test_stops_within_two_seconds_with_exit_0(store, children, how):
    root, _ = store
    child = children(root)
    child.hello()
    if how == "Q":
        child.send("Q")
    elif how == "EOF":
        child.proc.stdin.close()
    else:
        child.proc.send_signal(getattr(signal, how))
    assert child.ends_within() < 2.0
