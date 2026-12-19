"""The decode pool: the parent's side of process decode (decision D03).

A few decodeworker.py children (each one interpreter, so no GIL shared with the viewer) decode
blocks of a local OME-Zarr image into /dev/shm segments this side creates, one per block; the
prefetch thread that asked copies the block into its own array and unlinks the segment. The
caller falls back to reading in its own process whenever read() raises PoolUnavailable.

This module must not import chimerax (the portable tests import it as a plain module).
"""

import collections
import itertools
import json
import os
import re
import stat
import subprocess
import threading
import time

import numpy as np

SHM = "/dev/shm"
PREFIX = "ngffdec_"
BINS = 10000
COUNTS_BYTES = BINS * 8  # float64 counts, after the block in the segment (decodeworker.py)
HELLO_TIMEOUT = 5.0  # s the children have to say hello (as cache.HELLO_TIMEOUT)
MAX_FAILURES = 3  # failed jobs and dead children after which the pool closes itself
STOP_WAIT = 1.0  # s the children get to exit after Q before they are terminated
_STALE = re.compile(rf"{PREFIX}([0-9]+)_[0-9]+")
_seq = itertools.count(1)  # segment numbers, shared by every pool in the process


class PoolUnavailable(Exception):
    """The block cannot be decoded by the pool now: the caller reads it in its own process."""


def _pid_alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except OSError:  # PermissionError: it exists, another user's
        return True
    return True


def sweep_stale(shm=SHM):
    """Unlink the segments ngffdec_<pid>_<n> of processes that are gone (a crashed viewer leaves
    them). Only names of exactly that form, only regular files of this user. The names removed."""
    removed = []
    try:
        names = os.listdir(shm)
    except OSError:
        return removed
    me = os.getpid()
    for name in names:
        m = _STALE.fullmatch(name)
        if m is None or int(m.group(1)) == me or _pid_alive(int(m.group(1))):
            continue
        path = os.path.join(shm, name)
        try:
            st = os.lstat(path)
            if not stat.S_ISREG(st.st_mode) or st.st_uid != os.getuid():
                continue
            os.unlink(path)
        except OSError:
            continue
        removed.append(name)
    return removed


def _pread(fd, view, offset):
    """Fill view (a flat byte buffer) from the file at offset; the interpreter lock is not held."""
    got = 0
    while got < len(view):
        n = os.preadv(fd, [view[got:]], offset + got)
        if n <= 0:
            raise PoolUnavailable("the segment is shorter than the block")
        got += n


def _shm_free():
    st = os.statvfs(SHM)
    return st.f_bavail * st.f_frsize


class _Job:
    """One request: the event its read() waits on, and how it ended (tag D, F, dead, closed)."""

    def __init__(self, job_id):
        self.id = job_id
        self.event = threading.Event()
        self.tag = None
        self.data = None


# _FillChild (cache.py) is bound to the mirror's protocol and state, so it cannot be imported or
# subclassed: its reader thread, send and request_stop are copied here for the decode protocol.
class _Child:
    """One decode child as the parent sees it: its pipes, the job it works on (at most one) and
    a thread that turns its lines into calls on the pool."""

    def __init__(self, pool, index, proc):
        self.pool = pool
        self.index = index
        self.proc = proc
        self.hello = threading.Event()
        self.dead = False  # the pipe closed
        self.detached = False  # given up (no hello in time): its lines are ignored
        self.live = False  # counted in the pool's _live
        self.job = None  # guarded by pool._cond
        self._wlock = threading.Lock()  # writes to stdin
        self._stdin_open = True
        self.reader = threading.Thread(
            target=self._read, name=f"ngff-decode-read-{index}", daemon=True
        )

    def send(self, text):
        """True when the line was written."""
        data = text.encode("utf-8", "surrogateescape")
        with self._wlock:
            if not self._stdin_open:
                return False
            try:
                self.proc.stdin.write(data)
                self.proc.stdin.flush()
            except (OSError, ValueError):
                return False
        return True

    def request_stop(self):
        """Tell the child to stop (Q, then EOF); never blocks for long."""
        self.send("Q\n")
        with self._wlock:
            self._stdin_open = False
            try:
                self.proc.stdin.close()
            except (OSError, ValueError):
                pass

    def _read(self):
        pool = self.pool
        try:
            for raw in self.proc.stdout:
                if self.detached:
                    continue
                line = raw.decode("utf-8", "surrogateescape").rstrip("\n")
                tag, _, rest = line.partition(" ")
                try:
                    if tag == "H":
                        pool._hello(self)
                    elif tag == "D":
                        reply = json.loads(rest)
                        pool._reply(self, "D", reply["id"], reply)
                    elif tag == "F":
                        job_id, text = json.loads(rest)
                        pool._reply(self, "F", job_id, text)
                except (ValueError, TypeError, KeyError):  # a line this parent cannot read
                    continue
        finally:
            self.dead = True
            try:
                self.proc.stdout.close()
            except (OSError, ValueError):
                pass
            pool._gone(self)


def _reap_all(children, budget=STOP_WAIT):
    """Wait up to budget s for the children to exit, then terminate the rest, then kill them
    (the ladder of _FillChild.reap, run over all of them at once: n stuck children cost one
    ladder, not n)."""
    procs = [c.proc for c in children]

    def wait_all(procs, seconds):
        end = time.monotonic() + seconds
        for p in procs:
            try:
                p.wait(max(0.0, end - time.monotonic()))
            except subprocess.TimeoutExpired:
                pass
        return [p for p in procs if p.poll() is None]

    left = wait_all(procs, budget)
    for p in left:
        p.terminate()
    left = wait_all(left, 0.3)
    for p in left:
        p.kill()
    wait_all(left, 0.5)


class DecodePool:
    """n decode children for one image, and the blocks they decode into shared memory."""

    def __init__(self, n, python=None, script=None):
        self.n = max(1, int(n))
        self.python = python
        self.script = script or os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "decodeworker.py"
        )
        self.closed = False
        self.failures = 0
        self.children = []
        self._cond = threading.Condition()  # everything below, and every child's job
        self._idle = collections.deque()
        self._live = 0  # children that said hello and have not died
        self._segments = {}  # seq -> segment name, until unlinked
        self._closing = False
        self._done = threading.Event()  # close() has finished
        self._started = False

    # -- start ---------------------------------------------------------------------

    @property
    def ready(self):
        """At least one child said hello (and the pool is open)."""
        return self._live > 0 and not self.closed

    def start(self, root, series=None):
        """Spawn the children from a background thread and return at once."""
        with self._cond:
            if self._started or self.closed:
                return
            self._started = True
        threading.Thread(
            target=self._spawn, args=(root, series), name="ngff-decode-start", daemon=True
        ).start()

    def _spawn(self, root, series):
        try:
            python = self.python
            if python is None:
                from . import cache  # lazily: cache pulls in s3 and the mirror

                python = cache._fill_python()
            if python is None or not os.path.isfile(self.script):
                self.close()
                return
            sweep_stale()
            header = json.dumps({"root": str(root), "series": series}) + "\n"
            env = {k: v for k, v in os.environ.items() if not k.startswith("AWS_")}
            flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
            for i in range(self.n):
                try:
                    proc = subprocess.Popen(
                        [python, "-I", self.script],
                        stdin=subprocess.PIPE,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.DEVNULL,
                        env=env,
                        creationflags=flags,
                    )
                except OSError:
                    break
                child = _Child(self, i, proc)
                with self._cond:
                    stopped = self.closed
                    if not stopped:
                        self.children.append(child)
                if stopped:  # close() ran meanwhile and did not see this child
                    proc.kill()
                    proc.wait()
                    return
                child.reader.start()
                child.send(header)
            end = time.monotonic() + HELLO_TIMEOUT
            with self._cond:
                kids = list(self.children)
                self._cond.wait_for(
                    lambda: self.closed or all(c.hello.is_set() or c.dead for c in kids),
                    max(0.0, end - time.monotonic()),
                )
                late = [c for c in kids if not c.hello.is_set() and not c.dead]
                for c in late:
                    c.detached = True
                alive = self._live
            for c in late:
                c.request_stop()
            if alive == 0:  # nobody will ever serve
                self.close()
        except Exception:
            self.close()

    # -- the children's lines ------------------------------------------------------

    def _hello(self, child):
        with self._cond:
            if child.detached or child.hello.is_set():
                return
            child.hello.set()
            if self.closed:
                return
            child.live = True
            self._live += 1
            self._idle.append(child)
            self._cond.notify_all()

    def _reply(self, child, tag, job_id, data):
        with self._cond:
            job = child.job
            if job is None or job.id != job_id:
                return  # an F with a null id (the image did not open): the child exits next
            child.job = None
            job.tag, job.data = tag, data
            job.event.set()
            if child.hello.is_set() and not child.dead and not self.closed:
                self._idle.append(child)  # an F too: the child serves on
                self._cond.notify_all()

    def _gone(self, child):
        hit = False
        with self._cond:
            if child.live:
                child.live = False
                self._live -= 1
            try:
                self._idle.remove(child)
            except ValueError:
                pass
            job, child.job = child.job, None
            if job is not None:
                job.tag = "dead"
                job.event.set()
            if not self.closed:
                self.failures += 1
                hit = self.failures >= MAX_FAILURES
            self._cond.notify_all()
        if hit:
            self.close()

    def _failed(self):
        with self._cond:
            if self.closed:
                return
            self.failures += 1
            hit = self.failures >= MAX_FAILURES
        if hit:
            self.close()

    # -- a read --------------------------------------------------------------------

    def _segment(self, size):
        """(seq, name, fd) of a new segment of size bytes, registered. The fd stays open: the
        block is read from it with preadv (no mapping: mmap and munmap of a 450 MB segment hold
        the interpreter lock for up to 90 ms while other threads fault pages in)."""
        for _ in range(8):
            seq = next(_seq)
            name = f"{PREFIX}{os.getpid()}_{seq}"
            try:
                fd = os.open(f"{SHM}/{name}", os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o600)
            except FileExistsError:  # a leftover of an earlier process with this pid
                continue
            except OSError as e:
                raise PoolUnavailable(f"no shared-memory segment: {e}") from e
            try:
                os.ftruncate(fd, size)
            except (OSError, ValueError) as e:
                os.close(fd)
                self._unlink(name)
                raise PoolUnavailable(f"no shared-memory segment: {e}") from e
            with self._cond:
                self._segments[seq] = name
            return seq, name, fd
        raise PoolUnavailable("no free shared-memory segment name")

    def _unlink(self, name):
        try:
            os.unlink(f"{SHM}/{name}")
        except FileNotFoundError:
            pass
        except OSError:
            pass

    def _acquire(self, job):
        """The idle child that now has job (first come, first served); waits for one."""
        with self._cond:
            while True:
                if self.closed:
                    raise PoolUnavailable("the decode pool is closed")
                if self._idle:
                    child = self._idle.popleft()
                    child.job = job
                    return child
                if self._live == 0:
                    raise PoolUnavailable("no decode process is running")
                self._cond.wait()

    def read(self, grid, origin, size, step, out=None, report=None):
        """(m, complete, triple, read_s, hist_s): the block of grid at origin, size and step as
        a child decoded it. m is out (a new array when None) and holds the block; complete is
        False when no chunk of the block is in the store; triple is (min, max, counts) of the
        block, or None when the child did not count it; the seconds are the child's own. report
        gets the read's report dict. Blocks the calling thread; raises PoolUnavailable when the
        caller has to read the block itself."""
        if self.closed or not self.ready:
            raise PoolUnavailable("the decode pool is not ready")
        shape = tuple(1 + (int(s) - 1) // int(st) for s, st in zip(size, step, strict=True))[::-1]
        dtype = np.dtype(np.uint8 if grid.vmax is not None else grid.value_type)
        nbytes = int(np.prod(shape, dtype=np.int64)) * dtype.itemsize
        size_seg = nbytes + COUNTS_BYTES
        try:
            free = _shm_free()
        except OSError as e:
            raise PoolUnavailable(f"/dev/shm is not usable: {e}") from e
        if free < 2 * size_seg:
            raise PoolUnavailable(f"/dev/shm has {free} bytes free, the block needs {size_seg}")
        seq, name, seg = self._segment(size_seg)  # seg: the segment's file descriptor
        try:
            job = _Job(seq)
            child = self._acquire(job)
            request = {
                "id": seq,
                "level": int(grid.level),
                "t": int(grid.t),
                "c": int(grid.c),
                "origin": [int(v) for v in origin],
                "size": [int(v) for v in size],
                "step": [int(v) for v in step],
                "conv": {"vmax": grid.vmax},
                "shm": name,
                "shape": list(shape),
                "dtype": dtype.str,
            }
            if not child.send("J " + json.dumps(request, separators=(",", ":")) + "\n"):
                child.proc.kill()  # its reader sees the end and fails the job
            job.event.wait()
            if job.tag == "F":
                self._failed()
                from . import cache

                raise PoolUnavailable(f"decode process: {cache._child_error(job.data)}")
            if job.tag != "D":
                raise PoolUnavailable(
                    "a decode process died" if job.tag == "dead" else "the decode pool is closed"
                )
            reply = job.data
            target = out
            if out is None or not (
                out.flags.c_contiguous and out.shape == shape and out.dtype == dtype
            ):
                target = np.empty(shape, dtype)
            _pread(seg, memoryview(target.reshape(-1).view(np.uint8)), 0)
            if out is None:
                out = target
            elif target is not out:  # not a plain buffer of this block: as np.copyto handles it
                np.copyto(out, target, casting="no")
            triple = None
            if reply.get("counts"):
                counts = np.empty(BINS, np.float64)
                _pread(seg, memoryview(counts).cast("B"), nbytes)
                triple = (int(reply["min"]), int(reply["max"]), counts)
            if report is not None:
                report.update(reply.get("report") or {})
            return (
                out,
                bool(reply["complete"]),
                triple,
                float(reply["read_s"]),
                float(reply["hist_s"]),
            )
        finally:
            try:
                os.close(seg)
            except OSError:
                pass
            self._unlink(name)
            with self._cond:
                self._segments.pop(seq, None)

    # -- close ---------------------------------------------------------------------

    def close(self):
        """Stop every child (Q, then terminate, then kill) and unlink every segment still
        registered. Idempotent; a second caller waits for the first."""
        with self._cond:
            first = not self._closing
            self._closing = True
            self.closed = True
            kids = list(self.children)
            for c in kids:
                job, c.job = c.job, None
                if job is not None:
                    job.tag = "closed"
                    job.event.set()
            self._idle.clear()
            self._cond.notify_all()
        if not first:
            self._done.wait(10.0)
            return
        try:
            for c in kids:
                c.request_stop()
            _reap_all(kids)
            with self._cond:
                names = list(self._segments.values())
                self._segments.clear()
            for name in names:
                self._unlink(name)
        finally:
            self._done.set()
