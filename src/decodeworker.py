"""The decode child: one block of a local OME-Zarr image, decoded on its own interpreter.

Started as `python -I decodeworker.py` by the prefetcher's decode pool (decodepool.py). It runs
the bundle's own Image.read_block into a shared-memory segment the parent created, so the parent
only copies the block and never decodes it on its own interpreter (decision D03). Local stores
only: the child opens the image itself and has no credentials.

  stdin line 1:  {"root": str, "series": str|null}      the image to open
  stdin, then:   J <json>    one job: {"id", "level", "t", "c", "origin" [3], "size" [3],
                             "step" [3], "conv": {"vmax": int|null}, "shm": segment name under
                             /dev/shm, "shape" [3] (z, y, x), "dtype"}
                 Q           stop after the job in progress (so do EOF, SIGTERM and SIGINT)
  stdout:        H                                       the image is open
                 D <json {id, complete, report, min, max, counts, read_s, hist_s}>
                                                         the block is in the segment; with
                                                         counts true, 10000 float64 bin counts
                                                         follow the block in the segment
                 F <json [id, "Name: message"]>          a job failed (id null: the image did
                                                         not open, and the child exits)
The child does not use multiprocessing.shared_memory: it opens /dev/shm/<name> and maps it, so
it never registers a segment it does not own with a resource tracker.
"""

import json
import mmap
import os
import queue
import signal
import sys
import threading
import time
import types

BINS = 10000
COUNTS_BYTES = BINS * 8  # float64 counts after the block


def _modules():
    """(ngff, store, stats): from the bundle when imported there, else as a private package.

    src/__init__.py imports chimerax, so it never runs here: the folder is registered as a
    package named ngffdec with its __init__ left out.
    """
    if __package__:
        from . import ngff, stats, store

        return ngff, store, stats
    here = os.path.dirname(os.path.abspath(__file__))
    pkg = types.ModuleType("ngffdec")
    pkg.__path__ = [here]
    sys.modules["ngffdec"] = pkg
    from ngffdec import ngff, stats, store

    return ngff, store, stats


class SyncPool:
    """One thread per process: the bundle's background decode pool becomes a plain map."""

    def map(self, f, items):
        return map(f, items)


def message(e):
    """One line: the exception's name and text."""
    return " ".join(f"{type(e).__name__}: {e}".split())[:400]


class Worker:
    def __init__(self, out):
        self.out = out
        self.stop = False
        self.jobs = queue.Queue()
        self.olock = threading.Lock()

    def emit(self, text):
        try:
            with self.olock:
                self.out.write(text.encode("utf-8", "surrogateescape"))
                self.out.flush()
        except (OSError, ValueError):  # the parent is gone
            self.stop = True

    def failed(self, job_id, e):
        self.emit("F " + json.dumps([job_id, message(e)], separators=(",", ":")) + "\n")

    def open(self, hdr):
        """Open the image. False after an F line when that is not possible."""
        try:
            self.ngff, self.store, self.stats = _modules()
            self.store._BACKGROUND_POOL = SyncPool()
            self.store.no_hugepage_stalls()
            self.image = self.ngff.open_image(hdr["root"], series=hdr.get("series"))
        except Exception as e:
            self.failed(None, e)
            return False
        return True

    # -- the parent --------------------------------------------------------------

    def read_commands(self, stdin):
        for raw in stdin:
            line = raw.decode("utf-8", "surrogateescape").rstrip("\n")
            if not line:
                continue
            if line[0] == "Q":
                break
            if line[0] == "J":
                self.jobs.put(line[2:])
        self.jobs.put(None)  # Q, or EOF: the parent is gone

    # -- a job -------------------------------------------------------------------

    def job(self, text):
        job_id = None
        try:
            job = json.loads(text)
            job_id = job.get("id")
            self.decode(job_id, job)
        except Exception as e:
            self.failed(job_id, e)

    def decode(self, job_id, job):
        import numpy as np

        dtype = np.dtype(job["dtype"])
        shape = tuple(int(n) for n in job["shape"])
        nbytes = int(np.prod(shape, dtype=np.int64)) * dtype.itemsize
        fd = os.open("/dev/shm/" + os.path.basename(job["shm"]), os.O_RDWR)
        try:
            seg = mmap.mmap(fd, 0)
        finally:
            os.close(fd)
        out = None
        try:
            if len(seg) < nbytes:
                raise ValueError(f"segment holds {len(seg)} bytes, the block needs {nbytes}")
            out = np.frombuffer(seg, dtype, nbytes // dtype.itemsize).reshape(shape)
            report = {}
            t0 = time.perf_counter()
            self.image.read_block(
                int(job["level"]),
                int(job["t"]),
                int(job["c"]),
                job["origin"],
                job["size"],
                job["step"],
                background=True,
                report=report,
                vmax=(job.get("conv") or {}).get("vmax"),
                out=out,
            )
            read_s = time.perf_counter() - t0
            complete = report.get("missing", 0) < report.get("chunks", 1)
            reply = {
                "id": job_id,
                "complete": complete,
                "report": report,
                "min": None,
                "max": None,
                "counts": False,
                "read_s": read_s,
                "hist_s": 0.0,
            }
            if complete and self.stats.can_count(out):
                if len(seg) < nbytes + COUNTS_BYTES:
                    raise ValueError(
                        f"segment holds {len(seg)} bytes, the block and its counts "
                        f"need {nbytes + COUNTS_BYTES}"
                    )
                t1 = time.perf_counter()
                mn, mx, counts = self.stats.value_counts(out, BINS)
                seg[nbytes : nbytes + COUNTS_BYTES] = np.ascontiguousarray(
                    counts, np.float64
                ).tobytes()
                reply.update(min=int(mn), max=int(mx), counts=True, hist_s=time.perf_counter() - t1)
        finally:
            out = None
            try:
                seg.close()
            except BufferError:  # a view is still alive: the mapping goes with the process
                pass
        self.emit("D " + json.dumps(reply, separators=(",", ":")) + "\n")

    def run(self, stdin):
        threading.Thread(target=self.read_commands, args=(stdin,), daemon=True).start()
        self.emit("H\n")
        while not self.stop:
            try:
                text = self.jobs.get(timeout=0.1)  # also how soon SIGTERM is noticed
            except queue.Empty:
                continue
            if text is None:
                break
            self.job(text)


def main():
    stdin, stdout = sys.stdin.buffer, sys.stdout.buffer
    worker = Worker(stdout)
    try:
        hdr = json.loads(stdin.readline().decode("utf-8"))
    except ValueError as e:
        worker.failed(None, e)
        os._exit(0)
    if not worker.open(hdr):
        os._exit(0)

    def on_signal(*_):
        worker.stop = True  # the loop notices within 0.1 s; a lock here could deadlock

    signal.signal(signal.SIGTERM, on_signal)
    signal.signal(signal.SIGINT, on_signal)
    worker.run(stdin)
    os._exit(0)


if __name__ == "__main__":
    main()
