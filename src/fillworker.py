"""The fill's child process: lists and fetches S3 objects into the scratch mirror.

This module must not import chimerax. cache.Mirror starts it as `python -I fillworker.py` (a few
of them, each with its share of the connections) so the fill's receive, MD5 and disk writes run
outside the viewer's process: one Python process cannot receive faster than about 560 MB/s, and
a fill sharing the viewer's GIL makes a cold read twice as slow (T13). The child is stdlib only:
it loads s3.py and cache.py of this folder as a private package, so signing, TLS, retries, the
error text, the key checks and the file layout are the same code as in the viewer's process.

Protocol: lines of UTF-8 text on the pipes, nothing else.

  stdin, line 1: JSON header {endpoint, region, bucket, access_key, secret_key, session_token,
                 base (the store's folder in the mirror), cache_root (optional: the folders
                 above base are made from there, as cache.make_dirs does), threads,
                 list_threads, timeout, group_rule (optional, see below)}.
                 The credentials travel only here: none is in the arguments, the environment
                 (the parent removes every AWS_* name) or a file.
  stdin, then:   L <d> <prefix>     list the keys under prefix (d "/" = with the delimiter, the
                                    prefix's own files and sub-folders; "-" = all of them)
                 I <size> <etag> <key>   fetch this object (size -1: unknown), in the order sent
                 C <n>              at most n requests in progress from now on (0 = pause)
                 Q                  stop now (so do EOF, the parent is gone, SIGTERM and SIGINT)
  stdout:        H                  hello (the credentials were read and the client is ready)
                 B <json>           some keys of a listing page that share one planner group:
                                    {"k": [keys], "s": [sizes, null: unknown], "e": [etags],
                                     "g": group}. The child has checked every key (cache.check_key)
                                    and, with a group_rule, placed it: g is the group as a JSON
                                    list, null when the rule cannot place the key, "x" for a key
                                    that is not safe (listed, never fetched); without a group_rule
                                    there is no "g" and the parent places the keys itself. The
                                    parent takes a whole batch in one call, no work per key
                 V <prefix>, then Z <prefix>   one listing page: its sub-folders, its end (the lines
                                    of a page, B first, are written together)
                 Y <prefix>         listing task done; U <json [prefix, text]> listing task failed
                 E <json>           objects that are in the mirror, [[key, nbytes, fetched], ...]
                                    (fetched 0: the file was there already), sent when 128 are
                                    waiting or 50 ms after the first one
                 G <key>            the object is gone from S3
                 M <nbytes> <key>   fetched but could not be written
                 F <json [key, text]>   failed (text: exception name and the same message the
                                    viewer would log; the secret key is replaced by ***)
                 P <objects> <bytes> <failed> <in progress>   every second
                 X <user cpu s> <system cpu s>   at exit

group_rule: {"meta": [file names], "meta_group": [...], "levels": [[prefix, k, ndim, t_axis], ...]}
(fill.NGFFPlanner.group_rule). make_grouper(rule) is the one place that turns a key into a group;
the planner uses it too, so the child and the parent cannot disagree.

A listing key with a newline in it cannot be sent and is left out. An object is written to
<base>/<key> through a temp file (host, pid and a random part in its name), fchmod 0660, and
renamed into place, the directories 2770 (as cache.write_atomic and MirrorStore._ensure_dir do).
On Q, EOF or SIGTERM the child stops taking work, waits up to 1 s for the objects in progress,
removes its own temp files and exits (code 0).

Second mode, `fillworker.py evict`: one eviction sweep of the cache folder (cache.run_sweep) so the
walk's CPU is not the viewer's.
  stdin, line 1: JSON {cache_root, limit_bytes, limit_days,
                       open: [[cache_root, host, bucket, root], ...]}
                 (no credentials; open = the roots the parent has open now)
  stdin, then:   A <json [cache_root, host, bucket, root]>   the parent opened this root meanwhile
                 Q                  cancel (so do EOF, SIGTERM and SIGINT): the walk stops at its
                                    next file and removes nothing by size
  stdout:        H, then R <json report>, or U <json text> when the sweep failed, then X <cpu>
The child runs at a lower priority (nice 10, where the system has it).
"""

import collections
import json
import os
import re
import signal
import stat
import sys
import threading
import time
import types

JOIN_WAIT = 1.0  # s the child waits for the objects in progress when it is told to stop
BEAT = 1.0  # s between the P lines
DONE_BATCH = 128  # objects done that are reported at once
DONE_DELAY = 0.05  # s the first object done waits for company


def _modules():
    """(s3, cache): from the bundle when imported there, else as a private package."""
    if __package__:
        from . import cache, s3

        return s3, cache
    here = os.path.dirname(os.path.abspath(__file__))
    pkg = types.ModuleType("ngfffill")
    pkg.__path__ = [here]
    sys.modules["ngfffill"] = pkg
    from ngfffill import cache, s3

    return s3, cache


_DIGITS = re.compile(r"\d+")


def make_grouper(rule):
    """group(key) for a group_rule (see the module docstring): a tuple such as ("meta",) or
    (level, time chunk index), or None for a key that cannot be placed. The planner's own
    group() is this function (fill.NGFFPlanner), and the child uses it for every listed key."""
    meta = frozenset(rule["meta"])
    meta_group = tuple(rule["meta_group"])
    levels = [
        (prefix, int(k), int(ndim), None if t_axis is None else int(t_axis))
        for prefix, k, ndim, t_axis in rule["levels"]
    ]
    findall = _DIGITS.findall

    def group(key):
        if key.rpartition("/")[2] in meta:
            return meta_group
        for prefix, k, ndim, t_axis in levels:
            if prefix and not key.startswith(prefix + "/"):
                continue
            rel = key[len(prefix) + 1 :] if prefix else key
            digits = findall(rel)
            if len(digits) != ndim:
                return None
            return (k, int(digits[t_axis]) if t_axis is not None else 0)
        return None

    return group


class Worker:
    def __init__(self, hdr, out):
        s3, cache = _modules()
        self.cache = cache
        self.StorageError = cache.StorageError
        self.out = out
        self.olock = threading.Lock()
        self.bucket = hdr["bucket"]
        self.base = hdr["base"]
        # folders are made down from here (the cache folder): <host>/<bucket> may be pruned by
        # another process's eviction while this child runs
        self.top = hdr.get("cache_root") or self.base
        self.threads = max(1, int(hdr["threads"]))
        self.list_threads = max(1, int(hdr.get("list_threads") or 1))
        self.secrets = [s for s in (hdr["secret_key"], hdr.get("session_token")) if s]
        creds = s3.Credentials(hdr["access_key"], hdr["secret_key"], hdr.get("session_token"))
        region = hdr.get("region") or s3.DEFAULT_REGION
        timeout = hdr.get("timeout")
        self.fill_client = s3.S3Client(
            hdr["endpoint"], creds, region, max_connections=self.threads, timeout=timeout
        )
        self.list_client = s3.S3Client(
            hdr["endpoint"], creds, region, max_connections=self.list_threads, timeout=timeout
        )
        self.cond = threading.Condition()
        self.queue = collections.deque()  # (size, etag, key) to fetch
        self.lists = collections.deque()  # (delimiter or None, prefix) to list
        self.allowed = self.threads
        self.inflight = 0
        self.stop = False
        self.done_n = self.done_b = self.failed = 0
        self.dirs = set()
        self.tmps = set()  # temp files being written now
        self.list_workers = []
        rule = hdr.get("group_rule")
        self.grouper = make_grouper(rule) if rule else None
        self.dlock = threading.Lock()
        self.dbuf = []  # [key, nbytes, fetched] done and not reported yet
        self.dwake = threading.Event()  # the first object of a batch is waiting

    # -- output ------------------------------------------------------------------

    def emit(self, text):
        try:
            with self.olock:
                self.out.write(text.encode("utf-8", "surrogateescape"))
                self.out.flush()
        except (OSError, ValueError):  # the parent is gone
            self.request_stop()

    def message(self, e):
        """One line, no secret: the exception's name and text (the client's messages never hold
        one; the secret key and token are replaced anyway)."""
        text = f"{type(e).__name__}: {e}"
        for secret in self.secrets:
            text = text.replace(secret, "***")
        return " ".join(text.split())[:400]

    def request_stop(self):
        with self.cond:
            self.stop = True
            self.cond.notify_all()

    # -- the disk ------------------------------------------------------------------

    def ensure_dir(self, d):
        """Make directory d (below the cache folder) with mode 2770, once.

        An existing one must be a real directory, not a link (a write cannot be led out of the
        cache).
        """
        if d in self.dirs:
            return
        if len(d) <= len(self.top):
            self.dirs.add(d)
            return
        parent = os.path.dirname(d)
        for _attempt in range(3):
            self.ensure_dir(parent)
            try:
                os.mkdir(d)
            except FileExistsError:
                if not stat.S_ISDIR(os.lstat(d).st_mode):
                    raise OSError(f"{d} is not a directory of the cache") from None
                break
            except FileNotFoundError:  # the parent was pruned meanwhile
                self.dirs.discard(parent)
                continue
            else:
                try:
                    os.chmod(d, self.cache.DIR_MODE)
                except OSError:
                    pass
                break
        else:
            raise FileNotFoundError(d)
        self.dirs.add(d)

    def write(self, path, data):
        """True when the object is in place. A directory that was pruned or is being made by
        another process is tried again; any other failure gives False."""
        cache = self.cache
        d = os.path.dirname(path)
        for attempt in range(4):
            tmp = cache._tmp_name(path)
            try:
                self.ensure_dir(d)
                self.tmps.add(tmp)
                try:
                    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, cache.FILE_MODE)
                    try:
                        os.fchmod(fd, cache.FILE_MODE)
                        view = memoryview(data)
                        off = 0
                        while off < len(data):
                            off += os.write(fd, view[off:])
                    finally:
                        os.close(fd)
                    os.replace(tmp, path)
                except BaseException:
                    try:
                        os.unlink(tmp)
                    except OSError:
                        pass
                    raise
                finally:
                    self.tmps.discard(tmp)
                return True
            except (FileNotFoundError, PermissionError):
                self.dirs.discard(d)
                time.sleep(0.01 * (attempt + 1))
            except OSError:
                break
        return False

    # -- one object ------------------------------------------------------------------

    def done(self, key, nbytes, fetched):
        """One object is in the mirror: reported with the others that are done (E line)."""
        with self.dlock:
            self.dbuf.append([key, nbytes, fetched])
            n = len(self.dbuf)
        if n >= DONE_BATCH:
            self.flush_done()
        elif n == 1:
            self.dwake.set()

    def flush_done(self):
        with self.dlock:
            batch, self.dbuf = self.dbuf, []
        if batch:
            self.emit("E " + json.dumps(batch, separators=(",", ":")) + "\n")

    def flusher(self):
        """Report the objects done, DONE_DELAY after the first of a batch."""
        while not self.stop:
            self.dwake.wait(0.1)
            if not self.dwake.is_set():
                continue
            time.sleep(DONE_DELAY)
            self.dwake.clear()
            self.flush_done()

    def fetch(self, size, etag, key):
        cache = self.cache
        try:
            cache.check_key(key)
        except self.StorageError as e:
            raise self.StorageError(f"s3://{self.bucket}: {e}") from None
        path = os.path.join(self.base, *key.split("/"))
        try:
            st = os.lstat(path)
            if stat.S_ISREG(st.st_mode) and (size is None or st.st_size == size):
                self.done(key, st.st_size, 0)
                return st.st_size
        except OSError:
            pass
        problem = ""
        for _attempt in range(2):
            got = self.fill_client.get_object(self.bucket, key)
            if got is None:
                self.emit(f"G {key}\n")
                return 0
            body, got_etag = got
            problem = cache.MirrorStore._problem(body, got_etag or etag, size)
            if not problem:
                break
        else:
            raise self.StorageError(f"s3://{self.bucket}/{key}: bad download ({problem})")
        n = len(body)
        if self.write(path, body):
            self.done(key, n, 1)
        else:
            self.emit(f"M {n} {key}\n")
        return n

    def work(self):
        while True:
            with self.cond:
                while not self.stop and not (self.queue and self.inflight < self.allowed):
                    self.cond.wait(0.1)
                if self.stop:
                    return
                size, etag, key = self.queue.popleft()
                self.inflight += 1
            n = 0
            try:
                n = self.fetch(size, etag, key)
            except Exception as e:
                with self.cond:
                    self.failed += 1
                self.emit("F " + json.dumps([key, self.message(e)]) + "\n")
            finally:
                with self.cond:
                    self.inflight -= 1
                    self.done_n += 1
                    self.done_b += n
                    self.cond.notify_all()

    # -- listing ------------------------------------------------------------------------

    def batches(self, objects):
        """The B lines of one listing page: its keys checked, and grouped when there is a rule
        (a batch for each group, in the order the groups first appear)."""
        safe = self.cache.safe_key
        grouper = self.grouper
        by_group = {}
        for key, size, etag in objects:
            if "\n" in key:  # a line cannot hold it
                continue
            if not safe(key):
                g = "x"
            elif grouper is not None:
                g = grouper(key)
            else:
                g = ()
            b = by_group.get(g)
            if b is None:
                b = by_group[g] = ([], [], [])
            b[0].append(key)
            b[1].append(size)
            b[2].append(etag)
        lines = []
        for g, (keys, sizes, etags) in by_group.items():
            batch = {"k": keys, "s": sizes, "e": etags}
            if grouper is not None or g == "x":
                batch["g"] = g if g is None or g == "x" else list(g)
            lines.append("B " + json.dumps(batch, separators=(",", ":")))
        return lines

    def list_work(self):
        while True:
            with self.cond:
                while not self.stop and not self.lists:
                    self.cond.wait(0.1)
                if self.stop:
                    return
                delimiter, prefix = self.lists.popleft()
            try:
                pages = self.list_client.list_pages(self.bucket, prefix, delimiter)
                for objects, common in pages:
                    if self.stop:
                        return
                    lines = self.batches(objects)
                    lines.extend(f"V {cp}" for cp in common if "\n" not in cp)
                    lines.append(f"Z {prefix}")
                    self.emit("\n".join(lines) + "\n")
                self.emit(f"Y {prefix}\n")
            except Exception as e:
                self.emit("U " + json.dumps([prefix, self.message(e)]) + "\n")

    def add_list(self, delimiter, prefix):
        with self.cond:
            self.lists.append((delimiter, prefix))
            if len(self.list_workers) < self.list_threads:
                t = threading.Thread(target=self.list_work, daemon=True)
                self.list_workers.append(t)
                t.start()
            self.cond.notify_all()

    # -- the parent ---------------------------------------------------------------------

    def read_commands(self, stdin):
        for raw in stdin:
            line = raw.decode("utf-8", "surrogateescape").rstrip("\n")
            if not line:
                continue
            tag = line[0]
            try:
                if tag == "I":
                    _, size, etag, key = line.split(" ", 3)
                    with self.cond:
                        self.queue.append((None if size == "-1" else int(size), etag, key))
                        self.cond.notify_all()
                elif tag == "L":
                    _, d, prefix = line.split(" ", 2)
                    self.add_list(None if d == "-" else "/", prefix)
                elif tag == "C":
                    with self.cond:
                        self.allowed = max(0, min(self.threads, int(line.split()[1])))
                        self.cond.notify_all()
                elif tag == "Q":
                    break
            except (ValueError, IndexError):  # a line this child does not understand
                continue
        self.request_stop()  # Q, or EOF: the parent is gone

    def run(self, stdin):
        threading.Thread(target=self.read_commands, args=(stdin,), daemon=True).start()
        workers = [threading.Thread(target=self.work, daemon=True) for _ in range(self.threads)]
        for t in workers:
            t.start()
        threading.Thread(target=self.flusher, daemon=True).start()
        self.emit("H\n")
        beat = time.monotonic() + BEAT
        while True:
            with self.cond:
                if not self.stop:
                    self.cond.wait(0.1)  # also how soon SIGTERM is noticed
                if self.stop:
                    break
                line = f"P {self.done_n} {self.done_b} {self.failed} {self.inflight}\n"
            if time.monotonic() >= beat:
                beat = time.monotonic() + BEAT
                self.emit(line)
        deadline = time.monotonic() + JOIN_WAIT
        for t in workers + self.list_workers:
            t.join(max(0.0, deadline - time.monotonic()))
        self.flush_done()
        for tmp in list(self.tmps):  # a write cut short by the exit
            try:
                os.unlink(tmp)
            except OSError:
                pass
        t = os.times()
        self.emit(f"X {t.user:.2f} {t.system:.2f}\n")


class Sweeper:
    """The eviction mode: one cache.run_sweep, with the roots the parent has open, and a way to
    stop it."""

    def __init__(self, hdr, out):
        _s3, self.cache = _modules()
        self.hdr = hdr
        self.out = out
        self.cancelled = threading.Event()

    def emit(self, text):
        try:
            self.out.write(text.encode("utf-8", "surrogateescape"))
            self.out.flush()
        except (OSError, ValueError):  # the parent is gone
            self.cancelled.set()

    def read_commands(self, stdin):
        cache = self.cache
        for raw in stdin:
            line = raw.decode("utf-8", "surrogateescape").rstrip("\n")
            try:
                if line.startswith("A "):
                    cache.add_open_elsewhere(tuple(json.loads(line[2:])))
                elif line == "Q":
                    break
            except (ValueError, TypeError):
                continue
        self.cancelled.set()  # Q, or EOF: the parent is gone

    def run(self, stdin):
        cache = self.cache
        for key in self.hdr.get("open") or ():
            cache.add_open_elsewhere(tuple(key))
        threading.Thread(target=self.read_commands, args=(stdin,), daemon=True).start()
        self.emit("H\n")
        try:
            report = cache.run_sweep(
                self.hdr["cache_root"],
                self.hdr.get("limit_bytes"),
                self.hdr.get("limit_days"),
                cancel=self.cancelled.is_set,
            )
            self.emit("R " + json.dumps(report, separators=(",", ":")) + "\n")
        except Exception as e:
            text = " ".join(f"{type(e).__name__}: {e}".split())[:400]
            self.emit("U " + json.dumps(text) + "\n")
        t = os.times()
        self.emit(f"X {t.user:.2f} {t.system:.2f}\n")


def main():
    stdin, stdout = sys.stdin.buffer, sys.stdout.buffer
    hdr = json.loads(stdin.readline().decode("utf-8"))
    if sys.argv[1:2] == ["evict"]:
        try:
            os.nice(10)  # the walk is not urgent: the viewer's cores first
        except (AttributeError, OSError):
            pass
        sweeper = Sweeper(hdr, stdout)
        del hdr

        def on_stop(*_):
            sweeper.cancelled.set()

        signal.signal(signal.SIGTERM, on_stop)
        signal.signal(signal.SIGINT, on_stop)
        sweeper.run(stdin)
        os._exit(0)
    worker = Worker(hdr, stdout)
    del hdr

    def on_signal(*_):
        worker.stop = True  # the main loop wakes within BEAT; a lock here could deadlock

    signal.signal(signal.SIGTERM, on_signal)
    signal.signal(signal.SIGINT, on_signal)
    worker.run(stdin)
    os._exit(0)


if __name__ == "__main__":
    main()
