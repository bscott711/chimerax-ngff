"""A shared, read-through mirror of S3 stores on scratch, with a full-speed fill engine.

This module must not import chimerax (the portable tests run it outside ChimeraX).

One cache for the whole lab: every user and every machine that sees the cache folder uses the
same one. cache_status() says where it is and how it can be used:

  NGFF_CACHE_DIR set          that folder (created, mode 2770, when it does not exist), which
                              must be dedicated to the cache: empty, or already a cache folder
                              (it holds .ngff-cache); another non-empty folder turns the cache
                              off, because the cache deletes old data in what it owns;
                              set to an empty string, the cache is turned off
  not set                     DEFAULT_CACHE_DIR (never created: when it is missing, no cache)
  mode "rw"                   the folder is writable: reads are served from it and every object
                              fetched is written to it; start_mirror() fills it in the background
  mode "ro"                   readable but not writable: hits are served, misses are read from S3
                              and not written, no fill
  mode "off"                  missing, unreadable or turned off: reads go straight to S3; the
                              reason is in CacheStatus.reason (open.py logs it)

Nothing ever falls back to another folder (not /dev/shm, not the home folder).

Layout (an object is stored byte for byte, as on S3):

  <cache_dir>/<host>/<bucket>/<key>                 the mirror; a filled store directory is a
                                                    valid local zarr store
  <cache_dir>/.ngff-cache/stores/<host>/<bucket>/<hash of root key>/manifest.json, used
                                                    book-keeping: what the last listing said,
                                                    and a last-used stamp (the file's mtime)

<host> is the endpoint's host, with "_<port>" appended unless the port is the scheme's default
(endor.sdstate.edu_9000). No file name or file here holds a credential, header or signature.

Sharing: every directory made here has mode 2770 and every file 0660, set explicitly (the umask
does not matter), so the group can read, write and evict. Many processes use the cache at once:
a file is written to a temp name that carries host, pid and a random part and renamed into
place (atomic); there are no locks; two processes fetching one object waste one download and
corrupt nothing; a cached file that disappears under a reader (another process evicted it) is a
miss and is fetched again.

Reads
  read(key)        a cached file whose size matches the manifest (when the manifest knows the key)
                   is returned with no request. Else the object is fetched now on the caller's
                   thread (never queued behind fill work), checked (Content-Length, the manifest's
                   size) and returned at once. The MD5 (against the ETag, when it is a plain MD5)
                   and the write are deferred: the writer pool takes the bytes only when the
                   viewer has been idle for FILL_HOLD_OFF (a read in progress or waiting, or one
                   that ended less than that ago, keeps it off), checks the MD5 and writes; a body
                   that fails the MD5 is not written (the next read fetches it again). The bytes
                   waiting for that are bounded (DEFER_BYTES, NGFF_CACHE_DEFER_MB): a read whose
                   bytes would overflow the buffer is returned all the same and its file is not
                   written (the fill fetches it later). One fetch per object at a time: a second
                   reader (or the filler) takes the bytes of the fetch in flight, also while they
                   are waiting to be written (it checks the MD5 itself, once).
  read_range, read_suffix   from the cached file; a miss is a direct ranged read and puts the
                   whole object at the top of the fill queue.
  exists, list     from the manifest once a listing is complete, else from S3. A listing is
                   complete only when it finished during this open: a manifest read from disk or
                   left by an earlier open only gives sizes (for the cached-file check) and is
                   never the reason to answer "absent", also when the fresh listing fails.

Fill engine: start_mirror(url, root_key, planner) lists the store (one prefix per level array
the planner knows, several in parallel, plus the folder's own files), and the keys go into the
fill queue as the listing pages arrive: the fill starts within about a second of a cold open and
does not wait for the whole listing. A warm open starts from the persisted manifest at once
while a fresh listing runs; objects that changed upstream are dropped and fetched again. Keys
not listed yet are not "absent": a missing key is answered from the manifest only when the
listing is complete (finished during this open; see Reads).

The listing and the fill run in child processes (fillworker.py, stdlib only;
NGFF_CACHE_FILL_PROCS of them, default 2, sharing NGFF_CACHE_FILL_CONNECTIONS connections,
default 32), so the receive, the MD5 and the disk writes never share the viewer's GIL: a fill in
the viewer's process makes a cold read twice as slow, and one Python process cannot receive
faster than about 560 MB/s. The parent keeps the order (manifest, planner, boosts, set_view): it
sends each child a small window of objects at a time, in the planner's order, and takes the
listing's keys, and the results, from the children's lines; the credentials go to a child on its
stdin only, and a child skips an object whose file is already there with the listed size (the
parent makes no per-key lstat). The children also do the per-key work of the listing: a child
checks each key (check_key) and places it in its planner group with the rule the planner sent at
the start (fill.NGFFPlanner.group_rule), and sends a page as batches of one group each; the parent
takes a batch with a few dict updates and no work per key, and a child reports objects done in
batches too (fillworker.py, protocol). On a cold open the planner's shown time point (when its
folder can be named: fill.NGFFPlanner.shown_prefix) is listed first, then the arrays whole (the keys
that come twice are in the manifest and the queue once). An object the viewer is fetching when the
fill's turn for it comes (its flight is in the table until its file is written) is looked at again
later: by then a child finds the file, or the write was dropped and the child fetches it. A child
that does not start, does not say hello within HELLO_TIMEOUT, or dies, and
NGFF_CACHE_FILL_PROCS=0, give the in-process engine (one log line):
NGFF_CACHE_FILL_CONNECTIONS workers fetch on their own S3Client (their own connection pool). The
fill ends when the mirror stops, the parent exits or the pipe closes (a child exits at EOF).
Foreground reads use the shared 16-slot client, so they never wait for fill. With
FILL_CHILD_BUSY_CAP set (default None: off, the children do not slow the viewer) the children are
told by `C n` to have at most n requests in progress while the viewer is reading; the in-process
engine always does that: while the viewer is reading (a foreground read in progress or waiting,
and FILL_HOLD_OFF after the last one) at most FILL_BUSY_CAP (2) requests are in progress, all
`connections` when it is idle.
In the in-process engine fetched objects go to the writer pool, which verifies the MD5, writes
and renames; the bytes waiting for the pool are bounded (WRITE_QUEUE_BYTES), which slows the fill
down and never a foreground read. The order comes from a planner (fill.py): metadata, then
what is on screen, then the playhead forward, then the other levels. set_view re-orders what is
still queued.

Disposal (evict): NGFF_CACHE_MAX_GB (2000) and NGFF_CACHE_MAX_DAYS (14) for the whole shared
folder. Sizes are real disk usage (st_blocks * 512), in the cap and in the report. A sweep runs in a
child process (fillworker.py evict, nice 10; a thread of this process when there is no interpreter
or NGFF_CACHE_FILL_PROCS=0), so a walk of a large cache (tens of CPU-seconds and thousands of stat
calls) costs this process nothing, and never on the caller of open, resolve or start_mirror or on a
reader. The child is told which roots this process has open (also the ones opened while it walks)
and stops when this process exits. A sweep is started at mirror start at most every
max(EVICT_INTERVAL, EVICT_SPACING x the last sweep's duration); the duration is kept, with the time,
in the shared book-keeping file .ngff-cache/evicted (JSON, atomic, mode 0660 in the 2770 folder: any
lab user can write it); one more sweep runs when a fill that fetched something ends. Whole stores
go, least recently used first, by the mtime of the store's "used" marker
(touched at open and every couple of minutes while open; never atime). A store whose marker is
less than 30 minutes old is never removed (another process may have it open), nor one open in
this process; temp files go when more than an hour old; orphan files (no manifest covers them)
by their own mtime. Only what the cache owns is ever deleted: the <host>/<bucket> folders it wrote
in (those with book-keeping in .ngff-cache/stores/<host>/<bucket>) and .ngff-cache itself; any
other file in the cache folder is left alone, however old. Symlinks are never followed and nothing
outside the folder is touched.
"""

import atexit
import bisect
import collections
import hashlib
import itertools
import json
import os
import re
import socket
import stat
import subprocess
import sys
import threading
import time
from collections import deque, namedtuple
from urllib.parse import urlsplit

from . import s3
from .storage import S3Store, StorageError

DEFAULT_CACHE_DIR = "/mmfs1/scratch/jacks.local/microscopy/ngff-cache"
DEFAULT_FILL_CONNECTIONS = 32
DEFAULT_FILL_PROCS = 2
DEFAULT_MAX_GB = 2000.0
DEFAULT_MAX_DAYS = 14.0
DEFAULT_WRITERS = 16
DEFAULT_DEFER_MB = 512

DIR_MODE = 0o2770  # every directory made here (setgid: new entries keep the folder's group)
FILE_MODE = 0o660  # every file made here

BOOK = ".ngff-cache"  # book-keeping directory inside the cache dir (outside every mirror tree)
TMP_MARK = ".ngfftmp."  # in the name of a file being written, before os.replace
TMP_MAX_AGE = 3600.0  # a temp file older than this is stale (seconds)
ACTIVE_WINDOW = 1800.0  # a store used this recently is never evicted (seconds)
STAMP_INTERVAL = 120.0  # last-used stamp refresh while open (seconds)
EVICT_INTERVAL = 600.0  # at most one eviction walk per this at mirror start (seconds)
EVICT_SPACING = 10.0  # ... and not before this many times the last walk's duration have passed
WRITE_QUEUE_BYTES = 256 * 1024 * 1024  # most bytes waiting for the writer pool (fill waits)
LIST_WORKERS = 6  # listing requests in flight at most
GATE_TIMEOUT = 0.8  # the fill waits at most this long for the first page of every listing
FILL_BUSY_CAP = 2  # fill requests in progress at most while the viewer is reading (T08)
FILL_HOLD_OFF = 0.05  # s the viewer counts as reading after its last read ended
FILL_CHILD_BUSY_CAP = None  # requests in progress in all the fill children while the viewer reads
HELLO_TIMEOUT = 5.0  # s a fill child has to say hello before the in-process engine is used
MANIFEST_VERSION = 1

_MISSING = object()
_UNPLACED = object()  # a listed batch the child did not place (the planner has no group_rule)
_MD5 = re.compile(r"[0-9a-fA-F]{32}")
_HOST = re.sub(r"[^A-Za-z0-9-]", "_", socket.gethostname().split(".")[0]) or "host"


# ---------------------------------------------------------------------------
# Settings

CacheStatus = namedtuple("CacheStatus", "path mode reason")


def cache_status(environ=os.environ):
    """Where the shared cache is and how it can be used: CacheStatus(path, mode, reason).

    mode is "rw", "ro" or "off"; path is None when off; reason says why it is off or read-only
    ("" when rw). NGFF_CACHE_DIR names the folder (an empty value turns the cache off; a folder
    that does not exist is created); without it the lab's folder DEFAULT_CACHE_DIR is used, which
    is never created. Never any other place.

    The cache deletes old data (evict), so a writable folder is used read-write only when it is
    the cache's own: empty (it becomes one: BOOK is made in it) or already holding BOOK. Any other
    non-empty folder is off, with the reason; nothing in it is touched.
    """
    raw = environ.get("NGFF_CACHE_DIR")
    explicit = raw is not None
    if explicit and not raw.strip():
        return CacheStatus(None, "off", "NGFF_CACHE_DIR is empty, which turns the cache off")
    path = os.path.abspath(os.path.expanduser(raw.strip())) if explicit else DEFAULT_CACHE_DIR
    which = "NGFF_CACHE_DIR" if explicit else "the default cache folder"
    try:
        st = os.stat(path)
    except FileNotFoundError:
        if not explicit:
            return CacheStatus(None, "off", f"{which} {path} does not exist")
        try:
            make_dirs(path)
            st = os.stat(path)
        except OSError as e:
            return CacheStatus(None, "off", f"cannot create {which} {path} ({e.strerror or e})")
    except OSError as e:
        return CacheStatus(None, "off", f"cannot use {which} {path} ({e.strerror or e})")
    if not stat.S_ISDIR(st.st_mode):
        return CacheStatus(None, "off", f"{which} {path} is not a folder")
    if not os.access(path, os.R_OK | os.X_OK):
        return CacheStatus(None, "off", f"{which} {path} is not readable by you")
    if not os.access(path, os.W_OK | os.X_OK):
        return CacheStatus(path, "ro", f"{which} {path} is not writable by you")
    book = os.path.join(path, BOOK)
    if not _plain_dir_path(book):  # not a cache folder yet: only an empty folder becomes one
        try:
            names = os.listdir(path)
        except OSError as e:
            return CacheStatus(None, "off", f"cannot use {which} {path} ({e.strerror or e})")
        if names:
            return CacheStatus(
                None,
                "off",
                f"{path} is not empty and is not an ngff cache folder "
                "(NGFF_CACHE_DIR must name a dedicated folder)",
            )
        try:
            make_dirs(book)  # the folder itself is left as it is
        except OSError as e:
            return CacheStatus(None, "off", f"cannot use {which} {path} ({e.strerror or e})")
    return CacheStatus(path, "rw", "")


def _plain_dir_path(path):
    try:
        return stat.S_ISDIR(os.lstat(path).st_mode)
    except OSError:
        return False


def cache_dir(environ=os.environ):
    """The cache folder (absolute), or None when the cache is off (see cache_status)."""
    return cache_status(environ).path


def _number(environ, name, default, kind):
    try:
        value = kind(environ[name])
    except (KeyError, ValueError):
        return default
    return value if value > 0 else default


def fill_connections(environ=os.environ):
    return _number(environ, "NGFF_CACHE_FILL_CONNECTIONS", DEFAULT_FILL_CONNECTIONS, int)


def fill_procs(environ=os.environ):
    """Fill child processes (NGFF_CACHE_FILL_PROCS, default 2; 0 = fill in this process)."""
    try:
        return max(0, int(environ["NGFF_CACHE_FILL_PROCS"]))
    except (KeyError, ValueError):
        return DEFAULT_FILL_PROCS


def writers(environ=os.environ):
    return _number(environ, "NGFF_CACHE_WRITERS", DEFAULT_WRITERS, int)


def defer_bytes(environ=os.environ):
    """Most bytes of foreground reads that may wait to be checked and written (NGFF_CACHE_DEFER_MB,
    default 512). A read that would overflow it is not written (the fill fetches it later)."""
    return int(_number(environ, "NGFF_CACHE_DEFER_MB", DEFAULT_DEFER_MB, float) * 1024 * 1024)


def max_bytes(environ=os.environ):
    return int(_number(environ, "NGFF_CACHE_MAX_GB", DEFAULT_MAX_GB, float) * 1e9)


def max_days(environ=os.environ):
    return _number(environ, "NGFF_CACHE_MAX_DAYS", DEFAULT_MAX_DAYS, float)


# ---------------------------------------------------------------------------
# Names and paths


def host_dir(endpoint):
    """Directory name for an endpoint URL: the host, plus _<port> unless it is the default."""
    parts = urlsplit(endpoint if "://" in endpoint else "https://" + endpoint)
    default = 443 if parts.scheme == "https" else 80
    name = parts.hostname or ""
    if parts.port not in (None, default):
        name += f"_{parts.port}"
    name = re.sub(r"[^A-Za-z0-9._-]", "_", name)
    if not name or name.startswith("."):
        raise StorageError(f"cannot name a cache directory after endpoint {endpoint!r}")
    return name


def check_key(key):
    """Refuse a key that could leave the mirror tree: empty, a leading "/", a backslash or a
    "", "." or ".." segment (StorageError)."""
    if (
        not isinstance(key, str)
        or not key
        or key.startswith("/")
        or "\\" in key
        or "\0" in key
        or any(seg in ("", ".", "..") for seg in key.split("/"))
    ):
        raise StorageError(f"refusing unsafe object key {key!r}")
    if TMP_MARK in key.rpartition("/")[2]:
        raise StorageError(f"refusing object key {key!r}: reserved name")


def safe_key(key):
    try:
        check_key(key)
    except StorageError:
        return False
    return True


def _check_prefix(root):
    if root and any(seg in ("", ".", "..") for seg in root.split("/")) or "\\" in root:
        raise StorageError(f"refusing unsafe store key {root!r}")


def _overlap(a, b):
    """True when store roots a and b (key prefixes, "" = the whole bucket) share objects."""
    return a == "" or b == "" or a == b or a.startswith(b + "/") or b.startswith(a + "/")


def _covers(root, key):
    return root == "" or key.startswith(root + "/")


def book_dir(cache_root, host, bucket, root):
    return os.path.join(
        cache_root, BOOK, "stores", host, bucket, hashlib.sha1(root.encode()).hexdigest()[:16]
    )


def make_dirs(path):
    """Create path and every missing parent, each new directory with mode 2770 (an explicit
    chmod after the mkdir: the umask does not matter). A directory made by someone else in the
    meantime is left as it is."""
    path = os.path.abspath(path)
    missing = []
    p = path
    while not os.path.isdir(p):
        missing.append(p)
        parent = os.path.dirname(p)
        if parent == p:
            break
        p = parent
    for d in reversed(missing):
        try:
            os.mkdir(d)
        except FileExistsError:
            continue
        try:
            os.chmod(d, DIR_MODE)
        except OSError:
            pass


def _tmp_name(path):
    return f"{path}{TMP_MARK}{_HOST}.{os.getpid()}.{os.urandom(4).hex()}"


def write_atomic(path, data, mode=FILE_MODE):
    """Write data to path through a temp file in the same directory, then os.replace. The temp
    name carries host, pid and a random part (two writers never share one); the file gets mode
    (fchmod, not the umask's idea of it) before it is renamed into place."""
    tmp = _tmp_name(path)
    try:
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, mode)
        try:
            os.fchmod(fd, mode)
        except BaseException:
            os.close(fd)
            raise
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def touch_file(path):
    """Set the mtime of path to now, making the file (mode 0660, empty) when it is missing."""
    try:
        os.utime(path, None)
        return
    except FileNotFoundError:
        pass
    except OSError:
        return
    try:
        make_dirs(os.path.dirname(path))
        write_atomic(path, b"")
    except OSError:
        pass


def touch_stamp(book):
    """Mark a store as used now (the mtime of its "used" file)."""
    touch_file(os.path.join(book, "used"))


# ---------------------------------------------------------------------------
# Manifest


class Manifest:
    """What a listing said: key -> (size, etag) for every object under the root key. Only a
    complete manifest, one made by a listing that finished during this open, says a key is
    absent. Any other (the listing is still running or failed, or it was read from disk or left
    by an earlier open) gives sizes for the cached-file check and nothing more: a key it does not
    have is asked of S3."""

    def __init__(self, root, entries, complete=True):
        self.root = root
        self.entries = entries
        self.complete = complete
        self._sorted = None
        self._lock = threading.Lock()

    def covers(self, prefix):
        return _covers(self.root, prefix)

    def keys_with_prefix(self, prefix):
        with self._lock:
            if self._sorted is None:
                self._sorted = sorted(self.entries)
            keys = self._sorted
        out = []
        for i in range(bisect.bisect_left(keys, prefix), len(keys)):
            if not keys[i].startswith(prefix):
                break
            out.append(keys[i])
        return out


class _Root:
    """One open store root of a MirrorStore."""

    __slots__ = ("prefix", "manifest", "book", "last_touch")

    def __init__(self, prefix, book):
        self.prefix = prefix
        self.manifest = None
        self.book = book
        self.last_touch = 0.0


class _Flight:
    """One object being fetched (and then written); waiters block on event. The entry stays
    in the table until the file is written, so a reader that arrives meanwhile gets the bytes
    and makes no second request. verified is False for a fill fetch whose MD5 has not been
    checked yet (the writer does that); a waiter then checks it itself."""

    __slots__ = ("event", "data", "error", "verified", "etag", "size")

    def __init__(self):
        self.event = threading.Event()
        self.data = None
        self.error = None
        self.verified = True
        self.etag = ""
        self.size = None


class _Job:
    """One object waiting for the writer pool."""

    __slots__ = (
        "path",
        "full",
        "data",
        "nbytes",
        "flight",
        "verify",
        "etag",
        "size",
        "client",
        "on_done",
        "fill",
    )

    def __init__(
        self,
        path,
        full,
        data,
        flight,
        verify=False,
        etag="",
        size=None,
        client=None,
        on_done=None,
        fill=False,
    ):
        self.path, self.full, self.data, self.flight = path, full, data, flight
        self.nbytes = len(data)
        self.verify, self.etag, self.size, self.client = verify, etag, size, client
        self.on_done, self.fill = on_done, fill


# ---------------------------------------------------------------------------
# The store


class MirrorStore(S3Store):
    """An S3Store that reads through the shared cache. Keys are bucket keys (prefix "").

    readonly: the cache folder is readable but not writable: hits are served, misses are read
    from S3 and nothing is written (no manifest, no marker, no fill)."""

    def __init__(self, bucket, prefix, client, cache_root, readonly=False):
        super().__init__(bucket, prefix, client)
        if not bucket or bucket in (".", "..") or "/" in bucket or "\\" in bucket:
            raise StorageError(f"refusing unsafe bucket name {bucket!r}")
        _check_prefix(self.prefix)
        self.cache_root = os.path.abspath(cache_root)
        self.readonly = bool(readonly)
        self.host = host_dir(client.endpoint)
        self.base = os.path.join(self.cache_root, self.host, bucket)
        self.write_errors = 0
        self.write_limit = WRITE_QUEUE_BYTES
        self.defer_limit = defer_bytes()
        self.dropped_writes = 0  # foreground writes dropped because the defer buffer was full
        self.rejected_bodies = 0  # foreground bodies whose MD5 failed at write time (not written)
        self.peak_wbytes = 0  # most bytes that waited for the writer pool at once
        self._roots = {}
        self._engines = []
        self._inflight = {}
        self._flock = threading.Lock()
        self._fg_active = 0
        self._fg_last_end = 0.0  # time.monotonic() when a foreground read last ended
        self._good_dirs = set()
        self._top_ok = False
        self._fill_clients = {}
        # the writer pool: foreground jobs are written before fill jobs
        self._wcond = threading.Condition()
        self._wq_fg = deque()
        self._wq_fill = deque()
        self._wbytes = 0  # fill bytes queued or being written
        self._dbytes = 0  # foreground bytes waiting for the viewer to be idle, or being written
        self._watching = False  # one writer thread times the viewer's idleness
        self._wjobs = 0  # jobs queued or being written
        self._wthreads = []
        self._wclosed = False
        self._nwriters = writers()

    def __repr__(self):
        return (
            f"MirrorStore({self.bucket!r}, {self.prefix!r}, {self.client!r}, "
            f"cache={self.cache_root!r})"
        )

    # -- paths ---------------------------------------------------------------

    def path_of(self, full):
        """Local path of a bucket key (StorageError for an unsafe key)."""
        check_key(full)
        return os.path.join(self.base, *full.split("/"))

    def _ensure_dir(self, d):
        """Make directory d (below this store's base) with mode 2770, once.

        The cache folder is made if it is missing; a new directory is made straight under a
        parent already known to be good (one mkdir and one chmod: GPFS makes these dear), and
        one that is already there must be a real directory, not a symlink (so a write cannot be
        led out of the cache folder)."""
        good = self._good_dirs
        if d in good:
            return
        if not self._top_ok:
            make_dirs(self.cache_root)
            # this pair's book-keeping folder: what marks <host>/<bucket> as ours for evict()
            make_dirs(os.path.join(self.cache_root, BOOK, "stores", self.host, self.bucket))
            self._top_ok = True
        if len(d) <= len(self.cache_root):  # the cache folder itself (checked above)
            good.add(d)
            return
        parent = os.path.dirname(d)
        for _attempt in range(3):
            self._ensure_dir(parent)
            try:
                os.mkdir(d)
            except FileExistsError:  # there already: it must be a real directory, not a link
                if not stat.S_ISDIR(os.lstat(d).st_mode):
                    raise OSError(f"{d} is not a directory of the cache") from None
                break
            except FileNotFoundError:  # the parent was pruned meanwhile
                good.discard(parent)
                continue
            else:
                try:
                    os.chmod(d, DIR_MODE)
                except OSError:
                    pass
                break
        else:
            raise FileNotFoundError(d)
        good.add(d)

    # -- roots and manifests -------------------------------------------------

    def add_root(self, root):
        _check_prefix(root)
        with self._flock:
            r = self._roots.get(root)
            if r is None:
                r = self._roots[root] = _Root(
                    root, book_dir(self.cache_root, self.host, self.bucket, root)
                )
            return r

    def _root_for(self, full):
        best = None
        for r in tuple(self._roots.values()):
            if _covers(r.prefix, full) and (best is None or len(r.prefix) > len(best.prefix)):
                best = r
        return best

    def _touch(self, root):
        if self.readonly:
            return
        now = time.monotonic()
        if now - root.last_touch < STAMP_INTERVAL:
            return
        root.last_touch = now
        touch_stamp(root.book)

    def _lookup(self, full):
        """(root, manifest-or-None, (size, etag)-or-None) for a bucket key."""
        root = self._root_for(full)
        if root is None:
            return None, None, None
        self._touch(root)
        man = root.manifest
        return root, man, (man.entries.get(full) if man is not None else None)

    @staticmethod
    def _absent(man, full, info):
        return man is not None and man.complete and info is None and man.covers(full)

    def save_manifest(self, root, man):
        if self.readonly:
            return
        r = self.add_root(root)
        doc = {
            "version": MANIFEST_VERSION,
            "host": self.host,
            "bucket": self.bucket,
            "root": root,
            "listed": time.time(),
            "entries": {k: [s, e] for k, (s, e) in man.entries.items()},
        }
        try:
            make_dirs(r.book)
            write_atomic(
                os.path.join(r.book, "manifest.json"),
                json.dumps(doc, separators=(",", ":")).encode(),
            )
            touch_stamp(r.book)
        except OSError:
            self._write_error()

    def load_manifest(self, root):
        """The persisted manifest of a root (never complete: it is not from this open), or None."""
        r = self.add_root(root)
        try:
            with open(os.path.join(r.book, "manifest.json"), "rb") as f:
                doc = json.loads(f.read())
            if (
                doc.get("version") != MANIFEST_VERSION
                or doc.get("root") != root
                or doc.get("bucket") != self.bucket
                or doc.get("host") != self.host
            ):
                return None
            entries = {k: (v[0], v[1]) for k, v in doc["entries"].items()}
        except (OSError, ValueError, KeyError, TypeError, IndexError, AttributeError):
            return None
        return Manifest(root, entries, complete=False)  # a past listing: sizes, never "absent"

    def forget(self, full):
        """Drop a cached object (file and in-memory metadata); used when it changed upstream."""
        if not self.readonly:
            try:
                path = self.path_of(full)
                if stat.S_ISREG(os.lstat(path).st_mode):
                    os.unlink(path)
            except (OSError, StorageError):
                pass
        with self._meta_lock:
            self._meta.pop(full, None)

    def _write_error(self):
        with self._flock:
            self.write_errors += 1

    # -- fill clients and engines ------------------------------------------------

    def _own_client(self, key, connections):
        with self._flock:
            c = self._fill_clients.get(key)
            if c is None:
                c = self._fill_clients[key] = s3.S3Client(
                    self.client.endpoint,
                    self.client.credentials,
                    self.client.region,
                    max_connections=connections,
                    timeout=self.client.timeout,
                )
            return c

    def fill_client(self, connections):
        """The S3Client with its own pool that fill workers use."""
        return self._own_client(connections, connections)

    def list_client(self):
        """The S3Client with its own pool that listings use (they never wait behind fill)."""
        return self._own_client("list", LIST_WORKERS)

    def fg_busy(self):
        """True while a foreground request is being served or waits for a connection."""
        return self._fg_active > 0 or self.client.waiting > 0

    def _enter_fg(self):
        with self._flock:
            self._fg_active += 1
        if FILL_CHILD_BUSY_CAP is not None:
            for engine in tuple(self._engines):
                engine._fg_changed()

    def _leave_fg(self):
        with self._flock:
            self._fg_active -= 1
            self._fg_last_end = time.monotonic()
        for engine in tuple(self._engines):  # held-back fill workers need not poll
            engine._fg_changed()

    def close(self):
        """Stop this store's mirrors, the writer pool and the fill connections."""
        for engine in tuple(self._engines):
            engine.stop()
        with self._wcond:
            self._wclosed = True
            threads = list(self._wthreads)
            self._wcond.notify_all()
        deadline = time.monotonic() + 1.0
        for t in threads:
            t.join(max(0.0, deadline - time.monotonic()))
        with self._flock:
            clients, self._fill_clients = list(self._fill_clients.values()), {}
        for c in clients:
            c.close()

    def _boost(self, full):
        for engine in tuple(self._engines):
            if engine.root_prefix_covers(full):
                engine.boost(full)

    # -- cached files ----------------------------------------------------------

    def cached_ok(self, full, size):
        """True when a regular file of the right size is cached for the key."""
        try:
            st = os.lstat(self.path_of(full))
        except OSError:
            return False
        return stat.S_ISREG(st.st_mode) and (size is None or st.st_size == size)

    def _from_cache(self, path, size):
        """The cached bytes, or None (absent, gone, unreadable, or not the manifest's size). A
        file that vanishes (another process evicted it) is a miss, never an error."""
        try:
            with open(path, "rb") as f:
                if size is not None and os.fstat(f.fileno()).st_size != size:
                    return None
                data = f.read()
        except OSError:
            return None
        if size is not None and len(data) != size:
            return None
        return data

    def _commit(self, path, data):
        """Write one object (directory, temp file, rename). A directory that was pruned or is
        still being made by another process is tried again; any other failure is counted."""
        d = os.path.dirname(path)
        for attempt in range(4):
            try:
                self._ensure_dir(d)
                write_atomic(path, data)
                return True
            except (FileNotFoundError, PermissionError):
                self._good_dirs.discard(d)
                time.sleep(0.01 * (attempt + 1))
            except OSError:
                break
        self._write_error()
        return False

    # -- the writer pool ---------------------------------------------------------

    def _ensure_writers(self):
        """Start the writer threads (caller holds _wcond)."""
        while len(self._wthreads) < self._nwriters:
            t = threading.Thread(
                target=self._writer, name=f"ngff-write-{len(self._wthreads)}", daemon=True
            )
            self._wthreads.append(t)
            t.start()

    def _submit(self, job, block, stop=None):
        """Queue a write. block=True (fill) waits while too many bytes wait already; a
        foreground job (the viewer's read, written when the viewer is idle) never waits: when its
        bytes would overflow the defer buffer (defer_limit) it is dropped, the fill fetches that
        object later. False when nothing is queued (dropped, the pool is closed or stop() says
        so)."""
        with self._wcond:
            if block:
                while (
                    self._wbytes > 0
                    and self._wbytes + job.nbytes > self.write_limit
                    and not self._wclosed
                    and not (stop and stop())
                ):
                    self._wcond.wait(0.05)
            if self._wclosed or (stop and stop()):
                queued = False
            elif not job.fill and self._dbytes + job.nbytes > self.defer_limit:
                self.dropped_writes += 1
                queued = False
            else:
                if job.fill:
                    self._wq_fill.append(job)
                    self._wbytes += job.nbytes
                    self.peak_wbytes = max(self.peak_wbytes, self._wbytes)
                else:
                    self._wq_fg.append(job)
                    self._dbytes += job.nbytes
                self._wjobs += 1
                self._ensure_writers()
                self._wcond.notify()
                queued = True
        if not queued:
            self._drop(job.full, job.flight)
        return queued

    def _viewer_idle(self):
        """True when no foreground request is in progress or waiting and the last one ended at
        least FILL_HOLD_OFF ago: the deferred writes may start."""
        return not self.fg_busy() and time.monotonic() - self._fg_last_end >= FILL_HOLD_OFF

    def _idle_wait(self):
        """How long until the viewer may be idle (a read in progress is polled; its end is not
        signalled here)."""
        if self.fg_busy():
            return 0.05
        return max(0.001, min(0.05, FILL_HOLD_OFF - (time.monotonic() - self._fg_last_end)))

    def _next_job(self):
        """The job a writer may take now, or None (caller holds _wcond). A fill job goes at
        once (the fill holds itself back while the viewer reads); a foreground job only when the
        viewer is idle."""
        if self._wq_fg and self._viewer_idle():
            return self._wq_fg.popleft()
        if self._wq_fill:
            return self._wq_fill.popleft()
        return None

    def _writer(self):
        while True:
            with self._wcond:
                job = None
                while job is None:
                    if self._wclosed:
                        return
                    job = self._next_job()
                    if job is not None:
                        break
                    # foreground jobs wait for the viewer to be idle, and nothing signals that:
                    # one writer at a time looks at the clock, the others sleep
                    watch = bool(self._wq_fg) and not self._watching
                    if watch:
                        self._watching = True
                    try:
                        self._wcond.wait(self._idle_wait() if watch else None)
                    finally:
                        if watch:
                            self._watching = False
                if self._wq_fill or (self._wq_fg and self._viewer_idle()):
                    self._wcond.notify()  # more to do: wake another writer
            try:
                self._run_job(job)
            finally:
                with self._wcond:
                    if job.fill:
                        self._wbytes -= job.nbytes
                    else:
                        self._dbytes -= job.nbytes
                    self._wjobs -= 1
                    self._wcond.notify_all()

    def _run_job(self, job):
        err = None
        nbytes = job.nbytes
        try:
            data = job.data
            if job.verify:  # the MD5 is checked here, before anything is committed
                if self._problem(data, job.etag, job.size):
                    if job.client is None:  # a foreground read: it has its bytes; no file, the
                        data = None  # entry stays a miss and the next read fetches it again
                        with self._flock:
                            self.rejected_bodies += 1
                    else:  # a fill fetch: once more
                        data = self._download(job.full, job.size, job.client, attempts=1)
                        if data is None:
                            raise StorageError(
                                f"s3://{self.bucket}/{job.full}: gone since the listing"
                            )
                        nbytes = len(data)
                else:
                    job.flight.verified = True
            if data is not None:
                self._commit(job.path, data)
        except Exception as e:
            err = e
        finally:
            self._drop(job.full, job.flight)
        job.data = None
        if job.on_done is not None:
            job.on_done(None if err else nbytes, err, True)

    def wait_writes(self, timeout=None):
        """Block until every queued write is done; True when it is."""
        with self._wcond:
            return self._wcond.wait_for(lambda: self._wjobs == 0, timeout)

    # -- fetching: one request per object at a time ----------------------------

    @staticmethod
    def _problem(body, etag, size, md5=True):
        """ "" when the bytes are what the listing and the ETag say, else what is wrong
        (md5=False: the size only)."""
        if size is not None and len(body) != size:
            return f"{len(body)} bytes, the listing says {size}"
        if md5 and _MD5.fullmatch(etag or "") and hashlib.md5(body).hexdigest() != etag.lower():
            return "the MD5 of the bytes differs from the ETag"
        return ""

    def _get(self, full, size, client, attempts=2, md5=True):
        """(validated bytes, etag) of the object, None when it does not exist. get_object has
        compared the body with Content-Length; md5=False leaves the MD5 to the caller."""
        problem = ""
        for _attempt in range(attempts):
            got = client.get_object(self.bucket, full)
            if got is None:
                return None
            body, etag = got
            problem = self._problem(body, etag, size, md5)
            if not problem:
                return body, etag
        raise StorageError(f"s3://{self.bucket}/{full}: bad download ({problem})")

    def _download(self, full, size, client, attempts=2):
        """Validated bytes of the object (None when it does not exist)."""
        got = self._get(full, size, client, attempts)
        return None if got is None else got[0]

    def _join(self, full):
        """(flight, leader): the fetch in flight for the key, or a new one this caller leads."""
        with self._flock:
            flight = self._inflight.get(full)
            lead = flight is None
            if lead:
                flight = self._inflight[full] = _Flight()
        return flight, lead

    def _drop(self, full, flight):
        with self._flock:
            if self._inflight.get(full) is flight:
                del self._inflight[full]

    def fetch(self, full, size):
        """Bytes of one object for a reader (cache, an in-flight fetch, or S3); None when it
        does not exist.

        The leader of a fetch downloads and checks the length (Content-Length, and the manifest's
        size when it has one), publishes the bytes to every waiter, hands them to the deferred
        writer (MD5 against the ETag, then the file, when the viewer is idle) and returns at once.
        A waiter checks the MD5 itself. An error reaches every waiter."""
        path = self.path_of(full)
        flight, lead = self._join(full)
        if not lead:
            flight.event.wait()
            if flight.error is not None:
                raise flight.error
            data = flight.data
            if data is not None and not flight.verified:  # a fill fetch, not checked yet
                if self._problem(data, flight.etag, size if size is not None else flight.size):
                    return self._download(full, size, self.client)
                flight.verified = True
            return data
        self._enter_fg()
        fresh = False
        try:
            got = self._get(full, size, self.client, md5=False)
            if got is not None:
                data, flight.etag = got
                flight.size = size
                flight.verified = False  # the writer checks the MD5; a waiter checks it itself
                fresh = True
            else:
                data = None
            flight.data = data
        except BaseException as e:
            flight.error = e
            self._drop(full, flight)
            flight.event.set()
            raise
        finally:
            self._leave_fg()
        flight.event.set()
        if fresh and not self.readonly:
            self._submit(
                _Job(path, full, data, flight, verify=True, etag=flight.etag, size=size),
                block=False,
            )
        else:
            self._drop(full, flight)
        return data

    def fetch_fill(self, full, size, client, on_done, stop=None):
        """The fill's fetch of one object: download on client, hand the bytes (unchecked) to the
        writer pool, which verifies the MD5, writes and renames. on_done(nbytes, error, fetched)
        is called exactly once, on this thread or a writer's (nbytes None: the object is gone).
        Waits only when the writer pool holds too many bytes. Returns False when nothing was
        queued and on_done will not be called (stopped or closed)."""
        path = self.path_of(full)
        flight, lead = self._join(full)
        if not lead:  # a reader has it: it writes the file
            flight.event.wait()
            if flight.error is not None:
                raise flight.error
            on_done(None if flight.data is None else len(flight.data), None, False)
            return True
        try:
            data = self._from_cache(path, size)
            if data is None:
                got = client.get_object(self.bucket, full)
                if got is not None:
                    data, flight.etag = got
                    flight.size = size
                    flight.verified = False
            else:
                flight.verified = True
            flight.data = data
        except BaseException as e:
            flight.error = e
            self._drop(full, flight)
            flight.event.set()
            raise
        flight.event.set()
        if data is None or flight.verified:  # gone, or found on disk after all
            self._drop(full, flight)
            on_done(None if data is None else len(data), None, False)
            return True
        return self._submit(
            _Job(
                path,
                full,
                data,
                flight,
                verify=True,
                etag=flight.etag,
                size=size,
                client=client,
                on_done=on_done,
                fill=True,
            ),
            block=True,
            stop=stop,
        )

    # -- the S3Store methods ---------------------------------------------------

    def _read_object(self, key):
        check_key(key)
        full = self._full(key)
        check_key(full)
        root, man, info = self._lookup(full)
        if self._absent(man, full, info):
            return None
        size = info[0] if info else None
        data = self._from_cache(self.path_of(full), size)
        if data is not None:
            return data
        return self.fetch(full, size)

    def read(self, key):
        if not self._is_metadata(key):
            return self._read_object(key)
        with self._meta_lock:
            data = self._meta.get(key, _MISSING)
        if data is _MISSING:
            data = self._read_object(key)
            with self._meta_lock:
                self._meta[key] = data
        return data

    def _open_cached(self, full, size):
        """(file, size) of a cached object, or None; the caller closes the file."""
        try:
            f = open(self.path_of(full), "rb")
        except OSError:
            return None
        try:
            n = os.fstat(f.fileno()).st_size
        except OSError:
            f.close()
            return None
        if size is not None and n != size:
            f.close()
            return None
        return f, n

    def read_range(self, key, start, length):
        check_key(key)
        full = self._full(key)
        check_key(full)
        if length <= 0:
            return b""
        root, man, info = self._lookup(full)
        if self._absent(man, full, info):
            return None
        opened = self._open_cached(full, info[0] if info else None)
        if opened is not None:
            f, n = opened
            with f:
                if start >= n:  # what S3 answers with 416
                    raise StorageError(
                        f"{self.url(key)}: range not satisfiable (starts at {start}, size {n})"
                    )
                f.seek(start)
                return f.read(length)
        self._boost(full)
        self._enter_fg()
        try:
            return self.client.get_range(self.bucket, full, start, length)
        finally:
            self._leave_fg()

    def read_suffix(self, key, length):
        check_key(key)
        full = self._full(key)
        check_key(full)
        if length <= 0:
            return b""
        root, man, info = self._lookup(full)
        if self._absent(man, full, info):
            return None
        opened = self._open_cached(full, info[0] if info else None)
        if opened is not None:
            f, n = opened
            with f:
                if n == 0:  # what S3 answers with 416
                    raise StorageError(f"{self.url(key)}: range not satisfiable (empty file)")
                f.seek(max(0, n - length))
                return f.read()
        self._boost(full)
        self._enter_fg()
        try:
            return self.client.get_suffix(self.bucket, full, length)
        finally:
            self._leave_fg()

    def exists(self, key):
        check_key(key)
        full = self._full(key)
        check_key(full)
        root, man, info = self._lookup(full)
        if man is not None and man.complete and man.covers(full):
            return info is not None
        if self._is_metadata(key):
            return self.read(key) is not None
        if self.cached_ok(full, info[0] if info else None):
            return True
        return self.client.head(self.bucket, full) is not None

    def list(self, prefix=""):
        full = self._full("") + "/" + prefix if self.prefix else prefix
        root = self._root_for(full)
        man = root.manifest if root is not None else None
        if man is not None and man.complete and man.covers(full):
            cut = len(self.prefix) + 1 if self.prefix else 0
            return sorted(k[cut:] for k in man.keys_with_prefix(full))
        return super().list(prefix)


# ---------------------------------------------------------------------------
# Open roots and running mirrors (this process)

_open_roots = collections.Counter()  # (cache_root, host, bucket, root) -> mirrors open on it
_open_elsewhere = (
    set()
)  # roots open in the process that asked this one for a sweep (fillworker.py evict)
_registry_lock = threading.Lock()
_running = set()
_sweeps = set()  # the eviction children running now


def _open_add(key):
    with _registry_lock:
        _open_roots[key] += 1
        sweeps = list(_sweeps)
    for sweep in sweeps:  # a sweep that began before this open must know it too
        sweep.tell_open(key)


def _open_remove(key):
    with _registry_lock:
        _open_roots[key] -= 1
        if _open_roots[key] <= 0:
            del _open_roots[key]


def add_open_elsewhere(key):
    """In an eviction child: the parent has this root (cache_root, host, bucket, root) open."""
    with _registry_lock:
        _open_elsewhere.add(tuple(key))


def _is_open(cache_root, host, bucket, root):
    with _registry_lock:
        return any(
            cr == cache_root and h == host and b == bucket and _overlap(r, root)
            for (cr, h, b, r) in itertools.chain(_open_roots, _open_elsewhere)
        )


def stop_all(timeout=1.0):
    """Stop every running mirror of this process (atexit, storage.clear_stores)."""
    with _registry_lock:
        engines = list(_running)
    deadline = time.monotonic() + timeout
    for engine in engines:
        engine.stop(max(0.05, deadline - time.monotonic()))


atexit.register(stop_all, 0.5)


# ---------------------------------------------------------------------------
# The fill engine

Progress = namedtuple("Progress", "objects_done objects_total bytes_done bytes_total")

_PYTHON_NAME = re.compile(r"python[0-9.]*(\.exe)?", re.IGNORECASE)


def _fill_python():
    """The interpreter that runs the fill children, or None. Inside ChimeraX sys.executable is
    the launcher, not a Python: the interpreter is then the one in sys.prefix."""
    exe = sys.executable or ""
    if _PYTHON_NAME.fullmatch(os.path.basename(exe)) and os.path.isfile(exe):
        return exe
    if os.name == "nt":
        names = [os.path.join(sys.prefix, "python.exe")]
    else:
        v = sys.version_info
        names = [
            os.path.join(sys.prefix, "bin", n)
            for n in (f"python{v[0]}.{v[1]}", f"python{v[0]}", "python")
        ]
    for path in names:
        if os.path.isfile(path) and os.access(path, os.X_OK):
            return path
    return None


def _worker_script():
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), "fillworker.py")


def _child_error(text):
    """An exception for the text of a child's report ("Name: message")."""
    name, _, message = text.partition(": ")
    return StorageError(message) if name == "StorageError" else RuntimeError(text)


class _FillChild:
    """One fill child process (fillworker.py) as the parent sees it: its pipes, the objects it
    was sent and has not answered, and a thread that turns its lines into calls on the mirror.
    The window of objects the parent sends is small, so a write to the child never blocks."""

    def __init__(self, mirror, index, proc, threads):
        self.m = mirror
        self.index = index
        self.proc = proc
        self.threads = threads
        self.window = 2 * threads  # objects sent and not answered, at most
        self.cap = threads  # the last `C n` sent
        self.hello = threading.Event()
        self.dead = False  # the pipe closed
        self.detached = False  # the mirror gave this child up: its lines are ignored
        self.cpu = None  # (user, system) seconds, from its last line
        self.inflight = {}  # key -> deque of the sizes sent under it
        self.n_out = 0
        self._lock = threading.Lock()  # inflight
        self._wlock = threading.Lock()  # writes to stdin
        self._stdin_open = True
        self.reader = threading.Thread(
            target=self._read, name=f"ngff-fill-read-{index}", daemon=True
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

    def outstanding(self):
        return self.n_out

    def add(self, pairs):
        """[(key, size)] was sent (call before the line is written: the answer may come back
        at once)."""
        with self._lock:
            for key, size in pairs:
                self.inflight.setdefault(key, deque()).append(size)
            self.n_out += len(pairs)

    def take(self, keys):
        """The sizes of the oldest object sent under each of keys that the child was sent and has
        not answered (keys it was not sent, or answers after detach(), are left out), as a list of
        (key, size)."""
        got = []
        with self._lock:
            if self.detached:
                return got
            inflight = self.inflight
            for key in keys:
                waiting = inflight.get(key)
                if not waiting:
                    continue
                got.append((key, waiting.popleft()))
                if not waiting:
                    del inflight[key]
            self.n_out -= len(got)
        return got

    def discard(self, pairs):
        """The objects (key, size) that could not be sent after all."""
        with self._lock:
            for key, size in pairs:
                waiting = self.inflight.get(key)
                if waiting and size in waiting:
                    waiting.remove(size)
                    self.n_out -= 1
                    if not waiting:
                        del self.inflight[key]

    def detach(self):
        """Give the child up: [(key, size)] it was sent and has not answered."""
        with self._lock:
            self.detached = True
            lost = [(k, size) for k, waiting in self.inflight.items() for size in waiting]
            self.inflight, self.n_out = {}, 0
        self.request_stop()
        return lost

    def request_stop(self):
        """Tell the child to stop (Q, then EOF); never blocks."""
        self.send("Q\n")
        with self._wlock:
            self._stdin_open = False
            try:
                self.proc.stdin.close()
            except (OSError, ValueError):
                pass

    def reap(self, budget):
        """Wait up to budget s for the child to exit, then terminate it, then kill it."""
        proc = self.proc
        try:
            proc.wait(max(0.0, budget))
            return
        except subprocess.TimeoutExpired:
            pass
        proc.terminate()
        try:
            proc.wait(0.3)
        except subprocess.TimeoutExpired:
            proc.kill()
            try:
                proc.wait(0.5)
            except subprocess.TimeoutExpired:
                pass

    def _read(self):
        m = self.m
        page, common = [], []
        try:
            for raw in self.proc.stdout:
                if self.detached:
                    continue
                line = raw.decode("utf-8", "surrogateescape")
                if line.endswith("\n"):
                    line = line[:-1]
                tag, _, rest = line.partition(" ")
                try:
                    if tag == "B":
                        page.append(json.loads(rest))
                    elif tag == "E":
                        m._child_done(self, json.loads(rest))
                    elif tag == "V":
                        common.append(rest)
                    elif tag == "Z":
                        m._lister_page(self, rest, page, common)
                        page, common = [], []
                    elif tag == "Y":
                        m._lister_done(self, rest, None)
                    elif tag == "U":
                        prefix, text = json.loads(rest)
                        m._lister_done(self, prefix, text)
                    elif tag in "GMF":
                        m._child_report(self, tag, rest)
                    elif tag == "H":
                        self.hello.set()
                    elif tag == "X":
                        user, system = rest.split()
                        self.cpu = (float(user), float(system))
                        m._note_cpu(self.cpu)
                except (
                    ValueError,
                    TypeError,
                    IndexError,
                    KeyError,
                ):  # a line this parent cannot read
                    continue
        finally:
            self.dead = True
            try:
                self.proc.stdout.close()
            except (OSError, ValueError):
                pass
            m._child_gone(self)


class _Sweep:
    """One eviction sweep in a child process (fillworker.py evict): the walk's CPU and its
    thousands of stat calls are not the viewer's. The child is told which roots this process has
    open, and every one opened while it walks. It stops when this process exits (its stdin
    closes) or cancel() is called."""

    def __init__(self, cache_root, limit_bytes, limit_days):
        self.cache_root = cache_root
        self.limits = (limit_bytes, limit_days)
        self.proc = None
        self.cpu = None
        self._wlock = threading.Lock()
        self._stdin_open = True
        self._started = False  # the header line has been written
        self._early = []  # "A" lines asked for before that: they follow the header

    def _send(self, text):
        with self._wlock:
            if not self._stdin_open or self.proc is None:
                return False
            try:
                self.proc.stdin.write(text.encode("utf-8", "surrogateescape"))
                self.proc.stdin.flush()
            except (OSError, ValueError):
                return False
        return True

    def tell_open(self, key):
        line = "A " + json.dumps(list(key)) + "\n"
        with self._wlock:
            if not self._started:  # the child parses its first line as the header: wait
                self._early.append(line)
                return
        self._send(line)

    def _send_header(self, header):
        """The header line, then the "A" lines that were asked for before it was written."""
        first = (json.dumps(header) + "\n").encode("utf-8", "surrogateescape")
        with self._wlock:
            if not self._stdin_open or self.proc is None:
                return False
            try:
                self.proc.stdin.write(first)
                for line in self._early:
                    self.proc.stdin.write(line.encode("utf-8", "surrogateescape"))
                self._early = []
                self.proc.stdin.flush()
            except (OSError, ValueError):
                return False
            self._started = True
        return True

    def cancel(self):
        self._send("Q\n")
        with self._wlock:
            self._stdin_open = False
            try:
                self.proc.stdin.close()
            except (AttributeError, OSError, ValueError):
                pass

    def run(self):
        """The sweep's report (a dict) once the child is done; None when no child could be started
        (the caller sweeps on its own thread then). Blocks: call it on a thread of its own."""
        python = _fill_python()
        script = _worker_script()
        if python is None or not os.path.isfile(script):
            return None
        env = {k: v for k, v in os.environ.items() if not k.startswith("AWS_")}
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
        try:
            proc = subprocess.Popen(
                [python, "-I", script, "evict"],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                env=env,
                creationflags=flags,
            )
        except OSError:
            return None
        self.proc = proc
        hello = threading.Event()

        def no_hello():
            if not hello.is_set():
                proc.kill()

        timer = threading.Timer(HELLO_TIMEOUT, no_hello)
        timer.daemon = True
        timer.start()
        report = error = None
        with _registry_lock:
            _sweeps.add(self)
            open_now = [list(k) for k in _open_roots]
        try:
            header = {
                "cache_root": self.cache_root,
                "limit_bytes": self.limits[0],
                "limit_days": self.limits[1],
                "open": open_now,
            }
            if self._send_header(header):
                for raw in proc.stdout:
                    line = raw.decode("utf-8", "surrogateescape").rstrip("\n")
                    tag, _, rest = line.partition(" ")
                    try:
                        if tag == "H":
                            hello.set()
                        elif tag == "R":
                            report = json.loads(rest)
                        elif tag == "U":
                            error = json.loads(rest)
                        elif tag == "X":
                            user, system = rest.split()
                            self.cpu = (float(user), float(system))
                    except (ValueError, TypeError):
                        continue
        finally:
            timer.cancel()
            with _registry_lock:
                _sweeps.discard(self)
            self.cancel()
            try:
                proc.stdout.close()
            except (OSError, ValueError):
                pass
            try:
                proc.wait(5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
        if report is not None:
            return report
        if error is not None:
            raise RuntimeError(error)
        if not hello.is_set():
            return None  # it never started
        raise RuntimeError("the eviction process exited without a report")


class Mirror:
    """The fill of one store root. Made by start_mirror; stop() ends it."""

    GATE_TIMEOUT = GATE_TIMEOUT

    def __init__(self, store, root, planner=None, connections=None, procs=None):
        self.store = store
        self.root = root
        self.planner = planner
        self.connections = connections or fill_connections()
        self.procs = fill_procs() if procs is None else max(0, int(procs))
        self.fill_note = None  # one line: why the fill runs in this process, when it does
        self.child_cpu = []  # (user, system) seconds of each fill child that has exited
        self.error = None  # the listing (or another fatal) error; reads still work
        self.failed = 0  # objects the fill could not fetch
        self.last_error = None
        self.evicted = None  # the last eviction report
        self.state = "starting"  # listing, filling, done, stopped, failed
        self.started_at = None  # time.monotonic() of start()
        self.listed_at = None  # ... when the listing was complete
        self.first_fetch_at = None  # ... when the first object was fetched
        self.finished_at = None  # ... when the mirror was done
        self.fetched_bytes = 0  # bytes this mirror fetched from S3 (not what was already there)
        self.fetched_objects = 0
        self.initial_objects = 0  # objects that were already cached when they were listed
        self._root = store.add_root(root)
        self._was = None  # the manifest found at start (in memory), never complete
        self._key = (store.cache_root, store.host, store.bucket, root)
        self._stop = threading.Event()
        self._abort = False  # the listing failed: the fill ends
        self._done = threading.Event()  # everything is over, the end-of-fill sweep too
        self._filled = threading.Event()  # the fill is over (not the sweep after it)
        self._sweeping = False  # the thread is walking the cache after the fill
        self._listed = threading.Event()
        self._listing_over = threading.Event()  # every key is in the queue (or listing failed)
        self._gate = threading.Event()  # the fill may start (first pages are in, or timeout)
        self._qlock = threading.Lock()
        self._qcond = threading.Condition(self._qlock)
        self._groups = {}
        self._order = []
        self._pos = 0
        self._pending = {}  # key -> size, queued and not taken yet
        self._boosted = deque()
        self._plock = threading.Lock()
        self._known = {}  # key -> [size, cached]; guarded by _plock
        self._alock = threading.Lock()
        self._slotcond = threading.Condition(self._alock)  # a slot may be free (in-process)
        self._active = 0  # fill requests running now
        self._out = 0  # fetches handed out whose write is not finished yet (guarded by _plock)
        self._outcond = threading.Condition(self._plock)
        self._counts = [0, 0, 0, 0]  # objects done, total, bytes done, total
        self._workers = []
        self._thread = None
        self._timer = None
        self._closed = False
        self._children = []  # the fill child processes (see _FillChild)
        self._use_children = False  # the fill and the listing run in the children
        self._closing = False  # the children are being stopped: their exit is not a failure
        self._fblock = threading.Lock()
        self._lister = None
        self._later = []  # (key, size) the viewer was fetching when their turn came (the feeder's)
        self._fresh = {}  # key -> (size, etag) of the listing of this open
        self._old = None  # the persisted manifest's entries, or None

    def __repr__(self):
        return f"Mirror({self.store.url(self.root)!r}, {self.state}, {tuple(self.progress())})"

    # -- public --------------------------------------------------------------

    def start(self):
        store = self.store
        with store._flock:
            store._engines.append(self)
        _open_add(self._key)
        with _registry_lock:
            _running.add(self)
        if self.planner is not None:
            self.planner.subscribe(self._reorder)
        # A manifest left by an earlier open must not answer "absent" for this one, not even
        # before the thread runs: swap in a copy that is not complete (the sizes stay).
        before = self._root.manifest
        if before is not None:
            self._was = Manifest(self.root, before.entries, complete=False)
            self._root.manifest = self._was
        self.started_at = time.monotonic()
        self._thread = threading.Thread(target=self._run, name="ngff-mirror", daemon=True)
        self._thread.start()
        return self

    def progress(self):
        """Progress(objects_done, objects_total, bytes_done, bytes_total). The totals grow while
        the listing runs and are final once wait_listed() returns. Objects already cached when
        they were listed count as done."""
        with self._plock:
            return Progress(*self._counts)

    @property
    def done(self):
        """True when the fill has finished (or stopped, or failed)."""
        return self._done.is_set()

    @property
    def seconds(self):
        """Seconds from start to done (so far, while running)."""
        if self.started_at is None:
            return 0.0
        return (self.finished_at or time.monotonic()) - self.started_at

    def wait(self, timeout=None):
        """Block until done; True if it is."""
        return self._done.wait(timeout)

    def wait_fill(self, timeout=None):
        """Block until the fill is over (state done, stopped or failed; the eviction sweep after
        a fill may still be running, wait() waits for that too); True if it is."""
        return self._filled.wait(timeout)

    def wait_listed(self, timeout=None):
        """Block until the manifest is complete (listed or failed); True if it is."""
        return self._listed.wait(timeout)

    def boost(self, key):
        """Fetch this object next (a key already cached or fetched is ignored)."""
        with self._qlock:
            if key in self._pending:
                self._boosted.append(key)
                return True
        return False

    def root_prefix_covers(self, full):
        return _covers(self.root, full)

    def stop(self, timeout=2.0):
        """Cancel queued work and join the threads (in-flight requests are abandoned after
        timeout seconds). Safe to call twice."""
        self._stop.set()
        self._signal_children()
        with self._qcond:
            self._groups, self._order, self._boosted = {}, [], deque()
            self._pending = {}
            self._qcond.notify_all()
        with self._slotcond:
            self._slotcond.notify_all()
        if self._timer is not None:
            self._timer.cancel()
        self._gate.set()
        deadline = time.monotonic() + timeout
        for t in [self._thread] + list(self._workers):
            if t is self._thread and self._sweeping:
                continue  # it is walking the cache: not worth the wait, it ends on its own
            if t is not None and t is not threading.current_thread():
                t.join(max(0.0, deadline - time.monotonic()))
        self._reap_children(max(0.0, deadline - time.monotonic()))
        if self.state not in ("done", "failed"):
            self.state = "stopped"
        self._filled.set()
        self._done.set()
        self._listed.set()
        if not self._closed:
            self._closed = True
            _open_remove(self._key)
            with self.store._flock:
                if self in self.store._engines:
                    self.store._engines.remove(self)
        with _registry_lock:
            _running.discard(self)

    # -- the thread ----------------------------------------------------------

    def _run(self):
        store = self.store
        try:
            touch_stamp(self._root.book)  # in use now (on this thread: GPFS makes folders slowly)
            was = self._was or store.load_manifest(self.root)
            entries = {}
            if was is None:  # cold: a partial manifest fills as the listing pages arrive
                self._root.manifest = Manifest(self.root, entries, complete=False)
                old = None
                self._timer = threading.Timer(self.GATE_TIMEOUT, self._gate.set)
                self._timer.daemon = True
                self._timer.start()
            else:  # warm: the fill starts from the old manifest, a fresh listing follows. The
                # old one gives sizes only: it says "absent" for nothing, whatever happens to
                # the listing, and only the listing completed below makes a manifest complete.
                self._root.manifest = was
                old = was.entries
                self._gate.set()
            if self._stop.is_set():
                return
            self.state = "listing"
            self._fresh, self._old = entries, old
            self._start_fill()
            threading.Thread(target=self._evict_at_start, name="ngff-evict", daemon=True).start()
            lister = self._lister = _Lister(self, old, entries)
            if lister.remote and (
                not self._use_children or any(c.dead for c in list(self._children))
            ):
                # a child died between the lister's making and the line above: _fall_back
                # could not hand it the listing
                if self._use_children:
                    self._fall_back("a fill process exited")
                lister.fail_over()
            lister.start()
            if old is not None:
                self._ingest_new([(k, v[0]) for k, v in list(old.items())])
            lister.join()
            if self._stop.is_set():
                return
            man = Manifest(self.root, entries, complete=True)
            if old is not None:
                for k in [k for k in old if k not in entries]:  # gone upstream
                    self._ingest_gone(k)
            self._root.manifest = man
            store.save_manifest(self.root, man)
            self.listed_at = time.monotonic()
            self._listed.set()
            self._listing_over.set()
            self._gate.set()
            with self._qcond:
                self._qcond.notify_all()
            self.state = "filling"
            while True:
                while any(t.is_alive() for t in self._workers):
                    for t in self._workers:
                        t.join(0.05)
                    if self._stop.is_set():
                        return
                with self._outcond:  # every fetched object is written (or has failed)
                    while self._out > 0 and not self._stop.is_set():
                        self._outcond.wait(0.05)
                if self._stop.is_set():
                    return
                with self._fblock:  # not while the children's work is being taken over
                    if self._out == 0 and not any(t.is_alive() for t in self._workers):
                        self._closing = True  # a child that exits now is no failure
                        break
            self._signal_children()
            # the walk that follows is not part of the fill: its time, the "complete" line
            # (wait_fill) and stop() (the main thread, at app quit) do not include it
            self.finished_at = time.monotonic()
            self._sweeping = True
            self.state = "done"
            self._filled.set()
            if self.fetched_objects:
                self._evict()
        except Exception as e:  # the fill is best effort: reads go on straight to S3
            self.error = e
            self.state = "failed"
        finally:
            self._abort = self.state == "failed"
            self._listed.set()
            self._listing_over.set()
            self._gate.set()
            if self.finished_at is None:
                self.finished_at = time.monotonic()
            self._signal_children()
            self._reap_children(1.0)
            self._filled.set()
            self._done.set()
            with _registry_lock:
                _running.discard(self)

    def _evict(self):
        """One eviction sweep, in a child process (a thread of this process when the interpreter
        is missing, a child does not start, or NGFF_CACHE_FILL_PROCS=0); the caller is a thread
        that may block until it is over."""
        try:
            report = None
            if self.procs > 0:
                report = _Sweep(self.store.cache_root, max_bytes(), max_days()).run()
            if report is None:
                report = run_sweep(self.store.cache_root)
            self.evicted = report
        except Exception as e:
            self.last_error = f"eviction: {type(e).__name__}: {e}"

    def _evict_at_start(self):
        """Old data goes at open too, but off the fill's path and not more often than
        _evict_due says (a walk of a large shared folder is not free)."""
        if not self.store.readonly and _evict_due(self.store.cache_root, EVICT_INTERVAL):
            self._evict()

    # -- the queue -------------------------------------------------------------

    def _ingest_new(self, pairs):
        """Queue the objects (key, size) that are not cached; count them."""
        store = self.store
        groups = {}
        planner = self.planner
        cached = []
        look = not self._use_children  # the children skip what is there; no lstat per key here
        for key, size in pairs:
            if self._stop.is_set():
                return
            if not safe_key(key):
                continue
            cached.append((key, size, look and store.cached_ok(key, size)))
        with self._plock:
            todo = []
            for key, size, ok in cached:
                if key in self._known:
                    continue
                self._known[key] = [size, ok]
                self._counts[1] += 1
                self._counts[3] += size or 0
                if ok:
                    self._counts[0] += 1
                    self._counts[2] += size or 0
                    self.initial_objects += 1
                else:
                    todo.append((key, size))
        for key, size in todo:
            groups.setdefault(planner.group(key) if planner else None, []).append((key, size))
        if not todo:
            return
        with self._qlock:
            for g, items in groups.items():
                dq = self._groups.setdefault(g, deque())
                for key, size in items:
                    dq.append(key)
                    self._pending[key] = size
        self._reorder()
        with self._qcond:
            self._qcond.notify_all()

    def _ingest_batch(self, group, keys, sizes):
        """Queue objects of one planner group that a fill child has already checked and placed
        (nothing is looked at per key here: the parent's share of a listing is a few dict
        updates per page). keys that are known already are skipped."""
        if not keys or self._stop.is_set():
            return
        with self._plock:
            known = self._known
            if not known.keys().isdisjoint(keys):
                pairs = [(k, n) for k, n in zip(keys, sizes, strict=False) if k not in known]
                if not pairs:
                    return
                keys = [k for k, _ in pairs]
                sizes = [n for _, n in pairs]
            known.update({k: [n, False] for k, n in zip(keys, sizes, strict=False)})
            self._counts[1] += len(keys)
            self._counts[3] += sum(n or 0 for n in sizes)
        with self._qlock:
            dq = self._groups.get(group)
            if dq is None:
                dq = self._groups[group] = deque()
            dq.extend(keys)
            self._pending.update(zip(keys, sizes, strict=False))
        self._reorder()
        with self._qcond:
            self._qcond.notify_all()

    def _ingest_changed(self, pairs):
        """Objects that changed upstream since the persisted listing: drop the file, queue again."""
        planner = self.planner
        for key, size in pairs:
            if not safe_key(key):
                continue
            self.store.forget(key)
            with self._plock:
                known = self._known.get(key)
                if known is None:
                    new = True
                else:
                    new = False
                    self._counts[3] += (size or 0) - (known[0] or 0)
                    if known[1]:
                        self._counts[0] -= 1
                        self._counts[2] -= known[0] or 0
                    known[0], known[1] = size, False
            if new:
                self._ingest_new([(key, size)])
                continue
            with self._qlock:
                if key in self._pending:
                    self._pending[key] = size
                else:
                    self._groups.setdefault(
                        planner.group(key) if planner else None, deque()
                    ).append(key)
                    self._pending[key] = size
        self._reorder()
        with self._qcond:
            self._qcond.notify_all()

    def _ingest_gone(self, key):
        """An object of the persisted listing that is no longer on S3."""
        self.store.forget(key)
        with self._plock:
            known = self._known.pop(key, None)
            if known is not None:
                self._counts[1] -= 1
                self._counts[3] -= known[0] or 0
                if known[1]:
                    self._counts[0] -= 1
                    self._counts[2] -= known[0] or 0
        with self._qlock:
            self._pending.pop(key, None)

    def _reorder(self):
        """Put the remaining groups in the planner's current order (any thread)."""
        planner = self.planner
        with self._qlock:
            live = [g for g, dq in self._groups.items() if dq]
            if planner is not None:
                live.sort(key=lambda g: (1, ()) if g is None else (0, planner.rank(g)))
            self._order = live
            self._pos = 0

    def _next(self):
        """(key, size) to fetch next, or (None, None)."""
        with self._qlock:
            while self._boosted:
                key = self._boosted.popleft()
                if key in self._pending:
                    return key, self._pending.pop(key)
            order = self._order
            i = self._pos
            while i < len(order):
                dq = self._groups[order[i]]
                while dq:
                    key = dq.popleft()
                    if key in self._pending:
                        self._pos = i
                        return key, self._pending.pop(key)
                i += 1
            self._pos = i
            return None, None

    # -- the workers -----------------------------------------------------------

    def _start_workers(self):
        self._workers = [
            threading.Thread(target=self._work, name=f"ngff-fill-{i}", daemon=True)
            for i in range(self.connections)
        ]
        for t in self._workers:
            t.start()

    # -- the fill children -----------------------------------------------------

    def _start_fill(self):
        """Start the fill: in child processes, or (NGFF_CACHE_FILL_PROCS=0, or a child that does
        not start) in this process, with the reason in fill_note."""
        if self.procs > 0:
            if self._spawn_children():
                self._use_children = True
                feeder = threading.Thread(target=self._feed, name="ngff-fill-feed", daemon=True)
                self._workers = [feeder]
                feeder.start()
                if any(c.dead for c in list(self._children)):
                    # one died after its hello, before the flag above: _child_gone did nothing
                    self._fall_back("a fill process exited")
                return
        else:
            self.fill_note = "NGFF_CACHE_FILL_PROCS=0: the fill runs in this process"
        self._start_workers()

    def _spawn_children(self):
        """Start the children; True when every one has said hello. Otherwise nothing is left
        running and fill_note says why."""
        store = self.store
        python = _fill_python()
        script = _worker_script()
        if python is None or not os.path.isfile(script):
            self.fill_note = "no Python interpreter for the fill processes; filling in this process"
            return False
        n = max(1, min(self.procs, self.connections))
        header = {
            "endpoint": store.client.endpoint,
            "region": store.client.region,
            "bucket": store.bucket,
            "base": store.base,
            "cache_root": store.cache_root,
            "threads": -(-self.connections // n),
            "list_threads": -(-LIST_WORKERS // n),
            "timeout": store.client.timeout,
        }
        rule = getattr(self.planner, "group_rule", None)
        if rule is not None:  # the child places every listed key itself
            try:
                header["group_rule"] = rule()
            except Exception:
                pass
        creds = store.client.credentials
        header.update(
            access_key=creds.access_key,
            secret_key=creds.secret_key,
            session_token=creds.session_token,
        )
        # The credentials go through the child's stdin and nowhere else.
        env = {k: v for k, v in os.environ.items() if not k.startswith("AWS_")}
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
        children = []
        try:
            store._ensure_dir(store.base)
            for i in range(n):
                proc = subprocess.Popen(
                    [python, "-I", script],
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.DEVNULL,
                    env=env,
                    creationflags=flags,
                )
                child = _FillChild(self, i, proc, header["threads"])
                children.append(child)
                child.reader.start()
                if not child.send(json.dumps(header) + "\n"):
                    raise RuntimeError("a fill process closed its input")
            deadline = time.monotonic() + HELLO_TIMEOUT
            for child in children:
                if not child.hello.wait(max(0.0, deadline - time.monotonic())) or child.dead:
                    raise RuntimeError("a fill process did not start")
        except Exception as e:
            for child in children:
                child.detached = True
                child.request_stop()
            for child in children:
                child.reap(0.0)
            self.fill_note = (
                f"fill processes not started ({type(e).__name__}: {e}); filling in this process"
            )
            return False
        finally:
            del header, creds
        self._children = children
        return True

    def _etag_of(self, key):
        got = self._fresh.get(key)
        if got is None and self._old is not None:
            got = self._old.get(key)
        return got[1] if got else ""

    def _feed(self):
        """Child mode: keep each child's window of objects full, in the planner's order (the
        parent keeps the order; a child takes what it is sent in turn). A child gets what it
        lacks in one write."""
        while not self._stop.is_set() and not self._abort and self._use_children:
            if not self._gate.is_set():  # wait for the first pages of the listing
                self._gate.wait(0.05)
                continue
            self._update_caps()
            over = self._listing_over.is_set()
            if self._later:
                self._retry_later()
            inflight = self.store._inflight
            sent = empty = False
            for child in sorted(
                (c for c in self._children if not c.dead), key=_FillChild.outstanding
            ):
                batch = []
                room = child.window - child.outstanding()
                while room > 0:
                    key, size = self._next()
                    if key is None:
                        empty = True
                        break
                    if key in inflight:  # the viewer has fetched it and writes it when it is idle
                        self._later.append(
                            (key, size)
                        )  # (one download is enough): look again later
                        continue
                    if "\n" in key:  # a line cannot hold it
                        with self._outcond:
                            self.failed += 1
                            self.last_error = (
                                f"s3://{self.store.bucket}/{key!r}: a key with a newline"
                            )
                        continue
                    batch.append((key, size))
                    room -= 1
                if batch and self._send_objects(child, batch):
                    sent = True
                if empty:
                    break
            if empty and over and not self._later:
                return
            if not sent:
                with self._qcond:
                    self._qcond.wait(self._feed_wait())

    def _retry_later(self):
        """Objects the viewer was fetching when their turn came: those whose fetch is over (the
        file is written, so a child finds it and fetches nothing, or the write was dropped and
        the child fetches it) are queued again, first."""
        later, self._later = self._later, []
        inflight = self.store._inflight
        for key, size in later:
            if key in inflight:
                self._later.append((key, size))
            else:
                self._requeue(key, size)

    def _feed_wait(self):
        if FILL_CHILD_BUSY_CAP is None or self.store._fg_active > 0:
            return 0.05
        left = FILL_HOLD_OFF - (time.monotonic() - self.store._fg_last_end)
        return max(0.001, min(0.05, left)) if left > 0 else 0.05

    def _send_objects(self, child, batch):
        """Send objects [(key, size)] to a child in one write; False when the child could not
        take them (they are queued again)."""
        with self._outcond:
            self._out += len(batch)
        child.add(batch)
        text = "".join(
            f"I {-1 if size is None else size} {self._etag_of(key)} {key}\n" for key, size in batch
        )
        if child.send(text):
            return True
        child.discard(batch)
        with self._outcond:
            self._out -= len(batch)
            self._outcond.notify_all()
        for key, size in batch:
            self._requeue(key, size)
        return False

    def _requeue(self, key, size):
        with self._qlock:
            self._pending[key] = size
            self._boosted.append(key)
        with self._qcond:
            self._qcond.notify_all()

    def _update_caps(self):
        """Tell each child how many requests it may have in progress (FILL_CHILD_BUSY_CAP while
        the viewer is reading, else all its threads)."""
        cap = FILL_CHILD_BUSY_CAP
        if cap is None:
            return
        busy = self._viewer_busy()
        children = [c for c in self._children if not c.dead]
        for child in children:
            want = child.threads
            if busy:
                want = min(child.threads, -(-cap // len(children)))
            if want != child.cap and child.send(f"C {want}\n"):
                child.cap = want

    def _child_done(self, child, items):
        """The objects a child has put in the mirror: [[key, nbytes, fetched], ...] (an E line),
        counted in one go."""
        got = child.take([item[0] for item in items])
        if not got:
            return
        if len(got) != len(items):  # some were not sent to this child (or twice)
            keys = {k for k, _ in got}
            items = [item for item in items if item[0] in keys]
        with self._outcond:
            counts, known = self._counts, self._known
            fetched_any = False
            for key, nbytes, fetched in items:
                counts[0] += 1
                counts[2] += nbytes
                k = known.get(key)
                if k is not None:
                    k[1] = True
                if fetched:
                    self.fetched_bytes += nbytes
                    self.fetched_objects += 1
                    fetched_any = True
                else:  # it was on disk already
                    self.initial_objects += 1
            if fetched_any and self.first_fetch_at is None:
                self.first_fetch_at = time.monotonic()
            self._out -= len(items)
            self._outcond.notify_all()
        with self._qcond:
            self._qcond.notify_all()

    def _child_report(self, child, tag, rest):
        """One answer of a child about an object that is not simply done (G, M or F)."""
        if tag == "F":
            key, text = json.loads(rest)
        elif tag == "M":
            nbytes, key = rest.split(" ", 1)
        else:  # G
            key = rest
        if not child.take([key]):
            return
        if tag == "M":  # fetched but not written (disk full, no permission): as in this
            self.store._write_error()  # process it counts as done, and is read from S3 each time
            self._finish(key, int(nbytes), None, True)
        elif tag == "G":
            self._finish(key, None, None, False)
        else:
            self._finish(key, None, text, False)
        with self._qcond:
            self._qcond.notify_all()

    def _lister_page(self, child, prefix, batches, common):
        lister = self._lister
        if lister is not None:
            lister.on_page(prefix, batches, common)

    def _lister_done(self, child, prefix, error_text):
        lister = self._lister
        if lister is not None:
            lister.on_done(prefix, error_text)

    def _note_cpu(self, cpu):
        self.child_cpu.append(cpu)

    def _child_gone(self, child):
        """A child's pipe closed. When nobody asked for that, the rest is done in this process."""
        if not (self._closing or child.detached):
            self._fall_back("a fill process exited")

    def _fall_back(self, why):
        """A child is gone while the fill runs: stop the others, queue again what they were
        sent, and do the rest of the fill and the listing in this process."""
        with self._fblock:
            if not self._use_children or self._closing:
                return
            self.fill_note = f"{why}; the rest of the fill runs in this process"
            children, self._children = self._children, []
            lost = []
            for child in children:
                lost.extend(child.detach())
            later, self._later = self._later, []  # not out of this process's hands: not in _out
            for key, size in lost + later:
                self._requeue(key, size)
            if self._lister is not None:
                self._lister.fail_over()
            if not self._stop.is_set():
                self._start_workers()  # before the objects count as out of the children's hands
            with self._outcond:
                self._out -= len(lost)
                self._outcond.notify_all()
            self._use_children = False  # the feeder ends
        for child in children:
            child.reap(1.0)

    def _signal_children(self):
        """Tell every child to stop (never blocks)."""
        self._closing = True
        for child in list(self._children):
            child.request_stop()

    def _reap_children(self, budget):
        """Wait up to budget s for the children to exit, then terminate and kill them."""
        children, self._children = list(self._children), []
        deadline = time.monotonic() + budget
        for child in children:
            child.reap(deadline - time.monotonic())

    def _work(self):
        store = self.store
        client = store.fill_client(self.connections)
        while not self._stop.is_set() and not self._abort:
            if not self._gate.is_set():  # wait for the first pages of the listing
                self._gate.wait(0.05)
                continue
            if not self._take_slot():  # the foreground has these connections right now
                self._wait_slot()
                continue
            try:
                over = self._listing_over.is_set()
                key, size = self._next()
                if key is None:
                    if over:
                        return
                    with self._qcond:
                        self._qcond.wait(0.05)
                    continue
                if self._stop.is_set():
                    return
                with self._outcond:
                    self._out += 1
                done = self._done_callback(key)
                try:
                    queued = store.fetch_fill(key, size, client, done, stop=self._stop.is_set)
                except Exception as e:
                    done(None, e, False)
                else:
                    if not queued:
                        with self._outcond:
                            self._out -= 1
                            self._outcond.notify_all()
            finally:
                with self._slotcond:
                    self._active -= 1
                    self._slotcond.notify()

    def _done_callback(self, key):
        called = []

        def done(nbytes, error, fetched):
            if called:
                return
            called.append(1)
            self._finish(key, nbytes, error, fetched)

        return done

    def _finish(self, key, nbytes, error, fetched):
        """One object is over: counted, or failed (error), or gone (nbytes None)."""
        with self._outcond:
            if error is not None:
                self.failed += 1
                self.last_error = (
                    error if isinstance(error, str) else f"{type(error).__name__}: {error}"
                )
            elif nbytes is None:
                self.failed += 1
                self.last_error = f"s3://{self.store.bucket}/{key}: gone since the listing"
            else:
                self._counts[0] += 1
                self._counts[2] += nbytes
                known = self._known.get(key)
                if known is not None:
                    known[1] = True
                if fetched:
                    self.fetched_bytes += nbytes
                    self.fetched_objects += 1
                    if self.first_fetch_at is None:
                        self.first_fetch_at = time.monotonic()
            self._out -= 1
            self._outcond.notify_all()

    def _viewer_busy(self):
        """True while a foreground read is in progress or waiting for a pool slot, and
        FILL_HOLD_OFF s after the last one."""
        store = self.store
        return (
            store._fg_active > 0
            or store.client.waiting > 0
            or time.monotonic() - store._fg_last_end < FILL_HOLD_OFF
        )

    def _slot_limit(self):
        return min(self.connections, FILL_BUSY_CAP) if self._viewer_busy() else self.connections

    def _take_slot(self):
        """True (and a fill request is counted) when one may start. While the viewer is reading
        (see _viewer_busy) at most FILL_BUSY_CAP fill requests are in progress, so the fill leaves
        the wire to the viewer; when the viewer is idle the fill has every one of its
        connections."""
        limit = self._slot_limit()
        with self._alock:
            if self._active < limit:
                self._active += 1
                return True
        return False

    def _wait_slot(self):
        """Wait (in-process engine) until a slot may be free: a request ends (notify), the
        viewer's read ends (notify from MirrorStore._leave_fg), or its hold-off runs out (the
        timeout). Only a viewer waiting for a pool slot, which nothing signals, is polled."""
        store = self.store
        with self._slotcond:
            if self._active < self._slot_limit():
                return
            if store._fg_active > 0:  # _leave_fg wakes us
                timeout = 1.0
            elif store.client.waiting > 0:
                timeout = 0.05
            else:  # the hold-off after the last read
                timeout = max(
                    0.001, min(0.05, FILL_HOLD_OFF - (time.monotonic() - store._fg_last_end))
                )
            self._slotcond.wait(timeout)

    def _fg_changed(self):
        """The viewer started or ended a read (MirrorStore calls this)."""
        with self._slotcond:
            self._slotcond.notify_all()
        if self._use_children and FILL_CHILD_BUSY_CAP is not None:
            with self._qcond:
                self._qcond.notify_all()

    # -- the listing -----------------------------------------------------------

    def _shown_prefix(self, arrays):
        """The key prefix (with a trailing "/") of the time point on screen, when the planner can
        name one under one of the arrays (chunk keys with "/" as separator and time first); else
        None. It is listed first, so the fill starts on what the viewer plays."""
        shown = getattr(self.planner, "shown_prefix", None)
        if shown is None:
            return None
        try:
            prefix = shown()
        except Exception:
            return None
        if (
            prefix
            and prefix.endswith("/")
            and any(prefix.startswith(a) and prefix != a for a in arrays)
        ):
            return prefix
        return None

    def _array_prefixes(self):
        """Key prefixes (with a trailing "/") of the arrays the planner knows, on-screen level
        first; [] when it knows none (then the whole root is listed as one)."""
        lister = getattr(self.planner, "list_prefixes", None)
        if lister is None:
            return []
        try:
            prefixes = list(lister())
        except Exception:
            return []
        rs = self.root + "/" if self.root else ""
        out = []
        for p in prefixes:
            p = (p or "").strip("/")
            if not p or p == self.root or (rs and not p.startswith(rs)):
                if p == self.root:
                    return []  # the root is itself an array: list it whole
                continue
            if p + "/" not in out:
                out.append(p + "/")
        return out


class _Lister:
    """Lists a store root on a few threads, in priority order, and feeds each page to the fill
    queue as it arrives.

    With arrays (prefixes the planner knows) the tasks are: the root folder itself (delimiter "/":
    its own files, and the sub-folders that are not arrays, which become tasks of their own) and
    one full listing per array, on-screen level first. Without arrays: one full listing of the
    root. The gate of the mirror opens when every task has delivered its first page."""

    def __init__(self, mirror, old, entries):
        self.m = mirror
        self.remote = mirror._use_children  # the fill children list (else threads of this process)
        self.sent = {}  # prefix -> delimiter of the tasks a child is listing now
        self.firsts = set()  # prefixes whose first page has been delivered
        self.rr = 0
        self.old = old  # the persisted manifest's entries, or None (cold)
        self.entries = entries  # key -> (size, etag) of the fresh listing
        self.rs = mirror.root + "/" if mirror.root else ""
        arrays = mirror._array_prefixes()
        self.skip = set(arrays)
        shown = mirror._shown_prefix(arrays) if old is None else None
        self.tasks = deque(
            [(self.rs, "/")] + ([(shown, None)] if shown else []) + [(a, None) for a in arrays]
            if arrays
            else [(self.rs, None)]
        )
        self.queued = {t[0] for t in self.tasks}
        self.first_left = len(self.tasks)
        self.active = 0
        self.error = None
        self.cond = threading.Condition()
        self.elock = threading.Lock()
        self.threads = []
        self.n = min(LIST_WORKERS, max(1, len(self.tasks))) if arrays else 1

    def start(self):
        if self.remote:
            self._dispatch()
        else:
            self._start_local()

    def _start_local(self):
        with self.cond:
            if self.threads:  # fail_over and start() can both come here
                return
            self.threads = threads = [
                threading.Thread(target=self._loop, name=f"ngff-list-{i}", daemon=True)
                for i in range(self.n)
            ]
        for t in threads:
            t.start()

    def join(self):
        """Wait for every task; raises the first listing error."""
        with self.cond:
            while (
                (self.tasks or self.active > 0) and self.error is None and not self.m._stop.is_set()
            ):
                self.cond.wait(0.05)
        for t in list(self.threads):
            while t.is_alive():
                t.join(0.05)
                if self.m._stop.is_set():
                    return
        if self.error is not None:
            raise self.error

    # -- listing in the fill children ---------------------------------------------

    def _dispatch(self):
        """Send every waiting task to a fill child, round robin, in order."""
        sends = []
        with self.cond:
            children = [c for c in self.m._children if not c.dead]
            while self.remote and self.tasks and children:
                prefix, delimiter = self.tasks.popleft()
                child = children[self.rr % len(children)]
                self.rr += 1
                self.sent[prefix] = delimiter
                self.active += 1
                sends.append((child, prefix, delimiter))
        for child, prefix, delimiter in sends:
            child.send(f"L {'/' if delimiter else '-'} {prefix}\n")  # a dead child: fail_over

    def on_page(self, prefix, batches, common):
        """One listing page from a child: batches of keys it has checked (and placed)."""
        with self.cond:
            if prefix not in self.sent:  # a task this process took back
                return
        self._deliver(prefix, None, common, batches)

    def on_done(self, prefix, error_text):
        """A child finished (or failed) a task."""
        with self.cond:
            if prefix not in self.sent:  # a task this process took back
                return
            del self.sent[prefix]
            self.active -= 1
            if error_text is not None and self.error is None:
                self.error = _child_error(error_text)
            self.cond.notify_all()

    def fail_over(self):
        """The children are gone: the tasks they had are listed again on threads of this
        process (keys already delivered are skipped by _page)."""
        with self.cond:
            if not self.remote:
                return
            self.remote = False
            for prefix, delimiter in self.sent.items():
                self.tasks.appendleft((prefix, delimiter))
            self.active -= len(self.sent)
            self.sent = {}
            self.cond.notify_all()
        self._start_local()

    def _loop(self):
        m = self.m
        while True:
            with self.cond:
                while (
                    not self.tasks
                    and self.active > 0
                    and self.error is None
                    and not m._stop.is_set()
                ):
                    self.cond.wait(0.05)
                if self.error is not None or m._stop.is_set() or not self.tasks:
                    return
                prefix, delimiter = self.tasks.popleft()
                self.active += 1
            try:
                self._run_task(prefix, delimiter)
            except BaseException as e:
                with self.cond:
                    if self.error is None:
                        self.error = e
            finally:
                with self.cond:
                    self.active -= 1
                    self.cond.notify_all()

    def _run_task(self, prefix, delimiter):
        m = self.m
        client = m.store.list_client()
        for objects, common in client.list_pages(m.store.bucket, prefix, delimiter):
            if m._stop.is_set() or self.error is not None:
                return
            self._deliver(prefix, objects, common)

    def _deliver(self, prefix, objects, common, batches=None):
        """One page of a task (from a thread of this process: objects, or from a child:
        batches): its keys go to the queue, its sub-folders become tasks, and the gate opens
        when every task has delivered its first page."""
        m = self.m
        if batches is not None:
            self._page_batches(batches)
        else:
            self._page(objects)
        with self.cond:
            for cp in common:
                if cp not in self.skip and cp not in self.queued:
                    self.queued.add(cp)
                    # a folder above known arrays (a series folder: 0/ over 0/0, 0/1, ...)
                    # is listed with the delimiter, so no key is listed twice
                    above = any(a.startswith(cp) for a in self.skip)
                    self.tasks.append((cp, "/" if above else None))
                    self.first_left += 1
            if prefix not in self.firsts:
                self.firsts.add(prefix)
                self.first_left -= 1
                if self.first_left <= 0:
                    m._gate.set()
            self.cond.notify_all()
        if self.remote:
            self._dispatch()

    def _page(self, objects):
        m, old, rs = self.m, self.old, self.rs
        new = []
        with self.elock:
            for key, size, etag in objects:
                if key.startswith(rs) and key not in self.entries:
                    self.entries[key] = (size, etag)
                    new.append((key, size, etag))
        if old is None:
            m._ingest_new([(k, s) for k, s, _e in new])
            return
        changed, added = [], []
        for key, size, etag in new:
            was = old.get(key)
            if was is None:
                added.append((key, size))
            elif was != (size, etag):
                changed.append((key, size))
        if changed:
            m._ingest_changed(changed)
        if added:
            m._ingest_new(added)

    def _page_batches(self, batches):
        """The batches of one page from a child (see fillworker.py, B lines). A key is in the
        manifest once, however many listing tasks return it (the shown time point is listed first
        and again with its array); only the new ones are queued."""
        m, old = self.m, self.old
        for batch in batches:
            keys, sizes, etags = batch["k"], batch["s"], batch["e"]
            if "g" in batch:
                group = batch["g"]
                if isinstance(group, list):
                    group = tuple(group)
            else:
                group = _UNPLACED  # the planner has no rule: place the keys here
            with self.elock:
                entries = self.entries
                if not entries.keys().isdisjoint(keys):
                    new = [i for i, k in enumerate(keys) if k not in entries]
                    keys = [keys[i] for i in new]
                    sizes = [sizes[i] for i in new]
                    etags = [etags[i] for i in new]
                entries.update(zip(keys, zip(sizes, etags, strict=False), strict=False))
            if not keys or group == "x":  # nothing new, or keys that are not safe: listed only
                continue
            if old is not None:
                added, changed = [], []
                for i, key in enumerate(keys):
                    was = old.get(key)
                    if was is None:
                        added.append(i)
                    elif was != (sizes[i], etags[i]):
                        changed.append((key, sizes[i]))
                if changed:
                    m._ingest_changed(changed)
                keys, sizes = [keys[i] for i in added], [sizes[i] for i in added]
            if group is _UNPLACED:
                m._ingest_new(list(zip(keys, sizes, strict=False)))
            else:
                m._ingest_batch(group, keys, sizes)


def start_mirror(target, root_key=None, planner=None, connections=None, procs=None):
    """Start filling the mirror of one store root; returns the Mirror, or None when the target
    is not mirrored (a local path, the cache is off, or the cache is read-only for this user).

    target is an s3:// URL (root_key defaults to its key) or a MirrorStore (root_key is then the
    bucket key of the store root, "" for the whole bucket). planner: fill.NGFFPlanner or any
    object with group(key), rank(group) and subscribe(callback) (and, optionally,
    list_prefixes()); None fills in manifest order. The listing and the fetching run in the
    mirror's child processes (procs of them, NGFF_CACHE_FILL_PROCS by default; 0: threads of this
    process) and its own threads: this call returns at once.
    """
    from . import storage

    if isinstance(target, MirrorStore):
        store = target
    else:
        store, key = storage.resolve(target)
        if root_key is None:
            root_key = key
    if not isinstance(store, MirrorStore) or store.readonly:
        return None
    root = (root_key or "").strip("/")
    return Mirror(store, root, planner, connections, procs).start()


# ---------------------------------------------------------------------------
# Disposal


class _StoreInfo:
    __slots__ = ("host", "bucket", "root", "book", "used", "size", "files")

    def __init__(self, host, bucket, root, book, used):
        self.host, self.bucket, self.root, self.book, self.used = host, bucket, root, book, used
        self.size = 0
        self.files = []


def _scandir(path):
    try:
        with os.scandir(path) as it:
            return list(it)
    except OSError:
        return []


def usage(st):
    """Bytes a file really takes on disk (st_blocks * 512; st_size where the system has no
    st_blocks). Block granularity makes this more than st_size for small files on GPFS."""
    blocks = getattr(st, "st_blocks", None)
    return st.st_size if blocks is None else blocks * 512


def _walk_files(top):
    """(path, rel, lstat) of every regular file below top; symlinks are never followed."""
    stack = [(top, "")]
    while stack:
        path, rel = stack.pop()
        for e in _scandir(path):
            try:
                if e.is_symlink():
                    continue
                if e.is_dir(follow_symlinks=False):
                    stack.append((e.path, rel + e.name + "/"))
                elif e.is_file(follow_symlinks=False):
                    yield e.path, rel + e.name, e.stat(follow_symlinks=False)
            except OSError:
                continue


def _read_stores(cache_root):
    stores = []
    top = os.path.join(cache_root, BOOK, "stores")
    for host in _scandir(top):
        for bucket in _scandir(host.path) if _plain_dir(host) else ():
            for book in _scandir(bucket.path) if _plain_dir(bucket) else ():
                if not _plain_dir(book):
                    continue
                mpath = os.path.join(book.path, "manifest.json")
                try:
                    with open(mpath, "rb") as f:
                        doc = json.loads(f.read())
                    root = doc["root"]
                    if (
                        doc["host"] != host.name
                        or doc["bucket"] != bucket.name
                        or not isinstance(root, str)
                    ):
                        continue
                    _check_prefix(root)
                    try:
                        used = os.lstat(os.path.join(book.path, "used")).st_mtime
                    except OSError:
                        used = os.lstat(mpath).st_mtime
                except (OSError, ValueError, KeyError, TypeError, StorageError):
                    continue
                stores.append(_StoreInfo(host.name, bucket.name, root, book.path, used))
    return stores


def _plain_dir(entry):
    try:
        return entry.is_dir(follow_symlinks=False) and not entry.is_symlink()
    except OSError:
        return False


def _prune(path, stop):
    """Remove empty directories from path upwards, not stop itself."""
    stop = os.path.normpath(stop)
    path = os.path.normpath(path)
    while path != stop and path.startswith(stop + os.sep):
        try:
            os.rmdir(path)
        except OSError:
            return
        path = os.path.dirname(path)


def _owner(roots, key):
    """The store whose root covers key: the longest root that is a folder above it (or ""),
    found by looking up each folder above the key instead of trying every store."""
    i = key.rfind("/")
    while i > 0:
        s = roots.get(key[:i])
        if s is not None:
            return s
        i = key.rfind("/", 0, i)
    return roots.get("")


_evict_lock = threading.Lock()


def evict(cache_root, limit_bytes=None, limit_days=None, now=None, cancel=None):
    """Dispose of old data under cache_root; returns a dict describing what went. Sizes (the cap,
    bytes_freed, bytes_left) are real usage, st_blocks * 512 (see usage()).

    Only what the cache owns is walked: the <host>/<bucket> folders that have book-keeping in
    BOOK/stores/<host>/<bucket>, and BOOK itself; anything else in cache_root is never touched.
    Stale temp files (older than an hour) and orphan files (no manifest covers them) go by their
    own mtime. Whole stores go when unused for limit_days days, then least recently used first
    while the total is above limit_bytes (defaults: the environment, 2000 GB and 14 days); "used"
    is the mtime of the store's marker file. A store open in this process, or whose marker is
    less than 30 minutes old (another process may have it open), is never removed. Only regular
    files below cache_root are touched; no symlink is followed; a file or folder that another
    process removed meanwhile is skipped.

    cancel: a callable that says True when the sweep should stop. It is asked at every file and
    before every store is removed; a cancelled sweep removes no store by size or age (its totals
    are incomplete) and returns report["cancelled"] = True.
    """
    limit_bytes = max_bytes() if limit_bytes is None else limit_bytes
    max_age = (max_days() if limit_days is None else limit_days) * 86400.0
    now = time.time() if now is None else now
    cache_root = os.path.abspath(cache_root)
    report = {"stores": [], "orphans": 0, "temps": 0, "bytes_freed": 0, "bytes_left": 0}
    with _evict_lock:
        stores = _read_stores(cache_root)
        by_bucket = collections.defaultdict(dict)  # (host, bucket) -> {store root: store}
        for s in stores:
            by_bucket[(s.host, s.bucket)][s.root] = s
        unowned_size = 0
        for host in _scandir(cache_root):
            if host.name == BOOK or not _plain_dir(host):
                continue
            for bucket in _scandir(host.path):
                # only a <host>/<bucket> with book-keeping (made when the cache first wrote there)
                # is the cache's own; any other folder in the root is not ours and stays
                if not _plain_dir(bucket) or not _plain_dir_path(
                    os.path.join(cache_root, BOOK, "stores", host.name, bucket.name)
                ):
                    continue
                roots = by_bucket.get((host.name, bucket.name), {})
                for path, rel, st in _walk_files(bucket.path):
                    if cancel is not None and cancel():
                        report["cancelled"] = True
                        return report
                    if TMP_MARK in os.path.basename(path):
                        if now - st.st_mtime > TMP_MAX_AGE and _unlink(path):
                            report["temps"] += 1
                            report["bytes_freed"] += usage(st)
                            _prune(os.path.dirname(path), bucket.path)
                        continue
                    owner = _owner(roots, rel)
                    if owner is not None:
                        used_bytes = usage(st)
                        owner.size += used_bytes
                        owner.files.append((path, used_bytes))
                    elif (
                        now - st.st_mtime > max_age
                        and not _is_open(cache_root, host.name, bucket.name, rel)
                        and _unlink(path)
                    ):
                        report["orphans"] += 1
                        report["bytes_freed"] += usage(st)
                        _prune(os.path.dirname(path), bucket.path)
                    else:
                        unowned_size += usage(st)
        for path, _rel, st in _walk_files(os.path.join(cache_root, BOOK)):
            if cancel is not None and cancel():
                report["cancelled"] = True
                return report
            if (
                TMP_MARK in os.path.basename(path)
                and now - st.st_mtime > TMP_MAX_AGE
                and _unlink(path)
            ):
                report["temps"] += 1
        total = unowned_size + sum(s.size for s in stores)
        candidates = sorted(
            (
                s
                for s in stores
                if now - s.used >= ACTIVE_WINDOW
                and not _is_open(cache_root, s.host, s.bucket, s.root)
            ),
            key=lambda s: s.used,
        )
        for s in candidates:
            if cancel is not None and cancel():
                report["cancelled"] = True
                break
            try:  # another process may have opened it since the walk began
                s.used = max(s.used, os.lstat(os.path.join(s.book, "used")).st_mtime)
            except OSError:
                pass
            if now - s.used < ACTIVE_WINDOW:
                continue
            if now - s.used > max_age or total > limit_bytes:
                _remove_store(cache_root, s)
                total -= s.size
                report["bytes_freed"] += s.size
                report["stores"].append(f"{s.host}/{s.bucket}/{s.root}")
        report["bytes_left"] = total
    return report


def _evict_book(cache_root):
    return os.path.join(cache_root, BOOK, "evicted")


def _last_sweep_seconds(path):
    """How long the last finished sweep took (0.0 when the file says nothing)."""
    try:
        with open(path, "rb") as f:
            seconds = float(json.loads(f.read(4096))["seconds"])
    except (OSError, ValueError, KeyError, TypeError):
        return 0.0
    return seconds if 0.0 <= seconds < 1e7 else 0.0


def _evict_due(cache_root, interval):
    """True (and the time is recorded for the other processes) when no eviction walk of this
    folder started within the last max(interval, EVICT_SPACING x the last walk's duration)
    seconds: a walk of a large cache takes minutes, and on a full cache it must not be started
    again as soon as it ends. The duration is in the same book-keeping file (see run_sweep)."""
    path = _evict_book(cache_root)
    try:
        age = time.time() - os.stat(path).st_mtime
        if age < max(interval, EVICT_SPACING * _last_sweep_seconds(path)):
            return False
    except OSError:
        pass
    touch_file(path)
    return True


def _record_sweep(cache_root, seconds):
    """Write how long a sweep took into the shared book-keeping file (atomic, mode 0660, in the
    2770 folder: any lab user can replace it). The file's mtime is then the end of the sweep."""
    path = _evict_book(cache_root)
    doc = {"seconds": round(seconds, 2), "at": round(time.time(), 1)}
    try:
        make_dirs(os.path.dirname(path))
        write_atomic(path, json.dumps(doc).encode())
    except OSError:
        pass


def run_sweep(cache_root, limit_bytes=None, limit_days=None, cancel=None):
    """evict(), and the time it took recorded for _evict_due (unless it was cancelled). This is
    what the eviction child runs; a thread of the viewer's process runs it only when there is
    no interpreter for a child."""
    t0 = time.monotonic()
    report = evict(cache_root, limit_bytes, limit_days, cancel=cancel)
    seconds = time.monotonic() - t0
    report["seconds"] = round(seconds, 2)
    if not report.get("cancelled"):
        _record_sweep(cache_root, seconds)
    return report


def _unlink(path):
    try:
        os.unlink(path)
        return True
    except OSError:
        return False


def _remove_store(cache_root, s):
    bucket_dir = os.path.join(cache_root, s.host, s.bucket)
    for path, _size in s.files:
        _unlink(path)
        _prune(os.path.dirname(path), bucket_dir)
    _prune(bucket_dir, os.path.join(cache_root, s.host))
    _prune(os.path.join(cache_root, s.host), cache_root)
    for name in ("manifest.json", "used"):
        _unlink(os.path.join(s.book, name))
    _prune(s.book, os.path.join(cache_root, BOOK, "stores", s.host, s.bucket))
