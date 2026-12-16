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
                   thread (never queued behind fill work), validated (length, size, MD5 when the
                   ETag is a plain MD5) and returned; the file is written by a small writer pool,
                   off the caller's thread. One fetch per object at a time: a second reader (or
                   the filler) takes the bytes of the fetch in flight, also while they are still
                   being written.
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
listing is complete (finished during this open; see Reads). NGFF_CACHE_FILL_CONNECTIONS workers
(default 32) fetch on their own S3Client (their own connection pool). Foreground reads use the
shared 16-slot client, so they never wait for fill; and while the viewer is reading (a foreground
read in progress or waiting, and FILL_HOLD_OFF after the last one) the fill has at most
FILL_BUSY_CAP (2) requests in progress, all `connections` when it is idle, so the fill leaves
the wire to the viewer and still moves.
Fetched objects go to the writer pool, which verifies the MD5, writes and
renames; the bytes waiting for the pool are bounded (WRITE_QUEUE_BYTES), which slows the fill
down and never a foreground read. The order comes from a planner (fill.py): metadata, then
what is on screen, then the playhead forward, then the other levels. set_view re-orders what is
still queued.

Disposal (evict): NGFF_CACHE_MAX_GB (2000) and NGFF_CACHE_MAX_DAYS (14) for the whole shared
folder. Whole stores go, least recently used first, by the mtime of the store's "used" marker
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
import json
import os
import re
import socket
import stat
import threading
import time
from collections import deque, namedtuple
from urllib.parse import urlsplit

from . import s3
from .storage import S3Store, StorageError

DEFAULT_CACHE_DIR = "/mmfs1/scratch/jacks.local/microscopy/ngff-cache"
DEFAULT_FILL_CONNECTIONS = 32
DEFAULT_MAX_GB = 2000.0
DEFAULT_MAX_DAYS = 14.0
DEFAULT_WRITERS = 16

DIR_MODE = 0o2770  # every directory made here (setgid: new entries keep the folder's group)
FILE_MODE = 0o660  # every file made here

BOOK = ".ngff-cache"  # book-keeping directory inside the cache dir (outside every mirror tree)
TMP_MARK = ".ngfftmp."  # in the name of a file being written, before os.replace
TMP_MAX_AGE = 3600.0  # a temp file older than this is stale (seconds)
ACTIVE_WINDOW = 1800.0  # a store used this recently is never evicted (seconds)
STAMP_INTERVAL = 120.0  # last-used stamp refresh while open (seconds)
EVICT_INTERVAL = 600.0  # at most one eviction walk per this at mirror start (seconds)
WRITE_QUEUE_BYTES = 256 * 1024 * 1024  # most bytes waiting for the writer pool (fill waits)
LIST_WORKERS = 6  # listing requests in flight at most
GATE_TIMEOUT = 0.8  # the fill waits at most this long for the first page of every listing
FILL_BUSY_CAP = 2  # fill requests in progress at most while the viewer is reading (T08)
FILL_HOLD_OFF = 0.05  # s the viewer counts as reading after its last read ended
MANIFEST_VERSION = 1

_MISSING = object()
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


def writers(environ=os.environ):
    return _number(environ, "NGFF_CACHE_WRITERS", DEFAULT_WRITERS, int)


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
        self._wbytes = 0  # bytes queued or being written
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

    def _leave_fg(self):
        with self._flock:
            self._fg_active -= 1
            self._fg_last_end = time.monotonic()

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
        """Queue a write. block=True (fill) waits while too many bytes wait already; foreground
        jobs never wait. False when the pool is closed or stop() says so (nothing is queued)."""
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
            else:
                (self._wq_fill if job.fill else self._wq_fg).append(job)
                self._wbytes += job.nbytes
                self._wjobs += 1
                self.peak_wbytes = max(self.peak_wbytes, self._wbytes)
                self._ensure_writers()
                self._wcond.notify()
                queued = True
        if not queued:
            self._drop(job.full, job.flight)
        return queued

    def _writer(self):
        while True:
            with self._wcond:
                while not (self._wq_fg or self._wq_fill) and not self._wclosed:
                    self._wcond.wait()
                if self._wclosed:
                    return
                job = (self._wq_fg or self._wq_fill).popleft()
            try:
                self._run_job(job)
            finally:
                with self._wcond:
                    self._wbytes -= job.nbytes
                    self._wjobs -= 1
                    self._wcond.notify_all()

    def _run_job(self, job):
        err = None
        nbytes = job.nbytes
        try:
            data = job.data
            if job.verify:  # a fill fetch: the MD5 is checked here, before anything is committed
                if self._problem(data, job.etag, job.size):
                    data = self._download(job.full, job.size, job.client, attempts=1)
                    if data is None:
                        raise StorageError(f"s3://{self.bucket}/{job.full}: gone since the listing")
                    nbytes = len(data)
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
    def _problem(body, etag, size):
        """ "" when the bytes are what the listing and the ETag say, else what is wrong."""
        if size is not None and len(body) != size:
            return f"{len(body)} bytes, the listing says {size}"
        if _MD5.fullmatch(etag or "") and hashlib.md5(body).hexdigest() != etag.lower():
            return "the MD5 of the bytes differs from the ETag"
        return ""

    def _download(self, full, size, client, attempts=2):
        """Validated bytes of the object (None when it does not exist)."""
        problem = ""
        for _attempt in range(attempts):
            got = client.get_object(self.bucket, full)
            if got is None:
                return None
            body, etag = got
            problem = self._problem(body, etag, size)
            if not problem:
                return body
        raise StorageError(f"s3://{self.bucket}/{full}: bad download ({problem})")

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

        The leader of a fetch downloads and validates (length, size, MD5), publishes the bytes
        to every waiter, hands them to the writer pool and returns without waiting for the disk.
        An error reaches every waiter."""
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
            return data
        self._enter_fg()
        fresh = False
        try:
            data = self._from_cache(path, size)  # a fetch that finished a moment ago
            if data is None:
                data = self._download(full, size, self.client)
                fresh = data is not None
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
            self._submit(_Job(path, full, data, flight), block=False)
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
_registry_lock = threading.Lock()
_running = set()


def _open_add(key):
    with _registry_lock:
        _open_roots[key] += 1


def _open_remove(key):
    with _registry_lock:
        _open_roots[key] -= 1
        if _open_roots[key] <= 0:
            del _open_roots[key]


def _is_open(cache_root, host, bucket, root):
    with _registry_lock:
        return any(
            cr == cache_root and h == host and b == bucket and _overlap(r, root)
            for (cr, h, b, r) in _open_roots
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


class Mirror:
    """The fill of one store root. Made by start_mirror; stop() ends it."""

    GATE_TIMEOUT = GATE_TIMEOUT

    def __init__(self, store, root, planner=None, connections=None):
        self.store = store
        self.root = root
        self.planner = planner
        self.connections = connections or fill_connections()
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
        self._done = threading.Event()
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
        self._active = 0  # fill requests running now
        self._out = 0  # fetches handed out whose write is not finished yet (guarded by _plock)
        self._outcond = threading.Condition(self._plock)
        self._counts = [0, 0, 0, 0]  # objects done, total, bytes done, total
        self._workers = []
        self._thread = None
        self._timer = None
        self._closed = False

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
        with self._qcond:
            self._groups, self._order, self._boosted = {}, [], deque()
            self._pending = {}
            self._qcond.notify_all()
        if self._timer is not None:
            self._timer.cancel()
        self._gate.set()
        deadline = time.monotonic() + timeout
        for t in [self._thread] + list(self._workers):
            if t is not None and t is not threading.current_thread():
                t.join(max(0.0, deadline - time.monotonic()))
        if self.state not in ("done", "failed"):
            self.state = "stopped"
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
            self._start_workers()
            threading.Thread(target=self._evict_at_start, name="ngff-evict", daemon=True).start()
            lister = _Lister(self, old, entries)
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
            if self.fetched_objects:
                self._evict()
            self.finished_at = time.monotonic()
            self.state = "done"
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
            self._done.set()
            with _registry_lock:
                _running.discard(self)

    def _evict(self):
        try:
            self.evicted = evict(self.store.cache_root)
        except Exception as e:
            self.last_error = f"eviction: {type(e).__name__}: {e}"

    def _evict_at_start(self):
        """Old data goes at open too, but off the fill's path and at most once per
        EVICT_INTERVAL (a walk of a large shared folder is not free)."""
        if not self.store.readonly and _evict_due(self.store.cache_root, EVICT_INTERVAL):
            self._evict()

    # -- the queue -------------------------------------------------------------

    def _ingest_new(self, pairs):
        """Queue the objects (key, size) that are not cached; count them."""
        store = self.store
        groups = {}
        planner = self.planner
        cached = []
        for key, size in pairs:
            if self._stop.is_set():
                return
            if not safe_key(key):
                continue
            cached.append((key, size, store.cached_ok(key, size)))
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

    def _work(self):
        store = self.store
        client = store.fill_client(self.connections)
        while not self._stop.is_set() and not self._abort:
            if not self._gate.is_set():  # wait for the first pages of the listing
                self._gate.wait(0.05)
                continue
            if not self._take_slot():  # the foreground has these connections right now
                time.sleep(0.005)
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
                with self._alock:
                    self._active -= 1

    def _done_callback(self, key):
        called = []

        def done(nbytes, error, fetched):
            if called:
                return
            called.append(1)
            with self._outcond:
                if error is not None:
                    self.failed += 1
                    self.last_error = f"{type(error).__name__}: {error}"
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

        return done

    def _take_slot(self):
        """True (and a fill request is counted) when one may start. While the viewer is reading
        (a foreground read in progress or waiting for a pool slot, and FILL_HOLD_OFF s after the
        last one) at most FILL_BUSY_CAP fill requests are in progress, so the fill leaves the wire
        to the viewer; when the viewer is idle the fill has every one of its connections."""
        store = self.store
        busy = (
            store._fg_active > 0
            or store.client.waiting > 0
            or time.monotonic() - store._fg_last_end < FILL_HOLD_OFF
        )
        limit = min(self.connections, FILL_BUSY_CAP) if busy else self.connections
        with self._alock:
            if self._active < limit:
                self._active += 1
                return True
        return False

    # -- the listing -----------------------------------------------------------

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
        self.old = old  # the persisted manifest's entries, or None (cold)
        self.entries = entries  # key -> (size, etag) of the fresh listing
        self.rs = mirror.root + "/" if mirror.root else ""
        arrays = mirror._array_prefixes()
        self.skip = set(arrays)
        self.tasks = deque(
            [(self.rs, "/")] + [(a, None) for a in arrays] if arrays else [(self.rs, None)]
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
        self.threads = [
            threading.Thread(target=self._loop, name=f"ngff-list-{i}", daemon=True)
            for i in range(self.n)
        ]
        for t in self.threads:
            t.start()

    def join(self):
        """Wait for every task; raises the first listing error."""
        for t in self.threads:
            while t.is_alive():
                t.join(0.05)
                if self.m._stop.is_set():
                    return
        if self.error is not None:
            raise self.error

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
        first = True
        for objects, common in client.list_pages(m.store.bucket, prefix, delimiter):
            if m._stop.is_set() or self.error is not None:
                return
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
                if first:
                    first = False
                    self.first_left -= 1
                    if self.first_left <= 0:
                        m._gate.set()
                self.cond.notify_all()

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


def start_mirror(target, root_key=None, planner=None, connections=None):
    """Start filling the mirror of one store root; returns the Mirror, or None when the target
    is not mirrored (a local path, the cache is off, or the cache is read-only for this user).

    target is an s3:// URL (root_key defaults to its key) or a MirrorStore (root_key is then the
    bucket key of the store root, "" for the whole bucket). planner: fill.NGFFPlanner or any
    object with group(key), rank(group) and subscribe(callback) (and, optionally,
    list_prefixes()); None fills in manifest order. The listing and the fetching run on the
    mirror's own threads: this call returns at once.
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
    return Mirror(store, root, planner, connections).start()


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


_evict_lock = threading.Lock()


def evict(cache_root, limit_bytes=None, limit_days=None, now=None):
    """Dispose of old data under cache_root; returns a dict describing what went.

    Only what the cache owns is walked: the <host>/<bucket> folders that have book-keeping in
    BOOK/stores/<host>/<bucket>, and BOOK itself; anything else in cache_root is never touched.
    Stale temp files (older than an hour) and orphan files (no manifest covers them) go by their
    own mtime. Whole stores go when unused for limit_days days, then least recently used first
    while the total is above limit_bytes (defaults: the environment, 2000 GB and 14 days); "used"
    is the mtime of the store's marker file. A store open in this process, or whose marker is
    less than 30 minutes old (another process may have it open), is never removed. Only regular
    files below cache_root are touched; no symlink is followed; a file or folder that another
    process removed meanwhile is skipped.
    """
    limit_bytes = max_bytes() if limit_bytes is None else limit_bytes
    max_age = (max_days() if limit_days is None else limit_days) * 86400.0
    now = time.time() if now is None else now
    cache_root = os.path.abspath(cache_root)
    report = {"stores": [], "orphans": 0, "temps": 0, "bytes_freed": 0, "bytes_left": 0}
    with _evict_lock:
        stores = _read_stores(cache_root)
        by_bucket = collections.defaultdict(list)
        for s in stores:
            by_bucket[(s.host, s.bucket)].append(s)
        for lst in by_bucket.values():
            lst.sort(key=lambda s: -len(s.root))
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
                for path, rel, st in _walk_files(bucket.path):
                    if TMP_MARK in os.path.basename(path):
                        if now - st.st_mtime > TMP_MAX_AGE and _unlink(path):
                            report["temps"] += 1
                            report["bytes_freed"] += st.st_size
                            _prune(os.path.dirname(path), bucket.path)
                        continue
                    owner = next(
                        (
                            s
                            for s in by_bucket.get((host.name, bucket.name), ())
                            if _covers(s.root, rel)
                        ),
                        None,
                    )
                    if owner is not None:
                        owner.size += st.st_size
                        owner.files.append((path, st.st_size))
                    elif (
                        now - st.st_mtime > max_age
                        and not _is_open(cache_root, host.name, bucket.name, rel)
                        and _unlink(path)
                    ):
                        report["orphans"] += 1
                        report["bytes_freed"] += st.st_size
                        _prune(os.path.dirname(path), bucket.path)
                    else:
                        unowned_size += st.st_size
        for path, _rel, st in _walk_files(os.path.join(cache_root, BOOK)):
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


def _evict_due(cache_root, interval):
    """True (and the time is recorded for the other processes) when no eviction walk of this
    folder started within the last interval seconds."""
    path = os.path.join(cache_root, BOOK, "evicted")
    try:
        if time.time() - os.stat(path).st_mtime < interval:
            return False
    except OSError:
        pass
    touch_file(path)
    return True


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
