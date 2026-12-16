"""Where zarr bytes come from: a local directory or an S3 bucket, behind one small interface.

This module must not import chimerax or store.py (the portable tests run it outside ChimeraX).
s3.py (the client) imports StorageError from here, so this module imports s3 lazily.

A store object has a root; keys are "/"-separated and relative to that root, with no leading
"/". LocalStore and S3Store have the same methods:

  read(key)                   bytes, or None when the key does not exist
  read_range(key, start, n)   n bytes from start (fewer at the end of the object), or None;
                              a start at or after the end is a StorageError (S3's 416)
  read_suffix(key, n)         the last n bytes (the whole object if it is shorter), or None
  exists(key)                 True for an existing object (a file), False for anything else
  list(prefix="")             sorted keys that start with prefix, recursively
  url(key="")                 a path (local) or s3:// URL (S3) for messages and display

Unless the shared cache is off (cache.cache_status(): missing, unreadable, or NGFF_CACHE_DIR set
to an empty string), resolve() gives s3:// URLs a cache.MirrorStore (an S3Store that reads
through the shared scratch cache, see cache.py) instead of a plain S3Store.

resolve(path) turns a user-given path or s3:// URL into (store, key); join, basename and
normalize do the string work for both kinds of path.
"""

import os
import threading


class StorageError(ValueError):
    """A remote (or storage-level) read failed. The text never contains a secret."""


# Small JSON files read again and again while a store is opened; cached for the lifetime of an
# S3Store. Chunk data is never cached here.
METADATA_NAMES = frozenset(("zarr.json", ".zarray", ".zgroup", ".zattrs", ".zmetadata"))

_MISSING = object()


def is_url(path):
    """True for an S3 location: a string starting with "s3:" (any case)."""
    return isinstance(path, str) and path[:3].lower() == "s3:"


# ---------------------------------------------------------------------------
# Local files


class LocalStore:
    """Keys are paths below the root directory."""

    def __init__(self, root):
        self.root = os.path.abspath(os.path.expanduser(str(root)))

    def __repr__(self):
        return f"LocalStore({self.root!r})"

    def _path(self, key):
        return os.path.join(self.root, *key.split("/")) if key else self.root

    def read(self, key):
        try:
            with open(self._path(key), "rb") as f:
                return f.read()
        except (FileNotFoundError, NotADirectoryError):
            return None

    def read_range(self, key, start, length):
        try:
            with open(self._path(key), "rb") as f:
                size = f.seek(0, os.SEEK_END)
                if length > 0 and start >= size:  # what S3 answers with 416
                    raise StorageError(
                        f"{self.url(key)}: range not satisfiable (starts at {start}, size {size})"
                    )
                f.seek(start)
                return f.read(length)
        except (FileNotFoundError, NotADirectoryError):
            return None

    def read_suffix(self, key, length):
        try:
            with open(self._path(key), "rb") as f:
                size = f.seek(0, os.SEEK_END)
                if length > 0 and size == 0:  # what S3 answers with 416
                    raise StorageError(f"{self.url(key)}: range not satisfiable (empty file)")
                f.seek(max(0, size - length))
                return f.read()
        except (FileNotFoundError, NotADirectoryError):
            return None

    def exists(self, key):
        return os.path.isfile(self._path(key))

    def list(self, prefix=""):
        head, _, _leaf = prefix.rpartition("/")
        top = self._path(head)
        keys = []
        for dirpath, _dirs, files in os.walk(top):
            rel = os.path.relpath(dirpath, self.root)
            parts = [] if rel == "." else rel.split(os.sep)
            for name in files:
                key = "/".join(parts + [name])
                if key.startswith(prefix):
                    keys.append(key)
        return sorted(keys)

    def url(self, key=""):
        return self._path(key)


# ---------------------------------------------------------------------------
# S3


class S3Store:
    """Keys are object keys below prefix in one bucket, read through an s3.S3Client."""

    def __init__(self, bucket, prefix, client):
        self.bucket = bucket
        self.prefix = prefix.strip("/")
        self.client = client
        self._meta = {}
        self._meta_lock = threading.Lock()

    def __repr__(self):
        return f"S3Store({self.bucket!r}, {self.prefix!r}, {self.client!r})"

    def _full(self, key):
        key = key.strip("/")
        if self.prefix and key:
            return self.prefix + "/" + key
        return self.prefix or key

    @staticmethod
    def _is_metadata(key):
        return key.rpartition("/")[2] in METADATA_NAMES

    def read(self, key):
        if not self._is_metadata(key):
            return self.client.get(self.bucket, self._full(key))
        with self._meta_lock:
            data = self._meta.get(key, _MISSING)
        if data is _MISSING:
            data = self.client.get(self.bucket, self._full(key))
            with self._meta_lock:
                self._meta[key] = data
        return data

    def read_range(self, key, start, length):
        return self.client.get_range(self.bucket, self._full(key), start, length)

    def read_suffix(self, key, length):
        return self.client.get_suffix(self.bucket, self._full(key), length)

    def exists(self, key):
        if self._is_metadata(key):
            return self.read(key) is not None
        return self.client.head(self.bucket, self._full(key)) is not None

    def list(self, prefix=""):
        full = self._full("") + "/" + prefix if self.prefix else prefix
        keys, _prefixes = self.client.list(self.bucket, full)
        cut = len(self.prefix) + 1 if self.prefix else 0
        return sorted(k[cut:] for k in keys)

    def url(self, key=""):
        return "s3://" + "/".join(p for p in (self.bucket, self._full(key)) if p)


# ---------------------------------------------------------------------------
# Paths and URLs

_stores = {}
_stores_lock = threading.Lock()


def clear_stores():
    """Forget the cached S3Store objects (and with them their metadata caches); mirrors of this
    process (cache.py) are stopped."""
    with _stores_lock:
        stores = list(_stores.values())
        _stores.clear()
    for store in stores:
        close = getattr(store, "close", None)
        if close is not None:
            close()


def resolve(path):
    """(store, key) for a local path or an s3:// URL; store.url(key) gives the location back.

    The store of an s3:// URL is a cache.MirrorStore (an S3Store that reads through the shared
    scratch cache, read-only when the folder is not writable for this user) when the cache is
    usable, else a plain S3Store.
    """
    if not is_url(path):
        path = normalize(path)
        return LocalStore(os.path.dirname(path)), os.path.basename(path)
    from . import cache, s3

    bucket, key = s3.parse_s3_url(path)
    endpoint = s3.endpoint_from_env()
    status = cache.cache_status()
    mirror_dir = status.path
    readonly = status.mode == "ro"
    with _stores_lock:
        store = _stores.get((endpoint, bucket, mirror_dir, readonly))
    if store is None:
        # The client is created (and credentials are read) outside the lock; two threads may
        # both build one, but get_client() hands both the same client and one store wins.
        client = s3.get_client(endpoint)
        made = (
            S3Store(bucket, "", client)
            if mirror_dir is None
            else cache.MirrorStore(bucket, "", client, mirror_dir, readonly=readonly)
        )
        with _stores_lock:
            store = _stores.setdefault((endpoint, bucket, mirror_dir, readonly), made)
    return store, key


def join(path, *parts):
    """os.path.join for local paths, "/"-join for URLs."""
    if not is_url(path):
        return os.path.join(path, *parts)
    out = [path.rstrip("/")]
    out.extend(p.strip("/") for p in parts if p and p.strip("/"))
    return "/".join(out)


def normalize(path):
    """Absolute local path, or the canonical s3://bucket/key (no trailing "/") for a URL."""
    path = os.fspath(path)
    if not is_url(path):
        return os.path.abspath(os.path.expanduser(path))
    from . import s3

    bucket, key = s3.parse_s3_url(path)
    return "s3://" + "/".join(p for p in (bucket, key) if p)


def basename(path):
    """Last component of a local path or URL (the bucket for a bucket-only URL)."""
    path = os.fspath(path)
    if not is_url(path):
        return os.path.basename(path.rstrip("/\\"))
    return normalize(path).rpartition("/")[2]
