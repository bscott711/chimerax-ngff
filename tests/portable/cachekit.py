"""Constants and the state reset shared by the cache tests (test_cache.py, test_cache_shared.py).
The fixtures that use them (isolated, bucket, server, cdir) are in conftest.py."""

from cxngff import s3, storage, store

BUCKET = "bkt"
ACCESS = "TESTACCESSKEY"
SECRET = "TESTSECRET/0123456789abcdefghijklmnopqrstuv"
WRONG_SECRET = "WRONGSECRET/zyxwvutsrqponmlkjihgfedcba9876543210"


def _reset():
    s3.clear_clients()
    storage.clear_stores()  # also stops the mirrors of the process
    store.CHUNK_CACHE.clear()
