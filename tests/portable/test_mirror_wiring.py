"""The fill's share of the connections while the viewer is reading (cache.Mirror._take_slot).

While the viewer reads (a foreground read in progress or waiting for a connection, and
FILL_HOLD_OFF after the last one) the fill has at most FILL_BUSY_CAP requests in progress: it
leaves the wire to the viewer and still moves. When the viewer is idle the fill has every
connection. The stand-in S3 server (tests/portable/s3standin.py) serves a small image on
127.0.0.1 with fake keys.
"""

import time

import numpy as np
import pytest
from cxngff import cache, s3, storage, store
from helpers import axes_04, group_v2, multiscales, pyramid, raw_v2
from s3standin import S3StandIn

BUCKET = "bkt"
ACCESS = "TESTACCESSKEY"
SECRET = "TESTSECRET/0123456789abcdefghijklmnopqrstuv"
IMG = "img.ome.zarr"
SCALES = [[5.0, 1.0] + [0.136 * 2**k] * 3 for k in range(3)]


def _reset():
    s3.clear_clients()
    storage.clear_stores()
    store.CHUNK_CACHE.clear()


@pytest.fixture(autouse=True)
def isolated(monkeypatch, tmp_path):
    for name in (
        "AWS_ENDPOINT_URL_S3",
        "AWS_SESSION_TOKEN",
        "AWS_PROFILE",
        "AWS_REGION",
        "AWS_DEFAULT_REGION",
        "CHIMERAX_NGFF_S3_TIMEOUT",
        "CHIMERAX_NGFF_S3_CONNECTIONS",
        "CHIMERAX_NGFF_S3_CA_BUNDLE",
        "NGFF_CACHE_MAX_GB",
        "NGFF_CACHE_MAX_DAYS",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("AWS_CONFIG_FILE", str(tmp_path / "no-aws-config"))
    monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", str(tmp_path / "no-aws-credentials"))
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", ACCESS)
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", SECRET)
    monkeypatch.setenv("NGFF_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("NGFF_CACHE_FILL_CONNECTIONS", "8")
    _reset()
    yield
    _reset()


@pytest.fixture
def mirror_store(tmp_path, monkeypatch):
    """(MirrorStore, root key) of a small image served by the stand-in."""
    bucket = tmp_path / "bucket"
    bucket.mkdir()
    rng = np.random.default_rng(7)
    data = rng.integers(1, 3000, (4, 2, 4, 8, 8)).astype("u2")
    root = bucket / IMG
    group_v2(str(root), {"multiscales": multiscales(["0", "1", "2"], SCALES, axes_04("tczyx"))})
    for k, lv in enumerate(pyramid(data, 3, [2, 3, 4])):
        raw_v2(str(root / str(k)), lv, (1, 1, 4, 4, 4))
    srv = S3StandIn(bucket, bucket=BUCKET, access_key=ACCESS, secret_key=SECRET).start()
    monkeypatch.setenv("AWS_ENDPOINT_URL", srv.endpoint)
    st, key = storage.resolve(f"s3://{BUCKET}/{IMG}")
    yield st, key
    srv.stop()


def slots_granted(mirror):
    n = 0
    while mirror._take_slot():
        n += 1
    return n


def restart(mirror):
    mirror._active = 0


def test_the_rule_is_two_requests_while_busy_and_a_short_hold_off():
    assert cache.FILL_BUSY_CAP == 2
    assert cache.FILL_HOLD_OFF == 0.05


def test_an_idle_viewer_leaves_the_fill_every_connection(mirror_store):
    st, key = mirror_store
    m = cache.Mirror(st, key, None, connections=8)  # not started: only the gate is tried
    try:
        assert st._fg_active == 0
        assert slots_granted(m) == 8
        restart(m)
        st._fg_last_end = time.monotonic() - cache.FILL_HOLD_OFF - 0.5  # long ago
        assert slots_granted(m) == 8
    finally:
        m.stop()


def test_a_reading_viewer_leaves_the_fill_at_most_the_cap(mirror_store):
    st, key = mirror_store
    m = cache.Mirror(st, key, None, connections=8)
    try:
        for busy in (1, 3, 7, 100):  # 100: more callers than the pool has connections
            st._fg_active = busy
            restart(m)
            assert slots_granted(m) == cache.FILL_BUSY_CAP, busy
        st._fg_active = 0
        restart(m)
        assert slots_granted(m) == 8  # the viewer stopped: the full pool at once
    finally:
        st._fg_active = 0
        m.stop()


def test_a_viewer_waiting_for_a_connection_counts_as_reading(mirror_store, monkeypatch):
    st, key = mirror_store
    m = cache.Mirror(st, key, None, connections=8)
    try:
        monkeypatch.setattr(st.client, "waiting", 1)
        assert st._fg_active == 0
        assert slots_granted(m) == cache.FILL_BUSY_CAP
    finally:
        m.stop()


def test_requests_in_progress_count_against_the_cap(mirror_store):
    st, key = mirror_store
    m = cache.Mirror(st, key, None, connections=8)
    try:
        m._active = 5  # the fill was running at full speed when the viewer started
        st._fg_active = 1
        assert slots_granted(m) == 0  # nothing new starts until it is down to the cap
        m._active = 1
        assert slots_granted(m) == 1
    finally:
        st._fg_active = 0
        m.stop()


def test_the_fill_stays_held_back_for_the_hold_off_after_the_last_read_then_resumes(mirror_store):
    st, key = mirror_store
    m = cache.Mirror(st, key, None, connections=8)
    try:
        st._enter_fg()
        st._leave_fg()  # a read just ended
        assert slots_granted(m) == cache.FILL_BUSY_CAP
        restart(m)
        time.sleep(cache.FILL_HOLD_OFF + 0.05)
        assert slots_granted(m) == 8  # resumed promptly, no read since
    finally:
        m.stop()


def test_the_fill_completes_while_a_foreground_read_is_always_in_progress(mirror_store):
    st, key = mirror_store
    st._fg_active = 1000  # as if the viewer never stopped reading
    m = cache.start_mirror(st, key, None, connections=8, procs=0)  # in-process: FILL_BUSY_CAP
    try:
        assert m.wait(30), m.progress()  # a gate with no new request while busy never finished
        assert m.state == "done" and m.failed == 0
        p = m.progress()
        assert p.objects_total > 0 and p.objects_done == p.objects_total
    finally:
        st._fg_active = 0
        m.stop()
