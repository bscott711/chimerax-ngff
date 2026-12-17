"""Opt-in check against the real Endor bucket: the same image over S3 and from scratch.

Skipped unless NGFF_S3_LIVE=1. Credentials come from the environment (AWS_ACCESS_KEY_ID,
AWS_SECRET_ACCESS_KEY) or ~/.aws/credentials; the endpoint is the default
(https://endor.sdstate.edu:9000) unless AWS_ENDPOINT_URL says otherwise. Reads only.
NGFF_S3_LIVE_T picks the time point (default 0). Run with -s to see the timings:

  AWS_ACCESS_KEY_ID=... AWS_SECRET_ACCESS_KEY=... NGFF_S3_LIVE=1
    pytest tests/portable/test_s3_live.py -s
"""

import os
import time

import numpy as np
import pytest
from cxngff import s3, storage, store
from cxngff.ngff import open_image

pytestmark = pytest.mark.skipif(
    os.environ.get("NGFF_S3_LIVE") != "1", reason="set NGFF_S3_LIVE=1 to read from Endor"
)

URL = "s3://zz-test-20261216/processed/Cell_001_dsr.ome.zarr"
LOCAL = (
    "/mmfs1/scratch/jacks.local/microscopy/"
    "20261211-SVO-LCKmNG_electra2xFYVE_AktPHmScar-FLM-Macropinocytosis_Starve_Stim/"
    "Cell_001/viewer/Cell_001_dsr.ome.zarr"
)


def timed_read(image, t, c):
    store.CHUNK_CACHE.clear()
    size = image.level_size(0)
    t0 = time.perf_counter()
    volume = image.read_block(0, t, c, (0, 0, 0), size, (1, 1, 1))
    return volume, time.perf_counter() - t0


def test_endor_copy_matches_scratch():
    s3.clear_clients()
    storage.clear_stores()
    store.CHUNK_CACHE.clear()
    t = int(os.environ.get("NGFF_S3_LIVE_T", "0"))
    remote, local = open_image(URL), open_image(LOCAL)
    assert remote.root == URL
    for image in (remote, local):
        assert image.nc == 3 and image.nt == 16 and len(image.levels) == 3
    assert [lv.array.shape for lv in remote.levels] == [lv.array.shape for lv in local.levels]
    assert [lv.scale for lv in remote.levels] == [lv.scale for lv in local.levels]
    assert [(c.label, c.rgba) for c in remote.channels] == [
        (c.label, c.rgba) for c in local.channels
    ]
    assert remote.name == local.name
    for c in range(remote.nc):  # one channel at a time; each volume is freed before the next
        a, s_remote = timed_read(remote, t, c)
        mb = a.nbytes / 2**20
        b, s_local = timed_read(local, t, c)
        same = np.array_equal(a, b)
        print(
            f"t={t} c={c} {a.shape} {mb:.0f} MB decoded: "
            f"s3 {s_remote:.2f} s ({mb / s_remote:.0f} MB/s), "
            f"scratch {s_local:.2f} s ({mb / s_local:.0f} MB/s), equal={same}"
        )
        del a, b
        store.CHUNK_CACHE.clear()
        assert same, f"channel {c} differs between S3 and scratch"
