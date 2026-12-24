"""ChimeraX check of the prefetcher on a single-level OME-Zarr (no pyramid; no display needed).

Run:
  chimerax --nogui --exit --script tests/chimerax/single_level_check.py
  NGFF_SINGLE_STORE=<single-level store> \\
  chimerax --nogui --exit --script tests/chimerax/single_level_check.py

Without NGFF_SINGLE_STORE it writes a tiny uncompressed OME-Zarr 0.4 store (zarr v2, one level,
t c z y x = 6 1 8 32 48, uint16) with numpy and json only, in a temporary folder removed at the end.
Opens it, lets the prefetcher run (in nogui there is no redraw loop, so the 'new frame' trigger is
fired by hand) and checks that it keeps running, fills the data cache bit-exact and follows
playback. Exits 1 on failure.
"""

import json
import os
import shutil
import sys
import tempfile
import time

import numpy as np
from chimerax.core.commands import run
from chimerax.map.volume import MultiChannelSeries
from chimerax.map_series import MapSeries

results = []


def say(msg):
    print(msg)
    if (
        sys.__stdout__ is not sys.stdout
    ):  # a GUI session swallows stdout; nogui must not print twice
        sys.__stdout__.write(msg + "\n")
        sys.__stdout__.flush()


def check(name, ok, detail=""):
    results.append(bool(ok))
    say(f"{'PASS' if ok else 'FAIL'}: {name}" + (f" ({detail})" if detail else ""))


def guarded(name, fn):
    """Run fn() -> (ok, detail); an exception is a FAIL, never a skipped check."""
    try:
        ok, detail = fn()
    except Exception as e:
        ok, detail = False, f"{type(e).__name__}: {e}"
    check(name, ok, detail)


def fire(seconds, until=lambda: False):
    """Fire 'new frame' every 10 ms for up to `seconds`, or until `until()`."""
    end = time.monotonic() + seconds
    while time.monotonic() < end and not until():
        session.triggers.activate_trigger("new frame", session.update_loop)
        time.sleep(0.01)


def write_store(root):
    shape = (6, 1, 8, 32, 48)
    data = np.random.default_rng(0).integers(0, 4000, size=shape, dtype=np.uint16)
    with open(os.path.join(root, ".zgroup"), "w") as f:
        json.dump({"zarr_format": 2}, f)
    axes = [{"name": "t", "type": "time"}, {"name": "c", "type": "channel"}]
    axes += [{"name": n, "type": "space", "unit": "micrometer"} for n in "zyx"]
    ms = {
        "version": "0.4",
        "name": "img",
        "axes": axes,
        "datasets": [
            {
                "path": "0",
                "coordinateTransformations": [
                    {"type": "scale", "scale": [1.0, 1.0, 1.0, 0.5, 0.5]}
                ],
            }
        ],
    }
    with open(os.path.join(root, ".zattrs"), "w") as f:
        json.dump({"multiscales": [ms]}, f)
    arr = os.path.join(root, "0")
    os.makedirs(arr)
    meta = {
        "zarr_format": 2,
        "shape": list(shape),
        "chunks": [1, 1, *shape[2:]],
        "dtype": data.dtype.str,
        "compressor": None,
        "fill_value": 0,
        "filters": None,
        "order": "C",
        "dimension_separator": "/",
    }
    with open(os.path.join(arr, ".zarray"), "w") as f:
        json.dump(meta, f)
    for t in range(shape[0]):
        os.makedirs(os.path.join(arr, str(t), "0", "0", "0"))
        with open(os.path.join(arr, str(t), "0", "0", "0", "0"), "wb") as f:
            f.write(np.ascontiguousarray(data[t, 0]).tobytes())


tmp = None
store = os.environ.get("NGFF_SINGLE_STORE")
if not store:
    tmp = tempfile.mkdtemp(prefix="ngff_single_")
    store = os.path.join(tmp, "single.ome.zarr")
    os.makedirs(store)
    write_store(store)

import chimerax.ngff  # noqa: E402

say(f"bundle under test: {chimerax.ngff.__file__}")

series = []
pf = None
try:
    models = run(session, f"open {store} format ngff")
    m = models[0]
    series = m.map_series if isinstance(m, MultiChannelSeries) else [m]
except Exception as e:
    print(f"open failed: {type(e).__name__}: {e}")

guarded(
    "opened a time series",
    lambda: (
        all(isinstance(s, MapSeries) for s in series) and len(series[0].maps) >= 4,
        f"{len(series)} series",
    ),
)
guarded(
    "store is single-level (no available_subsamplings)",
    lambda: (not hasattr(series[0].maps[0].data, "available_subsamplings"), ""),
)


def one_prefetcher():
    global pf
    pfs = getattr(session, "ngff_prefetchers", [])
    pf = pfs[0] if pfs else None
    return len(pfs) == 1 and not pfs[0].closed, f"{len(pfs)} prefetchers"


guarded("a prefetcher is running", one_prefetcher)
try:
    fire(20, until=lambda: pf.reads >= 4 * len(series) and not pf._inflight)
except Exception as e:
    print(f"fire failed: {type(e).__name__}: {e}")

guarded(
    "prefetcher still running after ticks (no 'NGFF prefetch stopped')",
    lambda: (not pf.closed and not pf._failed, pf.status()),
)
guarded("blocks reached the data cache", lambda: (pf.reads >= 4 * len(series), pf.status()))


def cache_hit():
    v = series[0].maps[2]
    before = pf.cache.used
    a = v.matrix()
    hit = pf.cache.used == before
    origin, size, step = v.step_aligned_region(v.region)
    b = v.data.read_matrix(
        origin, size, step, None
    )  # the read ChimeraX makes without the prefetcher
    exact = a.shape == b.shape and a.dtype == b.dtype and np.array_equal(a, b)
    return hit and exact, (
        f"cache unchanged: {hit}, bit-exact: {exact}, origin {tuple(origin)}, "
        f"size {tuple(size)}, step {tuple(step)}"
    )


guarded("matrix() of a prefetched frame is a cache hit and bit-exact", cache_hit)


def play():
    for t in (1, 2, 3):
        series[0].show_time(t)
        fire(1)
    return pf._cur == 3 and not pf.closed and not pf._failed, pf.status()


guarded("playing time points 1-3 moves the window and the prefetcher keeps running", play)

try:
    run(session, "close session")
except Exception as e:
    print(f"close failed: {type(e).__name__}: {e}")
guarded("closing the model stops the prefetcher", lambda: (pf.closed, ""))

if tmp:
    shutil.rmtree(tmp, ignore_errors=True)

say(f"SINGLE LEVEL CHECK: {sum(results)} passed, {len(results) - sum(results)} failed")
if not all(results):
    sys.stdout.flush()
    sys.__stdout__.flush()
    os._exit(1)
