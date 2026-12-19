"""The decode pool (chunk 4): how late the main thread runs while blocks are read, and whether the
blocks are the same ones. No display needed.

Latency (the default):
  NGFF_PREFETCH_STORE=<store with >= 20 time points> [CHIMERAX_NGFF_DECODE_PROCS=0] \\
  chimerax --nogui --exit --script tests/chimerax/decode_probe.py

Opens the store at step 1, reads 20 time points once and throws them away (the page cache is then
warm), closes the session, opens it again and reads the same 20 time points, while the main thread
runs `time.sleep(0.001)` in a loop and fires the 'new frame' trigger every 16 ms. Each sleep's
lateness (how much longer than 1 ms it took; the time inside the trigger is not part of it) is
recorded. Prints one line `PROBE {...}` with p50, p99 and worst lateness in ms, the worst time
inside the trigger, blocks per second and whether the decode pool served. Run it once with the
pool and once with CHIMERAX_NGFF_DECODE_PROCS=0. NGFF_PROBE_MAX_LATE_MS (default 5): exit 1 when
the worst lateness is more.

Equality (`--script "tests/chimerax/decode_probe.py --equal"`):
  Reads 4 blocks (time points NGFF_PROBE_T, default 3,41, of both channels) with the prefetcher's
  own read, through the pool when it serves, then in this process, and compares bytes and
  histograms; writes a digest of each block to NGFF_PROBE_DUMP (a json file) and, with
  NGFF_PROBE_REF=<a digest file of another install>, compares to that too. Run under a base
  install (no pool) it only writes the digests. Prints `equal` when every comparison held,
  `DIFFERENT: ...` and exit 1 otherwise.
"""

import hashlib
import json
import os
import sys
import time

import numpy as np
from chimerax.core.commands import run
from chimerax.map.volume import MultiChannelSeries

store = os.environ.get("NGFF_PREFETCH_STORE") or os.environ["NGFF_PLAYBACK_STORE"]
EQUAL = "--equal" in sys.argv or bool(os.environ.get("NGFF_PROBE_EQUAL"))
TIME_POINTS = 20
SLEEP_S = 0.001
FRAME_S = 0.016


def opened():
    """(series list, prefetcher) of the store opened at step 1."""
    models = run(session, f"open {store} format ngff")  # noqa: F821
    m = models[0]
    series = m.map_series if isinstance(m, MultiChannelSeries) else [m]
    for s in series:
        v = s.maps[getattr(s, "last_shown_time", 0)]
        run(session, f"volume #{v.id_string} step 1")  # noqa: F821
    live = [p for p in getattr(session, "ngff_prefetchers", []) if not p.closed]  # noqa: F821
    return series, live[-1]


def fire():
    session.triggers.activate_trigger("new frame", session.update_loop)  # noqa: F821


def pool_serves(pf):
    on = getattr(pf, "_decode_on", None)
    return bool(on and on())


def wait_pool(pf, seconds=60):
    """Wait for the decode children to say hello (a base install has no pool: returns at once)."""
    if not hasattr(pf, "_decode_on") or pf._decode is None:
        return
    end = time.monotonic() + seconds
    while not pool_serves(pf) and not pf._decode.closed and time.monotonic() < end:
        time.sleep(0.05)


def one_pass(label, record):
    series, pf = opened()
    wait_pool(pf)
    want = TIME_POINTS * len(series)
    late, trig, at = [], [], []
    t_start = time.perf_counter()
    last_fire = 0.0
    end = time.monotonic() + 180
    while time.monotonic() < end:
        t0 = time.perf_counter()
        time.sleep(SLEEP_S)
        t1 = time.perf_counter()
        late.append(t1 - t0 - SLEEP_S)
        at.append(t0 - t_start)
        if t1 - last_fire >= FRAME_S:
            last_fire = t1
            fire()
            trig.append(time.perf_counter() - t1)
        if pf.reads >= want:  # the nearest time points are read first
            break
    elapsed = time.perf_counter() - t_start
    reads_at_end = pf.reads
    on = pool_serves(pf)
    result = None
    if record:
        a = np.sort(np.array(late)) * 1000.0
        result = {
            "label": label,
            "pool": on,
            "reads": reads_at_end,
            "want": want,
            "seconds": round(elapsed, 2),
            "blocks_per_s": round(reads_at_end / elapsed, 2),
            "late_p50_ms": round(float(np.percentile(a, 50)), 3),
            "late_p99_ms": round(float(np.percentile(a, 99)), 3),
            "late_worst_ms": round(float(a[-1]), 3),
            "trigger_worst_ms": round(max(trig) * 1000.0, 3) if trig else None,
            "sleeps": len(a),
            "worst5": [
                [round(at[i], 3), round(late[i] * 1000.0, 2)]
                for i in sorted(range(len(late)), key=lambda i: -late[i])[:5]
            ],
        }
        print("PROBE " + json.dumps(result), flush=True)
    run(session, "close session")  # noqa: F821
    return result


def latency():
    one_pass("warm-up", False)
    time.sleep(1.0)
    result = one_pass("measured", True)
    limit = float(os.environ.get("NGFF_PROBE_MAX_LATE_MS", "5"))
    return 0 if result["late_worst_ms"] <= limit else 1


# -- equality ---------------------------------------------------------------------------------


def digest(m, st):
    a = np.ascontiguousarray(m)
    c = np.ascontiguousarray(st.counts, dtype=np.float64)
    return {
        "shape": list(a.shape),
        "dtype": str(a.dtype),
        "block": hashlib.blake2b(a.data, digest_size=16).hexdigest(),
        "min": int(st.minimum),
        "max": int(st.maximum),
        "counts": hashlib.blake2b(c.data, digest_size=16).hexdigest(),
        "counts_sum": float(c.sum()),
    }


def read_blocks(pf, keys):
    out = {}
    for name, key in keys.items():
        pf._read(key, None)
        got_key, m, st, error, _out, *_ = pf._done.get(timeout=120)
        if error is not None or m is None or st is None:
            raise RuntimeError(f"read of {name} gave {error!r} {m is None} {st is None}")
        out[name] = digest(m, st)
    return out


def equality():
    from chimerax.ngff.prefetch import block_request

    series, pf = opened()
    wait_pool(pf)
    times = [int(x) for x in os.environ.get("NGFF_PROBE_T", "3,41").split(",")]
    keys = {}
    for t in times:
        for c, s in enumerate(series):
            v = s.maps[t]
            grid, origin, size, step = block_request(v, v.region)
            keys[f"t{t}c{c}"] = (grid, origin, size, step)
    results = {}
    if pool_serves(pf):
        results["pool"] = read_blocks(pf, keys)
    saved = getattr(pf, "_decode", None)
    pf._decode = None  # the same read as CHIMERAX_NGFF_DECODE_PROCS=0 (a base install has no pool)
    try:
        results["in_process"] = read_blocks(pf, keys)
    finally:
        if saved is None:
            del pf._decode
        else:
            pf._decode = saved
    dump = os.environ.get("NGFF_PROBE_DUMP")
    if dump:
        with open(dump, "w") as f:
            json.dump(results["in_process"], f, indent=1)
    ref = os.environ.get("NGFF_PROBE_REF")
    if ref:
        with open(ref) as f:
            results["reference"] = json.load(f)
    names = list(results)
    bad = []
    for other in names[1:]:
        for k in keys:
            if results[other][k] != results[names[0]][k]:
                bad.append(f"{k}: {names[0]} != {other}")
    print(f"EQUAL compared {names} on {len(keys)} blocks", flush=True)
    run(session, "close session")  # noqa: F821
    if bad:
        print("DIFFERENT: " + "; ".join(bad), flush=True)
        return 1
    if len(names) < 2:  # a base install: only the digests were wanted
        print("digests written" if dump else "nothing to compare with", flush=True)
        return 0 if dump else 1
    print("equal", flush=True)
    return 0


rc = equality() if EQUAL else latency()
sys.stdout.flush()
os._exit(rc)
