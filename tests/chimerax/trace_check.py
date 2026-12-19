"""ChimeraX check of the trace and `ngff status` (no display needed).

Run, with the bundle installed:
  chimerax --nogui --exit --script tests/chimerax/trace_check.py
  (NGFF_TRACE_STORE=<store with >= 4 time points> uses that store instead of the tiny one it builds)

In nogui there is no redraw loop, so 'new frame' and 'frame drawn' are fired by hand. Four runs in
one process: (A) no env var and no command: no file, `trace.active is None`, the commands still
work; (B) `ngff trace start` / steps / `ngff status json true` / `ngff trace stop`: the file holds
meta, light and heavy samples, block, handed, replan, step or scrub, a summary; (C) the same with a
tiny CHIMERAX_NGFF_PREFETCH_GB: also evict records; (D) CHIMERAX_NGFF_TRACE=<folder> starts the
trace at the first prefetcher. Exits 1 on failure.
"""

import json
import os
import tempfile
import time

import numpy as np
from chimerax.core.commands import run
from chimerax.core.errors import UserError
from chimerax.map.volume import MultiChannelSeries
from chimerax.map_series import MapSeries
from chimerax.ngff import trace

NT, NC = 6, 2
results = []


def check(name, ok, detail=""):
    results.append(bool(ok))
    print(f"{'PASS' if ok else 'FAIL'}: {name}" + (f" ({detail})" if detail else ""))


def write_store(root):
    """A tiny uncompressed two-channel, two-level store of NT time points (raw numpy writes, no
    zarr). Two levels because the prefetcher expects ChimeraX's multi-resolution data."""
    os.makedirs(root)
    json.dump({"zarr_format": 2}, open(os.path.join(root, ".zgroup"), "w"))
    axes = [{"name": "t", "type": "time"}, {"name": "c", "type": "channel"}] + [
        {"name": n, "type": "space", "unit": "micrometer"} for n in "zyx"
    ]
    datasets = [
        {
            "path": str(k),
            "coordinateTransformations": [{"type": "scale", "scale": [1, 1] + [0.2 * 2**k] * 3}],
        }
        for k in range(2)
    ]
    json.dump(
        {
            "multiscales": [{"version": "0.4", "name": "cell", "axes": axes, "datasets": datasets}],
            "omero": {
                "channels": [
                    {"label": "GFP", "color": "00FF00"},
                    {"label": "mSc", "color": "FF00FF"},
                ]
            },
        },
        open(os.path.join(root, ".zattrs"), "w"),
    )
    rng = np.random.default_rng(1)
    for k in range(2):
        shape = (NT, NC, 8 // 2**k, 16 // 2**k, 20 // 2**k)
        data = rng.integers(0, 500, shape).astype("<u2")
        os.makedirs(os.path.join(root, str(k)))
        json.dump(
            {
                "zarr_format": 2,
                "shape": list(shape),
                "chunks": [1, 1, *shape[2:]],
                "dtype": "<u2",
                "compressor": None,
                "fill_value": 0,
                "filters": None,
                "order": "C",
                "dimension_separator": ".",
            },
            open(os.path.join(root, str(k), ".zarray"), "w"),
        )
        for t in range(NT):
            for c in range(NC):
                open(os.path.join(root, str(k), f"{t}.{c}.0.0.0"), "wb").write(data[t, c].tobytes())


def fire(seconds, until=lambda: False):
    """Fire 'new frame' and 'frame drawn' every 10 ms for up to `seconds`, or until `until()`."""
    end = time.monotonic() + seconds
    while time.monotonic() < end and not until():
        session.triggers.activate_trigger("new frame", session.update_loop)
        session.triggers.activate_trigger("frame drawn", None)
        time.sleep(0.01)


def records(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def kinds(recs, kind):
    return [r for r in recs if r["type"] == kind]


def open_store():
    m = run(session, f"open {store} format ngff")[0]
    series = m.map_series if isinstance(m, MultiChannelSeries) else [m]
    assert all(isinstance(s, MapSeries) for s in series) and len(series[0].maps) >= 4
    return series


def step_through(series, order):
    """Show each time point of `order` on every channel, a few frames each."""
    for t in order:
        for s in series:
            s.show_time(t)
        fire(0.15)


tmp = tempfile.mkdtemp(prefix="ngff-trace-check-")
store = os.environ.get("NGFF_TRACE_STORE")
if not store:
    store = os.path.join(tmp, "cell_dsr.ome.zarr")
    write_store(store)
default_dir = os.path.expanduser(trace.DEFAULT_DIR)
for var in ("CHIMERAX_NGFF_TRACE", "CHIMERAX_NGFF_TRACE_MS", "CHIMERAX_NGFF_TRACE_STALL_MS"):
    os.environ.pop(var, None)

# --- A: nothing asked for: no tracer, no file; the commands work with the trace off ------------

series = open_store()
nt = len(series[0].maps)
check("A: a prefetcher is running", len(getattr(session, "ngff_prefetchers", [])) == 1)
step_through(series, range(nt))
check("A: trace.active is None without the env var or the command", trace.active is None)
check(
    "A: no trace file or folder was made",
    not os.path.exists(default_dir) and not [f for f in os.listdir(tmp) if f.endswith(".jsonl")],
)
snap = run(session, "ngff status")
check(
    "A: ngff status works with the trace off",
    snap["trace"] is None and len(snap["pf"]) == 1 and snap["pf"][0]["t"] == nt - 1,
    str(snap["pf"][0]["t"]),
)
from chimerax.ngff import command  # noqa: E402

line = command.status_line(snap["pf"][0], snap["gate"], snap["trace"])
check(
    "A: the human line has its parts",
    line.startswith(f"NGFF pf0 t={nt - 1} dir=+1 L0/step1 | ready ")
    and all(
        part in line
        for part in (
            " | cache ",
            " | inflight ",
            " | read ",
            " | gate: idle, holds 0",
            " | player off",
        )
    )
    and line.endswith("| trace off"),
    line,
)
for name in ("ngff status", "ngff trace start", "ngff trace stop"):
    try:
        run(session, f"usage {name}")
        check(f"A: usage {name}", True)
    except Exception as e:
        check(f"A: usage {name}", False, repr(e))
try:
    run(session, "ngff trace stop")
    check("A: stop with none running is an error", False)
except UserError:
    check("A: stop with none running is an error", True)
run(session, "close session")
snap = run(session, "ngff status")
check("A: no series open", snap["pf"] == [])

# --- B: the commands ------------------------------------------------------------------------

path = os.path.join(tmp, "run.jsonl")
series = open_store()
nt = len(series[0].maps)
check(
    "B: ngff trace start returns the file",
    run(session, f"ngff trace start {path} interval 50") == path,
)
check("B: the trace is on", trace.active is not None and trace.active.interval_ms == 50)
try:
    run(session, f"ngff trace start {path}")
    check("B: starting twice is an error", False)
except UserError:
    check("B: starting twice is an error", True)
fire(1.0, until=lambda: session.ngff_prefetchers[0].reads >= NC * 3)
step_through(series, list(range(nt)) + list(range(nt - 2, -1, -1)))
# the player, for step events (the gate wrapper is installed with the bundle)
run(session, "vseries play #1 loop false maxFrameRate 60")
fire(1.0)
run(session, "vseries stop #1")
fire(0.3)
snap = run(session, "ngff status json true")
check(
    "B: ngff status json true gives a dict with pf[0].t",
    isinstance(snap, dict) and isinstance(snap["pf"][0]["t"], int),
    str(snap["pf"][0].get("t")),
)
json.dumps(snap)
status_file = os.path.join(tmp, "status.json")
run(session, f"ngff status file {status_file}")
check(
    "B: ngff status file writes the JSON",
    json.load(open(status_file))["pf"][0]["t"] == snap["pf"][0]["t"],
)
check("B: the snapshot names the trace file", snap["trace"] == path)
summary = run(session, "ngff trace stop")
check(
    "B: stop returns the summary and the trace is off",
    isinstance(summary, dict) and trace.active is None,
)
recs = records(path)
types = {r["type"] for r in recs}
check(
    "B: meta first, summary last",
    recs[0]["type"] == "meta" and recs[-1]["type"] == "summary",
    f"{recs[0]['type']} .. {recs[-1]['type']}",
)
check(
    "B: meta names the store and the series",
    recs[0].get("store") == store and recs[0].get("nt") == nt and recs[0].get("nc") == NC,
    str({k: recs[0].get(k) for k in ("store", "nt", "nc", "mount")}),
)
samples = kinds(recs, "sample")
check(
    "B: light and heavy samples",
    {s["kind"] for s in samples} == {"light", "heavy"},
    f"{len(samples)} samples",
)
check(
    "B: samples have the process, gate and frame groups",
    all({"pf", "proc", "gate", "frame"} <= set(s) for s in samples),
)
check(
    "B: frames were seen by the `frame drawn` handler",
    sum(s["frame"]["frames"] for s in samples) > 10,
)
for kind in ("block", "handed", "replan", "summary"):
    check(
        f"B: the file has {kind} records", kind in types, str(sum(r["type"] == kind for r in recs))
    )
check(
    "B: the file has step or scrub records",
    bool(types & {"step", "scrub"}),
    f"step {len(kinds(recs, 'step'))} scrub {len(kinds(recs, 'scrub'))}",
)
b = kinds(recs, "block")[0]
check(
    "B: a block record has its fields",
    {"c", "t", "level", "kind", "read_ms", "enc_bytes"} <= set(b),
    str(b),
)
check(
    "B: summary.json is next to the file", os.path.exists(path[: -len(".jsonl")] + ".summary.json")
)
check(
    "B: the summary has the trace cost",
    summary["trace_cost"]["light_n"] > 0 and summary["trace_cost"]["heavy_n"] > 0,
    str(summary["trace_cost"]),
)
print("B: trace cost", json.dumps(summary["trace_cost"]))
run(session, "close session")

# --- C: a tiny cache budget gives evictions --------------------------------------------------

os.environ["CHIMERAX_NGFF_PREFETCH_GB"] = "0.000002"
path = os.path.join(tmp, "evict.jsonl")
series = open_store()
nt = len(series[0].maps)
run(session, f"ngff trace start {path} interval 50 events true")
step_through(series, list(range(nt)) * 2)
run(session, "ngff trace stop")
recs = records(path)
check(
    "C: the tiny cache evicts and the trace says so",
    bool(kinds(recs, "evict")),
    str(len(kinds(recs, "evict"))),
)
check("C: an evict record has its cause", all(e.get("cause") for e in kinds(recs, "evict")))
run(session, "close session")
del os.environ["CHIMERAX_NGFF_PREFETCH_GB"]

# --- D: the env var starts the trace at the first prefetcher ---------------------------------

folder = os.path.join(tmp, "envtrace")
os.environ["CHIMERAX_NGFF_TRACE"] = folder
os.environ["CHIMERAX_NGFF_TRACE_MS"] = "50"
trace._env_checked = False
series = open_store()
check(
    "D: the env var started the trace",
    trace.active is not None and trace.active.path.startswith(folder),
    str(trace.active and trace.active.path),
)
step_through(series, range(nt))
path = trace.active.path
run(session, "ngff trace stop")
recs = records(path)
check(
    "D: the file has samples and a summary",
    bool(kinds(recs, "sample")) and recs[-1]["type"] == "summary",
)
run(session, "close session")
for var in ("CHIMERAX_NGFF_TRACE", "CHIMERAX_NGFF_TRACE_MS"):
    del os.environ[var]
check("D: trace.active is None at the end", trace.active is None)

print(f"TRACE CHECK: {sum(results)} passed, {len(results) - sum(results)} failed")
if not all(results):
    os._exit(1)
