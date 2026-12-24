"""The trace: an optional JSON-lines timeline of what the playback machinery did, and its summary.

This module must not import chimerax: the portable tests run it outside ChimeraX.

Off (`active is None`) costs one attribute test per hook: `tr = trace.active`, `if tr is not None:`.
On, a hook builds a dict and appends it to a deque (`Tracer.event`); a daemon thread serialises,
writes, rotates the segments and keeps the running aggregates that make the summary, so the main
thread never calls `json.dumps` and rotation never loses a total. `COUNTS` are process-wide
integer counters that are always on (they cost one increment where the event happens).
"""

import atexit
import collections
import gc
import json
import math
import os
import socket
import sys
import threading
import time
import weakref

SCHEMA = 1
NBUCKETS = 48  # log buckets of 2 ** (1/4): 19% resolution, 0.7 ms .. 2.9 s, the rest in the last
MAX_QUEUE = 50000  # records waiting for the writer; past that the oldest is dropped (and counted)
WRITE_EVERY_S = 1.0
CHECKPOINT_S = 5.0  # a run ended by os._exit leaves the totals as of the last checkpoint
HEAVY_EVERY = 4  # every 4th sample is heavy (a pass over the series); 16th for a long series
LONG_SERIES = 2000  # time points: past this the heavy sample runs every 4 s, not every second
GC_LOG_MS = 5.0  # a collection at least this long is a `gc` event (all are in the summary)
FRAME_TIMERS = (  # ChimeraX's own per-frame timers (core/updateloop.py), in the order of a frame
    "last_new_frame_time", "last_atomic_check_for_changes_time", "last_clip_time",
    "last_drawing_change_time", "last_draw_time",
)  # fmt: skip
DEFAULT_DIR = "~/ngff-trace"  # never /mmfs1: a trace must not add to the NFS load it measures


def _env_num(name, default):
    try:
        return float(os.environ.get(name, default))
    except ValueError:
        return float(default)


SEG_MB = _env_num("CHIMERAX_NGFF_TRACE_SEG_MB", 32)  # size of a segment file
KEEP = int(_env_num("CHIMERAX_NGFF_TRACE_KEEP", 4))  # newest segments kept

active = None  # the running Tracer, or None when the trace is off


class Counts:
    """Process-wide always-on counters: updated where the event happens, read by `ngff status`."""

    __slots__ = (
        "sync_n",
        "sync_s",
        "sync_main_n",
        "scrubs",
        "steps",
        "stock_fill_n",
        "stock_fill_s",
        "offered_n",
        "stats_now_n",
        "stats_now_s",
        "stats_approx_n",
        "sync_upload_n",
    )

    def __init__(self):
        self.reset()

    def reset(self):
        for name in self.__slots__:
            setattr(self, name, 0.0 if name.endswith("_s") else 0)

    def snapshot(self):
        return {name: getattr(self, name) for name in self.__slots__}


COUNTS = Counts()


class Hist:
    """Cumulative log-bucket histogram of milliseconds: O(1) to add, percentiles to 19%."""

    __slots__ = ("b", "n", "total", "max")

    def __init__(self):
        self.b = [0] * NBUCKETS
        self.n = 0
        self.total = 0.0
        self.max = 0.0

    def add(self, ms):
        i = math.floor(4 * math.log2(ms)) + 2 if ms > 0 else 0
        self.b[min(max(i, 0), NBUCKETS - 1)] += 1
        self.n += 1
        self.total += ms
        self.max = max(self.max, ms)

    def quantile(self, q):
        """Upper edge of the bucket holding the q-th fraction (never above the maximum)."""
        want, seen = math.ceil(q * self.n), 0
        for i, k in enumerate(self.b):
            seen += k
            if k and seen >= want:
                return min(2 ** ((i - 1) / 4), self.max)
        return 0.0

    def summary(self):
        return {
            "n": self.n,
            "total_ms": round(self.total, 1),
            "p50": round(self.quantile(0.5), 1),
            "p95": round(self.quantile(0.95), 1),
            "p99": round(self.quantile(0.99), 1),
            "max": round(self.max, 1),
        }


def resolve_path(arg, now=None, pid=None):
    """The trace file for `arg`: a name ending `.jsonl` is that file; `True`, 1, "1", "" or None is
    a file in the default folder; any other name is a folder (made) holding a file named by time."""
    if isinstance(arg, str) and arg.endswith(".jsonl"):
        path = os.path.abspath(os.path.expanduser(arg))
        os.makedirs(os.path.dirname(path), exist_ok=True)
        return path
    folder = DEFAULT_DIR if arg in (None, True, 1, "1", "") else str(arg)
    folder = os.path.abspath(os.path.expanduser(folder))
    os.makedirs(folder, mode=0o700, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S", time.localtime(now))
    return os.path.join(folder, f"ngff-trace-{stamp}-{pid or os.getpid()}.jsonl")


class Tracer:
    """One trace run: `event()` from any thread, a writer thread, segments, summary."""

    def __init__(self, path, interval_ms=250, stall_ms=100, meta=None, events=True):
        self.path = path
        self.events = events  # False: samples (and notes, summary) only
        self.base = path[: -len(".jsonl")] if path.endswith(".jsonl") else path
        self.interval_ms, self.stall_ms = interval_ms, stall_ms
        self.seg_bytes_max = int(SEG_MB * 1e6)
        self.keep = max(1, int(KEEP))
        self.t0 = time.perf_counter()
        self.wall0 = time.time()
        self.counts0 = COUNTS.snapshot()
        self.queue = collections.deque()
        self.dropped = 0
        self.unserialisable = 0
        self.hists = {}  # name -> Hist: frame, tick and draw times (`observe`)
        self.agg = _Aggregates()  # touched by the writer thread only (and by `close` after it)
        extra = dict(meta or {})
        self.mount = find_mount(extra["store"]) if extra.get("store") else None
        extra["mount"] = self.mount
        self.meta = self._meta(extra)
        # the sampler (main thread only, but for `_gc_cb`)
        self.session = None
        self.pfs = []  # weakrefs of the attached prefetchers
        self._handlers = []  # (triggers, handler) of the session
        self._next = 0.0  # monotonic time the next sample is due
        self._n = 0  # samples taken
        self._cost = {"light": [0, 0.0, 0.0], "heavy": [0, 0.0, 0.0]}  # n, total s, max s
        self._reused = 0  # heavy samples that repeated the last pass
        self._fr = self._new_frame_group()
        self._tot = {"frames": 0, "drawn": 0, "over50": 0, "over100": 0}  # whole run
        self._last_frame = None  # perf_counter of the previous `frame drawn`
        self._moved = None  # ts of the last step or scrub that no `shown` has answered yet
        self._shown = {}  # id of a prefetcher -> its series[0].last_shown_time at the last frame
        self._playing = {}  # id of a prefetcher -> player_active at the last sample
        self._prev = None  # (monotonic, io_bytes, srv_read) of the last sample, for the rates
        self._files = None  # (monotonic, light fields, heavy fields) the /proc thread read last
        self._gc_t0 = None
        self._gc_ms = 0.0  # longest collection since the last frame
        self._gc = {"n": 0, "total_ms": 0.0, "max_ms": 0.0}
        gc.callbacks.append(self._gc_cb)
        self.segments, self.seg_index, self.seg_bytes, self.fh = [], 0, 0, None
        self._open_segment()
        self._summary = None
        self._stop = threading.Event()
        self.thread = threading.Thread(target=self._run, name="ngff-trace-writer", daemon=True)
        self.thread.start()
        self.proc_thread = threading.Thread(
            target=self._run_proc, name="ngff-trace-proc", daemon=True
        )
        self.proc_thread.start()
        self.event("note", text="trace start")

    # ---- called from any thread

    def ts(self):
        return round(time.perf_counter() - self.t0, 3)

    def event(self, kind, /, **fields):
        """Queue one record `{"ts", "type": kind, **fields}`; never serialises, never raises.

        `kind` is positional-only: a `block` event has a field of its own called `kind`.
        """
        ts = self.ts()
        rec = {"ts": ts, "type": kind}
        rec.update(fields)
        rec["ts"], rec["type"] = ts, kind
        if kind == "step" or kind == "scrub":
            self._moved = ts
        if not self.events and kind not in ("sample", "note"):
            return
        q = self.queue
        q.append(rec)
        if len(q) > MAX_QUEUE:
            try:
                q.popleft()
                self.dropped += 1
            except IndexError:
                pass

    def observe(self, name, ms):
        """Add `ms` to the histogram `name` (frame, tick, draw times); it appears in the summary."""
        h = self.hists.get(name)
        if h is None:
            h = self.hists[name] = Hist()
        h.add(ms)

    # ---- the sampler (main thread)

    @staticmethod
    def _new_frame_group():
        return {"frames": 0, "drawn": 0, "frame_ms_sum": 0.0, "frame_ms_max": 0.0,
                "draw_ms_sum": 0.0, "over50": 0, "over100": 0,
                "ticks": 0, "tick_ms_sum": 0.0, "tick_ms_max": 0.0}  # fmt: skip

    def attach(self, pf):
        """Sample this prefetcher too; the first one also gives the session (`frame drawn`, quit)."""
        if any(r() is pf for r in self.pfs):
            return
        self.pfs.append(weakref.ref(pf))
        session = getattr(pf, "session", None)
        if self.mount is None and not self.meta.get("store"):
            root = _store_root(pf)
            if root:
                self.mount = self.meta["mount"] = find_mount(root)
                self.meta["store"] = root
        if session is not None and self.session is None:
            self.session = session
            try:
                triggers = session.triggers
                self._handlers.append(
                    (triggers, triggers.add_handler("frame drawn", self._on_frame_drawn))
                )
                self._handlers.append(
                    (triggers, triggers.add_handler("app quit", lambda *_: stop()))
                )
            except Exception as e:
                self.event("note", text=f"no frame handler: {e!r}")

    def _live(self):
        """[(index in session.ngff_prefetchers, prefetcher)] of the attached, open prefetchers."""
        out, keep = [], []
        order = list(getattr(self.session, "ngff_prefetchers", None) or [])
        for r in self.pfs:
            pf = r()
            if pf is None or getattr(pf, "closed", False):
                continue
            keep.append(r)
            out.append((order.index(pf) if pf in order else len(out), pf))
        self.pfs = keep
        return out

    def tick_done(self, dt):
        """The prefetcher's own tick took `dt` seconds (called from `_on_new_frame`)."""
        try:
            ms = 1000 * dt
            fr = self._fr
            fr["ticks"] += 1
            fr["tick_ms_sum"] += ms
            fr["tick_ms_max"] = max(fr["tick_ms_max"], ms)
            self.observe("tick", ms)
        except Exception as e:
            self._fail(e)

    def maybe_sample(self, now):
        """Take a sample if one is due (`now`: monotonic seconds). Never raises."""
        if now < self._next:
            return
        self._next = now + self.interval_ms / 1000
        try:
            self.sample(now)
        except Exception as e:
            self._fail(e)

    def sample(self, now=None):
        """Queue one `sample` record (light, or heavy every HEAVY_EVERY-th) and return it."""
        now = time.monotonic() if now is None else now
        c0 = time.perf_counter()
        live = self._live()
        longest = max((getattr(pf, "nt", 0) or 0 for _, pf in live), default=0)
        every = HEAVY_EVERY * (4 if longest > LONG_SERIES else 1)
        heavy = self._n % every == 0
        self._n += 1
        groups = state_groups(live, heavy, now, self.mount if heavy else None)
        at = groups["proc"].pop("_at", now)  # when the /proc thread read the fields, else now
        fr, self._fr = self._fr, self._new_frame_group()
        for k in ("frame_ms_sum", "frame_ms_max", "draw_ms_sum", "tick_ms_sum", "tick_ms_max"):
            fr[k] = round(fr[k], 3)
        if heavy:
            for name, key in (
                ("frame", "frame_p95_ms"),
                ("tick", "tick_p95_ms"),
                ("draw", "draw_p95_ms"),
            ):
                h = self.hists.get(name)
                fr[key] = round(h.quantile(0.95), 2) if h is not None else None
            h = self.hists.get("frame")
            fr["frame_p99_ms"] = round(h.quantile(0.99), 2) if h is not None else None
            proc = groups["proc"]
            if self._prev is not None and proc.get("srv_read") is not None and at > self._prev[0]:
                if self._prev[2] is not None:
                    proc["srv_rate"] = round(
                        (proc["srv_read"] - self._prev[2]) / (at - self._prev[0])
                    )
            self._prev = (at, proc.get("io_bytes"), proc.get("srv_read"))
        for i, pf in live:  # a player that has stopped is noticed here
            snap = next((s for s in groups["pf"] if s["i"] == i), None)
            was = self._playing.get(id(pf), False)
            now_active = bool(snap and snap.get("player_active"))
            self._playing[id(pf)] = now_active
            if was and not now_active:
                self.event("player", state="stop", loop=snap.get("loop") if snap else None)
        if heavy and live and all(s.get("heavy_reused") for s in groups["pf"]):
            self._reused += 1
        rec = {
            "kind": "heavy" if heavy else "light",
            **groups,
            "frame": fr,
            "interval_ms": self.interval_ms,
        }
        dt = time.perf_counter() - c0
        rec["cost_ms"] = round(1000 * dt, 3)
        row = self._cost["heavy" if heavy else "light"]
        row[0] += 1
        row[1] += dt
        row[2] = max(row[2], dt)
        self.event("sample", **rec)
        return rec

    # ---- the `frame drawn` handler and gc callback

    def _on_frame_drawn(self, *_):
        try:
            self._frame_drawn()
        except Exception as e:
            self._fail(e)

    def _frame_drawn(self):
        now = time.perf_counter()
        gap = None if self._last_frame is None else 1000 * (now - self._last_frame)
        self._last_frame = now
        u = self.session.update_loop
        fr, tot = self._fr, self._tot
        fr["frames"] += 1
        tot["frames"] += 1
        if hasattr(u, "last_draw_time"):  # ChimeraX-Core 1.7 may lack the timers
            parts = [1000 * (getattr(u, name, 0.0) or 0.0) for name in FRAME_TIMERS]
            new_ms, check_ms, clip_ms, change_ms, draw_ms = parts
            ms = sum(parts)
            if draw_ms > 0:
                fr["drawn"] += 1
                tot["drawn"] += 1
            fr["frame_ms_sum"] += ms
            fr["frame_ms_max"] = max(fr["frame_ms_max"], ms)
            fr["draw_ms_sum"] += draw_ms
            self.observe("frame", ms)
            self.observe("draw", draw_ms)
            if ms >= 50:
                fr["over50"] += 1
                tot["over50"] += 1
            if ms >= 100:
                fr["over100"] += 1
                tot["over100"] += 1
            if ms >= self.stall_ms:
                self.event("stall", ms=round(ms, 3), new_frame_ms=round(new_ms, 3),
                           check_ms=round(check_ms, 3), clip_ms=round(clip_ms, 3),
                           change_ms=round(change_ms, 3), draw_ms=round(draw_ms, 3),
                           gap_ms=None if gap is None else round(gap, 3),
                           gc_ms=round(self._gc_ms, 3))  # fmt: skip
        self._gc_ms = 0.0
        for _, pf in self._live():
            shown = getattr(pf.series[0], "last_shown_time", None) if pf.series else None
            if self._shown.get(id(pf), shown) != shown:
                latency = None if self._moved is None else 1000 * (self.ts() - self._moved)
                self.event(
                    "shown", t=shown, latency_ms=None if latency is None else round(latency, 3)
                )
                self._moved = None
            self._shown[id(pf)] = shown

    def _gc_cb(self, phase, info):
        if phase == "start":
            self._gc_t0 = time.perf_counter()
            return
        t0, self._gc_t0 = self._gc_t0, None
        if t0 is None:
            return
        ms = 1000 * (time.perf_counter() - t0)
        self._gc_ms = max(self._gc_ms, ms)
        g = self._gc
        g["n"] += 1
        g["total_ms"] += ms
        g["max_ms"] = max(g["max_ms"], ms)
        if ms >= GC_LOG_MS:
            self.event("gc", gen=info.get("generation"), ms=round(ms, 3))

    def _fail(self, error):
        """A hook or the sampler raised: one note, the trace goes off, nothing propagates."""
        global active
        try:
            self.event("note", text=f"trace disabled: {error!r}")
            if active is self:
                stop()
            else:
                self.close()
        except Exception:
            active = None if active is self else active

    def _detach(self):
        for triggers, handler in self._handlers:
            try:
                triggers.remove_handler(handler)
            except Exception:
                pass
        self._handlers = []
        try:
            gc.callbacks.remove(self._gc_cb)
        except ValueError:
            pass

    # ---- writer thread

    def _meta(self, extra):
        env = {k: v for k, v in os.environ.items() if k.startswith(("NGFF_", "CHIMERAX_NGFF_"))}
        meta = {
            "schema": SCHEMA,
            "rev": _bundle_version(),
            "wall0": self.wall0,
            "pid": os.getpid(),
            "host": socket.gethostname(),
            "argv": list(sys.argv),
            "env": env,
            "interval_ms": self.interval_ms,
            "stall_ms": self.stall_ms,
            "cpus": os.cpu_count(),
        }
        meta.update(extra)
        return meta

    def _segment_path(self, index):
        return self.path if index == 0 else f"{self.base}.{index}.jsonl"

    def _open_segment(self):
        """Start the next segment with a `meta` record; delete the segments beyond `keep`."""
        if self.fh is not None:
            self.fh.close()
        path = self._segment_path(self.seg_index)
        self.seg_index += 1
        self.fh = open(path, "w", encoding="utf-8")
        self.segments.append(path)
        self.seg_bytes = 0
        self._put({"ts": self.ts(), "type": "meta", **self.meta})
        while len(self.segments) > self.keep:
            try:
                os.remove(self.segments.pop(0))
            except OSError:
                pass

    def _put(self, rec):
        """Write one record, replacing one that cannot be serialised by a counted `note`."""
        try:
            line = json.dumps(rec, separators=(",", ":"))
        except (TypeError, ValueError, OverflowError, RecursionError) as e:
            self.unserialisable += 1
            note = {"ts": rec.get("ts"), "type": "note", "text": f"drop {rec.get('type')}: {e}"}
            line = json.dumps(note, separators=(",", ":"))
            rec = note
        self.fh.write(line + "\n")
        self.seg_bytes += len(line) + 1
        return rec

    def _write(self, rec):
        if self.seg_bytes >= self.seg_bytes_max:
            self._open_segment()
        self.agg.add(self._put(rec))

    def _drain(self):
        q = self.queue
        while True:
            try:
                rec = q.popleft()
            except IndexError:
                break
            self._write(rec)
        self.fh.flush()

    def _run(self):
        checkpoint = time.monotonic() + CHECKPOINT_S
        try:
            while not self._stop.wait(WRITE_EVERY_S):
                self._drain()
                if time.monotonic() >= checkpoint:
                    checkpoint = time.monotonic() + CHECKPOINT_S
                    self._checkpoint()
        except Exception as e:  # a failing writer switches the trace off; it never reaches the app
            global active
            self.failed = repr(e)
            if active is self:
                active = None

    def _read_proc(self):
        at = time.monotonic()
        heavy = _proc_files(True, self.mount)
        self._files = (at, {k: heavy[k] for k in LIGHT_FILE_FIELDS}, heavy)

    def _run_proc(self):
        """Read the /proc fields once an interval, so the sampler never opens a file itself."""
        try:
            while True:
                self._read_proc()
                if self._stop.wait(self.interval_ms / 1000):
                    break
        except Exception as e:  # without it the sampler reads the fields itself
            self._files = None
            self.event("note", text=f"proc reader off: {e!r}")

    def proc_files(self, heavy):
        """The /proc fields (the light ones, or all) as the thread last read them, with `_at`, the
        time of the reading; None before the first reading or when the thread is not running."""
        got = self._files
        if got is None or not self.proc_thread.is_alive():
            return None
        at, light, full = got
        return {**(full if heavy else light), "_at": at}

    def summary(self):
        a = self.agg
        out = {
            "duration_s": round(self.ts(), 3),
            "samples": a.types.get("sample", 0),
            "records": a.records,
            "dropped": self.dropped,
            "unserialisable": self.unserialisable,
            "segments": self.seg_index,
            "types": dict(a.types),
            "counts": {k: v - self.counts0[k] for k, v in COUNTS.snapshot().items()},
            "hists": {k: h.summary() for k, h in self.hists.items()},
        }
        out.update(a.sections())
        h, tot = self.hists, self._tot
        out["frames"] = {**(h["frame"].summary() if "frame" in h else {}), **tot}
        out["tick"] = h["tick"].summary() if "tick" in h else {}
        out["draw"] = h["draw"].summary() if "draw" in h else {}
        out["gc"] = {
            **out["gc"],
            "n": self._gc["n"],
            "logged": out["gc"]["n"],
            "total_ms": round(self._gc["total_ms"], 3),
            "max_ms": round(self._gc["max_ms"], 3),
        }  # every collection, not the logged
        out["trace_cost"] = self.cost()
        return out

    def cost(self):
        """What the sampling itself cost on the main thread (the `trace_cost` of the summary)."""
        (ln, lt, lm), (hn, ht, hm) = self._cost["light"], self._cost["heavy"]
        n = ln + hn
        return {
            "light_n": ln, "heavy_n": hn,
            "light_mean_ms": round(1000 * lt / ln, 4) if ln else None,
            "light_max_ms": round(1000 * lm, 4),
            "heavy_mean_ms": round(1000 * ht / hn, 4) if hn else None,
            "heavy_max_ms": round(1000 * hm, 4),
            "heavy_reused": self._reused,
            "mean_ms_per_sample": round(1000 * (lt + ht) / n, 4) if n else None,
            "share_of_interval": round((lt + ht) / (n * self.interval_ms / 1000), 6) if n else None,
        }  # fmt: skip

    def _checkpoint(self):
        """Rewrite `<base>.summary.json` atomically so a killed process still leaves its totals."""
        tmp = f"{self.base}.summary.json.tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(self.summary(), f)
        os.replace(tmp, f"{self.base}.summary.json")

    def close(self):
        """Stop the writer, flush, write the `summary` record and `<base>.summary.json`."""
        if self._summary is not None:
            return self._summary
        self._detach()
        self._stop.set()
        self.thread.join()
        self.proc_thread.join()
        self.event("note", text="trace stop")
        self._drain()
        summary = self.summary()
        self._summary = summary
        self._put({"ts": self.ts(), "type": "summary", **summary})
        self.fh.close()
        self._checkpoint()
        return summary


class _Aggregates:
    """Running totals over every record written, so rotation loses nothing."""

    def __init__(self):
        self.records = 0  # everything but the `meta` and `summary` records
        self.types = collections.Counter()
        self.blocks = {}  # "L0/shown" -> [n, read ms Hist, enc_bytes, dec_bytes]
        self.evictions = collections.Counter()  # "L0:reduce_use"
        self.sync = {"n": 0, "main_n": 0, "total_s": 0.0, "max_s": 0.0}
        self.holds = collections.Counter()  # by cause
        self.hold_ms, self.shown_ms = Hist(), Hist()
        self.gc = {"n": 0, "total_ms": 0.0, "max_ms": 0.0}
        self.timeouts = 0
        self.stalls = []
        self.play_s = 0.0
        self.last_sample = None  # ts of the previous sample
        self.ready_max = self.textured_max = 0
        self.run_ahead = [0, 0]  # sum, n of ready_run_ahead in heavy samples while playing
        self.rereads = {}  # prefetcher index -> rereads_by at its last sample
        self.io = [None, None]  # first and last (ts, io_bytes, io_chunks) of any sample
        self.srv = [None, None]  # the same for heavy samples that have `srv_read`

    def add(self, rec):
        kind = rec.get("type")
        if kind in ("meta", "summary"):
            return
        self.records += 1
        self.types[kind] += 1
        try:
            getattr(self, "_" + kind, lambda r: None)(rec)
        except (TypeError, ValueError, AttributeError):  # a field of the wrong type: counted only
            self.types["bad_" + str(kind)] += 1

    def _block(self, r):
        b = self.blocks.setdefault(f"L{r.get('level')}/{r.get('kind')}", [0, Hist(), 0, 0])
        b[0] += 1
        b[1].add(r.get("read_ms") or 0.0)
        b[2] += r.get("enc_bytes") or 0
        b[3] += r.get("dec_bytes") or 0

    def _evict(self, r):
        self.evictions[f"L{r.get('level')}:{r.get('cause')}"] += 1

    def _sync_read(self, r):
        s = self.sync
        s["n"] += 1
        s["main_n"] += bool(r.get("main"))
        dt = (r.get("ms") or 0.0) / 1000
        s["total_s"] += dt
        s["max_s"] = max(s["max_s"], dt)

    def _hold(self, r):
        self.holds[r.get("cause")] += 1
        self.timeouts += r.get("outcome") == "timeout"
        self.hold_ms.add(r.get("ms") or 0.0)

    def _shown(self, r):
        if r.get("latency_ms") is not None:
            self.shown_ms.add(r["latency_ms"])

    def _sample(self, r):
        ts = r.get("ts") or 0.0
        pfs = r.get("pf") or []
        playing = any(p.get("mode") == "play" for p in pfs)
        if playing and self.last_sample is not None:
            self.play_s += max(0.0, ts - self.last_sample)
        self.last_sample = ts
        for p in pfs:
            self.ready_max = max(self.ready_max, p.get("ready_n") or 0)
            self.textured_max = max(self.textured_max, p.get("textured_n") or 0)
            if playing and p.get("mode") == "play" and p.get("ready_run_ahead") is not None:
                self.run_ahead[0] += p["ready_run_ahead"]
                self.run_ahead[1] += 1
            self.rereads[p.get("i")] = p.get("rereads_by") or {}
        proc = r.get("proc") or {}
        if proc.get("io_bytes") is not None:
            row = (ts, proc["io_bytes"], proc.get("io_chunks"))
            self.io = [self.io[0] or row, row]
        if proc.get("srv_read") is not None:
            row = (ts, proc.get("io_bytes") or 0, proc["srv_read"])
            self.srv = [self.srv[0] or row, row]

    def _gc(self, r):
        self.gc["n"] += 1
        self.gc["total_ms"] += r.get("ms") or 0.0
        self.gc["max_ms"] = max(self.gc["max_ms"], r.get("ms") or 0.0)

    def _stall(self, r):
        self.stalls.append(r)
        self.stalls = sorted(self.stalls, key=lambda s: -(s.get("ms") or 0.0))[:10]

    def sections(self):
        blocks = {
            k: {"n": n, "read_ms": h.summary(), "enc_bytes": e, "dec_bytes": d}
            for k, (n, h, e, d) in self.blocks.items()
        }
        gate = {
            "holds": dict(self.holds),
            "timeouts": self.timeouts,
            "hold_ms": self.hold_ms.summary(),
        }
        rereads = collections.Counter()
        for by in self.rereads.values():
            rereads.update(by)
        (a, b), (sa, sb) = self.io, self.srv
        wire = {"io_bytes": 0, "io_chunks": 0, "srv_read": None, "other_readers": None,
                "mean_GBps": None}  # fmt: skip
        if a is not None:
            wire["io_bytes"] = b[1] - a[1]
            wire["io_chunks"] = (b[2] or 0) - (a[2] or 0)
            if b[0] > a[0]:
                wire["mean_GBps"] = round(wire["io_bytes"] / (b[0] - a[0]) / 1e9, 4)
        if sa is not None and sb is not sa:
            wire["srv_read"] = sb[2] - sa[2]
            io = sb[1] - sa[1]  # the process's own bytes over the same span
            wire["other_readers"] = bool(wire["srv_read"] > 1.1 * io and wire["srv_read"] > 0)
        run, n = self.run_ahead
        return {
            "blocks": blocks,
            "rereads": dict(rereads),
            "play_s": round(self.play_s, 3),
            "ready": {
                "max_ready_n": self.ready_max,
                "mean_run_ahead_playing": round(run / n, 2) if n else None,
            },
            "textured_max": self.textured_max,
            "wire": wire,
            "scrubs": {"scrubs": self.types.get("scrub", 0), "steps": self.types.get("step", 0)},
            "evictions": dict(self.evictions),
            "sync": dict(self.sync),
            "gate": gate,
            "shown_latency_ms": self.shown_ms.summary(),
            "gc": dict(self.gc),
            "top_stalls": list(self.stalls),
        }


# ---- what a sample holds (also what `ngff status` prints): one dict, `snapshot()`

_PAGE = os.sysconf("SC_PAGE_SIZE") if hasattr(os, "sysconf") else 4096
_store = None  # the store module (its IO counter), imported at the first sample
_player = None  # the player module (its gate registry)


def _read_file(path, size=-1):
    try:
        with open(path, "rb") as f:
            return f.read(size)
    except OSError:
        return None


def _meminfo():
    """(MemAvailable, MemFree) in bytes; the first lines of /proc/meminfo are all it reads."""
    avail = free = None
    for line in (_read_file("/proc/meminfo", 400) or b"").split(b"\n"):
        if line.startswith(b"MemAvailable:"):
            avail = int(line.split()[1]) * 1024
        elif line.startswith(b"MemFree:"):
            free = int(line.split()[1]) * 1024
    return avail, free


def find_mount(path):
    """The mount point of `path` when it is on NFS (longest-prefix match of its real path against
    /proc/self/mountinfo), else None."""
    try:
        real = os.path.realpath(os.path.expanduser(str(path)))
        best = None
        for line in (
            (_read_file("/proc/self/mountinfo") or b"").decode("utf-8", "replace").splitlines()
        ):
            head, _, tail = line.partition(" - ")
            fields = head.split()
            if len(fields) < 5 or not tail:
                continue
            point = fields[4].replace("\\040", " ")
            if (real == point or real.startswith(point.rstrip("/") + "/")) and (
                best is None or len(point) > len(best[0])
            ):
                best = (point, tail.split()[0])
        return best[0] if best is not None and best[1].startswith("nfs") else None
    except Exception:
        return None


def mount_server_read(mount):
    """Bytes the NFS client fetched from the server on `mount` (machine-wide), or None."""
    if mount is None:
        return None
    hit = False
    for line in (
        (_read_file("/proc/self/mountstats") or b"").decode("utf-8", "replace").splitlines()
    ):
        if line.startswith("device "):
            hit = f" mounted on {mount} " in line
        elif hit and line.strip().startswith("bytes:"):
            return int(line.split()[5])
    return None


LIGHT_FILE_FIELDS = ("mem_avail", "mem_free", "rss")  # the /proc fields of every sample


def _proc_files(heavy, mount=None):
    """The fields read from /proc: memory, and in a heavy sample /proc/self/io, the server bytes
    of the store's mount and the load average. Each file is an open, a read and a close, and each
    of those gives up the GIL and waits to get it back while the read threads are busy."""
    out = {}
    out["mem_avail"], out["mem_free"] = _meminfo()
    statm = _read_file("/proc/self/statm", 64)
    out["rss"] = int(statm.split()[1]) * _PAGE if statm else None
    if heavy:
        io = {}
        for line in (_read_file("/proc/self/io") or b"").decode().splitlines():
            key, _, value = line.partition(":")
            io[key] = int(value)
        out["rchar"], out["read_bytes"] = io.get("rchar"), io.get("read_bytes")
        out["srv_read"] = mount_server_read(mount)
        load = _read_file("/proc/loadavg", 32)
        out["loadavg1"] = float(load.split()[0]) if load else None
    return out


def _proc(heavy, mount=None, fresh=False):
    """The process and wire fields: `store.IO` (every encoded byte read; no file) and the /proc
    fields of `_proc_files`. A running trace has those read by its own thread once an interval, so
    its sampler on the main thread makes no system call (`_at` is when they were read, for the
    rates); `fresh` (`ngff status`) and a trace without that reading yet read them now."""
    global _store
    out = {}
    try:
        if _store is None:
            from . import store as _store_module

            _store = _store_module
        out["io_bytes"], out["io_chunks"] = _store.IO.bytes, _store.IO.chunks
    except Exception:
        out["io_bytes"] = out["io_chunks"] = None
    tr = None if fresh else active
    got = tr.proc_files(heavy) if tr is not None else None
    out.update(_proc_files(heavy, mount) if got is None else got)
    return out


def _gates(now):
    """The gate counters, summed over every live Gate (one per player): holds by cause, waits."""
    global _player
    if _player is None:
        from . import player as _player_module

        _player = _player_module
    out = {"waiting": None, "wait_s": 0.0, "timed_out": 0, "waits": 0,
           "holds": {"blocks": 0, "texture": 0}}  # fmt: skip
    for g in list(_player.GATES):
        out["timed_out"] += g.timed_out
        out["waits"] += g.waits
        for cause, n in g.holds.items():
            out["holds"][cause] = out["holds"].get(cause, 0) + n
        if g.waiting is not None and out["waiting"] is None:
            out["waiting"], out["wait_s"] = g.waiting, round(now - g.since, 3)
    return out


def state_groups(live, heavy, now, mount=None, fresh=False):
    """`pf[]`, `proc`, `gate`, `sync`, `tex`, `stats_now` for `live` = [(i, prefetcher)]; `fresh`
    reads the /proc fields now instead of taking the trace thread's last reading."""
    pfs = []
    for i, pf in live:
        snap = pf.snapshot(heavy=heavy, now=now)
        snap["i"] = i
        pfs.append(snap)
    c = COUNTS
    try:
        gate = _gates(now)
    except Exception:
        gate = None
    return {
        "pf": pfs,
        "proc": _proc(heavy, mount, fresh=True) if fresh else _proc(heavy, mount),
        "gate": gate,
        "sync": {"n": c.sync_n, "s": round(c.sync_s, 4), "main_n": c.sync_main_n,
                 "steps": c.steps, "scrubs": c.scrubs},
        "tex": {"stock_fill_n": c.stock_fill_n, "stock_fill_s": round(c.stock_fill_s, 4),
                "offered_n": c.offered_n, "sync_upload_n": c.sync_upload_n},
        "stats_now": {"n": c.stats_now_n, "wait_s": round(c.stats_now_s, 4),
                      "approx_n": c.stats_approx_n},
    }  # fmt: skip


def snapshot(session, heavy=False):
    """What every open NGFF series is doing now (`ngff status`): the record of a sample without
    the frame group. Works with the trace off; no prefetcher open gives an empty `pf`."""
    live = [
        (i, p)
        for i, p in enumerate(getattr(session, "ngff_prefetchers", None) or [])
        if not getattr(p, "closed", False)
    ]
    tr = active
    mount = tr.mount if tr is not None else None
    return {
        "trace": None if tr is None else tr.path,
        **state_groups(live, heavy, time.monotonic(), mount if heavy else None, fresh=True),
    }


def _store_root(pf):
    """The store path or URL of a prefetcher's images, or None."""
    try:
        from .prefetch import level_grids

        for g in level_grids(pf.series[0].maps[-1].data).values():
            return g.image.root
        return pf.series[0].maps[-1].data.path
    except Exception:
        return None


def meta_for(pf):
    """The run's `meta` fields from a prefetcher (store, nt, nc, levels, bits, block bytes,
    ChimeraX version); best effort, a missing field is left out."""
    out = {}
    try:
        out["nt"], out["nc"] = pf.nt, len(pf.series)
        root = _store_root(pf)
        if root:
            out["store"] = root
        from .prefetch import level_grids

        grids = list(level_grids(pf.series[0].maps[-1].data).values())
        out["levels"] = sorted(
            ({"level": g.level, "shape": [int(n) for n in g.size]} for g in grids),
            key=lambda d: d["level"],
        )
        out["bits"] = 8 if grids and grids[0].vmax is not None else 16
        geoms = getattr(pf, "_geometries", None) or {}
        out["block_bytes"] = {str(c): int(g[0] * g[1] * g[2] * g[3]) for c, g in geoms.items()}
    except Exception:
        pass
    try:
        import chimerax.core

        out["chimerax"] = chimerax.core.version
    except Exception:
        pass
    return out


_env_checked = False  # CHIMERAX_NGFF_TRACE is read once, at the first prefetcher


def start_from_env(pf):
    """Start the trace the first time a prefetcher is made if CHIMERAX_NGFF_TRACE is set (`1`, a
    folder, or a path ending `.jsonl`); returns the Tracer or None. Never raises."""
    global _env_checked
    if _env_checked:
        return None
    _env_checked = True
    arg = os.environ.get("CHIMERAX_NGFF_TRACE", "").strip()
    if arg in ("", "0"):
        return None
    try:
        interval = max(50, int(_env_num("CHIMERAX_NGFF_TRACE_MS", 250)))
        stall = _env_num("CHIMERAX_NGFF_TRACE_STALL_MS", 100)
        return start(arg, interval, stall, meta_for(pf))
    except Exception:
        return None


def attach(pf):
    """Called for every new prefetcher: sample it when a trace runs (the first one also starts the
    trace when CHIMERAX_NGFF_TRACE is set). Never raises."""
    try:
        tr = active
        if tr is None:
            tr = start_from_env(pf)
        if tr is not None:
            tr.attach(pf)
    except Exception:
        pass


def _bundle_version():
    try:
        from importlib.metadata import version

        return version("ChimeraX-NGFF")
    except Exception:
        return None


def start(path_or_dir_or_1=None, interval_ms=250, stall_ms=100, meta=None, events=True):
    """Start the trace (a file, a folder or `1` for the default folder); returns the Tracer.
    `events=False` writes samples only."""
    global active
    if active is not None:
        raise RuntimeError("an NGFF trace is already running")
    tr = Tracer(resolve_path(path_or_dir_or_1), interval_ms, stall_ms, meta, events)
    active = tr
    atexit.register(stop)
    return tr


def stop():
    """Stop the trace if one runs; returns its summary dict (None when off)."""
    global active
    tr, active = active, None
    return tr.close() if tr is not None else None


def event(kind, /, **fields):
    """Record an event if the trace is on (a convenience; hot paths test `active` themselves)."""
    tr = active
    if tr is not None:
        tr.event(kind, **fields)


def maybe_sample(now):
    tr = active
    if tr is not None:
        tr.maybe_sample(now)
