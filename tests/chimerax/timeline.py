"""Timeline hooks for playback.py and scrub.py (promoted from the wave-0 harness, w0a_timeline.py).

Loaded by those scripts when NGFF_TIMELINE=<out.json> is set; not a script of its own:
  NGFF_TIMELINE            output JSON (the hooks are off when unset)
  NGFF_TIMELINE_SAMPLE_MS  sampler period in ms (default 100)
  NGFF_TIMELINE_MOUNT      mount whose server-side read bytes are sampled (default /mmfs1/scratch)
  NGFF_RESIZE_AT_S         seconds after install() at which the main window is resized
                           (unset = no resize)
  NGFF_RESIZE_DW           pixels added to the main window's width at that resize (default 40,
                           may be negative)
  NGFF_RESIZE_DH           pixels added to the main window's height (default 40, may be negative)
  NGFF_FREEZE_STACKS       path of the stacks file; faulthandler dumps all thread stacks into it
                           on SIGUSR1 and a beat file `<that path>.beat` is rewritten every
                           100 ms (see watchdog.py)
A 100 ms sampler on the main thread (QTimer) plus hooks that log, with exact times:
  - each block handed to the cache (NGFFGrid.cache_data): the "ready" time of (c, t, level)
  - each block evicted from the cache (FrameCache.remove_data), who asked, and what kind of block it
    was (see `Timeline.logged_remove`)
  - the per-block read/histogram seconds (Prefetcher.timings, dumped at the end)
The sampler's own cost is recorded (sampler_cost_s). `Timeline(g)` takes the globals of the script that
loads it (T0, rel, phase, draws, calls, beats, holds, sync_reads, lines, series, watcher, summary, keep,
report, session, requested_level are read from there at each use: some are rebound by the script).
Every probe of a private attribute of the bundle stays inside try/except and stores `error`.
"""

import faulthandler
import json
import os
import signal
import sys
import threading
import time

from Qt.QtCore import QTimer


def _mount_server_read(mount):
    """Bytes the NFS client fetched from the server on `mount` (machine-wide, all processes)."""
    try:
        with open("/proc/self/mountstats") as f:
            hit = False
            for ln in f:
                if ln.startswith("device "):
                    hit = f" mounted on {mount} " in ln
                elif hit and ln.strip().startswith("bytes:"):
                    return int(ln.split()[5])  # server bytes read
    except Exception:
        pass
    return None


def _proc_io():
    try:
        d = {}
        with open("/proc/self/io") as f:
            for ln in f:
                k, v = ln.split(":")
                d[k] = int(v)
        return d.get("rchar"), d.get("read_bytes")
    except Exception:
        return None, None


def _meminfo():
    out = {}
    try:
        with open("/proc/meminfo") as f:
            for ln in f:
                k, v = ln.split(":")
                if k in ("MemAvailable", "MemFree", "Cached"):
                    out[k] = int(v.split()[0]) * 1024
    except Exception:
        pass
    return out


def _rss():
    try:
        with open("/proc/self/statm") as f:
            return int(f.read().split()[1]) * 4096
    except Exception:
        return None


def _ranges(ts):
    out = []
    for t in ts:
        if out and out[-1][1] == t - 1:
            out[-1][1] = t
        else:
            out.append([t, t])
    return out


class Timeline:
    def __init__(self, g, out, sample_ms=100, mount="/mmfs1/scratch"):
        self.g = g
        self.out = out
        self.sample_ms = sample_ms
        self.mount = mount
        self.data = {
            "samples": [],
            "ready": [],
            "evictions": [],
            "status_lines": [],
            "sampler_cost_s": 0.0,
            "sampler_calls": 0,
            "mount": mount,
        }
        self.timer = None

    def prefetcher(self):
        found = getattr(self.g["session"], "ngff_prefetchers", [])
        live = [p for p in found if not getattr(p, "closed", False)]
        return live[-1] if live else None

    def sample_once(self):
        g = self.g
        t1 = time.perf_counter()
        rec = {"at": g["rel"](t1), "phase": g["phase"][0]}
        rec["srv_read"] = _mount_server_read(self.mount)
        rec["rchar"], rec["read_bytes"] = _proc_io()
        mi = _meminfo()
        rec["mem_avail"] = mi.get("MemAvailable")
        rec["mem_free"] = mi.get("MemFree")
        rec["rss"] = _rss()
        p = self.prefetcher()
        if p is not None:
            try:
                from chimerax.ngff.prefetch import has_texture

                rec["cur"] = p._cur
                rec["dir"] = p._dir
                rec["cached"] = len(p.cache.data)
                rec["cache_used"] = p.cache.used
                rec["cache_size"] = p.cache.size
                rec["cap"] = p.cap
                rec["capacity"] = p._capacity
                rec["wanted"] = len(p._wanted)
                rec["inflight"] = len(p._inflight)
                rec["todo"] = len(p._todo)
                rec["in_flight_limit"] = p._in_flight_limit()
                rec["handed"] = p.reads
                rec["spare"] = len(p.cache.spare)
                rec["reused"] = p.cache.reused
                rec["gpu_frames"] = p._gpu_frames
                rec["built"] = p.built
                rec["playing_now"] = bool(p._playing_now(time.monotonic()))
                rec["hint"] = p._hint
                up = p._uploader
                if up is not None:
                    rec["up_inflight"] = len(up.entries)
                    rec["up_started"] = up.started
                    rec["up_finished"] = up.finished
                    rec["up_pool"] = len(up.pool)
                ready_ts = [t for t in range(p.nt) if p._state(t) == "ready"]
                rec["ready_n"] = len(ready_ts)
                rec["ready_ts"] = _ranges(ready_ts)
                textured = []
                for t in range(p.nt):
                    ok = bool(p._requests)
                    for c in p._requests:
                        v = p.series[c].maps[t]
                        if v is None or not has_texture(v):
                            ok = False
                            break
                    if ok:
                        textured.append(t)
                rec["textured_n"] = len(textured)
                rec["textured_ts"] = _ranges(textured)
                run = 0
                tt = p._cur
                for _ in range(p.nt):
                    tt = (tt + p._dir) % p.nt
                    if p._state(tt) == "ready":
                        run += 1
                    else:
                        break
                rec["ready_run_ahead"] = run
                n = len(self.data["samples"])
                if n % max(1, round(1000 / self.sample_ms)) == 0:
                    self.data["status_lines"].append([rec["at"], p.status()])
            except Exception as e:
                rec["error"] = repr(e)
        gate = None
        try:
            watcher = g["watcher"]
            if watcher is not None and watcher.player is not None:
                gate = watcher.player.__dict__.get("_ngff_gate")
        except Exception as e:
            rec["gate_error"] = repr(e)
        if gate is not None:
            try:
                rec["gate_waiting"] = gate.waiting
                rec["gate_timed_out"] = gate.timed_out
            except Exception as e:
                rec["gate_error"] = repr(e)
        rec["holds"] = len(g["holds"])
        rec["draws"] = len(g["draws"])
        rec["shown_t"] = g["shown_t"]() if g["series"] else None
        self.data["samples"].append(rec)
        self.data["sampler_cost_s"] += time.perf_counter() - t1
        self.data["sampler_calls"] += 1

    def logged_remove(self, stock_remove, cache, d):
        """Log one eviction, then do it. The record (a dict) has: at, c, t, level, caller (the function
        that asked), phase, origin and size (of the block), and
          own     the key is the prefetcher's own-region key of its channel
                  (`p._key(c, t, p._own_region[c])`), found by identity of the key, not by level
          coarse  its level is coarser than the level requested for that channel and it is not own
        (fine blocks, the requested level, are neither). A failed probe stores `error`."""
        g = self.g
        rec = {
            "at": round(time.perf_counter() - g["T0"], 4),
            "caller": None,
            "phase": g["phase"][0],
        }
        try:
            # frame 0 is this method, 1 the wrapper installed on remove_data, 2 who called remove_data
            rec["caller"] = sys._getframe(2).f_code.co_name
        except Exception as e:
            rec["error"] = repr(e)
        try:
            key = d.key
            grid = key[0]
            rec.update(c=grid.c, t=grid.t, level=grid.level, origin=list(key[1]), size=list(key[2]))
            own = False
            try:
                p = self.prefetcher()
                own = p is not None and key == p._key(grid.c, grid.t, p._own_region[grid.c])
            except Exception as e:
                rec["error"] = repr(e)
            req = g["requested_level"].get(grid.c)
            rec["own"] = own
            rec["coarse"] = bool(req is not None and grid.level > req and not own)
        except Exception as e:
            rec["error"] = repr(e)
        self.data["evictions"].append(rec)
        return stock_remove(cache, d)

    def _arm_freeze_capture(self):
        """With NGFF_FREEZE_STACKS set: dump all thread stacks into that file on SIGUSR1 and rewrite
        `<path>.beat` every 100 ms from the main thread, so an outside watchdog sees a frozen
        event loop."""
        g = self.g
        path = os.environ.get("NGFF_FREEZE_STACKS", "").strip()
        if not path:
            return
        try:
            self._stacks_file = open(path, "w")
            faulthandler.register(signal.SIGUSR1, file=self._stacks_file, all_threads=True)
            self._beat_fd = os.open(path + ".beat", os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)

            def tick():
                # fixed width, so a reader never sees a torn line
                line = f"{os.getpid()} {time.time():020.6f}\n"
                os.pwrite(self._beat_fd, line.encode(), 0)

            tick()
            tm = QTimer()
            tm.timeout.connect(tick)
            tm.start(100)
            g["keep"].append(tm)
            self._beat_timer = tm
            self.data["freeze_capture"] = {
                "stacks": path,
                "beat": path + ".beat",
                "pid": os.getpid(),
            }
        except Exception as e:
            self.data["freeze_capture"] = {"error": repr(e)}
            g["report"](f"TIMELINE note freeze capture not armed: {e!r}")

    def _arm_resize(self):
        """With NGFF_RESIZE_AT_S set: resize the main window once, that many seconds from now, and
        record the call and its return times under data["resize"]."""
        g = self.g
        at_env = os.environ.get("NGFF_RESIZE_AT_S", "").strip()
        if not at_env:
            return
        report = g["report"]
        try:
            at = float(at_env)
            dw = int(os.environ.get("NGFF_RESIZE_DW", "40"))
            dh = int(os.environ.get("NGFF_RESIZE_DH", "40"))
            rec = {"at_s": at, "dw": dw, "dh": dh, "armed_at": g["rel"](time.perf_counter())}
            self.data["resize"] = rec

            def do_resize():
                try:
                    mw = g["session"].ui.main_window
                    w, h = mw.width(), mw.height()
                    rec["before"] = [w, h]
                    call_at = g["rel"](time.perf_counter())
                    rec["call_at"] = call_at
                    mw.resize(w + dw, h + dh)
                    return_at = g["rel"](time.perf_counter())
                    rec["return_at"] = return_at
                    rec["after"] = [mw.width(), mw.height()]
                    report(
                        f"TIMELINE resize at {call_at:.3f} s: {w}x{h} -> {w + dw}x{h + dh}, "
                        f"returned after {return_at - call_at:.3f} s"
                    )
                except Exception as e:
                    rec["error"] = repr(e)
                    report(f"TIMELINE resize failed: {e!r}")

            tm = QTimer()
            tm.setSingleShot(True)
            tm.timeout.connect(do_resize)
            tm.start(int(at * 1000))
            g["keep"].append(tm)
            self._resize_timer = tm
        except Exception as e:
            self.data.setdefault("resize", {})["error"] = repr(e)
            report(f"TIMELINE resize not armed: {e!r}")

    def install(self):
        g = self.g
        report = g["report"]
        data = self.data
        self._arm_freeze_capture()
        try:
            from chimerax.ngff.grid import NGFFGrid

            stock_cache = NGFFGrid.cache_data

            def logged_cache(grid, m, origin, size, step):
                data["ready"].append(
                    [
                        round(time.perf_counter() - g["T0"], 4),
                        grid.c,
                        grid.t,
                        grid.level,
                        threading.current_thread().name[:14],
                    ]
                )
                return stock_cache(grid, m, origin, size, step)

            NGFFGrid.cache_data = logged_cache
        except Exception as e:
            report(f"TIMELINE note cache_data not logged: {e!r}")
        try:
            from chimerax.ngff.prefetch import FrameCache

            stock_remove = FrameCache.remove_data
            me = self

            def logged_remove(cache, d):
                return me.logged_remove(stock_remove, cache, d)

            FrameCache.remove_data = logged_remove
        except Exception as e:
            report(f"TIMELINE note evictions not logged: {e!r}")
        tm = QTimer()
        tm.timeout.connect(self.sample_once)
        tm.start(self.sample_ms)
        g["keep"].append(tm)
        self.timer = tm
        self._arm_resize()

    def finish(self, extra=None):
        g = self.g
        data = self.data
        try:
            self.timer.stop()
        except Exception:
            pass
        p = self.prefetcher()
        if p is not None:
            try:
                data["block_timings"] = [
                    [round(a, 3), round(b, 4), round(c, 4)] for a, b, c in p.timings
                ]
                data["final_status"] = p.status()
            except Exception as e:
                data["error"] = repr(e)
        data["final_mem"] = _meminfo()
        data["loadavg"] = open("/proc/loadavg").read().strip()
        data["draws"] = g["draws"]
        data["calls"] = g["calls"]
        rel = g["rel"]
        data["beats_over_20ms"] = [
            [round(b - a, 4), rel(b)] for a, b in zip(g["beats"], g["beats"][1:]) if b - a >= 0.02
        ]
        data["holds_at"] = [rel(h) for h in g["holds"]]
        data["sync_reads"] = [
            [round(r[0] - g["T0"], 3), round(r[1], 3), r[2], r[3]] for r in g["sync_reads"]
        ]
        data["lines"] = g["lines"]
        data["summary_passes"] = g["summary"].get("passes_summary")
        if extra:
            data.update(extra)
        if self.out:
            with open(self.out, "w") as f:
                json.dump(data, f, default=str)
            g["report"](f"TIMELINE {self.out}")


def load(g):
    """A Timeline for the script whose globals are `g`, from the environment (None when off)."""
    out = os.environ.get("NGFF_TIMELINE", "").strip()
    if not out:
        return None
    return Timeline(
        g,
        out,
        int(os.environ.get("NGFF_TIMELINE_SAMPLE_MS", "100")),
        os.environ.get("NGFF_TIMELINE_MOUNT", "/mmfs1/scratch"),
    )
