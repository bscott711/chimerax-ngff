"""Fixed-rate playback of a store in the ChimeraX GUI: achieved rate, late frames, main-thread
stalls.

timing.py steps frames as fast as it can; this plays them with ChimeraX's own series player at a set
rate, as a person watching would see it. Needs a display (see run_gui.sh; NGFF_GUI_GL=dcv is the one
that measures the GPU):
  NGFF_PLAYBACK_STORE=<store> [NGFF_PLAYBACK_STEP=1|2|4] [NGFF_PLAYBACK_START=0] \\
  [NGFF_PLAYBACK_FRAMES=20] [NGFF_PLAYBACK_FPS=5] [NGFF_PLAYBACK_PASSES=2] \\
  [NGFF_PLAYBACK_OUT=<file.json>] [NGFF_PLAYBACK_WAIT=0] [NGFF_PLAYBACK_SWITCH=1] \\
  [NGFF_PLAYBACK_EVICT=1] [NGFF_PLAYBACK_PLAYER=player|slider] [NGFF_PLAYBACK_JUMP=1] \\
  [NGFF_PLAYBACK_CHANNEL_STEPS=1,2] [NGFF_PLAYBACK_PROFILE=1] [NGFF_TIMELINE=<timeline.json>] \\
  tests/chimerax/run_gui.sh --exit --script tests/chimerax/playback.py
Environment:
  NGFF_PLAYBACK_STORE   a store folder (or s3:// URL); opened with `open "<store>" format ngff`, as
  the
                        argus-desktop link does (required)
  NGFF_PLAYBACK_STEP    display step (1 = full resolution, 2 = level 1, ...); unset = what the
  bundle
                        shows when the store opens
  NGFF_PLAYBACK_CHANNEL_STEPS  a step per channel, e.g. 1,2 (channel 0 full resolution, channel 1
                        level 1): set after the open (and after NGFF_PLAYBACK_STEP), one
                        `volume #<shown> step N` per channel, to play channels whose blocks
                        differ in size (with CHIMERAX_NGFF_DISPLAY_BITS=16 that is what used to
                        hold the player for the gate's 5 s: `gate_timed_out` must stay 0); an
                        empty entry (1,,2) leaves that channel as it is
  NGFF_PLAYBACK_START   first time point played (default 0)
  NGFF_PLAYBACK_FRAMES  time points per pass, start .. start+frames-1 (default 20)
  NGFF_PLAYBACK_FPS     target frames per second, the player's maxFrameRate (default 5)
  NGFF_PLAYBACK_PASSES  loops over those time points (default 2)
  NGFF_PLAYBACK_OUT     JSON file for the raw per-frame records and the summary (optional)
  NGFF_PLAYBACK_WAIT    seconds to sit after the open (and the step change) before playing, to see
  what
                        reading ahead from the open buys (default 0)
  NGFF_PLAYBACK_SWITCH  1: also measure switching an open store to full resolution (below)
  NGFF_PLAYBACK_EVICT   1: run evict.py first on the time points to be played at the level to be
                        played (and, with SWITCH, level 0 of the start time point), so they are read
                        cold
  NGFF_PLAYBACK_JUMP    1: the player itself moves to START first (player only; default 0: START is
  shown
                        first, unmeasured, and the player starts from it)
  NGFF_PLAYBACK_PLAYER  player (default): Play_Series.play(), as `vseries play`; slider: the series
  slider's
                        Play button, frame-counted (below)
  NGFF_PLAYBACK_TIMEOUT seconds without a drawn frame before the run is declared stuck (default 180)
  NGFF_PLAYBACK_PROFILE 1: attribute main-thread stalls (below); adds a little overhead of its own
  NGFF_TIMELINE         JSON file for the timeline hooks of timeline.py (100 ms sampler, blocks handed to
                        the cache, evictions with their kind); installed after the open (optional)

Player: ChimeraX's own, as Brandon uses it, with nothing of mine in its way. By default
chimerax.map_series.play.Play_Series is built the way the volume series slider builds it (the
rendering
cache holds every time point, so a time point drawn once keeps its image) with max_frame_rate = FPS,
as
`vseries play ... maxFrameRate FPS` does, and play() is called, with START on screen already (shown
first,
one unmeasured read, as when a person goes to a time and presses play): it steps on every 'new
frame'
(60 Hz), moving no sooner than 1/FPS after its last move, so its first move is to START+1 and a pass
is
START+1 .. START+FRAMES-1, START. NGFF_PLAYBACK_JUMP=1 does not go to START first: the player's own
first
move is to START from wherever it is (cold, that is a read of a time point nowhere near the one
shown). Whatever the bundle puts into that
player (the gate that holds a frame until its data is ready, chimerax.ngff.player, absent on older
versions) is therefore measured as it runs. NGFF_PLAYBACK_PLAYER=slider plays with the slider's Play
button instead (MapSeriesSlider.play(), a tool window while it runs): it counts frames, not seconds
(pause_frames = 60 / FPS), so its rate is only about FPS and a time point is shown for a number of
redraws, not for a time; it starts on the frame after START (START is shown first, unmeasured, JUMP
or not).
PROFILE=1 adds `PROFILE` lines: the main-thread seconds of each stage the bundle runs in a 'new
frame'
tick (the prefetcher's take/install/upload/trim steps, the uploader's begin/advance/cancel, the
volume image calls, the Model Panel refill) and, for every heartbeat gap over 100 ms while playing,
the stages inside it and the main thread's sampled stacks (every 2 ms while the heartbeat is late).
This script only watches: it records every move of the player (a wrapper round
Play_Series.change_time
that notes the call and whether it moved), every redraw and a heartbeat. The player's own pacing
means a
slow redraw loop drifts behind the target schedule (a move waits for the redraw after its interval
is
up, so 5 fps reads about 4.8 on an idle machine): the fps line shows it, and passes of 13 or more
frames
at 5 fps count the last ones late even when nothing waits; read `late` with the gap lines.

Per pass, as `PLAYBACK <key> <value>` lines on the terminal (also in the ChimeraX log) and in the
JSON.
A pass is the player's next FRAMES moves (START .. START+FRAMES-1, then it wraps):
  fps            frames shown / seconds from one frame interval before the pass's schedule start to
  its
                 last frame, so a player exactly on schedule reads the target rate; the schedule of
                 pass 1
                 starts at the play request, of a later pass at one interval after the last frame of
                 the
                 pass before (or on the continued schedule, if later); fps_after_first leaves the
                 first
                 frame out
  late           frames drawn more than one frame interval after their slot (slot k of a pass =
  schedule
                 start + k / fps), counted from when they were first drawn with their own data
  skipped        time points of START .. START+FRAMES-1 that were never drawn with their own data in
  the
                 pass (the player moved on before a draw followed); the first frame of pass 1 is not
                 redrawn when its time point is on screen already, as after the open at start 0: it
                 counts
                 as shown on time, `already_shown` in the JSON
  gap_*          seconds between consecutive frames shown (median, max), whatever the target says
  holds          ticks on which the bundle's gate kept the player on its frame for lack of data
  (counted
                 from chimerax.ngff.player.player_allows); n/a when the bundle has no gate (then the
                 player moves whether or not the data is there)
  sync_reads     reads of a block done on the main thread while the pass ran (a wrapper round
                 NGFFGrid.read_matrix: count, seconds in them); what the gate exists to remove
  stall_*        gaps between ticks of a 5 ms QTimer heartbeat on the main thread, while the pass
  runs
                 (anything that keeps the Qt event loop busy shows: the draw, GL upload, a read on
                 the
                 main thread, the GIL held by a worker): max, p95, count over 100 ms, the 5 worst
                 with
                 the time point being shown and when
  first_ok       for each time point, when it was first drawn with its own data at the requested
  level,
                 seconds from the pass's schedule start. "Own data at the requested level": after
                 each drawn
                 frame the shown volume of each channel has a 3-D texture whose size is the size of
                 the
                 requested level's block (so the image is of this time point's own volume, built at
                 the
                 level that was asked for, not a stale or coarser one; who filled the texture does
                 not
                 matter). A time point that is never drawn so, or any GL error (glGetError after
                 every
                 frame), fails the run (exit 1).
  free_video     free video memory (NVIDIA only, n/a elsewhere) at the start and end of the pass,
  and the
                 prefetcher's status() at the end (if the bundle has one)
Also: open_to_first_image (seconds from `open` to the first drawn frame showing the store) and, with
SWITCH=1, switch_to_full_res: the store open at its default step, the start time point shown, then
`volume <shown> step 1`; seconds until the first frame drawn at level 0 (the step is put back
after).
Needs a default step above 1, else the line says so. Exits 0, or 1 on a GL error, a stale frame, a
stuck run or an exception.
"""

import json
import os
import shutil
import subprocess
import sys
import time
import traceback

from chimerax.core.commands import run
from chimerax.map.volume import MultiChannelSeries
from chimerax.map_series.play import Play_Series

HERE = os.path.dirname(os.path.abspath(__file__))
store = os.environ["NGFF_PLAYBACK_STORE"]
step_env = os.environ.get("NGFF_PLAYBACK_STEP", "").strip()
channel_steps = [x.strip() for x in os.environ.get("NGFF_PLAYBACK_CHANNEL_STEPS", "").split(",")]
if not any(channel_steps):
    channel_steps = []
start = int(os.environ.get("NGFF_PLAYBACK_START", "0"))
nframes = int(os.environ.get("NGFF_PLAYBACK_FRAMES", "20"))
fps = float(os.environ.get("NGFF_PLAYBACK_FPS", "5"))
npasses = int(os.environ.get("NGFF_PLAYBACK_PASSES", "2"))
out_path = os.environ.get("NGFF_PLAYBACK_OUT", "").strip()
wait_s = float(os.environ.get("NGFF_PLAYBACK_WAIT", "0"))
do_switch = os.environ.get("NGFF_PLAYBACK_SWITCH") == "1"
do_evict = os.environ.get("NGFF_PLAYBACK_EVICT") == "1"
do_jump = os.environ.get("NGFF_PLAYBACK_JUMP") == "1"
player_kind = os.environ.get("NGFF_PLAYBACK_PLAYER", "player").strip() or "player"
if player_kind not in ("player", "slider"):
    raise SystemExit(f"NGFF_PLAYBACK_PLAYER must be player or slider, not {player_kind!r}")
stuck_s = float(os.environ.get("NGFF_PLAYBACK_TIMEOUT", "180"))
do_profile = os.environ.get("NGFF_PLAYBACK_PROFILE") in ("1", "2")
interval = 1.0 / fps
HEARTBEAT_MS = 5
RAW_GAP_S = 0.02  # heartbeat gaps at least this long are kept in the JSON

T0 = time.perf_counter()
lines = []


def report(msg):
    # In the GUI print() goes to the ChimeraX log; write to the terminal as well.
    print(msg)
    sys.__stdout__.write(msg + "\n")
    sys.__stdout__.flush()


def line(key, value):
    lines.append((key, value))
    report(f"PLAYBACK {key} {value}")


def rel(t):
    return None if t is None else round(t - T0, 6)


def pump(cond, what, timeout=None, progress=None):
    """Run the Qt event loop (redraws, the heartbeat, the player) until cond() is true. Stuck when
    nothing happens for `timeout` seconds (progress(): a value that changes while something does;
    without it, the whole wait)."""
    limit = timeout or stuck_s
    deadline = time.perf_counter() + limit
    seen = progress() if progress else None
    while not cond():
        if progress and progress() != seen:
            seen = progress()
            deadline = time.perf_counter() + limit
        if time.perf_counter() > deadline:
            raise TimeoutError(f"stuck: {what}")
        session.ui.processEvents()  # noqa: F821 - ChimeraX scripts get `session` as a global
        time.sleep(0.0005)


def sit(seconds):
    end = time.perf_counter() + seconds
    pump(lambda: time.perf_counter() >= end, "sitting")


# -- what is on screen ---------------------------------------------------------------------------

series = []
expect = {}  # channel -> (nx, ny, nz) of the requested level's block
requested_level = {}
shown_t = lambda: series[0].last_shown_time  # noqa: E731


def texture_size(v):
    im = v._image
    planes = getattr(im, "_planes_3d", None) if im is not None else None
    tex = getattr(planes, "texture", None) if planes is not None else None
    if tex is None or getattr(tex, "id", None) is None:
        return None
    size = getattr(tex, "size", None)  # (nx, ny, nz) however the texture was filled
    return None if size is None else tuple(int(n) for n in size)


def shown_volume(c):
    s = series[c]
    return s.maps[s.last_shown_time]


def request_of(v):
    """(level, (nx, ny, nz)) of the block the volume's region and step ask for."""
    from chimerax.ngff.prefetch import block_request

    grid, origin, size, step = block_request(v, v.region)
    return grid.level, tuple(size)


def calibrate():
    expect.clear()
    requested_level.clear()
    for c in range(len(series)):
        level, size = request_of(shown_volume(c))
        expect[c] = size
        requested_level[c] = level


def own_data():
    """(ok, reason) for what the last drawn frame shows, per the rules in the module docstring."""
    t = shown_t()
    for c, s in enumerate(series):
        v = s.maps[t]
        if v is None or not v.display or not getattr(v, "parents_displayed", True):
            return False, f"c{c} t{t} not displayed"
        if s.shown_times != {t}:
            return False, f"c{c} shows times {sorted(s.shown_times)}, not {t}"
        size = texture_size(v)
        if size is None:
            return False, f"c{c} t{t} has no texture"
        if expect and size != expect[c]:
            return False, f"c{c} t{t} texture {size} is not the requested level's {expect[c]}"
    return True, ""


# -- measurement state -----------------------------------------------------------------------------

draws = []  # one record per drawn frame
calls = []  # one record per player move
beats = []  # heartbeat times
gl_errors = []
phase = ["open"]


def on_frame_drawn(*_):
    now = time.perf_counter()
    errs = []
    try:
        from OpenGL import GL

        session.main_view.render.make_current()  # noqa: F821
        for _ in range(16):
            e = int(GL.glGetError())
            if not e:
                break
            errs.append(e)
    except Exception as e:  # keep the run going; the draw itself is what is measured
        errs = []
        if not gl_errors:
            report(f"PLAYBACK note glGetError unavailable: {e!r}")
    ok, reason = own_data()
    rec = {"at": rel(now), "t": shown_t(), "ok": ok, "phase": phase[0]}
    if not ok:
        rec["reason"] = reason
    if errs:
        rec["gl_errors"] = errs
        gl_errors.append((rel(now), shown_t(), errs))
    draws.append(rec)
    if calls and calls[-1]["t"] == rec["t"] and phase[0] == "play":
        c = calls[-1]
        c.setdefault("draws", []).append(len(draws) - 1)
        if ok and "first_ok" not in c:
            c["first_ok"] = rec["at"]
        watcher.after_draw(len(calls) - 1, now)


def on_beat():
    beats.append(time.perf_counter())


class Watcher:
    """Records every move of the player under test (it paces itself); ends the run after the last
    frame.

    Play_Series.change_time is wrapped for that one player: a call after which player.current_time
    is
    the time asked for is a move; one that leaves it (the bundle's gate holding the frame) is not.
    """

    def __init__(self):
        self.player = None
        self.stopper = None
        self.stock = None
        self.stopped = False
        self.done = False
        self.k = 0  # moves recorded
        self.passes = []
        self.prev_end = None  # last draw of the previous pass (pass 1: the play request)
        self.play_request = None
        self.last_move = None

    def install(self, player, stopper):
        self.player, self.stopper = player, stopper
        self.stock = Play_Series.change_time
        me = self

        def change_time(this, t):
            if this is not me.player or t is None or me.k >= nframes * npasses:
                return me.stock(this, t)
            return me.move(this, t)

        Play_Series.change_time = change_time
        self.play_request = self.prev_end = time.perf_counter()

    def uninstall(self):
        if self.stock is not None:
            Play_Series.change_time = self.stock
            self.stock = None

    def stop_player(self):
        if not self.stopped:
            self.stopped = True
            self.stopper()

    def move(self, player, t):
        now = time.perf_counter()
        before = shown_t()
        t1 = now
        result = self.stock(player, t)
        call_s = time.perf_counter() - t1
        if player.current_time != t:  # held: the player stayed on its frame
            return result
        p, i = divmod(self.k, nframes)
        if i == 0:
            if p == 0:
                anchor, lo = self.play_request, self.play_request
            else:  # one interval after the last frame of the pass before, or on schedule
                prev = self.passes[p - 1]
                if "end" not in prev:  # its last frame was never drawn
                    self.end_pass(p - 1, max(T0 + draws[-1]["at"], self.last_move))
                anchor = max(prev["anchor"] + nframes * interval, self.prev_end + interval)
                lo = self.prev_end
            self.passes.append(
                {"anchor": anchor, "lo": lo, "free_start": free_memory(), "calls": []}
            )
        info = self.passes[p]
        slot = info["anchor"] + i * interval
        rec = {
            "k": self.k,
            "pass": p,
            "i": i,
            "t": t,
            "at": rel(now),
            "slot": rel(slot),
            "call_s": round(call_s, 6),
        }
        calls.append(rec)
        info["calls"].append(len(calls) - 1)
        self.k += 1
        self.last_move = now
        if t == before and rec["k"] == 0:
            # The play request found its first time point on screen already: nothing is redrawn.
            rec["already_shown"] = True
            rec["drawn_at"] = rec["at"]
            if own_data()[0]:
                rec["first_ok"] = rec["at"]
        return result

    def end_pass(self, p, now):
        info = self.passes[p]
        info["end"] = now
        info["start_ref"] = info["anchor"] - interval  # one interval before slot 0
        info["free_end"] = free_memory()
        info["status"] = prefetch_status()
        self.prev_end = now

    def after_draw(self, index, now):
        c = calls[index]
        p = c["pass"]
        c.setdefault("drawn_at", rel(now))  # the first draw after the move
        if c["i"] != nframes - 1 or "end" in self.passes[p]:
            return
        self.end_pass(p, now)
        if p == npasses - 1:
            self.done = True
            self.stop_player()

    def finish_if_stale(self):
        """All moves made but the last frame never drawn: close the last pass without it."""
        if (
            self.k >= nframes * npasses
            and not self.done
            and time.perf_counter() - self.last_move > 1.0
        ):
            self.end_pass(npasses - 1, max(T0 + draws[-1]["at"], self.last_move))
            self.done = True
            self.stop_player()
        return self.done


holds = []  # perf_counter of each tick on which the bundle's gate kept the player on its frame
sync_reads = []  # (start, seconds, time point, channel) of each block read on the main thread
probes = {"gate": False, "reads": False}


def install_probes():
    """Count the gate's holds and the main thread's block reads, if the bundle has them."""
    import threading

    try:
        from chimerax.ngff.grid import NGFFGrid

        stock_read = NGFFGrid.read_matrix

        def counted_read(self, *a, **k):
            t1 = time.perf_counter()
            try:
                return stock_read(self, *a, **k)
            finally:
                if threading.current_thread() is threading.main_thread():
                    sync_reads.append(
                        (
                            t1,
                            time.perf_counter() - t1,
                            getattr(self, "t", None),
                            getattr(self, "c", None),
                        )
                    )

        NGFFGrid.read_matrix = counted_read
        probes["reads"] = True
    except Exception as e:
        report(f"PLAYBACK note main-thread reads not counted: {e!r}")
    try:
        from chimerax.ngff import player as ngff_player

        stock_allows = ngff_player.player_allows

        def counted_allows(player, t, *a, **k):
            ok = stock_allows(player, t, *a, **k)
            if not ok:
                holds.append(time.perf_counter())
            return ok

        ngff_player.player_allows = counted_allows
        probes["gate"] = True
    except ImportError:
        pass  # a bundle without the player gate: holds are n/a
    except Exception as e:
        report(f"PLAYBACK note holds not counted: {e!r}")


def free_memory():
    try:
        from chimerax.ngff.prefetch import free_video_memory

        v = free_video_memory(session.main_view.render)  # noqa: F821
        return None if v is None else int(v)
    except Exception:
        return None


def prefetch_status():
    found = getattr(session, "ngff_prefetchers", [])  # noqa: F821
    live = [p for p in found if not getattr(p, "closed", False)]
    if not live:
        return None
    try:
        return live[-1].status()
    except Exception as e:
        return f"status() failed: {e!r}"


def gb(v):
    return "n/a" if v is None else f"{v / 2**30:.2f} GB"


def apply_step(n):
    """`volume <shown frames> step n` and read them, as timing.py does (not the hidden frames)."""
    shown = " ".join("#" + shown_volume(c).id_string for c in range(len(series)))
    run(session, f"volume {shown} step {n}")  # noqa: F821
    for c in range(len(series)):
        shown_volume(c).matrix()


def apply_channel_steps(steps):
    """`volume <shown frame of channel c> step N` for each channel with a step in `steps`, and read
    the frames."""
    for c, n in enumerate(steps[: len(series)]):
        if n:
            run(session, f"volume #{shown_volume(c).id_string} step {n}")  # noqa: F821
    for c in range(len(series)):
        shown_volume(c).matrix()


def evict(level, first, last):
    """Run evict.py on the store for time points first..last at one level (a local store only)."""
    if not os.path.isdir(store):
        line("evict", f"skipped: {store} is not a local folder")
        return
    py = shutil.which("python3") or "python3"
    cmd = [
        py,
        "-I",
        os.path.join(HERE, "evict.py"),
        store,
        "--level",
        str(level),
        "--t",
        f"{first}-{last}",
    ]
    t1 = time.perf_counter()
    r = subprocess.run(cmd, capture_output=True, text=True)
    text = (r.stdout or r.stderr).strip()
    line(
        "evict",
        f"level {level} t {first}-{last} rc={r.returncode} {text} "
        f"({time.perf_counter() - t1:.2f} s)",
    )
    if r.returncode != 0:
        raise RuntimeError(f"evict.py failed: {text}")


def percentile(values, q):
    import numpy as np

    return float(np.percentile(values, q)) if values else 0.0


def stall_stats(lo, hi):
    """Heartbeat gaps inside [lo, hi] (started at or after lo, ended by hi): [(gap seconds, end
    time)]. The gap that straddles lo is the draw before it (for pass 1 the one that showed the
    start time point, which is not played): see straddling_gap."""
    return [(b - a, b) for a, b in zip(beats, beats[1:], strict=False) if lo <= a and b <= hi]


def straddling_gap(lo):
    """Seconds of the heartbeat gap that spans `lo` (0 if none)."""
    return max((b - a for a, b in zip(beats, beats[1:], strict=False) if a < lo <= b), default=0.0)


def call_before(when):
    """The play record of the last move at or before `when` (perf_counter)."""
    best = None
    for c in calls:
        if T0 + c["at"] <= when:
            best = c
        else:
            break
    return best


# -- attributing stalls (NGFF_PLAYBACK_PROFILE=1) ------------------------------------------------

stages = []  # (label, start, seconds) of a call on the main thread
reads_log = []  # (time, blocks handed to the cache so far)
up_events = []  # (time, "begin"|"advance", ...) of the uploader's calls
# (start, seconds, generation and thread) of every garbage collection of 10 ms or more
gc_log = []
gate_waits = {}  # why the gate held: blocks not read yet / textures not uploaded yet
model_changes = {}  # (add|remove, model class, callers) -> models, while playing
panel_asks = {}  # (keyword arguments, callers) -> count of Model Panel refill requests
samples = []  # (time, stack) of the main thread while the heartbeat was late
sampling = [False]


def timed(owner, name, label=None):
    """Replace owner.name with a wrapper that records its main-thread calls in `stages`."""
    import threading

    stock = getattr(owner, name, None)
    if stock is None:
        return
    label = label or f"{getattr(owner, '__name__', owner)}.{name}"

    def wrapper(*a, **k):
        t1 = time.perf_counter()
        try:
            return stock(*a, **k)
        finally:
            if threading.current_thread() is threading.main_thread():
                stages.append((label, t1, time.perf_counter() - t1))

    wrapper.__name__ = name
    setattr(owner, name, wrapper)


def callers(skip, n):
    """The n innermost callers (file:function:line) above the `skip` innermost frames, without
    the cost of traceback/linecache (a heavy probe moves the stalls it looks for)."""
    f = sys._getframe(skip + 1)
    out = []
    while f is not None and len(out) < n:
        out.append(f"{os.path.basename(f.f_code.co_filename)}:{f.f_code.co_name}:{f.f_lineno}")
        f = f.f_back
    return tuple(out)


def install_profile():
    import threading

    try:
        from chimerax.ngff.prefetch import Prefetcher
        from chimerax.ngff.upload import Uploader

        stock_uploaded = Prefetcher._uploaded

        def counted_uploaded(self, t):
            ok = stock_uploaded(self, t)
            if not ok:
                gate_waits["texture"] = gate_waits.get("texture", 0) + 1
            return ok

        Prefetcher._uploaded = counted_uploaded
        stock_take = Prefetcher._take_results

        def counted_take(self):
            took = stock_take(self)
            if took:
                reads_log.append((time.perf_counter(), self.reads))
            return took

        Prefetcher._take_results = counted_take
        stock_ready = Prefetcher.ready

        def counted_ready(self, t):
            ok = stock_ready(self, t)
            if not ok and self._state(t) == "wait":
                gate_waits["blocks"] = gate_waits.get("blocks", 0) + 1
            return ok

        Prefetcher.ready = counted_ready
        for n in (
            "tick",
            "_take_results",
            "_replan",
            "_build_todo",
            "_submit",
            "_manage_textures",
            "_resize_gpu",
            "_trim_images",
            "_advance_uploads",
            "_upload_ahead",
            "_warm_pool",
            "_install",
            "_draw_one_ahead",
            "_uploaded",
            "ready",
        ):
            timed(Prefetcher, n)
        for n in ("begin", "advance", "cancel", "_drop", "warm", "discard"):
            timed(Uploader, n)
        from chimerax.ngff.upload import GLBackend

        for n in ("alloc_texture", "new_pbo", "map", "unmap", "unmap_upload", "fence_signalled"):
            timed(GLBackend, n, f"GL.{n}")
        stock_begin, stock_advance = Uploader.begin, Uploader.advance

        def logged_begin(self, item, block, linear=True):
            r = stock_begin(self, item, block, linear)
            up_events.append((time.perf_counter(), "begin", item, r))
            return r

        def logged_advance(self, *a, **k):
            states = [(e.item, e.state) for e in self.entries]
            done = stock_advance(self, *a, **k)
            up_events.append((time.perf_counter(), "advance", [d[0] for d in done], states))
            return done

        Uploader.begin, Uploader.advance = logged_begin, logged_advance
        from chimerax.ngff.grid import NGFFGrid

        stock_cache = NGFFGrid.cache_data

        def logged_cache(self, m, origin, size, step):
            up_events.append((time.perf_counter(), "cached", (self.c, self.t, self.level)))
            return stock_cache(self, m, origin, size, step)

        NGFFGrid.cache_data = logged_cache
    except Exception as e:
        report(f"PROFILE note bundle stages not timed: {e!r}")
    for mod, cls, names in (
        (
            "chimerax.map.volume",
            "Volume",
            (
                "_update_image",
                "close_image",
                "matrix_value_statistics",
                "set_display_style",
                "_set_display_style",
            ),
        ),
        ("chimerax.map_series", "MapSeries", ("copy_display_parameters", "set_display_time")),
        ("chimerax.map.image3d", "Texture3dPlanes", ("_update_coloring", "_fill_textures")),
        ("chimerax.map.image3d", "PlanesDrawing", ("_update_colormap_texture",)),
        ("chimerax.map.image3d", "Image3d", ("_texture_3d_planes", "_color_table")),
        ("chimerax.graphics.opengl", "Texture", ("initialize_texture", "fill_opengl_texture")),
        ("chimerax.model_panel.tool", "ModelPanel", ("_fill_tree", "_initiate_fill_tree")),
        ("chimerax.ngff.open", None, ("open_ngff",)),
        ("chimerax.ngff.ngff", None, ("open_image",)),
        ("chimerax.ngff.grid", None, ("image_grids", "show_full_region")),
        ("chimerax.map.volume", None, ("open_grids",)),
        ("chimerax.ngff.homeview", None, ("schedule",)),
        ("chimerax.ngff.prefetch", None, ("start",)),
        ("chimerax.ngff.grid", "NGFFGrid", ("read_matrix",)),
        ("chimerax.core.updateloop", "UpdateLoop", ("draw_new_frame",)),
        ("chimerax.graphics.view", "View", ("draw", "_draw_scene")),
        ("chimerax.graphics.opengl", "Render", ("swap_buffers", "finish_rendering")),
    ):
        try:
            import importlib

            module = importlib.import_module(mod)
            owner = module if cls is None else getattr(module, cls)
            for n in names:
                timed(owner, n, f"{cls or mod.rsplit('.', 1)[-1]}.{n}")
        except Exception as e:
            report(f"PROFILE note {cls} not timed: {e!r}")
    try:  # who asks the Model Panel to refill, and how
        from chimerax.model_panel.tool import ModelPanel

        stock_init = ModelPanel._initiate_fill_tree

        def initiate(self, *a, **k):
            key = (phase[0], tuple(sorted(k)), callers(2, 6))
            panel_asks[key] = panel_asks.get(key, 0) + 1
            return stock_init(self, *a, **k)

        ModelPanel._initiate_fill_tree = initiate
    except Exception as e:
        report(f"PROFILE note Model Panel asks not counted: {e!r}")
    try:  # models added or closed while playing: who does it
        from chimerax.core.models import Models

        stock_add, stock_remove = Models.add, Models.remove

        def note(what, models):
            if phase[0] != "play":
                return
            key = (what, type(models[0]).__name__ if models else "-", callers(2, 6))
            model_changes[key] = model_changes.get(key, 0) + len(models)

        def add(self, models, *a, **k):
            note("add", list(models))
            return stock_add(self, models, *a, **k)

        def remove(self, models, *a, **k):
            note("remove", list(models))
            return stock_remove(self, models, *a, **k)

        Models.add, Models.remove = add, remove
    except Exception as e:
        report(f"PROFILE note model adds not counted: {e!r}")
    main_id = threading.main_thread().ident
    import gc

    gc_start = {}

    def gc_note(phase, info):
        # a collection runs on the thread that allocated the object that tripped it, holding the GIL
        # for all of it: the main thread waits whichever thread that is
        if phase == "start":
            gc_start["t"] = time.perf_counter()
        elif "t" in gc_start:
            dur = time.perf_counter() - gc_start.pop("t")
            if dur >= 0.01:
                name = threading.current_thread().name
                gc_log.append(
                    (time.perf_counter() - dur, dur, f"{info.get('generation')} on {name}")
                )

    gc.callbacks.append(gc_note)

    def sample():
        while sampling[0]:
            time.sleep(0.002)
            now = time.perf_counter()
            if beats and now - beats[-1] > 0.03:
                f = sys._current_frames().get(main_id)
                stack = []
                while f is not None and len(stack) < 14:
                    stack.append(
                        f"{os.path.basename(f.f_code.co_filename)}:{f.f_code.co_name}:{f.f_lineno}"
                    )
                    f = f.f_back
                samples.append((now, stack))

    sampling[0] = True
    th = threading.Thread(target=sample, name="ngff-profile-sampler", daemon=True)
    th.start()
    keep.append(th)


def report_open_profile(t_start, t_first):
    """PROFILE_open lines: what the main thread did from the open command to the first frame."""
    mine = sorted(
        (s for s in stages if t_start <= s[1] <= t_first and s[2] >= 0.003), key=lambda s: s[1]
    )
    for label, t1, dur in mine:
        line("PROFILE_open", f"+{(t1 - t_start) * 1000:.0f} ms {label} {dur * 1000:.0f} ms")
    flat = {}
    for when, stack in samples:
        if t_start <= when <= t_first:
            flat[tuple(stack[:3])] = flat.get(tuple(stack[:3]), 0) + 1
    for st, n in sorted(flat.items(), key=lambda kv: -kv[1])[:10]:
        line("PROFILE_open_stack", f"x{n} " + " < ".join(st))


def report_profile(t_play, t_end):
    """PROFILE lines: per stage over the play window, then each heartbeat gap over 100 ms."""
    sampling[0] = False
    mine = [s for s in stages if t_play <= s[1] <= t_end]
    by = {}
    for label, _t1, dur in mine:
        by.setdefault(label, []).append(dur)
    for label, ds in sorted(by.items(), key=lambda kv: -max(kv[1])):
        over = sum(1 for d in ds if d > 0.05)
        line(
            f"PROFILE_stage {label}",
            f"calls={len(ds)} total={sum(ds) * 1000:.0f} ms max={max(ds) * 1000:.1f} ms "
            f"p95={percentile(ds, 95) * 1000:.1f} ms over50ms={over}",
        )
    for p, info in enumerate(watcher.passes):  # the same, one pass at a time
        lo, hi = info.get("start_ref", t_play), info.get("end", t_end)
        per = {}
        for label, t1, dur in stages:
            if lo <= t1 <= hi:
                per[label] = per.get(label, 0.0) + dur
        n = len([s for s in stages if s[0] == "UpdateLoop.draw_new_frame" and lo <= s[1] <= hi])
        line(
            f"PROFILE_pass{p + 1}",
            f"{n} ticks in {(hi - lo) * 1000:.0f} ms: "
            + ", ".join(
                f"{k} {v * 1000:.0f}" for k, v in sorted(per.items(), key=lambda kv: -kv[1])[:14]
            ),
        )
    for when, dur, gen in gc_log:
        if t_play <= when <= t_end:
            line("PROFILE_gc", f"generation {gen}: {dur * 1000:.0f} ms at +{when - T0:.3f} s")
    if os.environ.get("NGFF_PLAYBACK_PROFILE") == "2":  # the uploader's calls, one line each
        for ev in up_events:
            if t_play <= ev[0] <= t_end:
                line("PROFILE_up", f"+{(ev[0] - t_play) * 1000:.0f} ms {ev[1:]}")
    inside = [r for r in reads_log if t_play <= r[0] <= t_end]
    if len(inside) >= 2:
        n = inside[-1][1] - inside[0][1]
        secs = inside[-1][0] - inside[0][0]
        line(
            "PROFILE_reads",
            f"{n} blocks handed over in {secs:.2f} s ({n / max(secs, 1e-6):.1f} blocks/s)",
        )
    line(
        "PROFILE_gate_waits", " ".join(f"{k}={v}" for k, v in sorted(gate_waits.items())) or "none"
    )
    for (ph, kw, stack), n in sorted(panel_asks.items(), key=lambda kv: -kv[1]):
        line(
            "PROFILE_panel_asks",
            f"[{ph}] x{n} {','.join(kw) or '-'}: " + " < ".join(reversed(stack)),
        )
    for (what, kind, stack), n in sorted(model_changes.items(), key=lambda kv: -kv[1]):
        line("PROFILE_models", f"{what} {kind} x{n}: " + " < ".join(reversed(stack)))
    gaps = [
        (b - a, a, b)
        for a, b in zip(beats, beats[1:], strict=False)
        if t_play <= b <= t_end and b - a > 0.1
    ]
    summary["profile_stalls"] = []
    for g, a, b in sorted(gaps, key=lambda x: x[1]):
        inside = [s for s in mine if s[1] < b and s[1] + s[2] > a and s[2] >= 0.01]
        inside.sort(key=lambda s: -s[2])
        stacks = {}
        for when, stack in samples:
            if a <= when <= b:
                stacks.setdefault(tuple(stack[:7]), []).append(when)
        top = sorted(stacks.items(), key=lambda kv: -len(kv[1]))[:3]
        c = call_before(b)
        line(
            "PROFILE_stall",
            f"{g * 1000:.0f} ms at +{a - T0:.3f} s t={None if c is None else c['t']}",
        )
        rec = {"ms": g * 1000, "at": a - T0, "stages": [], "stacks": []}
        for label, t1, dur in inside[:8]:
            line("PROFILE_in", f"{label} {dur * 1000:.0f} ms (+{(t1 - a) * 1000:.0f} ms)")
            rec["stages"].append([label, dur * 1000, (t1 - a) * 1000])
        for st, whens in top:
            line("PROFILE_stack", f"x{len(whens)} " + " < ".join(st))
            rec["stacks"].append([len(whens), list(st)])
        summary["profile_stalls"].append(rec)


# -- the run -----------------------------------------------------------------------------------

summary = {
    "store": store,
    "step": step_env or "default",
    "channel_steps": channel_steps,
    "start": start,
    "frames": nframes,
    "fps": fps,
    "passes": npasses,
    "wait_s": wait_s,
    "switch": do_switch,
    "evict": do_evict,
    "jump": do_jump,
    "player": player_kind,
    "epoch": time.time(),
    "gl": os.environ.get("NGFF_GUI_GL", ""),
}
exit_code = 0


def main():
    global series, watcher
    from Qt.QtCore import Qt, QTimer

    install_probes()
    if do_profile:
        install_profile()
    session.triggers.add_handler("frame drawn", on_frame_drawn)  # noqa: F821
    # ChimeraX starts its 60 Hz redraw timer after the startup scripts; start it now, as it is when
    # a person works (a no-op once started).
    session.update_loop.start_redraw_timer()  # noqa: F821
    beat_timer = QTimer()
    beat_timer.setTimerType(Qt.TimerType.PreciseTimer)
    beat_timer.timeout.connect(on_beat)
    beat_timer.start(HEARTBEAT_MS)
    keep.append(beat_timer)

    line(
        "config",
        f"store={os.path.basename(store.rstrip('/'))} step={step_env or 'default'} "
        f"player={player_kind} jump={int(do_jump)} start={start} frames={nframes} fps={fps:g} "
        f"passes={npasses} wait={wait_s:g} "
        f"switch={int(do_switch)} evict={int(do_evict)}",
    )
    fm0 = free_memory()
    line("free_video_start", gb(fm0))
    summary["free_video_start"] = fm0

    # The open, the way the argus-desktop link does it.
    t0 = time.perf_counter()
    models = run(session, f'open "{store}" format ngff')  # noqa: F821
    t_open = time.perf_counter() - t0
    m = models[0]
    series = [s for s in (m.map_series if isinstance(m, MultiChannelSeries) else [m])]
    n_times = len(series[0].maps)
    if nframes < 2:
        raise SystemExit("NGFF_PLAYBACK_FRAMES must be at least 2")
    if start + nframes > n_times:
        raise SystemExit(f"start {start} + frames {nframes} is beyond the {n_times} time points")
    line("open_command_s", f"{t_open:.3f}")
    n0 = len(draws)
    pump(lambda: len(draws) > n0 and draws[-1]["ok"], "first image")
    t_first = next(d["at"] for d in draws[n0:] if d["ok"]) + T0 - t0
    line("open_to_first_image_s", f"{t_first:.3f}")
    if do_profile:
        report_open_profile(t0, t0 + t_first)
    summary.update(
        open_command_s=t_open, open_to_first_image_s=t_first, n_times=n_times, channels=len(series)
    )
    if timeline is not None:
        timeline.install()
    calibrate()
    default_step = tuple(shown_volume(0).region[2])
    line("default_level", f"{requested_level[0]} (step {default_step[0]})")

    if do_switch:
        switch_measure(default_step)

    if step_env:
        phase[0] = "step"
        n0 = len(draws)
        apply_step(step_env)
        calibrate()
        pump(lambda: len(draws) > n0 and draws[-1]["ok"], "draw at the set step")
    if channel_steps:
        phase[0] = "step"
        n0 = len(draws)
        apply_channel_steps(channel_steps)
        calibrate()
        pump(lambda: len(draws) > n0 and draws[-1]["ok"], "draw at the channel steps")
        line("channel_steps", ",".join(channel_steps))
        line("channel_levels", ",".join(str(requested_level[c]) for c in sorted(requested_level)))
    line("play_level", requested_level[0])
    summary["play_level"] = requested_level[0]
    if do_evict:
        evict(requested_level[0], start, start + nframes - 1)
        sit(
            0.3
        )  # the evict blocks the event loop: let the heartbeat catch up, not count as a stall

    if wait_s > 0:
        phase[0] = "wait"
        sit(wait_s)

    phase[0] = "play"
    cache = sum(s.number_of_times() for s in series)  # as the series slider builds its player
    last = start + nframes - 1
    if shown_t() != start and (player_kind == "slider" or not do_jump):
        # Go to START as a person does (type the time, drag the slider: one read, not measured),
        # then play.
        t1 = time.perf_counter()
        n0 = len(draws)
        Play_Series(series, session).change_time(start)  # noqa: F821
        pump(lambda: len(draws) > n0, "start time point before playing")
        line("show_start_s", f"{time.perf_counter() - t1:.3f}")
    if player_kind == "slider":
        # The slider's Play button: its own player, stepped by its own value.
        from chimerax.map_series.slider import MapSeriesSlider

        pause = max(1, round(60 / fps))
        slider = MapSeriesSlider(session, series=series, pause_frames=pause)  # noqa: F821
        keep.append(slider)
        slider.loop = True
        player = slider._player
        player.time_range = (start, last, 1)
        slider.value_range = (start, last)
        slider.set_slider(start)
        slider._last_shown_value = start
        starter, stopper = slider.play, slider.stop
    else:
        # vseries play ... maxFrameRate: the player steps on every 'new frame', no sooner than 1/fps
        # after its last move (60 or more: every redraw, like the slider's default).
        player = Play_Series(
            series,
            session,
            range=(start, last, 1),
            start_time=start,  # noqa: F821
            loop=True,
            max_frame_rate=fps if fps < 60 else None,
            rendering_cache_size=cache,
        )
        if not do_jump:
            player.current_time = (
                start  # on START already: its first move is to the next time point
            )
        starter, stopper = player.play, player.stop
    watcher = Watcher()
    watcher.install(player, stopper)
    t_play = watcher.play_request
    starter()
    try:
        pump(watcher.finish_if_stale, "playing", progress=lambda: (len(draws), watcher.k))
    finally:
        watcher.stop_player()
        watcher.uninstall()
    sit(0.1)  # a few more heartbeats
    t_end = time.perf_counter()
    gate = player.__dict__.get("_ngff_gate")
    summary["gate_timed_out"] = None if gate is None else gate.timed_out
    line(
        "gate_timed_out", "n/a" if gate is None else gate.timed_out
    )  # time points shown after 5 s of holding
    summarize(t_play, t_end)
    if do_profile:
        report_profile(t_play, t_end)
    fm1 = free_memory()
    line("free_video_end", gb(fm1))
    summary["free_video_end"] = fm1


def switch_measure(default_step):
    if requested_level[0] == 0:
        line("switch_to_full_res_s", "n/a: the store opens at level 0")
        return
    phase[0] = "switch"
    first_level = requested_level[0]
    if shown_t() != start:  # show the start time point at the default level first, unmeasured
        t1 = time.perf_counter()
        n0 = len(draws)
        Play_Series(series, session).change_time(start)  # noqa: F821
        pump(lambda: len(draws) > n0 and draws[-1]["ok"], "start time point at the default step")
        line("show_start_at_default_s", f"{time.perf_counter() - t1:.3f}")
        calibrate()
    if do_evict:
        evict(0, start, start)
    t1 = time.perf_counter()
    n0 = len(draws)
    apply_step(1)
    calibrate()
    pump(
        lambda: len(draws) > n0 and draws[-1]["ok"] and draws[-1]["t"] == start,
        "first full-resolution frame",
    )
    secs = next(d["at"] for d in draws[n0:] if d["ok"]) + T0 - t1
    line("switch_to_full_res_s", f"{secs:.3f} (level {first_level} -> {requested_level[0]})")
    summary["switch_to_full_res_s"] = secs
    n0 = len(draws)  # put the default step back
    apply_step(default_step[0])
    calibrate()
    pump(lambda: len(draws) > n0 and draws[-1]["ok"], "back at the default step")
    phase[0] = "step"


def summarize(t_play, t_end):
    global exit_code
    passes_out = []
    not_own = 0
    for p, info in enumerate(watcher.passes):
        idxs = info["calls"]
        cs = [calls[i] for i in idxs]
        end = info.get("end")
        ref = info.get("start_ref", t_play)
        anchor = info["anchor"]
        lo = info["lo"]
        if end is None:
            line(f"pass{p + 1}_incomplete", f"{len(cs)} of {nframes} frames")
            exit_code = 1
            continue
        drawn = [c for c in cs if "drawn_at" in c]
        shown_at = {id(c): c.get("first_ok", c["drawn_at"]) for c in drawn}
        late = [c for c in drawn if shown_at[id(c)] - c["slot"] > interval]
        ok_times = {c["t"] for c in cs if "first_ok" in c}
        drawn_times = {c["t"] for c in cs if "draws" in c or c.get("already_shown")}
        skipped = sorted(set(range(start, start + nframes)) - drawn_times)  # no draw ever followed
        missing = sorted(set(range(start, start + nframes)) - ok_times)
        order = sorted(shown_at[id(c)] for c in drawn)
        gaps_shown = [b - a for a, b in zip(order, order[1:], strict=False)]
        pass_holds = [h for h in holds if lo <= h <= end] if probes["gate"] else None
        pass_reads = [r for r in sync_reads if lo <= r[0] <= end] if probes["reads"] else None
        wall = end - ref
        first_draw = T0 + min(c["drawn_at"] for c in drawn) if drawn else None
        fps_after_first = (
            (len(drawn) - 1) / (end - first_draw)
            if first_draw is not None and end > first_draw
            else None
        )
        gaps = stall_stats(lo, end)
        gvals = [g for g, _ in gaps]
        line(f"pass{p + 1}_stall_before_start_ms", f"{straddling_gap(lo) * 1000:.1f}")
        worst = sorted(gaps, reverse=True)[:5]
        worst_out = []
        for g, when in worst:
            c = call_before(when)
            worst_out.append(
                {
                    "gap_ms": round(g * 1000, 1),
                    "end_s": rel(when),
                    "t": None if c is None else c["t"],
                    "into_pass_s": round(when - lo, 3),
                }
            )
        gl_p = [e for e in gl_errors if cs and cs[0]["at"] <= e[0] <= rel(end) + 0.001]
        first_ok = {c["t"]: round(c["first_ok"] - (anchor - T0), 3) for c in cs if "first_ok" in c}
        not_own += len(missing)
        n = p + 1
        line(f"pass{n}_frames", len(cs))
        line(f"pass{n}_wall_s", f"{wall:.3f}")
        line(f"pass{n}_fps", f"{len(drawn) / wall:.2f}")
        if fps_after_first is not None:
            line(f"pass{n}_fps_after_first", f"{fps_after_first:.2f}")
        line(f"pass{n}_first_frame_s", f"{(first_draw - anchor):.3f}" if first_draw else "n/a")
        worst_s = max((shown_at[id(c)] - c["slot"] for c in drawn), default=0)
        line(
            f"pass{n}_late",
            f"{len(late)} of {len(drawn)} (more than {interval * 1000:.0f} ms "
            f"after the slot; worst {worst_s:.3f} s)",
        )
        line(f"pass{n}_skipped", f"{len(skipped)} (time points {skipped})")
        line(f"pass{n}_not_own_data", f"{len(missing)} (time points {missing})")
        line(f"pass{n}_gap_median_s", f"{percentile(gaps_shown, 50):.3f}")
        line(f"pass{n}_gap_max_s", f"{max(gaps_shown, default=0):.3f}")
        line(f"pass{n}_holds", "n/a" if pass_holds is None else len(pass_holds))
        line(
            f"pass{n}_sync_reads",
            "n/a"
            if pass_reads is None
            else f"{len(pass_reads)} ({sum(r[1] for r in pass_reads):.2f} s)",
        )
        line(f"pass{n}_stall_max_ms", f"{max(gvals, default=0) * 1000:.1f}")
        line(
            f"pass{n}_stall_median_ms", f"{percentile(gvals, 50) * 1000:.1f}"
        )  # idle: about {HEARTBEAT_MS}
        line(f"pass{n}_stall_p95_ms", f"{percentile(gvals, 95) * 1000:.1f}")
        line(f"pass{n}_stall_over_100ms", sum(1 for g in gvals if g > 0.1))
        line(
            f"pass{n}_stall_worst",
            "; ".join(f"{w['gap_ms']} ms at t={w['t']} +{w['into_pass_s']} s" for w in worst_out)
            or "none",
        )
        line(f"pass{n}_first_ok_draw_s", " ".join(f"t{t}:{v}" for t, v in first_ok.items()))
        line(f"pass{n}_gl_errors", len(gl_p))
        line(f"pass{n}_free_video", f"{gb(info['free_start'])} -> {gb(info['free_end'])}")
        line(f"pass{n}_prefetch", info["status"] or "n/a")
        passes_out.append(
            {
                "pass": n,
                "frames": len(cs),
                "wall_s": wall,
                "fps": len(drawn) / wall,
                "fps_after_first": fps_after_first,
                "first_frame_s": None if first_draw is None else first_draw - anchor,
                "late": len(late),
                "skipped": skipped,
                "not_own_data": missing,
                "gap_median_s": percentile(gaps_shown, 50),
                "gap_max_s": max(gaps_shown, default=0),
                "holds": None if pass_holds is None else len(pass_holds),
                "sync_reads": None if pass_reads is None else len(pass_reads),
                "sync_read_s": None if pass_reads is None else sum(r[1] for r in pass_reads),
                "sync_read_list": None
                if pass_reads is None
                else [[round(r[0] - T0, 3), round(r[1], 3), r[2], r[3]] for r in pass_reads],
                "stall_max_ms": max(gvals, default=0) * 1000,
                "stall_median_ms": percentile(gvals, 50) * 1000,
                "stall_p95_ms": percentile(gvals, 95) * 1000,
                "stall_over_100ms": sum(1 for g in gvals if g > 0.1),
                "stall_worst": worst_out,
                "first_ok_draw_s": first_ok,
                "gl_errors": [list(e) for e in gl_p],
                "free_video_start": info["free_start"],
                "free_video_end": info["free_end"],
                "prefetch_status": info["status"],
                "anchor_s": rel(info["anchor"]),
                "frame_records": [dict(c) for c in cs],
            }
        )
    summary["passes_summary"] = passes_out
    summary["heartbeat_gaps_over_20ms"] = [
        [round(b - a, 4), rel(b)]
        for a, b in zip(beats, beats[1:], strict=False)
        if b - a >= RAW_GAP_S
    ]
    summary["heartbeat_ticks"] = len(beats)
    summary["draws"] = draws
    summary["gl_errors"] = [list(e) for e in gl_errors]
    line("gl_errors", len(gl_errors))
    if gl_errors:
        exit_code = 1
    if not_own:
        exit_code = 1


keep = []
watcher = None
timeline = None  # tests/chimerax/timeline.py, when NGFF_TIMELINE=<out.json> is set
if os.environ.get("NGFF_TIMELINE", "").strip():
    sys.path.insert(0, HERE)
    import timeline as timeline_module

    timeline = timeline_module.load(globals())
try:
    main()
except SystemExit as e:
    report(f"PLAYBACK error {e}")
    exit_code = 1
except BaseException as e:
    report(f"PLAYBACK error {type(e).__name__}: {e}")
    report(traceback.format_exc())
    exit_code = 1
if timeline is not None:
    try:
        timeline.finish()
    except BaseException as e:
        report(f"TIMELINE error {e!r}")
summary["exit_code"] = exit_code
line("result", "OK" if exit_code == 0 else "FAIL")
summary["lines"] = lines
if out_path:
    try:
        with open(out_path, "w") as f:
            json.dump(summary, f, indent=1, default=str)
        report(f"PLAYBACK json {out_path}")
    except Exception as e:
        report(f"PLAYBACK error writing {out_path}: {e!r}")
sys.__stdout__.flush()
os._exit(exit_code)  # ChimeraX's own exit path reports 2 for any --script run on a display
