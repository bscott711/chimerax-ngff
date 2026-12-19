"""Resize-freeze probe, core: does a resize stall ChimeraX when many 3-D textures are resident?

Builds N 3-D textures (default 48 x 453 MB = 21.7 GB), fires a trigger (resize the main window,
...), and prints the main-thread stall and the change in this process's GPU memory, RSS and NVIDIA
eviction counters. No bundle needed: run it in a HOME without chimerax-ngff installed, so the freeze
is isolated from the bundle and from any data store.

Texture source (PROBE_SOURCE):
  volume  ChimeraX's own volume image textures (stock ChimeraX): each of N uint8 volumes is drawn
          once and hidden, so its 3-D texture stays resident, as in a scrubbed map series
          (default)
  gl      raw glTexImage3D textures in ChimeraX's GL context, only copied from, never drawn.
          Measured on DCV: 8 of them (3.4 GB) are not moved by a resize (stall 0.054 s,
          gb_moved 0.00), while ChimeraX volume textures freeze 1.5 s per GB, so `volume` is the
          default.

Run:
  NGFF_GUI_GL=dcv NGFF_GUI_HOME=<private home> tests/chimerax/run_gui.sh --exit \
      --script tests/chimerax/resize_probe.py

Environment (invalid values fall back to the default):
  PROBE_N          number of textures (default 48)
  PROBE_SHAPE      "z,y,x" of each uint8 texture (default "463,1536,637", 453 MB)
  PROBE_SOURCE     volume | gl (default volume)
  PROBE_TRIGGER    resize | px1 | maximize | dock | drag | toplevel | pbuffer | none (default
                   resize); anything else prints "PROBE trigger <name> unknown"
                     resize    main window +DW, +DH
                     px1       main window +1, +1
                     maximize  showMaximized on even repeat index, showNormal on odd
                     dock      toggle the docked Log tool (main window size unchanged, graphics
                               area changes)
                     drag      PROBE_DRAG_STEPS resizes of +2, +2, each followed by pump_for(0.016)
                     toplevel  graphics container pinned to its size, main window +DW, +DH, then
                               unpinned
                     pbuffer   no window change: create, use (glClear, glFinish) and destroy one
                               QOffscreenSurface (a GLX pbuffer on xcb) with ChimeraX's own
                               QOpenGLContext, then make it current again
  PROBE_DW, PROBE_DH  pixels added to the main window width / height per resize (default 40 / 40)
  PROBE_DRAG_STEPS number of resizes of the drag trigger (default 20)
  PROBE_RELEASE_ON_RESIZE  1: volume source only: on the first Resize event of the main window or
                   of the graphics container after a trigger, close the image (texture) of every
                   hidden probe volume, glFinish, and record release_at_s / release_s /
                   released_n (default 0)
  PROBE_REPEAT     number of triggers (default 1)
  PROBE_GAP_S      seconds pumped and measured after each trigger (default 8)
  PROBE_SETTLE_S   seconds pumped after building, before the first trigger (default 3)
  PROBE_REUSE      1: after the triggers, make the GPU read every texture again (volume source:
                   show each hidden volume for one frame, which re-builds a released one) and
                   print its time and memory (default 1)
  PROBE_OUT        JSON path (default $TMPDIR/resize_probe.json, /tmp if TMPDIR is unset)

Output lines:
  PROBE built n=<n> gb=<gb> gpu_gb=<gpu memory of this pid> source=<source> build_s=<>
        step=<region step of volume 0, volume source>
  PROBE trigger=<kind> i=<i> stall_s=<max(call, largest event-loop gap)> call_s=<trigger call>
        gb_moved=<GPU memory before - after> rss_delta_gb=<> evictions=<delta> evicted_gb=<delta>
        size=<WxH>-><WxH> gfx=<WxH>-><WxH> [release_at_s=<> release_s=<> released_n=<>]
        (na where a value is unavailable, e.g. NVX counters on Mesa; gfx is the graphics window)
  PROBE reuse touch_s=<> gpu_gb=<> evictions=<> evicted_gb=<>
  PROBE result OK <json path>      or      PROBE result FAIL <repr>
The script never exits ChimeraX itself; `--exit` ends it.
"""

import json
import os
import re
import subprocess
import sys
import time

import numpy as np
from OpenGL import GL
from Qt.QtCore import QEvent, QObject

# -- settings ------------------------------------------------------------------------------------


def env_int(name, default):
    try:
        return int(os.environ.get(name, "").strip())
    except ValueError:
        return default


def env_float(name, default):
    try:
        return float(os.environ.get(name, "").strip())
    except ValueError:
        return default


def env_shape(name, default):
    try:
        z, y, x = (int(v) for v in os.environ.get(name, "").split(","))
        if min(z, y, x) < 1:
            raise ValueError
        return z, y, x
    except ValueError:
        return default


SOURCE = os.environ.get("PROBE_SOURCE", "").strip() or "volume"
N = max(0, env_int("PROBE_N", 48))
SHAPE = env_shape("PROBE_SHAPE", (463, 1536, 637))
TRIGGER = os.environ.get("PROBE_TRIGGER", "").strip() or "resize"
DW = env_int("PROBE_DW", 40)
DH = env_int("PROBE_DH", 40)
DRAG_STEPS = max(1, env_int("PROBE_DRAG_STEPS", 20))
REPEAT = max(1, env_int("PROBE_REPEAT", 1))
GAP_S = env_float("PROBE_GAP_S", 8.0)
SETTLE_S = env_float("PROBE_SETTLE_S", 3.0)
REUSE = env_int("PROBE_REUSE", 1) != 0
RELEASE = env_int("PROBE_RELEASE_ON_RESIZE", 0) != 0
OUT = os.environ.get("PROBE_OUT", "").strip() or os.path.join(
    os.environ.get("TMPDIR") or "/tmp", "resize_probe.json"
)

# GL_NVX_gpu_memory_info
NVX_AVAIL_KB, NVX_EVICTIONS, NVX_EVICTED_KB = 0x9049, 0x904A, 0x904B
GB = 2**30

notes = {}  # things worth recording once (touch unavailable, ...)


def say(text):
    # In the GUI print() goes to the ChimeraX log; write to the terminal as well.
    print(text)
    sys.__stdout__.write(text + "\n")
    sys.__stdout__.flush()


def fmt(value, spec):
    return "na" if value is None else format(value, spec)


# -- measurements --------------------------------------------------------------------------------


def render():
    return session.main_view.render  # noqa: F821


def gl_int(render_, enum):
    """glGetIntegerv(enum) with the context current, or None when unsupported."""
    try:
        render_.make_current()
        return int(np.asarray(GL.glGetIntegerv(enum)).ravel()[0])
    except Exception:
        try:
            GL.glGetError()
        except Exception:
            pass
        return None


def gpu_gb_of_pid(pid):
    """This pid's GPU memory in GB: the compute-apps query, else the nvidia-smi process table."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=20,
        ).stdout
        for row in out.splitlines():
            parts = [p.strip() for p in row.split(",")]
            if len(parts) == 2 and parts[0] == str(pid):
                return float(parts[1]) / 1024
    except Exception:
        pass
    try:
        out = subprocess.run(["nvidia-smi"], capture_output=True, text=True, timeout=20).stdout
        for row in out.splitlines():
            if row.lstrip().startswith("|") and str(pid) in row.split():
                m = re.search(r"(\d+)MiB", row)
                if m:
                    return float(m.group(1)) / 1024
    except Exception:
        pass
    return None


def rss_gb():
    try:
        with open("/proc/self/status") as f:
            for row in f:
                if row.startswith("VmRSS:"):
                    return int(row.split()[1]) / 2**20
    except Exception:
        pass
    return None


def mem():
    r = render()
    avail = gl_int(r, NVX_AVAIL_KB)
    evictions = gl_int(r, NVX_EVICTIONS)
    evicted = gl_int(r, NVX_EVICTED_KB)
    return {
        "rss_gb": rss_gb(),
        "gpu_gb": gpu_gb_of_pid(os.getpid()),
        "avail_gb": None if avail is None else avail / 2**20,
        "evictions": evictions,
        "evicted_gb": None if evicted is None else evicted / 2**20,
    }


def delta(a, b, key):
    """b[key] - a[key], None if either is missing."""
    return None if a.get(key) is None or b.get(key) is None else b[key] - a[key]


# -- the event loop ------------------------------------------------------------------------------


def pump_for(seconds):
    """Drive the Qt event loop (scripts run by --exit never reach it) and draw each iteration.
    Returns the largest gap between consecutive iterations and when it started (s after the
    start)."""
    start = time.perf_counter()
    end = start + seconds
    prev = start
    max_gap, max_at, iters = 0.0, 0.0, 0
    while True:
        now = time.perf_counter()
        if now - prev > max_gap:
            max_gap, max_at = now - prev, prev - start
        prev = now
        if now >= end:
            break
        session.main_view.redraw_needed = True  # noqa: F821
        session.ui.processEvents()  # noqa: F821
        # A script run by --exit starts before the update loop's timer runs: draw (and fire the
        # "graphics update" trigger, which builds volume images) here.
        session.update_loop.draw_new_frame()  # noqa: F821
        iters += 1
        if time.perf_counter() - now < 0.005:
            time.sleep(0.005)
    return {"max_gap_s": max_gap, "max_gap_at_s": max_at, "iterations": iters}


# -- textures ------------------------------------------------------------------------------------


def build_textures(r):
    z, y, x = SHAPE
    plane = (np.arange(y * x, dtype=np.int64) % 251).astype(np.uint8).reshape(y, x)
    data = np.empty(SHAPE, dtype=np.uint8)
    data[:] = plane[None]
    ids = []
    r.make_current()
    GL.glPixelStorei(GL.GL_UNPACK_ALIGNMENT, 1)
    for _ in range(N):
        tid = int(GL.glGenTextures(1))
        ids.append(tid)  # recorded first so a failed upload is still deleted
        GL.glBindTexture(GL.GL_TEXTURE_3D, tid)
        GL.glTexParameteri(GL.GL_TEXTURE_3D, GL.GL_TEXTURE_MIN_FILTER, GL.GL_LINEAR)
        GL.glTexParameteri(GL.GL_TEXTURE_3D, GL.GL_TEXTURE_MAG_FILTER, GL.GL_LINEAR)
        GL.glTexImage3D(
            GL.GL_TEXTURE_3D, 0, GL.GL_R8, x, y, z, 0, GL.GL_RED, GL.GL_UNSIGNED_BYTE, data
        )
        GL.glBindTexture(GL.GL_TEXTURE_3D, 0)
    return ids


def copy_image_function():
    fn = getattr(GL, "glCopyImageSubData", None)
    if fn is None:
        from OpenGL.GL.ARB.copy_image import glCopyImageSubData as fn
    return fn


def touch(r, ids):
    """Make the GPU read every texture (one voxel copied out of each); seconds taken."""
    z, y, x = SHAPE
    try:
        copy = copy_image_function()
        r.make_current()
        t0 = time.perf_counter()
        scratch = int(GL.glGenTextures(1))
        GL.glBindTexture(GL.GL_TEXTURE_3D, scratch)
        GL.glTexImage3D(
            GL.GL_TEXTURE_3D, 0, GL.GL_R8, 1, 1, 1, 0, GL.GL_RED, GL.GL_UNSIGNED_BYTE, None
        )
        GL.glBindTexture(GL.GL_TEXTURE_3D, 0)
        try:
            for tid in ids:
                copy(
                    tid,
                    GL.GL_TEXTURE_3D,
                    0,
                    x // 2,
                    y // 2,
                    z // 2,
                    scratch,
                    GL.GL_TEXTURE_3D,
                    0,
                    0,
                    0,
                    0,
                    1,
                    1,
                    1,
                )
            GL.glFinish()
        finally:
            GL.glDeleteTextures([scratch])
        return time.perf_counter() - t0
    except Exception as e:
        notes["touch"] = "unavailable"
        notes["touch_error"] = repr(e)
        try:
            GL.glGetError()
        except Exception:
            pass
        return 0.0


def delete_textures(r, ids):
    try:
        r.make_current()
        if ids:
            GL.glDeleteTextures(ids)
        GL.glFinish()
    except Exception as e:
        say(f"PROBE note delete failed {e!r}")
    ids.clear()


# -- ChimeraX volumes as the texture source ------------------------------------------------------


def build_volumes():
    """N hidden uint8 volumes of SHAPE, each with its 3-D texture built and drawn once.
    Returns (volumes, seconds)."""
    from chimerax.map.volume import volume_from_grid_data
    from chimerax.map_data import ArrayGridData

    z, y, x = SHAPE
    plane = (np.arange(y * x, dtype=np.int64) % 251).astype(np.uint8).reshape(y, x)
    data = np.empty(SHAPE, dtype=np.uint8)
    data[:] = plane[None]  # one array shared by every volume
    vols = []
    t0 = time.perf_counter()
    for i in range(N):
        grid = ArrayGridData(data, name=f"probe{i}")
        v = volume_from_grid_data(grid, session, style="image", show_dialog=False)  # noqa: F821
        vols.append(v)  # recorded first so a failed build is still closed
        # Full resolution: ChimeraX re-chooses the step to fit its voxel limit unless that limit
        # is off and the step is not adjusted (else a 453 MB volume is cut to a few MB on the
        # GPU).
        v.set_parameters(
            projection_mode="3d",
            full_region_on_gpu=False,
            limit_voxel_count=False,
            colormap_on_gpu=True,
        )
        v.new_region(
            ijk_min=(0, 0, 0),
            ijk_max=tuple(s - 1 for s in grid.size),
            ijk_step=(1, 1, 1),
            adjust_step=False,
        )
        v.show(style="image")
        v.display = True
        pump_for(0.2)  # one frame: the texture is built and drawn
        v.display = False
    if vols:
        vols[0].display = True  # the shown one
        notes["step"] = tuple(int(s) for s in vols[0].region[2])
    return vols, time.perf_counter() - t0


def touch_volumes(vols):
    """Show each hidden volume for one pumped frame and hide it again (a released one is re-built);
    the volumes that were shown are restored. Seconds taken."""
    t0 = time.perf_counter()
    try:
        for v in vols:
            if v.deleted or v.display:
                continue
            if v._image is None:
                v._style_when_shown = (
                    "image"  # so it is rebuilt when shown (as src/prefetch.py _trim_images)
                )
            v.display = True
            pump_for(0.2)
            v.display = False
    except Exception as e:
        notes["touch"] = "unavailable"
        notes["touch_error"] = repr(e)
    return time.perf_counter() - t0


def close_volumes(vols):
    try:
        if vols:
            session.models.close(list(vols))  # noqa: F821
    except Exception as e:
        say(f"PROBE note close failed {e!r}")
    vols.clear()


class Releaser(QObject):
    """Event filter: on its first Resize event, closes the image of each hidden probe volume."""

    def __init__(self, vols, *targets):
        super().__init__()
        self.vols = vols
        self.targets = list(targets)
        self.done = False
        self.armed_at = time.perf_counter()
        self.rec = {"release_at_s": None, "release_s": None, "released_n": 0}
        for t in self.targets:
            t.installEventFilter(self)

    def eventFilter(self, obj, event):
        if not self.done and event.type() == QEvent.Type.Resize:
            self.done = True
            try:
                self.release()
            finally:
                self.remove()
        return False

    def release(self):
        t0 = time.perf_counter()
        n = 0
        for v in self.vols:
            if v.deleted or v.display or v._image is None:
                continue
            v.close_image()
            v._style_when_shown = "image"  # so it is rebuilt if it is shown again
            n += 1
        r = render()
        r.make_current()
        GL.glFinish()
        self.rec = {
            "release_at_s": t0 - self.armed_at,
            "release_s": time.perf_counter() - t0,
            "released_n": n,
        }

    def remove(self):
        for t in self.targets:
            t.removeEventFilter(self)
        self.targets = []


# -- triggers ------------------------------------------------------------------------------------

TRIGGERS = ("resize", "px1", "maximize", "dock", "drag", "toplevel", "pbuffer", "none")
SOURCES = ("volume", "gl")
UNPINNED_MAX = 16777215


def gfx_size():
    return list(session.main_view.window_size)  # noqa: F821


def resize_by(mw, dw, dh):
    w, h = mw.width(), mw.height()
    t0 = time.perf_counter()
    mw.resize(w + dw, h + dh)
    return time.perf_counter() - t0


def pbuffer_cycle(rec):
    """Create, use and destroy one pbuffer-backed surface in ChimeraX's GL context; no window is
    touched."""
    from Qt.QtGui import QOffscreenSurface

    r = render()
    octx = r._opengl_context  # the graphics OpenGLContext of the Render
    ctx = octx._qopengl_context  # its QOpenGLContext
    rec["context_attr"] = "session.main_view.render._opengl_context._qopengl_context"
    t0 = time.perf_counter()
    surface = QOffscreenSurface()
    surface.setFormat(ctx.format())
    surface.create()
    rec["surface_valid"] = bool(surface.isValid())
    ok = bool(ctx.makeCurrent(surface))
    if ok:
        GL.glClear(GL.GL_COLOR_BUFFER_BIT)
        GL.glFinish()
        ctx.doneCurrent()
    surface.destroy()
    try:
        back = bool(r.make_current())
    except Exception:
        back = False
    rec["make_current_ok"] = ok and back
    rec["call_s"] = time.perf_counter() - t0


def log_displayed():
    for t in session.tools.list():  # noqa: F821
        if getattr(t, "display_name", "") == "Log":
            try:
                return bool(t.displayed())
            except Exception:
                return None
    return None


def trigger(kind, i):
    """Fire one trigger of `kind`; the record says what was done and how long the call took."""
    rec = {"kind": kind, "i": i}
    mw = session.ui.main_window  # noqa: F821
    rec["before"] = [mw.width(), mw.height()]
    rec["gfx_before"] = gfx_size()
    if kind == "resize":
        rec["call_s"] = resize_by(mw, DW, DH)
    elif kind == "px1":
        rec["call_s"] = resize_by(mw, 1, 1)
    elif kind == "maximize":
        t0 = time.perf_counter()
        if i % 2 == 0:
            mw.showMaximized()
        else:
            mw.showNormal()
        rec["call_s"] = time.perf_counter() - t0
    elif kind == "dock":
        from chimerax.core.commands import run

        shown = log_displayed()
        if shown is None:
            shown = i % 2 == 0  # Log tool not found: assume it starts shown
        cmd = "ui tool hide Log" if shown else "ui tool show Log"
        rec["cmd"] = cmd
        t0 = time.perf_counter()
        run(session, cmd, log=False)  # noqa: F821
        rec["call_s"] = time.perf_counter() - t0
    elif kind == "drag":
        steps, gap = [], 0.0
        for _ in range(DRAG_STEPS):
            steps.append(resize_by(mw, 2, 2))
            gap = max(gap, pump_for(0.016)["max_gap_s"])
        rec["steps_s"] = steps
        rec["call_s"] = sum(steps)
        rec["max_gap_s"] = gap
    elif kind == "toplevel":
        gw = mw.graphics_window.widget  # the createWindowContainer widget of the graphics QWindow
        gw.setFixedSize(gw.size())
        rec["pinned"] = True
        rec["call_s"] = resize_by(mw, DW, DH)
    elif kind == "pbuffer":
        pbuffer_cycle(rec)
    elif kind == "none":
        rec["call_s"] = 0.0
    else:
        raise ValueError(f"unknown trigger {kind}")
    rec["after"] = [mw.width(), mw.height()]
    rec["gfx_after"] = gfx_size()
    return rec


def finish_trigger(rec):
    """After the post-trigger pump: undo what the trigger pinned and read the graphics size as it
    settled."""
    rec["gfx_after"] = gfx_size()
    if rec["kind"] == "toplevel":
        gw = session.ui.main_window.graphics_window.widget  # noqa: F821
        gw.setMinimumSize(0, 0)
        gw.setMaximumSize(UNPINNED_MAX, UNPINNED_MAX)
        rec["gfx_unchanged"] = rec["gfx_before"] == rec["gfx_after"]


# -- main ----------------------------------------------------------------------------------------


def size_text(rec, before="before", after="after"):
    b, a = rec.get(before), rec.get(after)
    return "na" if b is None or a is None else f"{b[0]}x{b[1]}->{a[0]}x{a[1]}"


def env_subset():
    keep = ("PROBE_", "DCV_GL_", "__GL_")
    out = {k: v for k, v in os.environ.items() if k.startswith(keep)}
    for k in ("LD_PRELOAD", "PYOPENGL_PLATFORM"):
        if k in os.environ:
            out[k] = os.environ[k]
    return out


def gl_strings():
    out = {}
    try:
        render().make_current()
        for name, enum in (
            ("GL_VENDOR", GL.GL_VENDOR),
            ("GL_RENDERER", GL.GL_RENDERER),
            ("GL_VERSION", GL.GL_VERSION),
        ):
            v = GL.glGetString(enum)
            out[name] = v.decode() if isinstance(v, bytes) else str(v)
    except Exception as e:
        out["error"] = repr(e)
    return out


def run():
    if TRIGGER not in TRIGGERS:
        say(f"PROBE trigger {TRIGGER} unknown")
        return
    if SOURCE not in SOURCES:
        say(f"PROBE source {SOURCE} unknown")
        return
    r = render()
    ids = []  # gl source: texture ids
    vols = []  # volume source: Volume models
    result = {
        "env": env_subset(),
        "pid": os.getpid(),
        "source": SOURCE,
        "n": N,
        "shape": list(SHAPE),
        "gb_built": N * SHAPE[0] * SHAPE[1] * SHAPE[2] / GB,
        "triggers": [],
    }
    release = RELEASE and SOURCE == "volume"
    try:
        result["gl"] = gl_strings()
        t0 = time.perf_counter()
        if SOURCE == "volume":
            vols, _ = build_volumes()
        else:
            ids = build_textures(r)
            touch(r, ids)
            GL.glFinish()
        result["build_s"] = time.perf_counter() - t0
        if SOURCE == "volume":
            result["images_resident"] = sum(1 for v in vols if v._image is not None)
            result["step"] = list(notes.get("step", ())) or None
        m_built = mem()
        result["m_built"] = m_built
        say(
            f"PROBE built n={N} gb={result['gb_built']:.2f} gpu_gb={fmt(m_built['gpu_gb'], '.2f')} "
            f"source={SOURCE} build_s={result['build_s']:.3f} step={notes.get('step', 'na')}"
        )

        result["settle"] = pump_for(SETTLE_S)
        m0 = mem()
        for i in range(REPEAT):
            rel = None
            if release:
                mw = session.ui.main_window  # noqa: F821
                rel = Releaser(vols, mw, mw.graphics_window.widget)
            try:
                rec = trigger(TRIGGER, i)
                p = pump_for(GAP_S)
                finish_trigger(rec)
            finally:
                if rel is not None:
                    rel.remove()
            if rel is not None:
                rec.update(rel.rec)
            m1 = mem()
            max_gap = max(rec.get("max_gap_s", 0.0), p["max_gap_s"])
            rec["max_gap_s"] = max_gap
            stall = max(rec["call_s"], max_gap)
            moved = delta(m1, m0, "gpu_gb")  # before - after
            rss_d = delta(m0, m1, "rss_gb")
            ev_d = delta(m0, m1, "evictions")
            evgb_d = delta(m0, m1, "evicted_gb")
            rec.update({"mem_before": m0, "mem_after": m1, "pump": p, "stall_s": stall})
            result["triggers"].append(rec)
            line = (
                f"PROBE trigger={TRIGGER} i={i} stall_s={stall:.3f} call_s={rec['call_s']:.3f} "
                f"gb_moved={fmt(moved, '.2f')} rss_delta_gb={fmt(rss_d, '.2f')} "
                f"evictions={fmt(ev_d, 'd')} evicted_gb={fmt(evgb_d, '.2f')} size={size_text(rec)} "
                f"gfx={size_text(rec, 'gfx_before', 'gfx_after')}"
            )
            if TRIGGER == "pbuffer":
                line += (
                    f" surface_valid={rec['surface_valid']}"
                    f" make_current_ok={rec['make_current_ok']}"
                )
            if rel is not None:
                line += (
                    f" release_at_s={fmt(rec['release_at_s'], '.3f')}"
                    f" release_s={fmt(rec['release_s'], '.3f')} "
                    f"released_n={rec['released_n']}"
                )
            say(line)
            m0 = m1
        if REUSE:
            touch_s = touch_volumes(vols) if SOURCE == "volume" else touch(r, ids)
            m2 = mem()
            result["reuse"] = {"touch_s": touch_s, "mem": m2}
            say(
                f"PROBE reuse touch_s={touch_s:.3f} gpu_gb={fmt(m2['gpu_gb'], '.2f')} "
                f"evictions={fmt(m2['evictions'], 'd')} evicted_gb={fmt(m2['evicted_gb'], '.2f')}"
            )
        close_volumes(vols)
        delete_textures(r, ids)
        result["notes"] = notes
        with open(OUT, "w") as f:
            json.dump(result, f, indent=1)
        say(f"PROBE result OK {OUT}")
    except Exception as e:
        say(f"PROBE result FAIL {e!r}")
        close_volumes(vols)
        delete_textures(r, ids)


try:
    run()
except Exception as e:  # e.g. no render context
    say(f"PROBE result FAIL {e!r}")
