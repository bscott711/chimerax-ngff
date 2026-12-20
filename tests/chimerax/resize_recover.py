"""A time point shown after a main-window resize is drawn correctly: the 3-D textures a resize
frees (or leaves) come back as the very block the bundle uploads, and as they were before the
resize.

Sibling of scrub.py (it loads that file's definitions, everything above its `def main():`, so the
two open the store, jump and measure the same way) and, like it, needs a display (see run_gui.sh;
NGFF_GUI_GL=dcv is the one with the real GPU). Measurement only; run it through measure.sh (case
resize-recover):
  NGFF_PLAYBACK_STORE=<store> [NGFF_RECOVER_OUT=<file.json>] [NGFF_RECOVER_T=91,93,95] \\
  [NGFF_RECOVER_OTHERS=10,50,90] [NGFF_RECOVER_REF=<earlier run.json>] \\
  tests/chimerax/run_gui.sh --exit --script tests/chimerax/resize_recover.py
Environment (the playback.py and scrub.py ones that apply too):
  NGFF_PLAYBACK_STORE     the store (required)
  NGFF_RECOVER_T          checked time points (default 91,93,95: the prefetcher keeps a hidden
                          time point's texture only inside its video memory window around the
                          one shown, which for the last of the others is the few time points
                          after it)
  NGFF_RECOVER_OTHERS     time points shown after them, so that the checked ones are hidden but
                          textured (default 10,50,90)
  NGFF_RECOVER_DW/DH      the window grows by this many pixels, then returns (default 40/40)
  NGFF_RECOVER_OUT        JSON file (default: NGFF_PLAYBACK_OUT)
  NGFF_RECOVER_REF        JSON file of an earlier run: every digest must equal that run's
  NGFF_RECOVER_EXPECT_FREED=1
                          the tree has the resize guard: also `differ` when a checked time point
                          was not textured before the resize or is still textured right after
                          `mw.resize` returns
  NGFF_RECOVER_NEG=1      negative control: each readback is compared with the block of the next
                          checked time point; the run must then report `differ`
  CHIMERAX_NGFF_DISPLAY_BITS  as for the bundle (recorded as `bits`)
Steps: open at step 1; show each checked time point then each of the others; per checked time
point, show it and read back each channel's 3-D texture (a digest); show the others again; note
which checked time points have a texture (`textured_before_resize`); grow the window, note the
textures at once (`textured_after_call`), pump 1.5 s, restore the size, pump 1.5 s, note them
again (`textured_after_resize`); show each checked time point and read back again. The reference
of each readback is the 3-D array the bundle builds the texture from (render._direct_block).
Prints `RECOVER equal` when every (t, channel) read back equal to its block both times and to
each other (and to NGFF_RECOVER_REF), else `RECOVER differ <first failing (t, c, which)>`; exit
code 0 / 1.
"""

import hashlib
import os

HERE = os.path.dirname(os.path.abspath(__file__))
_SCRUB = os.path.join(HERE, "scrub.py")
with open(_SCRUB) as _f:
    _text = _f.read()
_cut = _text.index("def main():")
exec(compile(_text[:_cut], _SCRUB, "exec"), globals())  # noqa: S102 - the shared definitions

# -- the check -----------------------------------------------------------------------------


def _ints(name, default):
    return [int(x) for x in os.environ.get(name, default).split(",") if x.strip()]


checked = _ints("NGFF_RECOVER_T", "91,93,95")
others = _ints("NGFF_RECOVER_OTHERS", "10,50,90")
dw = int(os.environ.get("NGFF_RECOVER_DW", "40"))
dh = int(os.environ.get("NGFF_RECOVER_DH", "40"))
recover_out = os.environ.get("NGFF_RECOVER_OUT", "").strip() or out_path
recover_ref = os.environ.get("NGFF_RECOVER_REF", "").strip()
expect_freed = os.environ.get("NGFF_RECOVER_EXPECT_FREED") == "1"
negative = os.environ.get("NGFF_RECOVER_NEG") == "1"
bits = os.environ.get("CHIMERAX_NGFF_DISPLAY_BITS", "").strip() or "default"
summary.update(
    {
        "checked": checked,
        "others": others,
        "bits": bits,
        "expect_freed": expect_freed,
        "negative": negative,
        "ref": recover_ref,
    }
)


def digest(a):
    import numpy

    return hashlib.blake2b(
        memoryview(numpy.ascontiguousarray(a)).cast("B"), digest_size=16
    ).hexdigest()


def textured(t):
    """Whether every channel's volume of time point t has a 3-D texture now."""
    from chimerax.ngff.prefetch import has_texture

    return all(has_texture(s.maps[t]) for s in series)


def read_back(v):
    """(digest of the texture read back, digest of the block it is built from) of volume v:
    strings, or "skip" for a block that is not an ngff direct block, "notexture" when it has no
    texture."""
    import numpy
    from chimerax.map import image3d
    from chimerax.ngff.render import _direct_block
    from OpenGL import GL

    im = v._image
    planes = getattr(im, "_planes_3d", None) if im is not None else None
    tex = getattr(planes, "texture", None) if planes is not None else None
    if tex is None or getattr(tex, "id", None) is None:
        return "notexture", "notexture"
    block = _direct_block(planes, image3d)
    if block is None:
        return "skip", "skip"
    if block.dtype == numpy.uint8:
        gl_type = GL.GL_UNSIGNED_BYTE
    elif block.dtype == numpy.uint16:
        gl_type = GL.GL_UNSIGNED_SHORT
    else:
        return "skip", "skip"
    block_digest = digest(block)
    session.main_view.render.make_current()  # noqa: F821
    out = numpy.empty(block.shape, block.dtype)
    GL.glPixelStorei(GL.GL_PACK_ALIGNMENT, 1)
    GL.glBindTexture(GL.GL_TEXTURE_3D, tex.id)
    try:
        GL.glGetTexImage(GL.GL_TEXTURE_3D, 0, GL.GL_RED, gl_type, out)
    finally:
        GL.glBindTexture(GL.GL_TEXTURE_3D, 0)
        GL.glPixelStorei(GL.GL_PACK_ALIGNMENT, 4)
    return digest(out), block_digest


def show(slider, t, cls):
    if shown_t() != t:  # a jump to the time point on screen draws nothing to wait for
        jump(slider, t, cls)


def snapshot(slider, stage):
    """{(t, c): (readback digest, block digest)} of the checked time points, each read while
    shown."""
    got = {}
    for t in checked:
        show(slider, t, f"read-{stage}")
        for c in range(len(series)):
            got[(t, c)] = read_back(shown_volume(c))
        line(
            "readback",
            f"{stage} t={t} " + " ".join(f"c{c}={got[(t, c)][0][:8]}" for c in range(len(series))),
        )
    return got


def window_size(mw):
    return [mw.width(), mw.height()]


def main():
    global series
    from Qt.QtCore import Qt, QTimer

    if negative and len(checked) < 2:
        raise SystemExit("NGFF_RECOVER_NEG needs at least two checked time points")
    install_probes()
    install_profile()
    session.triggers.add_handler("frame drawn", on_frame_drawn)  # noqa: F821
    session.update_loop.start_redraw_timer()  # noqa: F821
    beat_timer = QTimer()
    beat_timer.setTimerType(Qt.TimerType.PreciseTimer)
    beat_timer.timeout.connect(on_beat)
    beat_timer.start(HEARTBEAT_MS)
    keep.append(beat_timer)
    line(
        "config",
        f"checked={checked} others={others} dw={dw} dh={dh} bits={bits} "
        f"expect_freed={expect_freed} negative={negative}",
    )
    models = run(session, f'open "{store}" format ngff')  # noqa: F821
    m = models[0]
    series = [s for s in (m.map_series if isinstance(m, MultiChannelSeries) else [m])]
    n0 = len(draws)
    pump(lambda: len(draws) > n0 and draws[-1]["ok"], "first image")
    if timeline is not None:
        timeline.install()
    calibrate()
    phase[0] = "step"
    n0 = len(draws)
    apply_step(1)
    calibrate()
    pump(lambda: len(draws) > n0 and draws[-1]["ok"], "draw at step 1")
    line("play_level", requested_level[0])
    summary["play_level"] = requested_level[0]
    slider, auto = the_slider()
    summary["slider_auto"] = auto
    phase[0] = "scrub"
    mw = session.ui.main_window  # noqa: F821

    for t in checked + others:
        show(slider, t, "show")
    before = snapshot(slider, "before")
    for t in others:
        show(slider, t, "hide")
    t1 = time.perf_counter()
    try:  # the prefetcher builds the textures ahead of the shown one while idle
        pump(lambda: all(textured(t) for t in checked), "checked time points textured", timeout=15)
    except TimeoutError:
        pass
    summary["wait_textured_s"] = round(time.perf_counter() - t1, 2)
    tex_before = {t: textured(t) for t in checked}
    pf = live_prefetcher()
    summary["textured_set_before"] = [t for t in range(len(series[0].maps)) if textured(t)]
    summary["gpu_frames"] = getattr(pf, "_gpu_frames", None)
    line(
        "textured_set_before",
        f"{summary['textured_set_before']} gpu_frames={summary['gpu_frames']}",
    )
    line("textured_before_resize", tex_before)

    w, h = window_size(mw)
    mw.resize(w + dw, h + dh)
    tex_call = {
        t: textured(t) for t in checked
    }  # no pump: a guard that wraps mw.resize frees them here
    line("textured_after_call", tex_call)
    sit(1.5)
    grown = window_size(mw)
    mw.resize(w, h)
    sit(1.5)
    restored = window_size(mw)
    tex_after = {t: textured(t) for t in checked}
    line("textured_after_resize", tex_after)
    line("window", f"{[w, h]} -> {grown} -> {restored}")
    after = snapshot(slider, "after")

    ref = None
    if recover_ref:
        with open(recover_ref) as f:
            ref = json.load(f)["records"]
    records = {}
    failing = []  # (t, c, which), in the order of the checks
    for i, t in enumerate(checked):
        nxt = checked[(i + 1) % len(checked)]
        for c in range(len(series)):
            rb0, bk0 = before[(t, c)]
            rb1, bk1 = after[(t, c)]
            if negative:  # the block of the next checked time point instead of its own
                bk0, bk1 = before[(nxt, c)][1], after[(nxt, c)][1]
            skipped = {rb0, rb1, bk0, bk1} & {"skip", "notexture"}
            rec = {
                "digest_before": rb0,
                "digest_after": rb1,
                "equal_block_before": None if skipped else rb0 == bk0,
                "equal_block_after": None if skipped else rb1 == bk1,
                "equal_before_after": None if skipped else rb0 == rb1,
            }
            if skipped:
                rec["skipped"] = sorted(skipped)
            if ref is not None:
                want = ref.get(f"t{t}c{c}", {}).get("digest_before")
                rec["equal_ref"] = want is not None and rb0 == want and rb1 == want
            records[f"t{t}c{c}"] = rec
            for which in (
                "equal_block_before",
                "equal_block_after",
                "equal_before_after",
                "equal_ref",
            ):
                if which in rec and rec[which] is not True:
                    failing.append((t, c, "skip" if skipped else which))
    if expect_freed:
        for t in checked:
            if not tex_before[t]:
                failing.append((t, None, "not_textured_before_resize"))
            if tex_call[t]:
                failing.append((t, None, "still_textured_after_call"))
    summary.update(
        {
            "records": records,
            "textured_before_resize": tex_before,
            "textured_after_call": tex_call,
            "textured_after_resize": tex_after,
            "window_before": [w, h],
            "window_grown": grown,
            "window_after": restored,
            "failing": failing,
        }
    )
    if failing:
        report(f"RECOVER differ {failing[0]}")
        return 1
    report("RECOVER equal")
    return 0


try:
    exit_code = main()
except SystemExit as e:
    report(f"RECOVER error {e}")
    exit_code = 1
except BaseException as e:
    report(f"RECOVER error {type(e).__name__}: {e}")
    report(traceback.format_exc())
    exit_code = 1
summary["exit_code"] = exit_code
line("result", "OK" if exit_code == 0 else "FAIL")
summary["lines"] = lines
summary["draws_n"] = len(draws)
summary["gl_errors"] = [list(e) for e in gl_errors]
if timeline is not None:
    try:
        timeline.finish()
    except BaseException as e:
        report(f"TIMELINE error {e!r}")
if recover_out:
    try:
        with open(recover_out, "w") as f:
            json.dump(summary, f, indent=1, default=str)
        report(f"PLAYBACK json {recover_out}")
    except Exception as e:
        report(f"PLAYBACK error writing {recover_out}: {e!r}")
sys.__stdout__.flush()
os._exit(exit_code)
