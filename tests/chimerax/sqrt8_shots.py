"""Screenshots of two versions of the bundle, for judging the 8-bit mapping side by side.

Run with a display (see run_gui.sh), once per install (the baseline and the one under test), with the
same environment:
  NGFF_SHOTS_STORE=<store> NGFF_SHOTS_OUT=<dir> NGFF_SHOTS_TAG=<base|sqrt8> [NGFF_SHOTS_T=0,50] \\
  tests/chimerax/run_gui.sh --exit --script tests/chimerax/sqrt8_shots.py
Opens the store with its default levels (8-bit display), both channels at step 1 (full resolution),
shows each time point of NGFF_SHOTS_T and saves <dir>/<tag>-t<t>.png at 1920x1080, then, for each
channel alone, <dir>/<tag>-t<t>-c<c>.png. The camera is the one look.py uses (the view right after
open, looking down z), the same for every version. Prints the log line that names the mapping and the
image levels of each channel as SHOTS lines.
"""

import os
import sys

from chimerax.core.commands import run
from chimerax.map.volume import MultiChannelSeries
from chimerax.map_series.play import Play_Series

store = os.environ["NGFF_SHOTS_STORE"]
out = os.environ["NGFF_SHOTS_OUT"]
tag = os.environ.get("NGFF_SHOTS_TAG", "shot")
times = [int(t) for t in os.environ.get("NGFF_SHOTS_T", "0,50").split(",")]
os.makedirs(out, exist_ok=True)


def say(text):
    print(f"SHOTS {text}")
    sys.__stdout__.write(f"SHOTS {text}\n")
    sys.__stdout__.flush()


def settle():
    for _ in range(3):
        run(session, "wait 1")


run(session, "windowsize 1920 1080")
run(session, "set bgColor black")
m = run(session, f"open {store} format ngff")[0]
series = m.map_series if isinstance(m, MultiChannelSeries) else [m]
run(session, f"volume {' '.join('#' + s.maps[0].id_string for s in series)} step 1")
run(session, "view orient")
run(session, "turn x 180")
run(session, "view")
say(f"windowsize {tuple(session.main_view.window_size)}")
player = Play_Series(series, session)
for t in times:
    player.change_time(t)
    settle()
    maps = [s.maps[t] for s in series]
    for c, v in enumerate(maps):
        say(
            f"t={t} c={c} {v.name}: levels {[tuple(round(x, 3) for x in lv) for lv in v.image_levels]} "
            f"colors {[tuple(round(x, 3) for x in col) for col in v.image_colors[:1]]} "
            f"dtype {v.data.value_type}"
        )
    run(session, f"save {out}/{tag}-t{t}.png width 1920 height 1080 supersample 3")
    say(f"saved {tag}-t{t}.png")
    for c in range(len(maps)):  # each channel alone
        for k, v in enumerate(maps):
            v.display = k == c
        settle()
        run(session, f"save {out}/{tag}-t{t}-c{c}.png width 1920 height 1080 supersample 3")
        say(f"saved {tag}-t{t}-c{c}.png")
    for v in maps:
        v.display = True
run(session, "close session")
os._exit(0)
