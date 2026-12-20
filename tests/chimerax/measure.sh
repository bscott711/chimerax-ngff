#!/bin/sh
# One measured GUI run of playback.py, scrub.py or resize_recover.py, the same way every time, with its raw files kept.
#
#   NGFF_PLAYBACK_STORE=<store> NGFF_ISO=<isolated install dir> [NGFF_LOCK_DIR=<dir>] \
#     tests/chimerax/measure.sh <case> <out-dir>
#   python3 -I tests/chimerax/summarize.py <out-dir>/<case>.json [--check KEY<=VALUE ...]
#
# Environment:
#   NGFF_PLAYBACK_STORE  the store (required)
#   NGFF_ISO             the isolated ChimeraX install (required): a folder holding home/ and xdg/{data,config,
#                        cache,state}/ that the bundle under test was installed into with `devel install`
#                        (never the real ~/.local/share/ChimeraX); the run uses it as HOME and XDG_*
#   NGFF_LOCK_DIR        folder holding nfs.lock and gpu.lock: both are held for the evict and the run (taken
#                        together, polling, so two runs that want them cannot deadlock); skipped when unset
#   NGFF_GUI_GL          default dcv (the DCV desktop, real GPU); software for development without timing
#   ARGUS_CHIMERAX       ChimeraX binary (default: ~/software/chimerax/usr/bin/chimerax-daily)
#   NGFF_FIRST_LAUNCH    1: delete the isolated HOME's saved window size file (ui-1) first, as on a first launch
#   NGFF_RESIZE_AT_S, NGFF_RESIZE_DW, NGFF_RESIZE_DH
#                        a scripted main-window resize at that second of the run, grown by DW x DH pixels
#                        (handled by timeline.py; they pass through)
#   NGFF_FREEZE_STACKS   non-empty: run watchdog.py beside the GUI run, which dumps the stacks of a frozen run.
#                        1 means <out-dir>/<case>.stacks.txt; any other value is the path to use
#   anything else        passes through and wins over the case's defaults: NGFF_PLAYBACK_*, NGFF_SCRUB_*,
#                        CHIMERAX_NGFF_*, NGFF_TIMELINE_*
# The saved window size file $NGFF_ISO/xdg/config/ChimeraX/ui-1 is controlled so that runs do not freeze by chance
# (a HOME without it gets one Qt-forced main-window resize per run, which freezes a run with many textures resident
# for 33-49 s): NGFF_FIRST_LAUNCH=1 removes it; otherwise it is pinned to last_window_size = (986, 647) when absent
# or when NGFF_RESIZE_AT_S is set (the previous scripted run saved its grown size at exit); otherwise kept as it is.
# env.txt records the outcome as ui1=<removed|pinned|kept> <its last_window_size line>.
# Cases (store: 100 time points, level 0 = step 1; "cold" = page cache of levels 0-2, t 0-99 evicted first):
#   cold100         cold, step 1, 100 frames at 20/s, Play at once, 2 passes
#   cold100-settle  cold100 with 14 passes (so a progressive pass can settle)
#   warm20          step 1, 20-frame loop, 2 passes, no evict (the store page-cached by an earlier run)
#   warm100         step 1, 100 frames, no evict (page-cached by an earlier run)
#   l1cold100       step 2 (level 1), level 1 evicted, 100 frames
#   mixed           channel steps 1,2, 20 frames
#   bits16          CHIMERAX_NGFF_DISPLAY_BITS=16, 20 frames
#   gpu2            CHIMERAX_NGFF_GPU_GB=2, 20 frames
#   scrub-resident  scrub.py resident     scrub-cold  scrub.py cold (evicted)     scrub-cap  scrub.py cap, cache 40 GB
#   scrub-resize    scrub-resident with a scripted main-window resize at 30 s (NGFF_RESIZE_AT_S)
#   scrub-first-launch  scrub-resident with NGFF_FIRST_LAUNCH=1 (no ui-1)
#   resize-recover  resize_recover.py: the textures of time points shown after a main-window resize equal their block
#                   (NGFF_RECOVER_NEG=1, NGFF_RECOVER_EXPECT_FREED=1, NGFF_RECOVER_REF=<json>: see the script)
#   cap70-replay3   cache 70 GB, 100 frames, 3 passes, no evict
#   wait25          cold, step 1, 100 frames, 25 s idle before Play
# Writes <out-dir>/<case>.{json,timeline.json,out,env.txt,host.txt,evict.txt}, and with NGFF_FREEZE_STACKS
# <case>.stacks.txt* (the stack dumps) and <case>.watchdog.out; host.txt has uptime and free -g
# before the run (after the locks were taken, before the evict) and the exit code after. The exit code of the
# script is the run's; the files are kept whatever it is.
set -eu

case_name=${1:-}
out=${2:-}
if [ -z "$case_name" ] || [ -z "$out" ]; then
    sed -n '2,6p' "$0" >&2
    exit 2
fi
: "${NGFF_PLAYBACK_STORE:?set NGFF_PLAYBACK_STORE to the store}"
: "${NGFF_ISO:?set NGFF_ISO to the isolated install folder}"
here=$(cd "$(dirname "$0")" && pwd)
real_home=$HOME
mkdir -p "$out"
out=$(cd "$out" && pwd)
iso=$(cd "$NGFF_ISO" && pwd)

# defaults of the case, then of every case; the caller's environment wins
default() { eval "export $1=\${$1:-$2}"; }
script=playback.py
evict_levels=""
case "$case_name" in
    cold100) evict_levels="0 1 2" ;;
    cold100-settle) evict_levels="0 1 2"; default NGFF_PLAYBACK_PASSES 14 ;;
    warm20) default NGFF_PLAYBACK_FRAMES 20 ;;
    warm100) ;;
    l1cold100) evict_levels="1"; default NGFF_PLAYBACK_STEP 2 ;;
    mixed) default NGFF_PLAYBACK_FRAMES 20; default NGFF_PLAYBACK_CHANNEL_STEPS 1,2 ;;
    bits16) default NGFF_PLAYBACK_FRAMES 20; default CHIMERAX_NGFF_DISPLAY_BITS 16 ;;
    gpu2) default NGFF_PLAYBACK_FRAMES 20; default CHIMERAX_NGFF_GPU_GB 2 ;;
    scrub-resident) script=scrub.py; default NGFF_SCRUB_MODE resident; default NGFF_PLAYBACK_PROFILE 1 ;;
    scrub-cold) script=scrub.py; evict_levels="0 1 2"; default NGFF_SCRUB_MODE cold; default NGFF_PLAYBACK_PROFILE 1 ;;
    scrub-cap) script=scrub.py; default NGFF_SCRUB_MODE cap; default CHIMERAX_NGFF_PREFETCH_GB 40
        default NGFF_PLAYBACK_PROFILE 1 ;;
    scrub-resize) script=scrub.py; default NGFF_SCRUB_MODE resident; default NGFF_PLAYBACK_PROFILE 1
        default NGFF_RESIZE_AT_S 30 ;;
    scrub-first-launch) script=scrub.py; default NGFF_SCRUB_MODE resident; default NGFF_PLAYBACK_PROFILE 1
        default NGFF_FIRST_LAUNCH 1 ;;
    resize-recover) script=resize_recover.py ;;
    cap70-replay3) default CHIMERAX_NGFF_PREFETCH_GB 70; default NGFF_PLAYBACK_PASSES 3 ;;
    wait25) evict_levels="0 1 2"; default NGFF_PLAYBACK_WAIT 25 ;;
    *) echo "measure.sh: unknown case $case_name" >&2; exit 2 ;;
esac
default NGFF_PLAYBACK_FPS 20
default NGFF_PLAYBACK_PASSES 2
default NGFF_PLAYBACK_START 0
default NGFF_PLAYBACK_WAIT 0
default NGFF_PLAYBACK_STEP 1
default NGFF_PLAYBACK_FRAMES 100
export NGFF_PLAYBACK_OUT="$out/$case_name.json" NGFF_SCRUB_OUT="$out/$case_name.json"
export NGFF_TIMELINE="$out/$case_name.timeline.json"
export HOME="$iso/home" XDG_DATA_HOME="$iso/xdg/data" XDG_CONFIG_HOME="$iso/xdg/config"
export XDG_CACHE_HOME="$iso/xdg/cache" XDG_STATE_HOME="$iso/xdg/state"
export NGFF_GUI_HOME="$iso/home" NGFF_GUI_GL="${NGFF_GUI_GL:-dcv}"
export NGFF_SYSROOT="${NGFF_SYSROOT:-$real_home/opt/naparym-live/current/sysroot}"
export ARGUS_CHIMERAX="${ARGUS_CHIMERAX:-$real_home/software/chimerax/usr/bin/chimerax-daily}"
if [ -d "$real_home/opt/argus-desktop/lib" ]; then
    export LD_LIBRARY_PATH="$real_home/opt/argus-desktop/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
[ -d "$HOME" ] || { echo "measure.sh: $iso has no home/ (is it the isolated install?)" >&2; exit 2; }

# The saved window size file: removed, pinned or kept (see the header).
ui1="$iso/xdg/config/ChimeraX/ui-1"
if [ "${NGFF_FIRST_LAUNCH:-}" = 1 ]; then
    rm -f "$ui1"
    ui1_action=removed
elif [ ! -e "$ui1" ] || [ -n "${NGFF_RESIZE_AT_S:-}" ]; then
    mkdir -p "$(dirname "$ui1")"
    printf '[DEFAULT]\nlast_window_size = (986, 647)\n' > "$ui1"
    ui1_action=pinned
else
    ui1_action=kept
fi
ui1_size=$(grep '^last_window_size' "$ui1" 2>/dev/null || true)

# The freeze watchdog: 1 means the default path; ChimeraX sees the path through the exported variable.
if [ -n "${NGFF_FREEZE_STACKS:-}" ]; then
    [ "$NGFF_FREEZE_STACKS" != 1 ] || NGFF_FREEZE_STACKS="$out/$case_name.stacks.txt"
    export NGFF_FREEZE_STACKS
    rm -f "$NGFF_FREEZE_STACKS.beat" "$NGFF_FREEZE_STACKS.stop"
fi

{
    echo "case=$case_name script=$script"
    echo "date=$(date -Is)"
    echo "evict_levels=${evict_levels:-none}"
    echo "ui1=$ui1_action ${ui1_size:-none}"
    env | grep -E '^(NGFF_|CHIMERAX_NGFF|ARGUS_)' | grep -v -E '^NGFF_PLAYBACK_STORE=' | sort
} > "$out/$case_name.env.txt"

# Both locks or neither, taken without blocking on one while holding the other.
if [ -n "${NGFF_LOCK_DIR:-}" ]; then
    mkdir -p "$NGFF_LOCK_DIR"
    exec 8>"$NGFF_LOCK_DIR/nfs.lock" 9>"$NGFF_LOCK_DIR/gpu.lock"
    waited=$(date +%s)
    while :; do
        if flock -n 8; then
            if flock -n 9; then
                break
            fi
            flock -u 8
        fi
        sleep 2
    done
    echo "LOCKED waited $(($(date +%s) - waited)) s at $(date +%T)" >&2
fi

{
    echo "--- before the run $(date -Is)"
    uptime
    free -g
    nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv,noheader 2>&1 || true
} > "$out/$case_name.host.txt"

: > "$out/$case_name.evict.txt"
for lv in $evict_levels; do
    python3 -I "$here/evict.py" "$NGFF_PLAYBACK_STORE" --level "$lv" --t 0-99 >> "$out/$case_name.evict.txt" 2>&1
done

wd_pid=""
if [ -n "${NGFF_FREEZE_STACKS:-}" ]; then
    python3 -I "$here/watchdog.py" "$NGFF_FREEZE_STACKS" > "$out/$case_name.watchdog.out" 2>&1 8>&- 9>&- &
    wd_pid=$!
fi
rc=0
sh "$here/run_gui.sh" --exit --script "$here/$script" > "$out/$case_name.out" 2>&1 8>&- 9>&- || rc=$?
if [ -n "$wd_pid" ]; then
    touch "$NGFF_FREEZE_STACKS.stop"
    wait "$wd_pid" || true
fi
{
    echo "--- after $(date -Is) rc=$rc"
    uptime
    free -g
} >> "$out/$case_name.host.txt"
exit "$rc"
