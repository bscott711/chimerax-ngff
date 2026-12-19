"""Fidelity of the 8-bit sqrt display: what the sqrt codes collapse to 0 or clip, over a whole store.

Run with ChimeraX's Python, no display needed:
  NGFF_FIDELITY_STORE=<store> chimerax --nogui --exit --script tests/chimerax/fidelity.py
(NGFF_FIDELITY_T=0-99 limits the time points: N, A-B or a comma list; default all.)

For every time point and channel it reads the uint16 block of level 0 with the bundle's reader
(Image.read_block, uncached) and counts, from the block's histogram,
  collapsed: voxels with a count v > 0 whose sqrt code lut[v] is 0 (a signal shown as black),
  clipped:   voxels with v > vmax (shown at the top code, whatever their count),
with the vmax the bundle itself chose (image_grids with bits=8: opym.display.sqrt_vmax_for of the
channel's coarsest level at t=0). On t in {0, 50, 99} the same counts under the old linear8 rule
(v >> shift with the shift opym.display.display_shift gives for the top of the default ramp, clipped
to 255) are printed for the record. Prints one row per (t, c) and the totals; exit status 1 if
either sqrt total is not 0. The reads are cold only if the caller evicted the files first
(tests/chimerax/evict.py); the task wraps both in the NFS lock.
"""

import os
import sys
import time

import numpy as np

try:
    from chimerax.ngff.grid import _stats_block, auto_image_levels, image_grids
    from chimerax.ngff.ngff import open_image
except ImportError:  # the portable tests' alias, outside ChimeraX no grid module
    print("needs ChimeraX's Python (chimerax.ngff, chimerax.map_data)", file=sys.stderr)
    raise
from opym.display import display_shift, sqrt_lut

STORE = os.environ.get(
    "NGFF_FIDELITY_STORE",
    "/mmfs1/scratch/jacks.local/microscopy/20261105-SVO-memNG_mSc2xFYVE-FLM-STIM-Macropinocytosis/"
    "memNG_mSc2xFYVE-FLM-STIM-Macropinocytosis_006/viewer/"
    "memNG_mSc2xFYVE-FLM-STIM-Macropinocytosis_006_dsr.ome.zarr",
)
LINEAR_AT = (0, 50, 99)
SLAB = 16  # z planes per histogram step (bincount casts to 8 bytes a voxel)


def parse_times(text, nt):
    if not text:
        return list(range(nt))
    times = []
    for part in text.split(","):
        if "-" in part:
            a, b = part.split("-", 1)
            times.extend(range(int(a), int(b) + 1))
        else:
            times.append(int(part))
    return [t for t in times if 0 <= t < nt]


def histogram(m):
    """Counts of each uint16 value in m, a slab of planes at a time."""
    hist = np.zeros(65536, np.int64)
    for z in range(0, m.shape[0], SLAB):
        hist += np.bincount(m[z : z + SLAB].ravel(), minlength=65536)
    return hist


def main():
    image = open_image(STORE)
    grids, _ = image_grids(image, bits=8)  # the bundle's own choice of vmax per channel
    vmax = list(image.display_vmax)
    sublevels = image.subsample_levels()
    coarsest = sublevels[-1][0] if sublevels else 0
    luts = [sqrt_lut(v) for v in vmax]
    # the old rule's shift: the top of the default ramp (maximum of t=0 at the coarsest level)
    shifts = [
        display_shift(
            auto_image_levels(image, coarsest, c, _stats_block(image, coarsest, c))[-1][0]
        )
        for c in range(image.nc)
    ]
    times = parse_times(os.environ.get("NGFF_FIDELITY_T", ""), image.nt)
    print(f"store {STORE}")
    print(
        f"t {image.nt}, c {image.nc}, level 0 {image.level_size(0)} (x, y, z), "
        f"coarsest level {coarsest}"
    )
    print(f"vmax per channel {vmax}; old linear8 shift per channel {shifts}")
    print("t   c  vmax   voxels      nonzero     collapsed  clipped  | linear8 collapsed  clipped")
    total_collapsed = total_clipped = 0
    lin_collapsed = lin_clipped = 0
    values = np.arange(65536)
    t_start = time.perf_counter()
    for t in times:
        for c in range(image.nc):
            size = image.level_size(0)
            m = image.read_block(0, t, c, (0, 0, 0), size, (1, 1, 1), background=True)
            hist = histogram(m)
            nvox = int(m.size)
            del m
            lut = luts[c]
            collapsed = int(hist[(values > 0) & (lut == 0)].sum())
            clipped = int(hist[vmax[c] + 1 :].sum())
            nonzero = int(hist[1:].sum())
            total_collapsed += collapsed
            total_clipped += clipped
            old = ""
            if t in LINEAR_AT:
                sh = shifts[c]
                oc = int(hist[(values > 0) & ((values >> sh) == 0)].sum())
                ok = int(hist[256 << sh :].sum())
                lin_collapsed += oc
                lin_clipped += ok
                old = f"| {oc:>9d} {ok:>9d}"
            print(
                f"{t:<3d} {c}  {vmax[c]:<6d} {nvox:<11d} {nonzero:<11d} {collapsed:<9d} "
                f"{clipped:<8d} {old}",
                flush=True,
            )
    print(
        f"TOTAL over {len(times)} time points x {image.nc} channels at level 0: "
        f"collapsed {total_collapsed}, clipped {total_clipped}"
    )
    if any(t in LINEAR_AT for t in times):
        print(
            f"linear8 for the record (t in {sorted(set(LINEAR_AT) & set(times))}): "
            f"collapsed {lin_collapsed}, clipped {lin_clipped}"
        )
    print(f"elapsed {time.perf_counter() - t_start:.0f} s")
    return 0 if total_collapsed == 0 and total_clipped == 0 else 1


try:
    code = main()
except BaseException:  # --script would otherwise swallow it with exit status 0
    import traceback

    traceback.print_exc()
    code = 2
sys.stdout.flush()
os._exit(code)
