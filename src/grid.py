"""ChimeraX GridData for OME-Zarr images, modelled on chimerax.map_data.ims.ims_grid."""

import math
import threading
import time

import numpy as np
from chimerax.map_data import GridData
from opym.display import eight_bit_ok, sqrt_vmax_for

from . import trace as _trace
from .ngff import sqrt_codes
from .store import _POOL, lut_into

# Largest block (voxels) that read_matrix reads as 16-bit and converts whole; see read_matrix.
_WHOLE_BLOCK_VOXELS = 16 * 2**20


def _block_voxels(ijk_size, ijk_step):
    """Voxels of a block: each axis has 1 + (size - 1) // step values (as ngff.Image.read_block)."""
    return math.prod(1 + (int(n) - 1) // int(st) for n, st in zip(ijk_size, ijk_step, strict=True))


class NGFFGrid(GridData):
    """One (time point, channel, level) of an ngff.Image."""

    def __init__(self, image, level, t, c, name, rgba, vmax=None):
        self.image = image
        self.level = level
        self.t = t
        self.c = c
        self.vmax = vmax  # None: values as stored; else shown as uint8 sqrt codes (opym.display.sqrt_lut(vmax))
        lev = image.levels[level]
        # volume_from_grid_data reuses an open grid with the same (path, grid_id),
        # so every (level, t, c) needs its own id.
        value_type = image.value_type if vmax is None else np.dtype(np.uint8)
        GridData.__init__(self, image.level_size(level), value_type=value_type,
                          origin=image.level_origin(level, c), step=image.level_step(level),
                          name=name, path=image.root, file_type="ngff",
                          grid_id=f"{lev.path} t={t} c={c}", default_color=rgba)

    def read_matrix(self, ijk_origin, ijk_size, ijk_step, progress):
        """The block ChimeraX asks for, as stored or (with a vmax) as uint8 sqrt codes.

        A small block shown as 8-bit is read as 16-bit and converted once, a lookup over z slabs
        (as opym.display.to_8bit_sqrt does it whole): a block of default-step size is a few
        planes per chunk, and converting each of those small pieces inside the read workers
        cost more than one conversion of the block (measured on frame steps of an S3 store).
        A big block is converted chunk by chunk into the result (read_block vmax=), so the
        16-bit block, nearly a gigabyte at full resolution, is never held. The bytes are the
        same either way.

        Every call is counted in trace.COUNTS (sync_n, sync_s, and sync_main_n on the main thread):
        the prefetcher reads through read_ahead, so these are the reads ChimeraX itself does.
        """
        t0 = time.perf_counter()
        m = None
        try:
            if self.vmax is not None and _block_voxels(ijk_size, ijk_step) <= _WHOLE_BLOCK_VOXELS:
                m = self.image.read_block(self.level, self.t, self.c, ijk_origin, ijk_size,
                                          ijk_step)
                m = _codes(m, sqrt_codes(self.vmax))
            else:
                m = self.image.read_block(self.level, self.t, self.c, ijk_origin, ijk_size,
                                          ijk_step, vmax=self.vmax)
            return m
        finally:
            dt = time.perf_counter() - t0
            main = threading.current_thread() is threading.main_thread()
            counts = _trace.COUNTS
            counts.sync_n += 1
            counts.sync_s += dt
            if main:
                counts.sync_main_n += 1
            tr = _trace.active
            if tr is not None:
                tr.event("sync_read", c=self.c, t=self.t, level=self.level,
                         size=[int(n) for n in ijk_size], step=[int(n) for n in ijk_step],
                         ms=round(1000 * dt, 3), main=main,
                         dec_bytes=None if m is None else int(getattr(m, "nbytes", 0)))

    def read_ahead(self, ijk_origin, ijk_size, ijk_step, out=None, extra=None):
        """(matrix, any_data) for the prefetcher, read on its own threads.

        any_data is False when none of the chunks the block touches is in the store: the
        time point has not been written yet (a live acquisition), so the block of fill
        values must not be cached. Chunks missing among others are normal (all-zero chunks
        are not written) and give fill values, as they do when ChimeraX reads.

        out, a C-contiguous array of the block's shape and dtype (uint8 when the grid shows
        16-bit data as 8-bit), is filled and returned instead of a new array, so the
        memory of a block that is no longer wanted can be reused. When shown as 8-bit the
        chunks are converted straight into the block: the 16-bit block is never held.

        extra, a dict, gets the read's report (ZarrArray.read: "chunks", "missing", "bytes") for
        the trace; the return value is the same with or without it.
        """
        report = {}
        m = self.image.read_block(self.level, self.t, self.c, ijk_origin, ijk_size, ijk_step,
                                  background=True, report=report, vmax=self.vmax, out=out)
        if extra is not None:
            extra.update(report)
        return m, report.get("missing", 0) < report.get("chunks", 1)


def _codes(m, lut):
    """uint8 lut[m] of an unsigned 16-bit block, split over z slabs on the read pool (numpy
    releases the GIL on slabs this big), so a full-resolution block takes tens of milliseconds."""
    out = np.empty(m.shape, np.uint8)
    n = m.shape[0]
    slabs = [slice(i, min(i + 16, n)) for i in range(0, n, 16)]

    def one(sl):
        lut_into(m[sl], out[sl], lut)

    if len(slabs) == 1:
        one(slabs[0])
    else:
        list(_POOL.map(one, slabs))
    return out


def rendering_options(image, projection="mip", gpu_colormap=True):
    """Initial rendering options for the volumes of an image (GridData.initial_rendering_options).

    projection "mip" shows a maximum-intensity projection (channels are then drawn one over
    the other with a max blend, the usual fluorescence overlay); "blend" is ChimeraX's own
    blended image. Both use 3-D textures (ChimeraX would otherwise pick its projection from
    the single plane it shows while opening, before show_full_region widens it).
    gpu_colormap colours on the GPU: the 16-bit data is uploaded as it is and mapped through
    a 1-D colour table, instead of colouring every plane on the CPU into an RGBA texture.
    """
    options = {"colormap_on_gpu": bool(gpu_colormap)}
    if min(image.level_size(0)) >= 8:
        options["projection_mode"] = "3d"
    if projection == "mip":
        options["maximum_intensity_projection"] = True
    elif gpu_colormap:
        options["blend_on_gpu"] = True
    return options


def image_grids(image, levels="auto", projection="mip", gpu_colormap=True, bits=16):
    """Grids for every (t, c) of an image, each wrapping its subsample levels.

    Every grid gets initial_image_thresholds, so ChimeraX never reads a hidden frame
    just to choose its levels (in scripts it would otherwise read all of them while
    opening). levels="auto" uses a linear ramp from the background to the maximum of time
    point 0 at the coarsest level; "omero" uses the channel's OMERO window where there is
    one. projection and gpu_colormap are described at rendering_options(). bits=8 shows
    unsigned 16-bit data as uint8 sqrt codes (opym.display.sqrt_lut with a per-channel vmax, the
    live viewers' encoding): half the memory, half the bytes to the GPU, and image levels
    in code space that square the code back (sqrt_levels), so the picture is the linear ramp
    of counts; the vmaxes are in image.display_vmax.
    Returns (grids, warnings).
    """
    from chimerax.map_data.subsample import SubsampledGrid

    sublevels = image.subsample_levels()
    coarsest = sublevels[-1] if sublevels else (0, (1, 1, 1))
    eight = bits == 8 and eight_bit_ok(image.levels[0].array.dtype)
    thresholds = []
    vmaxes = [None] * image.nc
    for c, ch in enumerate(image.channels):
        block = _stats_block(image, coarsest[0], c) if eight else None
        if block is not None:
            vmaxes[c] = sqrt_vmax_for(block)
        if levels == "omero" and ch.window is not None:
            start, end = ch.window
            thresholds.append(((start, 0.0), (end, 1.0)))
        else:
            thresholds.append(auto_image_levels(image, coarsest[0], c, block))
    if eight:
        thresholds = [sqrt_levels(th, vm) for th, vm in zip(thresholds, vmaxes, strict=True)]
    image.display_vmax = vmaxes

    options = rendering_options(image, projection, gpu_colormap)
    nt, nc = image.nt, image.nc
    grids = []
    for t in range(nt):
        for c in range(nc):
            ch = image.channels[c]
            name = ch.label or image.name
            g = NGFFGrid(image, 0, t, c, name, ch.rgba, vmaxes[c])
            if sublevels:
                g = SubsampledGrid(g)
                for k, cell in sublevels:
                    g.add_subsamples(NGFFGrid(image, k, t, c, name, ch.rgba, vmaxes[c]), cell)
            if nt > 1:
                g.series_index = t
            if nc > 1:
                g.channel = c
            g.initial_style = "image"
            g.initial_image_thresholds = thresholds[c]
            g.initial_rendering_options = options
            grids.append(g)
    return grids, list(image.warnings)


# Voxel budget for the statistics read when the coarsest level is large: ChimeraX's
# default image voxel limit (16 Mvoxels).
_STATS_VOXELS = 16 * 2**20


def _stats_block(image, k, c):
    """Time point 0 of channel c at level k, read at the power-of-two step that keeps it under
    _STATS_VOXELS: what the automatic image levels and the sqrt codes' vmax are taken from."""
    size = image.level_size(k)
    step = 1
    while math.prod(-(-n // step) for n in size) > _STATS_VOXELS:
        step *= 2
    return image.read_block(k, 0, c, (0, 0, 0), size, (step, step, step))


def sqrt_levels(nodes, vmax, n=16):
    """Image levels in counts (value, brightness nodes, as auto_image_levels gives) as n nodes in
    the space of the sqrt codes (opym.display.sqrt_lut(vmax)) that show the same linear ramp.

    The codes are uniform from 255 * sqrt(lo / vmax) to 255 * sqrt(min(hi, vmax) / vmax), lo and hi
    the first and last node, and a code c has the brightness of the count (c / 255) ** 2 * vmax on
    the ramp: b * (count - lo) / (hi - lo), clipped to [0, b] (b the last node's brightness).
    The volume viewer takes few nodes, so the curve that squares the code back is a polyline, not
    the 256 entries of a table; 16 follow it within 0.2% of full scale at 256 codes.
    """
    (lo, b0), (hi, b1) = nodes[0], nodes[-1]
    lo, hi, vmax = float(lo), float(hi), float(vmax)
    if not hi > lo:
        hi = lo + 1.0
    c_lo = 255 * math.sqrt(min(max(lo, 0.0), vmax) / vmax)
    c_hi = 255 * math.sqrt(min(hi, vmax) / vmax)
    if not c_hi > c_lo:
        c_hi = c_lo + 1.0
    codes = np.linspace(c_lo, c_hi, n)
    frac = np.clip(((codes / 255) ** 2 * vmax - lo) / (hi - lo), 0.0, 1.0)
    return tuple((float(c), float(b0 + (b1 - b0) * f)) for c, f in zip(codes, frac, strict=True))


def auto_image_levels(image, k, c, block=None):
    """ChimeraX's initial image levels (Volume.initial_image_levels) for channel c.

    Computed from time point 0 of level k, read at the power-of-two step that keeps it
    under 16 Mvoxels: the 10th percentile (background) is black and the maximum is full
    brightness, joined by a straight line. ChimeraX's own rule bends the curve through the
    99th percentile at 0.8; a single linear ramp keeps brightness proportional to intensity.
    One deviation from ChimeraX: constant data (an empty store) is shown dark, where its
    rule puts the single value at full brightness and draws a solid white block.

    block, the data to take them from (_stats_block of the same k and c), is read when None.
    """
    from chimerax.map_data import MatrixValueStatistics

    m = _stats_block(image, k, c) if block is None else block
    ms = MatrixValueStatistics([m])
    vlow, vmax = ms.rank_data_value(0.10), ms.maximum
    if ms.minimum >= vmax:
        return ((vmax, 0.0), (vmax + 1.0, 1.0))
    if not vlow < vmax:
        vlow = ms.minimum
    return ((vlow, 0.0), (vmax, 1.0))


def show_full_region(volumes):
    """Show the whole volume where ChimeraX chose a single plane, if a subsample level serves it.

    ChimeraX shows only the middle z plane of maps over 256 Mvoxels, because reading
    them whole at a coarse step is slow. With multiscale levels it is cheap: the
    voxel-limit step is read from a coarser level.
    """
    from chimerax.map.volume import faces_per_axis, ijk_step_for_voxel_limit
    from chimerax.map_data.subsample import SubsampledGrid

    for v in volumes:
        d = v.data
        ijk_min, ijk_max, _ = v.region
        if not isinstance(d, SubsampledGrid) or d.size[2] == 1 or ijk_min[2] != ijk_max[2]:
            continue
        ro = v.rendering_options
        full_max = tuple(s - 1 for s in d.size)
        step = ijk_step_for_voxel_limit((0, 0, 0), full_max, (1, 1, 1),
                                        faces_per_axis(True, ro.image_mode),
                                        ro.limit_voxel_count, ro.voxel_limit)
        if tuple(d.choose_subsampling(step)[0]) == (1, 1, 1):
            continue  # would read full resolution at a coarse step: keep the plane
        v.new_region((0, 0, 0), full_max, step, adjust_step=False)
        refresh_projection(v)


def refresh_projection(volume):
    """Make an image that was set up on a single plane use a 3-D texture now that the region is whole.

    Image3d picks 2-D plane textures or one 3-D texture from the region it was given when it was
    set up, and takes a new region or new options only when the volume updates its settings. A
    volume that opened on the middle plane and was then widened therefore kept 2-D planes, which draw
    a maximum-intensity projection about a tenth as bright as the 3-D texture does, until the first
    edit of the levels (ChimeraX's volume command) updated its settings.
    """
    im = getattr(volume, "_image", None)
    if im is None:
        return  # not built yet: it will see the whole region
    try:
        im.update_settings()  # options and region, as the volume command does
        im._remove_all_drawings()  # drawings made for the old texture kind
        im.redraw_needed()
    except AttributeError:
        pass  # a ChimeraX whose image internals differ: the first edit of the levels still fixes it
