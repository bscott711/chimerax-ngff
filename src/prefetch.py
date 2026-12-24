"""Read time points ahead of the one on screen, so stepping and playing find them in memory.

ChimeraX reads a time point the first time it is shown. At full resolution that is
882 MB per channel, and the read, the histogram and the texture all wait on the user
interface thread. A Prefetcher watches which time point a series shows and, on its own
threads, reads the ones around it (ahead in the direction of travel first) and hands the
blocks to ChimeraX's data cache, where `Volume.matrix()` finds them. It also gives each
block's value histogram to the Volume Viewer, so that is not recomputed on the main thread.

All ChimeraX objects (the cache, volumes, the session) are touched on the main thread only;
workers just read and count, then queue the result for the next 'new frame'.
"""

import gc
import inspect
import os
import queue
import sys
import threading
import time
import weakref
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from chimerax.map_data.datacache import Data_Cache

from . import decodepool, resize_guard, schedule, upload
from . import trace as _trace
from .decodepool import PoolUnavailable

# Channel-frames being read at once. The decode threads are shared, so more reads in flight do not
# read bytes faster, but a block is only handed over when all its chunks are in: with few in flight
# and small blocks the mount is idle between them. So blocks under BIG_BLOCK_BYTES are read as many
# at a time as keep about IN_FLIGHT_BYTES of decoded data in flight (what four full-resolution
# blocks are), at least IN_FLIGHT and at most IN_FLIGHT_MAX: their Python code competes with the
# main thread for the GIL (with 24 in flight, drawing a frame took 0.4 s instead of 0.025 s).
IN_FLIGHT = 4
IN_FLIGHT_BYTES = 2 * 2**30
IN_FLIGHT_MAX = 8
BIG_BLOCK_BYTES = 256 * 2**20  # blocks this big are mostly I/O and decoding, not Python...
# ...so more of them can be read at once. The scratch mount saturates at about 8 file reads
# (about 2 time points a second of 2 channels at full resolution) and a block's chunks are read by
# a pool of threads, so a few blocks in flight already fill it; more only make the nearest time
# point wait for the later ones. Cold, playing 12 time points from the player: 2 in flight read
# 1.4 time points/s, 4 read 1.96, 8 read 1.87. Four is two time points of two channels at a time.
# CHIMERAX_NGFF_IN_FLIGHT_BIG overrides it.
IN_FLIGHT_BIG = 4
# The small blocks of each channel's own region (what `_state` needs beside the shown ones) are read
# in slots of their own, so the big reads do not hold them back: this many at once while the shown
# blocks are big. Shown blocks under BIG_BLOCK_BYTES (level 1 and up) cost about what an own block
# does (both are I/O latency): their own blocks get as many slots as the shown ones, or the own reads
# set the pace (level 1 cold first pass: 6.8 frames/s with 2 slots, 13.3 without own slots).
OWN_IN_FLIGHT = 2
POOL_THREADS = 20  # prefetch worker threads (at least IN_FLIGHT_MAX and IN_FLIGHT_BIG + 4)
# Reads of a local store decode in child processes (decodepool.py, decision D03) when there are at
# least DECODE_PROCS_MIN of them: the main thread then only copies each block, so many more can be
# in flight (min(procs, DECODE_IN_FLIGHT_*)) and the IN_FLIGHT_QUIET cap does not apply.
# CHIMERAX_NGFF_DECODE_PROCS sets the number; the pool is opt-in (unset: decode in this process,
# decision D09): it slowed replay after eviction and level-1 first passes in this run's measurements.
DECODE_PROCS_MIN = 4
DECODE_PROCS_MAX = 32
DECODE_IN_FLIGHT_BIG = 16
DECODE_IN_FLIGHT_SMALL = 16
IDLE_FRAMES = 24  # time points kept ready around the shown one until it starts moving
RESERVE_BYTES = 48 * 2**30  # the cache never takes memory below this much staying available
GPU_UNKNOWN_BYTES = 8 * 2**30  # texture budget where the free video memory cannot be read
GPU_RESERVE_BYTES = 24 * 2**30  # video memory left free for other programs (the decon server)
IDLE_S = 0.3  # nothing changing for this long: draw ahead
EMPTY_RETRY_S = 3.0  # how long before looking again for a time point not in the store yet
DEFAULT_FRACTION = 0.75  # of the memory available (plus what the cache holds already)
# Argus is shared: every DCV desktop and ChimeraX window draws on the same GPU, and the
# acquisition staging and the decon servers share the RAM. On 2026-10-23 one window drew a whole
# 100-time-point series ahead onto the GPU (50 GB, 98% of it full) and another cached 83 GB.
# Each window gets a fixed share by default; the env variables below still override.
# The caps are large so that a whole full-resolution series (90 GB at 8 bits, 100 time points of
# two channels) can stay in memory and loop from there; the bounds below still hold: never more
# than DEFAULT_FRACTION of the available memory, RESERVE_BYTES left available, GPU_RESERVE_BYTES
# of video memory left free.
DEFAULT_GPU_CAP_BYTES = 48 * 2**30  # video memory for time points drawn ahead
DEFAULT_CACHE_CAP_BYTES = 96 * 2**30  # memory for time points read ahead
GATE_UPLOAD_S = 1.0  # uploads ahead go on this long after the player's gate last waited for one
# While a series plays, textures are only started for the next AHEAD_FRAMES time points: each one
# costs the main thread 10 to 20 ms (the buffer, the fence, the colour table), and a replay of time
# points that are all textured already would otherwise spend it on the ones past the loop. When
# nothing has moved for IDLE_S the whole video memory window is drawn ahead again.
AHEAD_FRAMES = 8
# The same for reads: while a series plays and the next AHEAD_FRAMES time points are in memory, at
# most IN_FLIGHT_QUIET blocks are read at once. Reads compete with the main thread for the GIL (at
# half resolution, replaying time points already read, 8 in flight gave 22 frames/s and 2 gave 44 to
# 54), and the player does not need them yet; the rest of the series is still read, more slowly.
IN_FLIGHT_QUIET = 2
# A series plays from the first move of its player, which tells the prefetcher at every frame it
# runs (player.note_step): the play window, the quiet reads and the frozen collector apply at once,
# not after PLAYING_STREAK moves (the first three ticks of play ran with the idle-time uploads and
# eight reads still going: 100 to 125 ms ticks at the level the series opens at). The player has
# stopped when it has not run for PLAYER_ACTIVE_S.
PLAYER_ACTIVE_S = 0.5
# While the slider is dragged (the slider moved this series less than PLAYER_ACTIVE_S ago) textures
# are built ahead over the first SCRUB_FRAMES time points of the video memory window, in the order
# of the drag, not the play span: a drag reaches far more time points a second than a player.
SCRUB_FRAMES = 24
# Freeing textures (close_image: 10 to 20 ms of the main thread each, 68 of them was a 1.34 s tick
# at the first jump after a pass) takes at most this much of one tick, and one image on a tick where
# the shown time point changed or the slider is being dragged; the rest on the ticks after.
TRIM_BUDGET_S = 0.008
# Reads (and the textures built from them) start once the first image is on screen: the open and its
# first draw are on the main thread's clock, and 24 time points of reads started in the first tick
# took 86 to 135 ms of the 0.40 s from the open command to the first image (the reads and the first
# paint share the interpreter lock). Never longer than FIRST_IMAGE_WAIT_S (an image that is not a
# 3-D texture is never "built"). After that small blocks are read up to _in_flight at once: capping
# them for a while (4 in flight against 8) only slowed the first pass after a step change.
FIRST_IMAGE_WAIT_S = 3.0
GPU_RECHECK_S = 0.5  # how often the video memory window is re-sized while nothing changes
# Under Amazon DCV a resize of the window or the graphics area makes the NVIDIA driver move every
# idle texture to host memory on the main thread (30 to 47 s with 20 to 38 GB resident). The hidden
# textures are freed first (release_for_resize) and no texture is built until the size has been
# stable this long.
RESIZE_HOLD_S = 0.5
STATS_WAIT_S = 0.5  # the main thread waits this long for a histogram being counted
# A full garbage collection walks every object in the process (hundreds of thousands in ChimeraX)
# and holds the GIL for 60 to 100 ms, whichever thread's allocation trips it (reader threads
# allocate the most): a stall of the main thread, at random, a few times in a run of playing. While
# a series plays the objects there are at that moment are frozen (gc.freeze: later collections
# skip them), and thawed when nothing has moved for GC_THAW_S, when the next collection frees what
# died.
GC_THAW_S = 3.0
SPARE_MAX = 3  # evicted blocks kept to be read into again
SPARE_MIN_BYTES = 16 * 2**20  # smaller blocks are not worth keeping


def _gl_finish():
    """Wait for the GPU to finish what it was given (a seam for tests)."""
    from OpenGL import GL

    GL.glFinish()


_gc_owner = None  # the Prefetcher that froze the collector's objects, while its series plays


def available_bytes():
    """MemAvailable from /proc/meminfo, or None where it is not there."""
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except (OSError, ValueError):
        pass
    return None


def budget_bytes():
    """Memory the prefetch cache may use; 0 turns prefetch off.

    CHIMERAX_NGFF_PREFETCH_GB sets it; otherwise DEFAULT_FRACTION of the memory that is
    available (and re-read whenever the shown time point or region changes, so it follows
    what other programs on the machine are using), but never more than DEFAULT_CACHE_CAP_BYTES.
    """
    value = os.environ.get("CHIMERAX_NGFF_PREFETCH_GB", "").strip()
    if value:
        try:
            return max(0, int(float(value) * 2**30))
        except ValueError:
            pass
    return default_cache_bytes(available_bytes())


def default_cache_bytes(avail):
    """The prefetch cache's size with no CHIMERAX_NGFF_PREFETCH_GB: a share of `avail` (the
    memory available, or None where unknown), capped."""
    if not avail:
        return DEFAULT_CACHE_CAP_BYTES
    return min(int(DEFAULT_FRACTION * avail), DEFAULT_CACHE_CAP_BYTES)


def decode_procs():
    """Decode child processes: CHIMERAX_NGFF_DECODE_PROCS (an int >= 0), else 0 (opt-in). The
    pool is used from DECODE_PROCS_MIN on."""
    value = os.environ.get("CHIMERAX_NGFF_DECODE_PROCS", "").strip()
    if value:
        try:
            return max(0, int(value))
        except ValueError:
            pass
    return 0


def decode_in_flight(procs, big):
    """Blocks read at once through a decode pool of `procs` children."""
    return max(1, min(procs, DECODE_IN_FLIGHT_BIG if big else DECODE_IN_FLIGHT_SMALL))


def in_flight_big():
    """Big blocks read at once: CHIMERAX_NGFF_IN_FLIGHT_BIG, else IN_FLIGHT_BIG."""
    value = os.environ.get("CHIMERAX_NGFF_IN_FLIGHT_BIG", "").strip()
    if value:
        try:
            return max(1, int(value))
        except ValueError:
            pass
    return IN_FLIGHT_BIG


def in_flight_small(block_bytes):
    """Blocks under BIG_BLOCK_BYTES read at once: as many as hold IN_FLIGHT_BYTES, between
    IN_FLIGHT and IN_FLIGHT_MAX; CHIMERAX_NGFF_IN_FLIGHT overrides it."""
    value = os.environ.get("CHIMERAX_NGFF_IN_FLIGHT", "").strip()
    if value:
        try:
            return max(1, int(value))
        except ValueError:
            pass
    return max(IN_FLIGHT, min(IN_FLIGHT_MAX, IN_FLIGHT_BYTES // max(1, block_bytes)))


def upload_enabled():
    """Textures are uploaded ahead through pixel-unpack buffers (upload.py) unless
    CHIMERAX_NGFF_UPLOAD is 0/off/no/false (then ChimeraX's own upload builds them)."""
    value = os.environ.get("CHIMERAX_NGFF_UPLOAD", "").strip().lower()
    return value not in ("0", "off", "no", "false")


def gpu_cap_bytes():
    """Video memory for time points drawn ahead: CHIMERAX_NGFF_GPU_GB (0 turns off drawing ahead
    and bounding), else DEFAULT_GPU_CAP_BYTES."""
    value = os.environ.get("CHIMERAX_NGFF_GPU_GB", "").strip()
    if value:
        try:
            return max(0, int(float(value) * 2**30))
        except ValueError:
            pass
    return DEFAULT_GPU_CAP_BYTES


def free_video_memory(render):
    """Free video memory in bytes (NVIDIA's GL_NVX_gpu_memory_info), or None."""
    try:
        from OpenGL import GL
        render.make_current()
        kb = GL.glGetIntegerv(0x9049)  # GPU_MEMORY_INFO_CURRENT_AVAILABLE_VIDMEM_NVX
        return int(kb) * 1024
    except Exception:
        try:
            from OpenGL import GL
            GL.glGetError()
        except Exception:
            pass
        return None


def has_texture(volume):
    im = volume._image
    planes = getattr(im, "_planes_3d", None) if im is not None else None
    return planes is not None and getattr(planes, "texture", None) is not None


def texture_for(volume, region):
    """True when the volume's image holds a texture built for `region` (the region tuple the shown
    time point has): its step, as the texture holds the whole region at that step. A hidden volume
    keeps the image it had until ChimeraX updates its settings, so after a change of level it still
    holds a texture of the old one, which is not the texture of the block the player will show
    (has_texture is True for it)."""
    return has_texture(volume) and _texture_fits(volume._image, region)


def _texture_fits(image, region):
    """True when the texture of `image` was built for `region`'s step (the texture holds the whole
    region at that step on the GPU), or for exactly that region when it is not the whole of it."""
    got = getattr(image, "_region_unaligned", None)
    if got is None:
        return True
    if tuple(got[2]) != tuple(region[2]):
        return False
    options = getattr(image, "_rendering_options", None)
    return bool(getattr(options, "full_region_on_gpu", False)) or _region_tuple(got) == tuple(
        region
    )


class FrameCache(Data_Cache):
    """ChimeraX's data cache, evicting the time points furthest from the one shown first.

    The stock cache drops the least recently used block, which is the wrong one when a
    series plays: blocks read ahead are the newest but the ones needed last.

    A block evicted while nothing else holds it can be read into again instead of allocating
    a new 450 MB array (and faulting its pages in): take_buffer hands one out, give_back
    keeps one on a short free list. The free list counts against the size. on_recycle(array)
    is called when an array is handed out again, so its statistics can be dropped.
    """

    # trace counters (class-level defaults: a cache made without __init__ still counts)
    evict_by = None  # {"L0:reduce_use": n}: blocks evicted by level and cause
    evict_n = 0
    _evict_cause = "other"  # why `remove_data` is being called: set by reduce_use / take_buffer

    def __init__(self, size, score, on_recycle=None):
        Data_Cache.__init__(self, size)
        self.score = score
        self.on_recycle = on_recycle
        self.evict_by = {}
        self.spare = []  # arrays ready to be read into, oldest first
        self.spare_bytes = 0
        self.reused = 0  # arrays handed out again (for tests and timing)

    def _urgency(self, d):
        try:
            return self.score(d.key)
        except Exception:
            return 0.0

    def reduce_use(self):
        spare = getattr(self, "spare", None)
        if spare:
            while spare and self.used + self.spare_bytes > self.size:
                self.spare_bytes -= spare.pop(0).nbytes
        if self.used <= self.size:
            return
        self._evict_cause = "reduce_use"
        try:
            for d in sorted(self.data.values(), key=self._urgency, reverse=True):
                if sys.getrefcount(d.value) == 2:  # nothing else holds the array
                    value = d.value
                    self.remove_data(d)
                    self.give_back(value)
                    value = None
                    if self.used <= self.size:
                        break
        finally:
            self._evict_cause = "other"

    def remove_data(self, d):
        """Data_Cache.remove_data, counting the block by level and cause (`evict_by`)."""
        try:
            label = f"L{d.key[0].level}"
        except Exception:
            label = "L?"
        tr = _trace.active
        if tr is not None:
            try:
                g = d.key[0]
                tr.event("evict", c=g.c, t=g.t, level=g.level, cause=self._evict_cause,
                         bytes=int(d.size), urgency=round(float(self._urgency(d)), 3))
            except Exception:
                pass  # a key that is not a grid: counted below, not logged
        Data_Cache.remove_data(self, d)
        if self.evict_by is None:
            self.evict_by = {}
        name = f"{label}:{self._evict_cause}"
        self.evict_by[name] = self.evict_by.get(name, 0) + 1
        self.evict_n += 1

    def _reusable(self, a):
        return (isinstance(a, np.ndarray) and a.base is None and a.flags.c_contiguous
                and a.flags.writeable and a.nbytes >= SPARE_MIN_BYTES)

    def give_back(self, a):
        """Keep array `a`, which nothing else uses, for take_buffer if it fits in the budget."""
        if (not self._reusable(a) or len(self.spare) >= SPARE_MAX
                or self.used + self.spare_bytes + a.nbytes > self.size):
            return
        if self.on_recycle is not None:
            self.on_recycle(a)
        self.spare.append(a)
        self.spare_bytes += a.nbytes

    def take_buffer(self, shape, dtype, urgency):
        """An array of this shape and dtype to read a block into, or None.

        From the free list; else, when the new block would not fit without evicting, the
        cached block furthest away (and further than `urgency`, the new block's own score)
        of the same shape, evicted now so its memory is read into instead of freed.
        """
        shape, dtype = tuple(shape), np.dtype(dtype)
        for i, a in enumerate(self.spare):
            if a.shape == shape and a.dtype == dtype:
                del self.spare[i]
                self.spare_bytes -= a.nbytes
                return self._handed(a)
        nbytes = int(np.prod(shape, dtype=np.int64)) * dtype.itemsize
        if nbytes < SPARE_MIN_BYTES or self.used + self.spare_bytes + nbytes <= self.size:
            return None  # room for a new array
        best, worst = None, urgency
        for d in self.data.values():
            if (d.value.shape == shape and d.value.dtype == dtype
                    and sys.getrefcount(d.value) == 2 and self._reusable(d.value)):
                u = self._urgency(d)
                if u > worst:
                    best, worst = d, u
        if best is None:
            return None
        a = best.value
        self._evict_cause = "take_buffer"
        try:
            self.remove_data(best)
        finally:
            self._evict_cause = "other"
        return self._handed(a)

    def _handed(self, a):
        self.reused += 1
        if self.on_recycle is not None:
            self.on_recycle(a)
        return a


_EXTRA_OK = {}  # grid class -> read_ahead takes extra=


def _takes_extra(grid):
    """True when `grid.read_ahead` takes extra= (a dict that gets the read's report)."""
    kind = type(grid)
    ok = _EXTRA_OK.get(kind)
    if ok is None:
        try:
            ok = "extra" in inspect.signature(grid.read_ahead).parameters
        except (TypeError, ValueError):
            ok = False
        _EXTRA_OK[kind] = ok
    return ok


def _region_tuple(region):
    return tuple(tuple(r) for r in region)


def _plain(step):
    """A step (a tuple of ints, numpy ones too) as a JSON-serialisable list; anything else as is."""
    try:
        return [int(x) for x in step]
    except TypeError:
        return step


def _age(now, then):
    """Seconds since `then` (a monotonic time), None for "never"."""
    return None if then == float("-inf") else round(now - then, 3)


def _ranges(items):
    """Sorted integers as [[first, last], ...] runs."""
    out = []
    for i in items:
        if out and out[-1][1] == i - 1:
            out[-1][1] = i
        else:
            out.append([i, i])
    return out


def _root(a):
    import numpy as np
    while isinstance(a.base, np.ndarray):
        a = a.base
    return a


def make_stats_from(minimum, maximum, counts, bins=10000):
    """MatrixValueStatistics from a value_counts triple (also what a decode child returns)."""
    from chimerax.map_data import MatrixValueStatistics

    ms = MatrixValueStatistics.__new__(MatrixValueStatistics)
    ms.minimum, ms.maximum, ms.counts = minimum, maximum, counts
    ms.bins = bins
    ms.ccounts = None
    ms.cmass = None
    return ms


def make_stats(m, bins=10000, approx=False):
    """MatrixValueStatistics of an integer array from stats.value_counts; approx: the cheap
    estimate for the main thread (a small sample, its extremes), see stats.py."""
    from . import stats
    if approx:
        triple = stats.value_counts(m, bins, limit=stats.APPROX_VOXELS, exact_extent=False)
    else:
        triple = stats.value_counts(m, bins)
    return make_stats_from(*triple, bins=bins)


class Prefetcher:
    """Keeps the time points around the shown one in ChimeraX's data cache."""

    # defaults for a Prefetcher made without __init__ (tests)
    _uploader = None  # upload.Uploader, made at the first use of graphics
    _pool_n = 0  # blocks' worth of pixel-unpack buffers the video memory budget allows (0: stock)
    _upload_ok = True  # False once the upload ahead is off for good (not available, GL error)
    _upload_misses = 0  # finished textures in a row that the volume did not take
    sync_uploads = 0  # textures built at a miss through the buffers (upload_now), for tests
    _loop = None  # (first, last) time points of the loop a player goes round, or None
    _plan_kind = "wanted"  # "resident" while a loop longer than the cache keeps a fixed set
    _rank_src = None  # the _wanted list `_rank` was made from
    _rank = {}  # time point -> its index in that list
    _ahead_src = None  # the _wanted list `_ahead` was made from
    _ahead = ()  # that list in the order the player reaches it
    _capacity = None  # time points the cache holds at the last replan (None: not planned yet)
    _in_flight = IN_FLIGHT  # blocks read at once (set again per block size)
    _big_blocks = True  # the shown blocks are BIG_BLOCK_BYTES or more (set per replan)
    _decode = None  # decodepool.DecodePool reading local stores in child processes, or None
    _decode_flight = DECODE_IN_FLIGHT_BIG  # blocks read at once through it (set per block size)
    _decode_noted = False  # the log line for a pool that stopped has been written
    _geometry = None  # (shape z, y, x, bytes per value) of the biggest shown channel's block
    _geometries = None  # channel -> the same, of every shown channel
    _biggest = None  # bytes of the biggest shown channel's block
    _stock_channels = frozenset()  # channels whose blocks cannot get buffers: stock upload, no wait
    _player_at = float("-inf")  # when a player of this series last ran (player.note_step)
    _scrub_at = float("-inf")  # when the slider last moved this series (player.note_scrub)
    _trim_left = False  # _trim_images stopped at its budget: more textures to free next tick
    _resize_hold_until = 0.0  # no texture is built before this time (release_for_resize)
    _resize_warned = False  # the warning of a failed release_for_resize has been written
    _play_pending = False  # a player has started: the next tick goes to play mode
    _reads_held = False  # no reads yet: waiting for the first image (set in __init__)
    _born = 0.0
    _no_room = False  # the last upload ahead found no video memory for a block
    _gate_waited = float("-inf")  # when the player's gate last waited for a texture
    _awaited = None  # the time point it waited for then: its textures are uploaded first
    _ahead_ok = True
    _draw_ahead = True
    _camera = None  # the camera position at the last tick
    _idle_since = float("-inf")  # when the time point, region or camera last changed
    # Counters and last-seen values for `snapshot()` / the trace (class-level defaults so a
    # Prefetcher made without __init__ still works; the dicts are made on first use).
    _limit_by = "cap"  # what bounded the cache size at the last replan: cap / reserve / frame
    _cap_src = "default"  # where `cap` came from at the last replan: env / fraction / default
    _avail = None  # available_bytes() as the last replan read it
    _idle_capped = False  # the last replan limited the plan to IDLE_FRAMES (not moving, no fit)
    _gpu_free = None  # free video memory as _size_gpu_window last read it
    _why = None  # why `ready` last said no: "blocks" or "texture"
    _scrub_target = None  # the time point the slider last asked head_for to read
    _heavy_stamp = None  # what the last `snapshot(heavy=True)` pass depended on
    _heavy_last = None  # its result
    block_stats = None  # {level: [blocks, read s, histogram s, encoded bytes, decoded bytes]}
    _seen = None  # {(c, t, level, kind)} of every block read so far
    rereads_by = None  # {level: blocks read again}
    _reports = None  # key -> the read's report (chunks, missing, bytes), made while tracing

    def __init__(self, session, series, budget, on_view=None):
        self.session = session
        self.on_view = on_view  # called (level, t) when the shown level or time point changes
        self.series = list(series)  # one MapSeries per channel
        self.nt = len(self.series[0].maps)
        self.direction = schedule.Direction(self.nt)
        self.cache = FrameCache(budget, self._urgency, self._drop_stats)
        self.cap = budget
        self._explicit_budget = bool(os.environ.get("CHIMERAX_NGFF_PREFETCH_GB", "").strip())
        self._cur = 0
        self._dir = 1
        self._signature = None
        self._requests = {}  # channel -> (level, step, region) of the shown frame
        self._shapes = {}  # (channel, region) -> block_shape, the same for every time point
        self._frame_bytes = 1
        self._wanted = []
        self._inflight = {}  # key -> Future
        self._todo = []  # keys still to read, most urgent last
        self._empty = {}  # key -> when it was found to have no data in the store
        self._empty_checked = 0.0
        self._done = queue.SimpleQueue()
        self._stats = {}  # id(block) -> (weakref to block, MatrixValueStatistics)
        self._stats_pending = {}  # id(block) -> (block, Future of its MatrixValueStatistics)
        self._stats_pool = None  # one thread counting blocks ChimeraX read itself (made on need)
        self._in_flight_big = in_flight_big()
        self._decode = self._make_decode()
        flight = max(self._in_flight_big, in_flight_small(1))
        if self._decode is not None:
            flight = max(flight, decode_in_flight(self._decode.n, True),
                         decode_in_flight(self._decode.n, False))
        self._pool = ThreadPoolExecutor(max(POOL_THREADS, flight + 4),
                                        thread_name_prefix="chimerax-ngff-ahead")
        self._in_flight = IN_FLIGHT
        self._outs = {}  # key -> array being read into (a recycled one), while in flight
        self._can_out = {}  # grid class -> read_ahead takes out=
        self.ready_extra = [self._uploaded]  # callables (t) -> bool that are added to ready(t)
        self._upload_ok = upload_enabled()
        self._hint = None  # time point the player waits for that the schedule does not want
        self._gpu_checked = 0.0
        self._failed = False
        # The region the volumes have before they are shown (what ChimeraX reads first).
        self._own_region = {c: _region_tuple(s.maps[-1].region) for c, s in enumerate(self.series)}
        self._gpu_cap = gpu_cap_bytes()
        self._ahead_ok = self._gpu_cap != 0  # bounding textures at all
        self._draw_ahead = self._ahead_ok
        self._gpu_frames = 1  # time points whose textures may be kept
        self._idle_since = time.monotonic()
        self._camera = None
        self._born = time.monotonic()
        self._reads_held = True  # until the first image is drawn (_hold_reads)
        self.built = 0  # textures built ahead (for tests and timing)
        self.closed = False
        self.timings = []  # (time point, read seconds, histogram seconds) per block read
        self.reads = 0  # blocks handed to the cache (for tests and timing)
        self.block_stats, self._seen, self.rereads_by = {}, set(), {}
        for s in self.series:
            for v in s.maps:
                v.data.data_cache = self.cache
                _use_fast_stats(v, self)
        triggers = session.triggers
        try:  # before the "new frame" handler below: the guard's own handler then runs first
            resize_guard.register(session, self)
        except Exception:
            pass
        self._frame_handler = triggers.add_handler("new frame", self._on_new_frame)
        self._close_handler = triggers.add_handler("remove models", self._on_models_closed)
        try:  # stop reads that have not started when ChimeraX quits
            self._quit_handler = triggers.add_handler("app quit", lambda *_: self.close())
        except Exception:
            self._quit_handler = None

    # -- life cycle ---------------------------------------------------------

    def _make_decode(self):
        """A DecodePool (started) when the images are local OME-Zarr and decode_procs() allows,
        else None (reads then happen in this process; why is logged once)."""
        n = decode_procs()
        if n < DECODE_PROCS_MIN:
            return None
        from . import cache, storage
        from .grid import NGFFGrid

        try:
            images = set()
            for s in self.series:
                for v in s.maps:
                    for g in level_grids(v.data).values():
                        if not isinstance(g, NGFFGrid):
                            return self._decode_off("the image is not an OME-Zarr store")
                        images.add(id(g.image))
                        image = g.image
        except Exception as e:
            return self._decode_off(f"the grids cannot be checked ({e!r})")
        if len(images) != 1:
            return self._decode_off("the series are not of one image")
        if storage.is_url(image.root):
            return self._decode_off("the store is remote")
        python = cache._fill_python()
        if python is None:
            return self._decode_off("no Python interpreter was found")
        pool = decodepool.DecodePool(n, python)
        pool.start(image.root, getattr(image, "series", None))
        return pool

    def _decode_off(self, reason):
        self._decode_noted = True
        self.session.logger.info(f"NGFF: decoding in this process: {reason}")
        return None

    def _decode_status(self):
        d = self._decode
        if d is None:
            return "off"
        return f"{d.n} procs" + (" serving" if d.ready else " closed" if d.closed else " starting")

    def _decode_on(self):
        """True while the decode children serve (started, and not closed)."""
        d = self._decode
        return d is not None and d.ready

    def _note_decode(self):
        """Log once that a pool that was made has stopped (the reads are in this process now)."""
        d = self._decode
        if d is None or self._decode_noted or not d.closed:
            return
        self._decode_noted = True
        reason = ("decode processes failed" if d.failures >= decodepool.MAX_FAILURES
                  else "the decode processes did not start (no opym for the interpreter?)")
        self.session.logger.info(f"NGFF: decoding in this process: {reason}")

    def status(self):
        """One line for logs and tests: what is cached, in flight and wanted."""
        return (f"t={self._cur} dir={self._dir} wanted={len(self._wanted)} "
                f"inflight={len(self._inflight)} cached={len(self.cache.data)} blocks "
                f"({self.cache.used / 2**30:.1f}/{self.cache.size / 2**30:.1f} GB, "
                f"{len(self.cache.spare)} spare, {self.cache.reused} reused) "
                f"handed over={self.reads} textures built ahead={self.built} gpu window="
                f"{self._gpu_frames} frame={self._frame_bytes / 2**20:.0f} MB "
                f"closed={self.closed} decode={self._decode_status()} upload="
                f"{self._uploader.status() if self._uploader is not None else 'off'}")

    def snapshot(self, heavy=False, now=None):
        """What this prefetcher is doing now, as a JSON-serialisable dict (`ngff status`, the
        trace's samples; W0b section 2a). It reads attributes and counters only: no GL call, no
        `status()` string, no scan of the series. `heavy=True` adds the fields that take one pass
        over the time points and the cache (ready / have_shown / textured ranges, cached_by)."""
        now = time.monotonic() if now is None else now
        cache = self.cache
        d = self._decode
        up = self._uploader
        out = {
            "t": self._cur,
            "dir": self._dir,
            "shown": [[c, r[0], _plain(r[1])] for c, r in self._requests.items()],
            "mode": "play" if self._playing_now(now) else "idle",
            "player_active": self._player_active(now),
            "player_age_s": _age(now, self._player_at),
            "idle_s": _age(now, self._idle_since),
            "wanted_n": len(self._wanted),
            "todo_n": len(self._todo),
            "inflight_n": len(self._inflight),
            "inflight_by": self._inflight_by(),
            "inflight_limit": self._limit_now(),
            "inflight_nominal": self._in_flight,
            "hint": self._hint,
            "loop": None if self._loop is None else [int(self._loop[0]), int(self._loop[1])],
            "capacity": self._capacity,
            "capacity_mode": "idle_neighbourhood" if self._idle_capped else "full",
            "plan_kind": self._plan_kind,
            "resident": self._resident_range(),
            "cache_used": int(cache.used),
            "cache_size": int(cache.size),
            "cap": int(self.cap),
            "limit_by": self._limit_by,
            "cap_src": "env" if getattr(self, "_explicit_budget", False) else self._cap_src,
            "avail_at_plan": self._avail,
            "spare_n": len(cache.spare),
            "spare_bytes": int(cache.spare_bytes),
            "reused": cache.reused,
            "handed": self.reads,
            "read_by": {f"L{k}": [row[0], round(row[1], 4), round(row[2], 4), row[3], row[4]]
                        for k, row in sorted((self.block_stats or {}).items())},
            "rereads_by": {f"L{k}": n for k, n in sorted((self.rereads_by or {}).items())},
            "evict_by": dict(cache.evict_by or {}),
            "evict_n": cache.evict_n,
            "empty_n": len(self._empty),
            "failed": self._failed,
            "scrubbing": self._scrubbing(now),
            "scrub_target": self._scrub_pending(now),
            "sync_uploads": self.sync_uploads,
            "decode": {"on": self._decode_on(), "procs": 0 if d is None else d.n,
                       "failures": 0 if d is None else d.failures},
            "gpu": {
                "frames": self._gpu_frames, "frame_bytes": self._frame_bytes,
                "cap": self._gpu_cap, "ahead_ok": self._ahead_ok, "draw_ahead": self._draw_ahead,
                "upload_ok": self._upload_ok, "no_room": self._no_room, "built": self.built,
                "pool_n": self._pool_n, "free_bytes": self._gpu_free,
            },
            "up": None if up is None else {
                "entries": len(up.entries), "started": up.started, "finished": up.finished,
                "pool": len(up.pool), "pool_bytes": up.pool_bytes(),
                "disabled": up.disabled, "tick_max_ms": round(1000 * up.tick_max_s, 3),
            },
        }
        if heavy:
            out.update(self._scan())
        return out

    def _inflight_by(self):
        by = {}
        for key in list(self._inflight):
            name = f"L{key[0].level}c{key[0].c}"
            by[name] = by.get(name, 0) + 1
        return by

    def _limit_now(self):
        try:
            return self._in_flight_limit()
        except Exception:
            return None

    def _resident_range(self):
        """[first, last] of the time points a resident plan keeps (T11), else None."""
        if self._plan_kind != "resident" or not self._capacity:
            return None
        first, last = self._loop if self._loop is not None else (0, self.nt - 1)
        resident = self._capacity - max(0, min(schedule.STREAM_FRAMES, self._capacity // 4)) - 1
        if resident <= 0:
            return None
        return [first, first + resident - 1] if self._dir >= 0 else [last - resident + 1, last]

    def _scrub_pending(self, now):
        """The time point the slider is heading for while it is dragged and the block is not in
        memory yet, else None (the slider's own pending target is player.py's)."""
        t = self._scrub_target
        if t is None or not self._scrubbing(now):
            return None
        try:
            return t if self._state(t) == "wait" else None
        except Exception:
            return None

    def _scan(self):
        """The H fields: one pass over the time points (and one over the cache), repeated from
        the last pass when nothing it depends on has changed (`heavy_reused`)."""
        stamp = (len(self.cache.data), self.reads, self.cache.evict_n, self.built, self._cur,
                 getattr(self, "_signature", None),
                 self._uploader.finished if self._uploader is not None else 0)
        if stamp == self._heavy_stamp and self._heavy_last is not None:
            return dict(self._heavy_last, heavy_reused=True)
        # One pass: each (channel, time point) has its two keys made once, for `_state`'s answer,
        # the have/textured lists and the own blocks (`_is_own`), which took seven `_key` calls.
        ready, have, textured, states = [], [], [], {}
        data, empty = self.cache.data, self._empty
        own_keys = set()
        for t in range(self.nt):
            wait = gone = False
            keys, tex, any_shown = True, True, False
            for c, (_, _, region) in self._requests.items():
                v = self.series[c].maps[t]
                if v is None:
                    continue
                any_shown = True
                shown = self._key(c, t, region)
                mine = self._key(c, t, self._own_region[c])
                keys = keys and shown in data
                tex = tex and texture_for(v, region)
                if mine != shown:
                    own_keys.add(mine)
                for key in (shown,) if mine == shown else (shown, mine):
                    if key in data:
                        continue
                    if key in empty:
                        gone = True
                    else:
                        wait = True
            states[t] = "wait" if wait else "empty" if gone else "ready"
            if states[t] == "ready":
                ready.append(t)
            if any_shown and keys:
                have.append(t)
            if any_shown and tex:
                textured.append(t)
        cached_by, own = {}, 0
        for e in data.values():
            try:
                g = e.key[0]
                row = cached_by.setdefault(f"L{g.level}c{g.c}", [0, 0])
                row[0] += 1
                row[1] += int(e.size)
                own += e.key in own_keys
            except Exception:
                continue
        out = {
            "ready_ts": _ranges(ready), "ready_n": len(ready),
            "ready_run_ahead": self._run_ahead(states),
            "have_shown_ts": _ranges(have), "have_shown_n": len(have),
            "textured_ts": _ranges(textured), "textured_n": len(textured),
            "textured_bytes": int(self._textured_bytes()),
            "cached_by": cached_by, "cached_own_n": own,
        }
        self._heavy_stamp, self._heavy_last = stamp, out
        return dict(out, heavy_reused=False)

    def _run_ahead(self, states):
        """Time points in a row from the shown one, in the direction of travel (round the loop it
        goes), that are ready (the gate's meaning)."""
        n, t, run = self.nt, self._cur, 0
        loop = self._loop if schedule.in_loop(self._cur, self._loop) else None
        first, last = loop if loop is not None else (0, n - 1)
        for _ in range(last - first):
            t += self._dir
            if t > last or t < first:
                if loop is None:
                    break
                t = first if t > last else last
            if states.get(t) != "ready":
                break
            run += 1
        return run

    def close(self):
        if self.closed:
            return
        self.closed = True
        global _gc_owner
        if _gc_owner is self:
            _gc_owner = None
            gc.unfreeze()
        triggers = self.session.triggers
        for h in (self._frame_handler, self._close_handler, self._quit_handler):
            if h is None:
                continue
            try:
                triggers.remove_handler(h)
            except Exception:
                pass
        try:
            resize_guard.unregister(self.session, self)
        except Exception:
            pass
        for fut in self._inflight.values():
            fut.cancel()
        self._pool.shutdown(wait=False)
        if self._decode is not None:
            try:
                self._decode.close()
            except Exception:
                pass
        if self._stats_pool is not None:
            self._stats_pool.shutdown(wait=False)
        self._stats_pending.clear()
        self.cache.data.clear()
        self.cache.groups.clear()
        self.cache.used = 0
        self.cache.spare.clear()
        self.cache.spare_bytes = 0
        self._outs.clear()
        self._stats.clear()
        if self._uploader is not None:
            try:
                self._uploader.close()
            except Exception:
                pass
            self._uploader = None

    def _on_models_closed(self, trigger, models):
        closed = set(models)
        if any(s in closed for s in self.series):
            self.close()

    # -- per frame ----------------------------------------------------------

    def _on_new_frame(self, *_):
        if self.closed:
            return
        try:
            tr = _trace.active
            if tr is None:
                self.tick()
            else:  # the trace times the tick and takes a sample when one is due (never raises)
                t0 = time.perf_counter()
                self.tick()
                tr.tick_done(time.perf_counter() - t0)
                tr.maybe_sample(time.monotonic())
        except Exception as e:  # never let prefetch break drawing
            if not self._failed:
                self._failed = True
                self.session.logger.warning(f"NGFF prefetch stopped: {e!r}")
            self.close()

    def tick(self):
        """Take finished blocks, notice a change of frame or region, keep reads going."""
        took = self._take_results()
        self._collect_stats()
        sig = self._read_signature()
        sig_changed = sig != self._signature
        self._note_activity(sig_changed)
        self._gc_while_playing(time.monotonic())
        if sig_changed:
            self._signature = sig
            self._replan(sig)
            self._build_todo()
        elif not self._todo and (took or self._retry_due()):
            self._build_todo()
        if self._play_pending:
            self._play_pending = False
            if self._ahead_ok:
                self._guarded(self._enter_play)
        if self._hold_reads():
            self._want_stats()
            return
        if self._todo:
            self._submit()
        if self._todo and self._hint is not None:
            self._submit_hint()  # the player waits for it: not behind the reads already running
        self._want_stats()
        if self._ahead_ok:
            self._manage_textures(sig_changed)

    def _note_activity(self, changed):
        """Note when something last moved: the shown time point or region, or the camera (reads and
        drawing ahead wait for IDLE_S of stillness, or go on at once while a series plays)."""
        try:
            cam = tuple(self.session.main_view.camera.position.matrix.flat)
        except Exception:
            cam = self._camera
        if changed or cam != self._camera:
            self._camera = cam
            self._idle_since = time.monotonic()

    def _gc_while_playing(self, now):
        """Freeze the garbage collector's objects while a series plays, thaw them when it has
        stopped for GC_THAW_S (see GC_THAW_S)."""
        global _gc_owner
        if self._playing_now(now) or now - self._scrub_at < PLAYER_ACTIVE_S:
            if _gc_owner is None:
                gc.freeze()
                _gc_owner = self
        elif _gc_owner is self and now - self._idle_since > GC_THAW_S:
            _gc_owner = None
            gc.unfreeze()

    def _read_signature(self):
        t = self.series[0].last_shown_time
        parts = []
        for c, s in enumerate(self.series):
            v = s.maps[t]
            if v is None:
                parts.append((c, False, None))
                continue
            shown = bool(v.display) and bool(getattr(v, "parents_displayed", True))
            parts.append((c, shown, _region_tuple(v.region)))
        return t, tuple(parts)

    def _replan(self, sig):
        t, parts = sig
        tr = _trace.active
        was_t, was_plan = getattr(self, "_cur", None), self._plan_kind
        self._dir = self.direction.update(t, self._loop)
        self._cur = t
        total = 0
        before = {c: r[2] for c, r in self._requests.items()}
        self._requests = {}
        geometries = {}
        for c, shown, region in parts:
            if not shown:
                continue
            v = self.series[c].maps[t]
            grid, origin, size, step = block_request(v, region)
            self._requests[c] = (grid.level, step, region)
            total += size[0] * size[1] * size[2] * grid.value_type.itemsize
            geometries[c] = (
                tuple(1 + (int(n) - 1) // int(st) for n, st in zip(size, step, strict=False))[::-1],
                grid.value_type.itemsize,
            )
        self._geometries = geometries
        if before and any(before.get(c) != r[2] for c, r in self._requests.items()):
            self._drop_stale()  # the level or region changed: nothing built for the old one stays
        # The pixel-unpack buffers (and their pool limit) are sized by the biggest block of the
        # shown channels, not the last one's: channels at different steps have blocks of different
        # sizes.
        biggest = max(geometries.values(), key=lambda g: int(np.prod(g[0])) * g[1], default=None)
        if biggest is not None:
            self._geometry = biggest
            self._biggest = int(np.prod(biggest[0])) * biggest[1]
        self._frame_bytes = max(total, 1)
        if self.on_view is not None and self._requests:
            try:  # the scratch mirror fetches what is shown next first (cheap, thread-safe)
                self.on_view(min(r[0] for r in self._requests.values()), t)
            except Exception:
                self.on_view = None
        block = self._frame_bytes // max(1, len(self._requests))
        big = block >= BIG_BLOCK_BYTES
        self._in_flight = self._in_flight_big if big else in_flight_small(block)
        self._big_blocks = big
        if self._decode is not None:
            self._decode_flight = decode_in_flight(self._decode.n, big)
        avail = available_bytes()
        self._avail = avail
        held = self.cache.used + self.cache.spare_bytes
        if avail is not None and not self._explicit_budget:
            self.cap = default_cache_bytes(avail + held)
        self._cap_src = "env" if self._explicit_budget else (
            "fraction" if avail is not None and DEFAULT_FRACTION * (avail + held)
            < DEFAULT_CACHE_CAP_BYTES else "default")
        limit = self.cap
        self._limit_by = "cap"
        if avail is not None:
            room = held + max(0, avail - RESERVE_BYTES)
            if room < limit:
                self._limit_by = "reserve"
            limit = min(limit, room)
        if limit < self._frame_bytes:
            self._limit_by = "frame"
        self.cache.resize(max(limit, self._frame_bytes))
        # What a time point takes in the cache: the shown blocks and the blocks of the volumes' own
        # regions (read before the player copies the shown region onto them). Without the latter a
        # budget that holds N frames to the byte evicts a wanted one for them, reads it again,
        # evicts another: 971 reads for 12 time points.
        per_t = self._frame_bytes + self._own_bytes(t)
        capacity = max(1, self.cache.size // per_t)
        self._idle_capped = False
        if not self._is_playing(time.monotonic()) and capacity < self.nt:
            # Not playing or scrubbing, and the series does not fit: a neighbourhood is
            # enough. The whole budget is for when the time point starts moving, so looking at
            # one frame does not read what cannot all be kept anyway. A series that fits (the
            # whole of a half-resolution one) is read in full, so it loops from memory.
            capacity = min(capacity, IDLE_FRAMES)
            self._idle_capped = True
        if self._hint == t:
            self._hint = None  # the player is there
        self._capacity = capacity
        plan = None
        if self._player_active(time.monotonic()):
            plan = schedule.resident_plan(t, self._dir, self.nt, capacity, self._loop)
        self._plan_kind = "wanted" if plan is None else "resident"
        if tr is not None and was_plan != self._plan_kind:
            tr.event("plan_switch", t=t, was=was_plan, now=self._plan_kind, capacity=capacity)
        if plan is None:
            # idle read-ahead of a series that fits goes forward from the shown time point first
            forward = not self._is_playing(time.monotonic()) and capacity >= self.nt
            plan = schedule.wanted(t, self._dir, self.nt, capacity, self._loop,
                                   forward_first=forward)
        self._wanted = with_hint(plan, self._hint, capacity)
        if tr is not None:
            reason = ("t" if t != was_t else "region" if before != {
                c: r[2] for c, r in self._requests.items()} else "hint" if self._hint is not None
                else "loop")
            tr.event("replan", t=t, dir=self._dir,
                     shown=[[c, r[0], _plain(r[1])] for c, r in self._requests.items()],
                     capacity=capacity, limit_by=self._limit_by, avail=avail, reason=reason)

    def _own_bytes(self, t):
        """Bytes of the blocks of time point t that are read for the volumes' own regions and
        are not the shown blocks."""
        total = 0
        for c, (_, _, region) in self._requests.items():
            if self.series[c].maps[t] is None:
                continue
            shown = self._key(c, t, region)
            own = self._key(c, t, self._own_region[c])
            if own != shown:
                grid, _, size, step = own
                n = 1
                for s, st in zip(size, step, strict=False):
                    n *= 1 + (int(s) - 1) // int(st)
                total += n * np.dtype(grid.value_type).itemsize
        return total

    # -- textures ---------------------------------------------------------------

    def _manage_textures(self, changed):
        """Keep video memory bounded and, when idle, draw the next time points ahead."""
        now = time.monotonic()
        if now < self._resize_hold_until:
            return  # a resize: nothing is built, uploaded, warmed or trimmed until it has settled
        view = self.session.main_view
        if view.render is None:  # no graphics (nogui): nothing to keep in video memory
            self._ahead_ok = False
            return
        try:
            self._ensure_uploader(view.render)
            if changed:
                self._resize_gpu(now, changed)
            elif now - self._gpu_checked >= GPU_RECHECK_S:
                self._resize_gpu(now)  # other programs may have taken video memory
            elif self._trim_left:
                self._trim_images()  # what the budget left of the last one
            self._guarded(self._advance_uploads)  # uploads in flight move on every tick
            if self._warm_due(changed):
                self._guarded(self._warm_pool)
            if self._drawing_ahead_due(now):
                if self._upload_active():
                    self._guarded(self._upload_ahead)
                elif not changed:
                    self._draw_one_ahead()
        except Exception as e:
            self._ahead_ok = False
            self.session.logger.warning(f"NGFF drawing ahead stopped: {e!r}")

    def _drawing_ahead_due(self, now):
        """Draw (upload) time points ahead on this tick: once the camera has been still for IDLE_S,
        while a series plays or the slider is dragged, and while the player's gate waits for a
        texture (whatever the camera does: it is stepping)."""
        return self._draw_ahead and (now - self._idle_since >= IDLE_S or self._is_playing(now)
                                     or self._scrubbing(now)
                                     or now - self._gate_waited < GATE_UPLOAD_S)

    def _warm_due(self, changed):
        """Pin the next of the pool's buffers on this tick: right after opening, while nothing is
        moving, and only once the frame asked for is on screen (not on the tick of a change of
        level or time point)."""
        return (self._draw_ahead and self._upload_active()
                and not self._playing_now(time.monotonic())
                and not changed and self._shown_built())

    def _resize_gpu(self, now, changed=False):
        """Re-read the free video memory; free the textures outside a smaller window (changed: on
        a tick where the shown time point or region changed, see _trim_images)."""
        self._gpu_checked = now
        self._size_gpu_window()
        self._trim_images(changed)

    def _size_gpu_window(self):
        """How many time points' textures fit the video memory budget."""
        free = free_video_memory(self.session.main_view.render)
        self._gpu_free = free
        if free is None:
            budget = GPU_UNKNOWN_BYTES  # cannot see how much is free: be modest
        else:
            budget = self._textured_bytes() + max(0, free - GPU_RESERVE_BYTES)
        if self._gpu_cap is not None:
            budget = min(budget, self._gpu_cap)
        # The pixel-unpack buffers the upload ahead goes through are counted in the budget (they
        # are pinned memory, in video memory or host memory depending on the driver; counted in
        # both when they are in video memory). Where they and one frame ahead do not fit, the
        # window is what it was without them and the stock upload builds the textures.
        block = self._biggest_block()
        pool = upload.pool_size(budget, block) if self._uploader is not None else 0
        frames = max(1, int((budget - pool * block) // self._frame_bytes))
        if pool and frames < 2:
            pool, frames = 0, max(1, int(budget // self._frame_bytes))
        # Buffers held back for upload_now (a texture miss): one two-channel frame's worth, counted
        # in the pool's bytes, when the budget still holds the pool, them and two frames.
        reserve = 0
        if pool:
            left = int((budget - (pool + 2) * block) // self._frame_bytes)
            if left >= 2:
                reserve, frames = 2 * self._parts_per_block(), left
        self._pool_n = pool
        self._gpu_frames = frames
        if self._uploader is not None:
            limit = pool * self._parts_per_block()
            self._uploader.set_pool_limit(limit, reserve)
            self._update_stock_channels(limit)

    def _biggest_block(self):
        """Bytes of the biggest block of a shown channel (the pool is sized for it)."""
        mean = max(1, self._frame_bytes // max(1, len(self._requests)))
        return max(mean, self._biggest or 0)

    def _update_stock_channels(self, limit):
        """The channels whose blocks go through more buffers than the pool may hold take the stock
        upload (and the gate does not wait for their textures); the others are as they were."""
        geometries = self._geometries or {}
        stock = {c for c in self._stock_channels if c not in geometries}
        stock.update(c for c, g in geometries.items() if upload.part_count(*g) > max(0, limit))
        self._stock_channels = stock

    def _textured_bytes(self):
        n = sum(1 for s in self.series for v in s.maps if v is not None and has_texture(v))
        pending = self._uploader.pending_bytes() if self._uploader is not None else 0
        return n * (self._frame_bytes // max(1, len(self._requests))) + pending

    def _ahead_order(self):
        """The plan in the order the player reaches its time points: the plan itself, but under a
        resident plan (its first entries are the streamed time points, then the resident ones) by
        steps ahead of the shown one, a time point the player waits for after it."""
        if self._plan_kind != "resident":
            return self._wanted
        if self._ahead_src is not self._wanted:
            self._ahead_src = self._wanted
            hint = self._hint

            def key(t):
                if t == hint:
                    return 0.5
                return schedule.score(t, self._cur, self._dir, self.nt, self._loop or (0, self.nt - 1))

            self._ahead = sorted(self._wanted, key=key)
        return self._ahead

    def _gpu_wanted(self):
        return self._ahead_order()[:self._gpu_frames]

    def _scrubbing(self, now):
        """True while the slider is being dragged: it moved this series less than PLAYER_ACTIVE_S
        ago (player.note_scrub, through scrub_stepped)."""
        return now - self._scrub_at < PLAYER_ACTIVE_S

    def _upload_window(self, now):
        """Time points whose textures may be started on this tick, most urgent first: the video
        memory window, but while a series plays (moved less than IDLE_S ago) the shown one and the
        next AHEAD_FRAMES (inside the loop, when it goes round one), and while the slider is
        dragged (and no player runs) the first SCRUB_FRAMES of it, in the order of the drag."""
        order = self._gpu_wanted()
        if self._player_active(now):
            order = order[:self._play_span()]
        elif self._scrubbing(now):
            order = order[:SCRUB_FRAMES]
        elif self._playing_now(now):
            order = order[:self._play_span()]
        return order

    def _trim_images(self, changed=False):
        """Free the textures of time points outside the video memory window, at most what fits
        TRIM_BUDGET_S of this tick (at least one image), and on a tick where the signature changed
        or the slider is dragged one image per channel: a step builds that many, so fewer would let
        the textures outside the window add up against the video memory budget. What is left is
        freed on the ticks after (`_trim_left`). The keep set and the cancel of the uploads are
        those of the whole window."""
        keep = set(self._gpu_wanted())
        keep.add(self._cur)
        if self._uploader is not None:
            self._uploader.cancel(lambda item: item[1] in keep)
        start = time.monotonic()
        limit = max(1, len(self.series)) if changed or self._scrubbing(start) else None
        closable = [v for s in self.series for t, v in enumerate(s.maps)
                    if not (t in keep or v is None or v.display or v._image is None)]
        done = 0
        for v in closable:
            self._close_image(v)
            done += 1
            if (done >= limit) if limit else (time.monotonic() - start >= TRIM_BUDGET_S):
                break
        self._trim_left = done < len(closable)

    def _close_image(self, v):
        """Free the texture of a hidden volume."""
        v.close_image()
        v._style_when_shown = "image"  # so it is rebuilt if it is shown again

    def release_for_resize(self, source="resize"):
        """The window or the graphics area is being resized (main thread only): free every hidden
        time point's texture and the uploader's pixel buffers, wait for the GPU, and hold all
        texture builds for RESIZE_HOLD_S from the end of this call (every call extends the hold).
        The driver has nothing idle left to move to host memory. Never raises; returns the number
        of textures freed."""
        self._resize_hold_until = time.monotonic() + RESIZE_HOLD_S
        freed, had_up, finish_s = 0, False, 0.0
        try:
            render = self.session.main_view.render
            if self.closed or render is None:
                return 0
            t0 = time.perf_counter()
            render.make_current()
            for s in self.series:
                for v in s.maps:
                    if v is not None and not v.display and v._image is not None:
                        self._close_image(v)
                        freed += 1
            if self._uploader is not None:
                up, self._uploader = self._uploader, None
                up.close()
                had_up = True
            self._gpu_checked = 0.0  # the first tick after the hold re-sizes the window and pool
            self._trim_left = False
            if freed or had_up:
                f0 = time.perf_counter()
                _gl_finish()
                finish_s = time.perf_counter() - f0
            tr = _trace.active
            if tr is not None:
                tr.event("resize", source=source, freed=freed, uploader=had_up,
                         finish_s=round(finish_s, 4), s=round(time.perf_counter() - t0, 4))
        except Exception as e:
            if not self._resize_warned:
                self._resize_warned = True
                self.session.logger.warning(f"NGFF: freeing textures for a resize failed: {e!r}")
            return 0
        finally:
            self._resize_hold_until = time.monotonic() + RESIZE_HOLD_S  # counted from the end
        return freed

    def _drop_stale(self):
        """The shown region (its level or step) changed: free the textures of the other time points
        that were built for the old one, and stop the uploads of blocks of the old one. A texture
        of the old level must not stay in a volume that will be shown at the new one (it would count
        as the volume's texture, and the new one never be uploaded ahead)."""
        if self._uploader is not None:
            self._uploader.cancel(lambda item: False)  # all of them are for the old blocks
        for c, request in self._requests.items():
            for v in self.series[c].maps:
                if v is None or v.display or v._image is None:
                    continue
                if has_texture(v) and not texture_for(v, request[2]):
                    self._close_image(v)

    def _draw_one_ahead(self):
        """Build the texture of the next time point that has its data in memory.

        Time points are taken in the order the player will reach them, and only those the
        player's gate would let it move to (all shown channels' blocks in memory): never one
        beyond a time point still being read, so no main-thread time goes to a frame that is
        not next.
        """
        for t in self._upload_window(time.monotonic()):
            todo = [c for c in self._requests
                    if (v := self.series[c].maps[t]) is not None and not v.display
                    and not texture_for(v, self._requests[c][2])]
            if not todo:
                continue
            state = self._state(t)
            if state == "wait":
                return
            if state == "empty":
                continue
            c = todo[0]
            s = self.series[c]
            v = s.maps[t]
            render = self.session.main_view.render
            free = free_video_memory(render)
            if free is not None and free - self._frame_bytes // len(self._requests) < \
                    GPU_RESERVE_BYTES:
                self._resize_gpu(time.monotonic())  # the window shrinks to what is free
                return
            render.make_current()  # textures belong to this context
            s.copy_display_parameters(self._cur, t)
            im = v._update_image()  # also drops a texture left from another level
            if not (im._use_3d_texture and im._rendering_options.colormap_on_gpu):
                self._draw_ahead = False  # 2-D planes or CPU colours: not built ahead
                return
            pd = im._texture_3d_planes()
            pd._update_coloring()  # the colour table too: nothing left for the first draw
            table = getattr(pd, "colormap", None)
            if table is not None and table.data is not None:
                table.fill_opengl_texture()
            self.built += 1
            return

    # -- uploading textures ahead (upload.py) -----------------------------------------------

    def _ensure_uploader(self, render):
        """Make the uploader at the first use of graphics; give the path up where GL lacks what
        it needs."""
        if self._uploader is not None or not self._upload_ok:
            return
        backend = upload.GLBackend(render)
        try:
            backend.make_current()  # the functions are looked up in the current context
        except Exception as e:
            self._upload_off(f"no OpenGL context: {e!r}")
            return
        why = backend.check()
        if why:
            self._upload_off(why)
            return
        self._uploader = upload.Uploader(backend, log=self._upload_gave_up)

    def _upload_active(self):
        """True when textures ahead are uploaded through the pixel-unpack buffers: the path is on
        and the video memory budget holds the buffers and at least one frame besides the shown
        one."""
        return (self._upload_ok and self._uploader is not None and self._pool_n > 0
                and self._gpu_frames >= 2)

    def upload_now(self, volume, block, linear):
        """A texture of `block` uploaded now through the pool's warm buffers, for a volume of this
        series (the Volume, or its image, as render.py has it) whose texture ChimeraX is about to
        build with no finished one on offer; None when the upload path is not active, the volume
        is not of this series or the uploader cannot (no warm free buffers): the stock upload
        then builds it."""
        if getattr(self, "closed", False) or not self._upload_active():
            return None
        item = None
        for c, s in enumerate(self.series):
            for t, v in enumerate(s.maps):
                if v is not None and (v is volume or v._image is volume):
                    item = (c, t)
                    break
            if item is not None:
                break
        if item is None:
            return None
        texture = self._uploader.upload_now(item, block, linear)
        if texture is not None:
            self.sync_uploads += 1
            _trace.COUNTS.sync_upload_n += 1
        return texture

    def _upload_gave_up(self, reason):
        """The uploader has failed and cleaned up: textures are built the stock way from now on."""
        self._upload_ok = False
        self.session.logger.info(
            f"NGFF: uploading time points ahead through pixel buffers is off ({reason}); "
            "ChimeraX uploads them itself")

    def _upload_off(self, reason):
        """Turn the path off for good (clean up what is in flight)."""
        up, self._uploader = self._uploader, None
        was_on = self._upload_ok
        self._upload_ok = False
        if up is not None:
            try:
                up.close()
            except Exception:
                pass
        if was_on:
            self._upload_gave_up(reason)

    def _guarded(self, step):
        """Run a step of the upload; any failure turns the path off, never breaks drawing."""
        try:
            step()
        except Exception as e:
            self._upload_off(f"{e!r}")

    def _advance_uploads(self):
        """Move the uploads in flight on a stage and install the finished textures."""
        up = self._uploader
        if up is None:
            return
        n = upload.per_tick(self._frame_bytes // max(1, len(self._requests)), len(self._requests))
        if self._playing_now(time.monotonic()):
            # one time point of all its channels at most: each install is 4 to 10 ms of the main
            # thread, and the frame is drawn in the same tick
            done = up.advance(
                starts=n, ready=max(1, len(self._requests)), group=lambda item: item[1]
            )
        else:
            done = up.advance(starts=n, ready=n)
        i = 0
        try:
            while i < len(done):
                (c, t), block, texture = done[i]
                i += 1
                if self._uploader is not up:  # the path was turned off by the one before
                    up.discard(texture)
                    continue
                self._install(c, t, block, texture)
        except Exception:
            for _, _, texture in done[i:]:
                up.discard(texture)
            raise
        if self._uploader is up:
            up.trim_pool()

    def _upload_ahead(self):
        """Start uploading the next time points' blocks that are in memory, in the order the player
        reaches them, as many as the buffers and the video memory window allow.

        Only time points the player's gate would let it move to (every shown channel's blocks in
        memory), never one beyond a time point still being read, as in _draw_one_ahead."""
        up = self._uploader
        render = self.session.main_view.render
        block_bytes = self._frame_bytes // max(1, len(self._requests))
        started = 0
        most = upload.per_tick(block_bytes, len(self._requests))  # a whole time point, if need be
        now = time.monotonic()
        order = self._upload_window(now)
        first = self._awaited
        if first in self._gpu_wanted() and now - self._gate_waited < GATE_UPLOAD_S:
            # The player's gate waits for it (a jump to a far time point): before the ones the plan
            # reaches first, not after them.
            order = [first] + [t for t in order if t != first]
        else:
            first = None
        for t in order:
            todo = [c for c in self._requests
                    if c not in self._stock_channels
                    and (v := self.series[c].maps[t]) is not None and not v.display
                    and not texture_for(v, self._requests[c][2]) and not up.busy((c, t))]
            if not todo:
                continue
            state = self._state(t)
            if state == "wait":
                if t == first:
                    continue
                return
            if state == "empty":
                continue
            for c in todo:
                if started >= most:
                    return
                free = free_video_memory(render)
                if free is not None and free - block_bytes < GPU_RESERVE_BYTES:
                    self._no_room = True  # the gate does not wait for a texture that cannot come
                    self._resize_gpu(time.monotonic())  # the window shrinks to what is free
                    return
                entry = self.cache.data.get(self._key(c, t, self._requests[c][2]))
                if entry is None:
                    continue
                v = self.series[c].maps[t]
                linear = bool(getattr(v.rendering_options, "linear_interpolation", True))
                result = up.begin((c, t), entry.value, linear)
                if result == "started":
                    self._no_room = False
                    started += 1
                elif result == "full":
                    if upload.part_count(entry.value.shape, entry.value.dtype.itemsize) \
                            > max(0, up.pool_limit):
                        # the pool can never hold this block: the stock upload builds its texture
                        # and the gate does not wait for it
                        self._stock_channels = self._stock_channels | {c}
                        continue
                    return  # every buffer is in use: at a later tick
                else:  # unsupported block type, or the uploader gave up
                    self._upload_off("blocks of this type are not uploaded through buffers"
                                     if result == "unsupported" else result)
                    return

    def _parts_per_block(self):
        """Pixel-unpack buffers the biggest block of a shown channel goes through (upload.py cuts
        big blocks into slabs)."""
        geometries = list(self._geometries.values()) if self._geometries else []
        if self._geometry is not None:
            geometries.append(self._geometry)
        return max((upload.part_count(*g) for g in geometries), default=1)

    def _part_bytes(self):
        """Bytes of one of those buffers."""
        if self._geometry is None:
            return min(self._frame_bytes // max(1, len(self._requests)), upload.MAX_PART_BYTES)
        return upload.part_bytes(*self._geometry)

    def _warm_targets(self):
        """(bytes, count) of the buffers to have mapped once: for every buffer size the shown
        channels' blocks go through, the buffers of pool_n blocks of it, the biggest first, as many
        as the pool's limit and its sync reserve leave (channels at different steps need different
        sizes)."""
        up = self._uploader
        wants = {}
        for g in (list(self._geometries.values()) if self._geometries else []):
            size = upload.part_bytes(*g)
            wants[size] = max(wants.get(size, 0), upload.part_count(*g) * max(1, self._pool_n))
        room = up.pool_limit + up.sync_reserve  # the reserve is warmed too (of the biggest size)
        if not wants:
            return [(self._part_bytes(), room)]
        wants[max(wants)] += up.sync_reserve
        left, targets = room, []
        for size in sorted(wants, reverse=True):
            count = min(wants[size], left)
            left -= count
            if count > 0:
                targets.append((size, count))
        return targets

    def _warm_pool(self):
        """While nothing moves, map the pool's buffers once (one per tick): the driver pins the
        memory of a buffer at its first mapping, 0.3 ms per MB on the main thread, so that is spent
        here, not at a step of a player. Buffers are at most upload.MAX_PART_BYTES (30 ms). The
        sizes are those of the buffers the shown blocks take, so a tick does not make buffers the
        uploads then replace."""
        for nbytes, count in self._warm_targets():
            if self._uploader.warm(nbytes, count):
                return

    def _shown_built(self):
        """True when every shown channel's volume of the time point on screen has its texture."""
        for c, request in self._requests.items():
            v = self.series[c].maps[self._cur]
            if v is not None and not texture_for(v, request[2]):
                return False
        return True

    def _install(self, c, t, block, texture):
        tr = _trace.active
        if tr is None:
            return self._install_texture(c, t, block, texture)
        t0, built = time.perf_counter(), self.built
        try:
            return self._install_texture(c, t, block, texture)
        finally:
            tr.event("tex_install", c=c, t=t, ms=round(1000 * (time.perf_counter() - t0), 3),
                     ok=self.built != built)

    def _install_texture(self, c, t, block, texture):
        """Put a finished texture into volume c of time point t: build its Texture3dPlanes with the
        texture on offer (render.py's wrapper of _fill_textures keeps it instead of uploading),
        then the colour table, so the first draw has nothing to do. Deletes the texture when
        the volume cannot take it (it moved on, or has a texture for this region already)."""
        up = self._uploader
        s = self.series[c]
        v = s.maps[t]
        request = self._requests.get(c)
        entry = None if request is None or v is None else \
            self.cache.data.get(self._key(c, t, request[2]))
        if (entry is None or entry.value is not block or v.display
                or texture_for(v, request[2])):
            up.discard(texture)
            return
        offer = None
        try:
            render = self.session.main_view.render
            render.make_current()  # textures belong to this context
            s.copy_display_parameters(self._cur, t)
            # The image is brought to the volume's region first: one that still holds a texture of
            # another level drops it (as ChimeraX does at the next draw), so the planes built here
            # are for this block and take its texture.
            im = v._update_image()
            if not (im._use_3d_texture and im._rendering_options.colormap_on_gpu):
                up.discard(texture)  # 2-D planes or CPU colours: stock path
                self._upload_off(
                    "the image is not drawn as a 3-D texture with the colours on the GPU"
                )
                return
            with upload.offering(block, texture) as offer:
                pd = im._texture_3d_planes()
            if not offer.taken:
                up.discard(texture)  # the planes are for another block (region or step changed)
                self._upload_misses += 1
                if self._upload_misses >= 3:
                    self._upload_off("the textures are not the blocks ChimeraX draws")
                return
            self._upload_misses = 0
            pd._update_coloring()  # the colour table too: nothing left for the first draw
            table = getattr(pd, "colormap", None)
            if table is not None and table.data is not None:
                table.fill_opengl_texture()
            self.built += 1
        except BaseException:
            if offer is None or not offer.taken:
                up.discard(texture)
            raise

    def _uploaded(self, t):
        """Readiness check for the player's gate: the textures of time point t are uploaded. True
        where this path does not apply or cannot deliver (drawing ahead off or failed, the upload
        path off, no room in video memory for a frame ahead or for another block, t not one of the
        time points kept ready, a channel not in the store): the player then shows it as before.
        A False asks the uploads to go on (even with the camera moving, before play is noticed)."""
        if (not self._ahead_ok or not self._draw_ahead or not self._upload_active()
                or self._no_room or t not in self._gpu_wanted() or self._state(t) != "ready"):
            return True
        for c, request in self._requests.items():
            if c in self._stock_channels:
                continue  # its blocks cannot get buffers: the stock upload builds them, no waiting
            v = self.series[c].maps[t]
            if v is not None and not v.display and not texture_for(v, request[2]):
                self._gate_waited = time.monotonic()
                self._awaited = t
                return False
        return True

    # -- readiness (the player's gate) ----------------------------------------------

    def _state(self, t):
        """"ready" when every shown channel's block of time point t is in memory, "empty"
        when one is known to have no data in the store (it will not come), else "wait"."""
        empty = False
        for c, (_, _, region) in self._requests.items():
            if self.series[c].maps[t] is None:
                continue
            for key in dict.fromkeys((self._key(c, t, region),
                                      self._key(c, t, self._own_region[c]))):
                if key in self.cache.data:
                    continue
                if key in self._empty:
                    empty = True
                else:
                    return "wait"
        return "empty" if empty else "ready"

    def ready(self, t):
        """True when the player can move to time point t without waiting for anything on the
        main thread: its blocks are in memory (or cannot come: not in the store) and every
        check in ready_extra (later stages, e.g. texture uploaded) agrees. Also tells the
        read-ahead to head for t when it is not among the time points wanted."""
        if self.closed or not self._requests or t == self._cur:
            return True
        if self._state(t) == "wait":
            if not self._can_place(t):
                return True  # the cache cannot hold it beside the shown one: read as before
            self._head_for(t)
            self._why = "blocks"
            return False
        if self._hint == t:
            self._hint = None
        ok = all(check(t) for check in self.ready_extra)
        if not ok:
            self._why = "texture"
        return ok

    def in_memory(self, t):
        """True when time point t can be shown without a read on the main thread: its blocks are in
        memory (or cannot come: not in the store). The scrub gate's question; unlike `ready` it asks
        nothing of the later stages and does not steer the read-ahead."""
        return (self.closed or not self._requests or t == self._cur
                or self._state(t) != "wait")

    def trace_state(self, t):
        """(resident, textured) of time point t for the `step` / `scrub` events (tracing only):
        its blocks are all in memory (the gate's meaning), and every shown channel has a texture."""
        textured = all(
            texture_for(self.series[c].maps[t], r[2]) for c, r in self._requests.items()
            if self.series[c].maps[t] is not None)
        return self._state(t) == "ready", textured

    def head_for(self, t):
        """A scrub heads for t: read it next (`_head_for`, whether or not `_can_place` it)."""
        self._scrub_target = t
        self._head_for(t)

    def scrub_stepped(self):
        """The slider moved this series (player.note_scrub): keep the garbage collector frozen for
        PLAYER_ACTIVE_S. Not a player: play mode is not entered."""
        self._scrub_at = time.monotonic()

    def set_loop(self, loop):
        """The player goes round time points loop = (first, last) (None: the whole series, or not
        looping): plan for that loop, so its time points are kept ready, not the ones past its
        end."""
        if loop is not None:
            first, last = loop
            if not (0 <= first < last < self.nt - 1 or 0 < first < last < self.nt):
                loop = None  # the whole series, or no loop
        loop = None if loop is None else (int(loop[0]), int(loop[1]))
        if loop != self._loop:
            self._loop = loop
            self._signature = None  # replan at the next tick

    def _can_place(self, t):
        """True when the read-ahead can bring time point t in: it is wanted, or the cache holds
        two or more time points, so a hint puts it next after the shown one."""
        return t in self._wanted or self._capacity is None or self._capacity >= 2

    def _head_for(self, t):
        """The player is waiting for t: read it next, ahead of the time points the schedule puts
        before it (a jump to a far time point, a loop over part of a series that wraps to a time
        point the direction of travel puts behind)."""
        if self._hint == t:
            return
        if t in self._wanted:
            if self._wanted.index(t) < self._flight():
                return  # among the first to be read, or running: nothing to change
        self._hint = t
        self._signature = None  # replan at the next tick

    def _key(self, c, t, region):
        """Data cache key for time t of channel c shown with `region` (shape computed once)."""
        shape = self._shapes.get((c, region))
        v = self.series[c].maps[t]
        if shape is None:
            self._shapes[(c, region)] = shape = block_shape(self.series[c].maps[t], region)
        sub, origin, size, step = shape
        return level_grids(v.data)[sub], origin, size, step

    def _is_own(self, key):
        """True for the block of a channel's own region at a time point where it is not the block
        shown (`_state` needs both; the own one is small)."""
        try:
            grid = key[0]
            cur = self._requests.get(grid.c)
            if cur is None:
                return False
            return (key == self._key(grid.c, grid.t, self._own_region[grid.c])
                    and key != self._key(grid.c, grid.t, cur[2]))
        except Exception:
            return False

    def _time_urgency(self, t):
        """How far time point t is from being needed: its steps ahead; under a resident plan its
        index in the plan, and `nt` more than its steps ahead when it is not in it."""
        if self._plan_kind != "resident":
            return schedule.score(t, self._cur, self._dir, self.nt, self._loop)
        # round the loop, the whole series for no loop: the time point just passed is the one
        # needed last, not (as behind the shown one on a plain plan) the next after it
        score = schedule.score(t, self._cur, self._dir, self.nt, self._loop or (0, self.nt - 1))
        if self._rank_src is not self._wanted:
            self._rank_src = self._wanted
            self._rank = {w: i for i, w in enumerate(self._wanted)}
        rank = self._rank.get(t)
        return self.nt + score if rank is None else float(rank)

    def _urgency(self, key):
        grid = key[0]
        if self._is_own(key):
            # never stale, and below every shown block: evicted last
            return self._time_urgency(grid.t) - 2 * self.nt
        cur = self._requests.get(grid.c)
        stale = 0.0 if cur is None or cur[0] == grid.level else 1e6
        if grid.t == self._hint:
            return stale + 0.5  # the player is waiting for it: next after the shown one
        return stale + self._time_urgency(grid.t)

    def _retry_due(self):
        return bool(self._empty) and time.monotonic() - self._empty_checked > EMPTY_RETRY_S

    def _build_todo(self):
        """Blocks to read, most urgent first: the wanted time points, visible channels."""
        wanted = set(self._wanted)
        for key, fut in list(self._inflight.items()):
            if key[0].t not in wanted and fut.cancel():
                del self._inflight[key]
                self.cache.give_back(self._outs.pop(key, None))
        now = time.monotonic()
        self._empty_checked = now
        self._todo = []
        order = self._wanted
        if self._hint in order:  # the player waits for it: before the rest, wherever it is planned
            order = [self._hint] + [t for t in order if t != self._hint]
        for t in order:
            for c, (_, _, region) in self._requests.items():
                v = self.series[c].maps[t]
                if v is None:
                    continue
                # The block to show, and the one ChimeraX reads for this volume's own
                # region before the player copies the shown frame's region onto it.
                own = self._own_region[c]
                for key in dict.fromkeys((self._key(c, t, region), self._key(c, t, own))):
                    if key in self.cache.data or key in self._inflight:
                        continue
                    if now - self._empty.get(key, -EMPTY_RETRY_S) < EMPTY_RETRY_S:
                        continue
                    self._todo.append(key)
        self._todo.reverse()  # pop() takes the most urgent

    def _own_slots(self, limit):
        """Own-region blocks read at once: OWN_IN_FLIGHT beside big shown blocks, else as many as
        the shown ones (`limit`)."""
        return OWN_IN_FLIGHT if self._big_blocks else max(OWN_IN_FLIGHT, limit)

    def _submit(self):
        """Start reads, most urgent first, until the limit on blocks in flight."""
        limit = self._in_flight_limit()
        own_slots = self._own_slots(limit)
        own = sum(1 for key in self._inflight if self._is_own(key))
        shown = len(self._inflight) - own
        kept = []  # blocks whose kind has no free slot: they stay, in order
        while self._todo and (shown < limit or own < own_slots):
            key = self._todo.pop()
            if self._is_own(key):
                if own >= own_slots:
                    kept.append(key)
                    continue
                own += 1
            else:
                if shown >= limit:
                    kept.append(key)
                    continue
                shown += 1
            self._start(key)
        self._todo.extend(reversed(kept))

    def _play_span(self):
        """Time points of the plan the player reaches next: the shown one and AHEAD_FRAMES more (at
        most those of the loop it goes round)."""
        n = 1 + AHEAD_FRAMES
        if schedule.in_loop(self._cur, self._loop):
            n = min(n, self._loop[1] - self._loop[0] + 1)
        return n

    def player_stepped(self):
        """A player of this series ran on this frame (player.note_step calls it at every frame the
        player runs, held or not): the series plays, from its first move."""
        now = time.monotonic()
        if not self._player_active(now):
            self._play_pending = True  # a player starts: the next tick goes to play mode
            tr = _trace.active
            if tr is not None:
                tr.event("player", state="start", loop=self._loop)
        self._player_at = now

    def _player_active(self, now):
        return now - self._player_at < PLAYER_ACTIVE_S

    def _is_playing(self, now):
        """True for a series that plays or is scrubbed: its player is running, or it has moved
        PLAYING_STREAK times in one direction."""
        return self.direction.playing or self._player_active(now)

    def _playing_now(self, now):
        """True while a series plays: its player is running (from its first move), or it has moved
        less than IDLE_S ago, in one direction several times."""
        return self._player_active(now) or (
            self.direction.playing and now - self._idle_since < IDLE_S
        )

    def _enter_play(self):
        """A player has started: cancel the uploads started while nothing moved that the player will
        not reach (the whole video memory window, behind it too), as they would be installed one
        time point a tick, in the ticks of its first frames."""
        up = self._uploader
        if up is None or not self._playing_now(time.monotonic()):
            return
        keep = set(self._ahead_order()[:self._play_span()])
        keep.add(self._cur)
        up.cancel(lambda item: item[1] in keep)

    def _hold_reads(self):
        """True until the first image is on screen (the shown time point has its texture): reads and
        textures ahead wait for it (see FIRST_IMAGE_WAIT_S). Also false for a session with no
        graphics and when no volume is shown."""
        if not self._reads_held:
            return False
        try:
            wait = (self._requests and self.session.main_view.render is not None
                    and not self._shown_built()
                    and time.monotonic() - self._born < FIRST_IMAGE_WAIT_S)
        except Exception:
            wait = False
        if wait:
            return True
        self._reads_held = False
        return False

    def _flight(self):
        """Blocks that may be read at once: through the decode pool, its limit; else _in_flight."""
        return self._decode_flight if self._decode_on() else self._in_flight

    def _in_flight_limit(self):
        """Blocks to read at once now: `_flight()` (the decode pool's limit while it serves, else
        _in_flight), but IN_FLIGHT_QUIET while a series plays and the time points it reaches next are
        all in memory (the player is not waiting for a read). The cap holds with the pool too:
        without it the pool reads the evicted time points of a loop at its full limit while the
        player replays, and the replay slows (cap 70 GB, pass 2: 9.4 fps against 13.6)."""
        if self._decode is not None:
            self._note_decode()
        flight = self._flight()
        now = time.monotonic()
        if (flight > IN_FLIGHT_QUIET and self._playing_now(now)
                and all(self._state(t) != "wait" for t in self._ahead_order()[1:self._play_span()])):
            return IN_FLIGHT_QUIET
        return flight

    def _submit_hint(self):
        """Start the reads of the time point the player waits for at once, whatever is in flight
        (they are the first of the todo list: its urgency is next after the shown one)."""
        own_slots = self._own_slots(self._in_flight_limit())
        own = sum(1 for key in self._inflight if self._is_own(key))
        kept = []
        while self._todo and self._todo[-1][0].t == self._hint:
            key = self._todo.pop()
            if self._is_own(key):
                if own >= own_slots:
                    kept.append(key)
                    continue
                own += 1
            self._start(key)
        self._todo.extend(reversed(kept))

    def _start(self, key):
        if key in self.cache.data or key in self._inflight:
            return
        out = self._take_out(key)
        if out is not None:
            self._outs[key] = out
        self._inflight[key] = self._pool.submit(self._read, key, out)

    def _take_out(self, key):
        """A recycled array for the block of `key`, or None (also when the grid cannot read
        into one)."""
        grid, origin, size, step = key
        try:
            kind = type(grid)
            can = self._can_out.get(kind)
            if can is None:
                params = inspect.signature(grid.read_ahead).parameters
                can = self._can_out[kind] = "out" in params
            if not can:
                return None
            shape = [1 + (int(n) - 1) // int(st) for n, st in zip(size, step, strict=False)][::-1]
            return self.cache.take_buffer(shape, grid.value_type, self._urgency(key))
        except Exception:
            return None

    def _drop_stats(self, a):
        """The array is about to hold other data: its histogram is not valid any more."""
        self._stats.pop(id(a), None)

    def _read(self, key, out):
        grid, origin, size, step = key
        try:
            decoded = None
            report = {}  # the read's report (chunks, missing, bytes), kept for the trace
            tr = _trace.active
            t0 = time.perf_counter()
            if self._decode_on():
                try:
                    decoded = self._decode.read(grid, origin, size, step, out, report=report)
                except PoolUnavailable as e:
                    decoded = None  # read it here
                    if tr is not None:
                        tr.event("decode_fallback", c=grid.c, t=grid.t, level=grid.level,
                                 reason=str(e))
            thread = threading.current_thread().name
            if decoded is not None:
                m, complete, triple, read_s, hist_s = decoded
                stats = make_stats_from(*triple) if complete and triple is not None else None
                self.timings.append((grid.t, read_s, hist_s))
                # info: (read start on the perf_counter clock, read s, histogram s, encoded bytes
                # (None: not counted), thread) for the trace
                info = (t0, read_s, hist_s, report.get("bytes"), thread)
                self._note_report(key, report)
                self._done.put((key, m if complete else None, stats, None, out, info))
                return
            t0 = time.perf_counter()
            kw = {} if out is None else {"out": out}
            if _takes_extra(grid):
                kw["extra"] = report = {}
            m, complete = grid.read_ahead(origin, size, step, **kw)
            t1 = time.perf_counter()
            stats = None
            if complete:
                from .stats import can_count
                if can_count(m):
                    stats = make_stats(m)
            hist_s = time.perf_counter() - t1
            self.timings.append((grid.t, t1 - t0, hist_s))
            info = (t0, t1 - t0, hist_s, report.get("bytes"), thread)
            self._note_report(key, report)
            self._done.put((key, m if complete else None, stats, None, out, info))
        except BaseException as e:  # reported on the main thread
            self._done.put((key, None, None, e, out, None))

    def _take_results(self):
        took = False
        while True:
            try:
                key, m, stats, error, out, *rest = self._done.get_nowait()
            except queue.Empty:
                break
            took = True
            self._inflight.pop(key, None)
            self._outs.pop(key, None)
            tr = _trace.active
            report = self._reports.pop(key, None) if self._reports else None
            if error is not None:
                if tr is not None:
                    self._trace_drop(tr, key, "error")
                if not self._failed:
                    self._failed = True
                    self.session.logger.warning(f"NGFF prefetch read failed: {error!r}")
                # Look again in EMPTY_RETRY_S, not at once: a dead remote store would otherwise be
                # retried in a tight loop (2000 failed reads a second in a test).
                self._empty[key] = time.monotonic()
                self.cache.give_back(out)
                continue
            grid, origin, size, step = key
            if m is not None and rest and rest[0] is not None:
                self._count_block(key, m, rest[0])
            if tr is not None and rest and rest[0] is not None:
                self._trace_block(tr, key, m, rest[0], report)
            if m is None:
                if tr is not None:
                    self._trace_drop(tr, key, "empty")
                self._empty[key] = time.monotonic()  # not written yet: look again later
                self.cache.give_back(out)
                continue
            self._empty.pop(key, None)
            if key in self.cache.data or grid.t not in set(self._wanted):
                if tr is not None:
                    self._trace_drop(tr, key, "dup" if key in self.cache.data else "unwanted")
                self.cache.give_back(m)
                continue
            grid.cache_data(m, origin, size, step)
            self.reads += 1
            if tr is not None:
                self._trace_block_event(tr, "handed", key)
            if stats is not None:
                self._set_stats(m, stats)
        return took

    def _note_report(self, key, report):
        """Keep the read's report (chunks, missing) for the `block` event, while tracing."""
        if _trace.active is not None:
            self.__dict__.setdefault("_reports", {})[key] = report

    def _trace_block_event(self, tr, name, key, **fields):
        try:
            grid = key[0]
            tr.event(name, c=grid.c, t=grid.t, level=grid.level,
                     kind="own" if self._is_own(key) else "shown", **fields)
        except Exception:
            pass  # a hook never breaks reading

    def _trace_block(self, tr, key, m, info, report):
        """The `block` event: one read, as `_read` timed it (`info`), with its report."""
        t0, read_s, hist_s, enc, thread = info
        report = report or {}
        self._trace_block_event(
            tr, "block", key, thread=thread, start=round(t0 - tr.t0, 3),
            read_ms=round(1000 * read_s, 3), hist_ms=round(1000 * hist_s, 3), enc_bytes=enc,
            dec_bytes=None if m is None else int(getattr(m, "nbytes", 0)),
            chunks=report.get("chunks"), missing=report.get("missing"))

    def _trace_drop(self, tr, key, reason):
        self._trace_block_event(tr, "drop", key, reason=reason)

    def _count_block(self, key, m, info):
        """Add a block that was read (`info` as _read made it) to `block_stats`, and to
        `rereads_by` when this (channel, time point, level, kind) was read before."""
        try:
            grid = key[0]
            level = grid.level
            kind = "own" if self._is_own(key) else "shown"
            if self.block_stats is None:
                self.block_stats, self._seen, self.rereads_by = {}, set(), {}
            row = self.block_stats.setdefault(level, [0, 0.0, 0.0, 0, 0])
            row[0] += 1
            row[1] += info[1]
            row[2] += info[2]
            row[3] += info[3] or 0
            row[4] += int(getattr(m, "nbytes", 0))
            seen = (grid.c, grid.t, level, kind)
            if seen in self._seen:
                self.rereads_by[level] = self.rereads_by.get(level, 0) + 1
            else:
                self._seen.add(seen)
        except Exception:
            pass  # a counter never breaks reading

    def _set_stats(self, m, stats):
        ident = id(m)
        self._stats[ident] = (weakref.ref(m, lambda _, i=ident: self._stats.pop(i, None)), stats)

    # -- histograms -----------------------------------------------------------

    def _want_stats(self):
        """Count the histogram of the blocks on screen that nobody has counted: ChimeraX read
        them itself (a time point typed or dragged to, the first one shown), and the Volume Viewer
        asks for their histogram on the main thread a moment later. One thread does it, off the
        main thread; a later request finds the result (or waits for what is left of it)."""
        if self.closed:
            return
        from .stats import can_count

        try:
            for c, (_, _, region) in self._requests.items():
                entry = self.cache.data.get(self._key(c, self._cur, region))
                if entry is None:
                    continue
                m = entry.value
                ident = id(m)
                if ident in self._stats or ident in self._stats_pending or not can_count(m):
                    continue
                if self._stats_pool is None:
                    self._stats_pool = ThreadPoolExecutor(
                        1, thread_name_prefix="chimerax-ngff-stats")
                self._stats_pending[ident] = (m, self._stats_pool.submit(make_stats, m))
        except Exception:
            pass  # the histogram is counted when it is asked for, as before

    def _collect_stats(self):
        """Take the histograms the stats thread has finished."""
        for ident, (m, fut) in list(self._stats_pending.items()):
            if not fut.done():
                continue
            del self._stats_pending[ident]
            try:
                self._set_stats(m, fut.result())
            except Exception:
                pass  # counted on the main thread when asked for, as before

    def stats_now(self, m):
        """A histogram of block m to use at once, on the main thread: the prefetched one, else the
        one being counted (waited for up to STATS_WAIT_S), else a cheap estimate from a small
        sample (make_stats(approx=True)); never the exact walk of the whole block."""
        counts = _trace.COUNTS
        counts.stats_now_n += 1
        ms = self.stats_for(m)
        if ms is not None:
            return ms
        root = _root(m)
        item = self._stats_pending.get(id(root))
        waited = 0.0
        if item is not None and item[0] is root:
            t0 = time.perf_counter()
            try:
                item[1].result(timeout=STATS_WAIT_S)
            except Exception:
                pass
            waited = time.perf_counter() - t0
            counts.stats_now_s += waited
            self._collect_stats()
            ms = self.stats_for(m)
            if ms is not None:
                self._trace_stats_now(waited, False)
                return ms
        counts.stats_approx_n += 1
        self._trace_stats_now(waited, True)
        return make_stats(m, approx=True)

    def _trace_stats_now(self, waited, approx):
        tr = _trace.active
        if tr is not None:
            tr.event("stats_now", wait_ms=round(1000 * waited, 3), approx=approx)

    def stats_for(self, m):
        """Prefetched statistics when m is a whole prefetched block, else None."""
        root = _root(m)
        item = self._stats.get(id(root))
        if item is None or item[0]() is not root:
            return None
        if m.shape != root.shape or m.strides != root.strides:
            return None
        return item[1]


def with_hint(wanted, hint, capacity):
    """`wanted` with time point `hint` (the one the player waits for) put next after the shown
    one, if it is not among them; still at most `capacity` time points."""
    if hint is None or hint in wanted or capacity < 2:
        return wanted
    return wanted[:1] + [hint] + wanted[1:capacity - 1]


def level_grids(data):
    """The level grids of a volume's data, keyed by subsampling cell: its `available_subsamplings`,
    or `{(1, 1, 1): data}` for a bare grid (a single-level store is not wrapped in a
    SubsampledGrid)."""
    levels = getattr(data, "available_subsamplings", None)
    return levels if levels is not None else {(1, 1, 1): data}


def block_shape(volume, region):
    """(subsampling, origin, size, step) of the block ChimeraX asks for to show `region`.

    Mirrors Volume.region_matrix and SubsampledGrid.matrix, so a prefetched block is stored
    under the key ChimeraX looks up. The same for every time point of a series. A bare grid
    (no `choose_subsampling`) is read by GridData.matrix at full resolution: subsampling (1, 1, 1).
    """
    origin, size, step = volume.step_aligned_region(region)
    choose = getattr(volume.data, "choose_subsampling", None)
    sub = (1, 1, 1) if choose is None else tuple(choose(step)[0])
    return (sub,
            tuple(i // s for i, s in zip(origin, sub, strict=False)),
            tuple((n + s - 1) // s for n, s in zip(size, sub, strict=False)),
            tuple(i // s for i, s in zip(step, sub, strict=False)))


def block_request(volume, region):
    """(level grid, origin, size, step): the data cache key for `region` of this volume."""
    sub, origin, size, step = block_shape(volume, region)
    return level_grids(volume.data)[sub], origin, size, step


def _use_fast_stats(volume, prefetcher):
    """Make this volume's histogram come from stats.py, not ChimeraX's single-threaded walk."""
    import types

    from chimerax.map.volume import Volume

    from .stats import can_count

    def matrix_value_statistics(self, read_matrix=True):
        ms = self.matrix_stats
        if ms:
            return ms
        if getattr(self.data, "ignore_pad_value", None) is None:
            matrices = self.displayed_matrices(read_matrix)
            if len(matrices) == 1 and can_count(matrices[0]):
                m = matrices[0]
                if prefetcher.closed:
                    self.matrix_stats = make_stats(m)
                else:
                    self.matrix_stats = prefetcher.stats_now(m)
                return self.matrix_stats
        return Volume.matrix_value_statistics(self, read_matrix)

    volume.matrix_value_statistics = types.MethodType(matrix_value_statistics, volume)


def series_of(models):
    """The MapSeries (one per channel) among the opened models, if there is a time series."""
    from chimerax.map.volume import MultiChannelSeries
    from chimerax.map_series import MapSeries

    found = []
    for m in models:
        if isinstance(m, MultiChannelSeries):
            found.extend(m.map_series)
        elif isinstance(m, MapSeries):
            found.append(m)
    return [s for s in found if len(s.maps) > 1]


def shown_view(models):
    """(level, time point) of what the opened models show now: the finest level any shown volume
    reads at its current step, and the time point of the first shown one; (0, 0) if unknown."""
    from chimerax.map.volume import Volume

    best = None
    for m in models:
        for v in m.all_models():
            if not isinstance(v, Volume) or not v.display:
                continue
            try:
                grid = block_request(v, v.region)[0]
            except Exception:
                continue
            if best is None or grid.level < best[0]:
                best = (grid.level, grid.t)
    return best or (0, 0)


def start(session, models, on_view=None):
    """Prefetcher for the opened models, or None (no series, or prefetch turned off).

    on_view(level, t), when given, is called on the main thread whenever the shown level or time
    point changes (the S3 mirror's planner uses it to fetch what is needed next first)."""
    budget = budget_bytes()
    series = series_of(models)
    if budget <= 0 or not series:
        return None
    prefetcher = Prefetcher(session, series, budget, on_view)
    live = [p for p in getattr(session, "ngff_prefetchers", []) if not p.closed]
    session.ngff_prefetchers = live + [prefetcher]
    _trace.attach(prefetcher)  # samples it when a trace runs; CHIMERAX_NGFF_TRACE starts one
    session.logger.info(f"Reading time points ahead in the background "
                        f"(up to {budget / 2**30:.0f} GB of memory and "
                        f"{(gpu_cap_bytes() or 0) / 2**30:.0f} GB of video memory)")
    return prefetcher
