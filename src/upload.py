"""Upload the 3-D texture of a time point without stopping the main thread.

ChimeraX uploads a texture with glTexImage3D on the main thread: 45 ms for each 453 MB channel
of a full-resolution 8-bit time point, 90 to 150 ms for a frame of two channels, and the window
freezes for that long at every step. Here a channel's block goes through a pixel-unpack buffer
(PBO) in stages, each of them a few milliseconds at most on the main thread:

  a. main thread: texture storage allocated (immutable, glTexStorage3D, where the context has it:
     the first glTexSubImage3D into a glTexImage3D texture cost 45 to 55 ms in the driver, twice
     per time point), PBOs from a small reused pool mapped;
  b. worker threads: the block copied into the mapped memory (memcpy, no GIL, no GL);
  c. a later tick, main thread: buffer unmapped, glTexSubImage3D from it (the call returns at
     once, the DMA runs in the GPU), a fence inserted;
  d. a later tick: the fence has signalled, so the texture is ready to be drawn.

A block bigger than MAX_PART_BYTES goes through several buffers, one per slab of z planes, each
with its own copy, glTexSubImage3D and fence; the texture is ready when every slab's fence has
signalled. The driver pins a buffer's memory the first time it is mapped (0.3 ms per MB, on the main
thread), so a buffer is never bigger than a tick can afford, and a buffer that was never mapped is
mapped at most once per tick.

Every GL call is made by the thread that calls the Uploader (the main thread, with the main
view's context current); the workers only copy memory. At most pool_limit blocks are in flight
(each holds a PBO), and the pool is part of the video memory the prefetcher accounts for.

This module does not import chimerax or OpenGL at module level: the stages are driven by a
backend (GLBackend here, a fake in the tests), so the scheduling and state logic is tested
without a GPU. Textures the uploader finishes are handed to ChimeraX's Texture3dPlanes through
offering()/claim(), which render.py's wrapper of Texture3dPlanes._fill_textures calls.
"""

import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor

import numpy as np

COPY_THREADS = 8  # worker threads copying into the mapped buffer (8-16 ms per 453 MB channel)
COPY_SLABS = 16  # pieces a block is cut into along z for the workers
MAX_POOL = 3  # blocks the pool holds buffers for, at most (full-resolution blocks)
MAX_POOL_BYTES = 3 * 2**30 // 2  # smaller blocks get more buffers, up to this many bytes of them...
MAX_POOL_COUNT = 8  # ...and this many blocks
MAX_PART_BYTES = 96 * 2**20  # a pixel-unpack buffer is at most this big (a block goes in several)
COLD_MAP_MIN_BYTES = 16 * 2**20  # a buffer this big that was never mapped is mapped once a tick
COLD_MAPS_PER_TICK = 1
# A tick sends at most this much to the GPU, and at least one buffer. The GPU copies from the
# buffers at 42 to 49 GB/s (measured on the RTX PRO 6000) and the main thread only issues the call
# (0.1 ms per buffer), so the limit is what the GPU may spend between two frames: 10 ms of copying
# is 450 MB. A whole 8-bit full-resolution channel is 434 MiB, so the limit is a little over it:
# one channel goes in a tick, not a channel and a bit of the next (a loop of 100 full-resolution
# time points replayed at 28 frames a second with it, 3.4 with 128 MiB, stalls of the main thread
# under 35 ms).
SEND_BYTES = 512 * 2**20
MAX_STARTS = (
    1  # uploads started (and sent to the GPU) in one tick, at most (per_tick for small blocks)
)
MAX_READY = 1  # uploads finished (fence signalled, installed in a volume) in one tick, at most
# Small blocks go two to a tick, so that a time point of two channels does not take two ticks (at 35
# to 40 ms a tick that held the first pass at half resolution to 12 frames a second). Each upload
# costs the main thread 10 to 25 ms whatever its size (the buffer, the fence, the colour table, the
# texture), so never more than MAX_PER_TICK (four of them made ticks of 100 to 150 ms at the level
# the series opens at); a tick takes about TICK_BYTES of blocks.
TICK_BYTES = 128 * 2**20
MAX_PER_TICK = 2
FENCE_TIMEOUT_S = 10.0  # a fence not signalled after this long means the GPU is stuck: give up
POOL_IDLE_S = 600.0  # the pool is freed after this long with no upload in flight
# The first time a buffer is mapped the driver pins the whole buffer, whatever range is mapped:
# 0.3 ms per MB (measured on the RTX PRO 6000: 133 ms for 432 MB, 268 ms for 864 MB, 1 ms for
# 1 MB; mapping a 24 MB slice first costs the same as mapping all of it; glBufferStorage and
# persistent mapping do not change it), on the main thread; a buffer deleted and made again reuses
# the pinned memory at no cost. So no buffer is bigger than MAX_PART_BYTES (30 ms to pin) and
# at most COLD_MAPS_PER_TICK of them are pinned in a tick, by an upload or by warm(); warm() does
# it while nothing is moving, so playing finds every buffer ready.
SUPPORTED_DTYPES = ("uint8", "uint16")  # R8 and R16 textures, as Texture.texture_format makes

# GL constants the backend needs (numbers from the registry; PyOpenGL has the names too)
GL_ALREADY_SIGNALED = 0x911A
GL_CONDITION_SATISFIED = 0x911C
GL_WAIT_FAILED = 0x911D
GL_SYNC_GPU_COMMANDS_COMPLETE = 0x9117
GL_SYNC_FLUSH_COMMANDS_BIT = 1


class Unsupported(Exception):
    """This block cannot take the PBO path (the stock upload will do it)."""


def supported(block):
    """True when `block` can go through a PBO: a C-contiguous 3-D uint8 or uint16 array."""
    return (
        isinstance(block, np.ndarray)
        and block.ndim == 3
        and block.size > 0
        and block.dtype.name in SUPPORTED_DTYPES
        and block.flags.c_contiguous
    )


def same_block(a, b):
    """True when a and b are the same array or two views of the same memory with the same shape,
    strides and type (so the same values)."""
    if a is b:
        return True
    try:
        return (
            a.shape == b.shape
            and a.strides == b.strides
            and a.dtype == b.dtype
            and a.__array_interface__["data"][0] == b.__array_interface__["data"][0]
        )
    except Exception:
        return False


def split_planes(nz, plane_bytes):
    """The z ranges [(z0, z1), ...] a block of nz planes of plane_bytes goes through: slabs of
    equal height (the last may be shorter), each of at most MAX_PART_BYTES (one plane may be
    more)."""
    if nz <= 0:
        return []
    tallest = max(1, MAX_PART_BYTES // max(1, plane_bytes))  # planes a buffer can hold
    height = -(-nz // -(-nz // tallest))  # as few slabs as that takes, of equal height
    return [(z, min(z + height, nz)) for z in range(0, nz, height)]


def part_bytes(shape, itemsize):
    """Bytes of the pixel-unpack buffers a block of this shape (z, y, x) goes through."""
    nz, ny, nx = shape
    parts = split_planes(nz, ny * nx * itemsize)
    return max((z1 - z0 for z0, z1 in parts), default=0) * ny * nx * itemsize


def part_count(shape, itemsize):
    """How many buffers a block of this shape (z, y, x) goes through."""
    nz, ny, nx = shape
    return len(split_planes(nz, ny * nx * itemsize))


def per_tick(block_bytes, channels=1):
    """Uploads of blocks of block_bytes to start, and to finish, in one tick: as many as make about
    TICK_BYTES, between MAX_STARTS and MAX_PER_TICK, and at least `channels` (every channel of a
    time point can start in one tick; what goes to the GPU in it is limited by SEND_BYTES)."""
    return max(MAX_STARTS, channels, min(MAX_PER_TICK, TICK_BYTES // max(1, block_bytes)))


def pool_size(budget, block_bytes, most=None):
    """How many PBOs the pool may hold for blocks of block_bytes inside a video memory `budget`.

    At most a quarter of the budget goes to the pool, and `most` buffers (by default MAX_POOL,
    more for small blocks: as many as hold MAX_POOL_BYTES, at most MAX_POOL_COUNT); 0 (use the
    stock upload) when even one buffer would leave the budget too small to hold the buffers and
    two textures."""
    if block_bytes <= 0:
        return 0
    if most is None:
        most = max(MAX_POOL, min(MAX_POOL_COUNT, MAX_POOL_BYTES // block_bytes))
    blocks = int(budget // block_bytes)
    if blocks < 4:
        return 0
    return max(1, min(most, blocks // 4))


# -- handing a finished texture to ChimeraX --------------------------------------------------


class Offer:
    """A finished texture for the block it holds, offered to the Texture3dPlanes about to be
    built."""

    def __init__(self, block, texture):
        self.block = block
        self.texture = texture
        self.taken = False

    def __enter__(self):
        global _offer
        _offer = self
        return self

    def __exit__(self, *exc):
        global _offer
        _offer = None
        return False


_offer = None


def offering(block, texture):
    """with offering(block, texture) as offer: build the planes; offer.taken says if they used
    it."""
    return Offer(block, texture)


def offered():
    """True while a texture is on offer (cheap test for the _fill_textures wrapper)."""
    return _offer is not None


def claim(block):
    """The texture on offer if it holds `block` (same memory, shape and type), else None. Taking it
    passes its ownership (deleting it) to the caller."""
    offer = _offer
    if offer is None or offer.taken or not same_block(block, offer.block):
        return None
    offer.taken = True
    return offer.texture


# -- the staged uploader ---------------------------------------------------------------------


class _Buffer:
    def __init__(self, pbo, nbytes):
        self.pbo = pbo
        self.nbytes = nbytes
        self.busy = False
        self.warm = False  # mapped once already (the driver has pinned its memory)
        self.last_used = time.monotonic()


class _Part:
    """One slab of planes of a block, through one buffer."""

    def __init__(self, buf, z0, z1):
        self.buf = buf
        self.z0, self.z1 = z0, z1
        self.dst = None  # the mapped memory as an array, until unmapped
        self.futures = []
        self.fence = None
        self.sent_at = 0.0
        self.state = "new"  # new -> copying (mapped) -> fenced -> done


class _Entry:
    def __init__(self, item, block, texture, parts):
        self.item = item
        self.block = block  # held until the workers are done (the cache recycles unheld arrays)
        self.texture = texture
        self.parts = parts
        self.nbytes = block.nbytes
        self.sync = False  # made by upload_now: its texture is the caller's, not handed on

    @property
    def state(self):
        """ "copying" until every slab has been sent to the GPU, then "fenced"."""
        return "fenced" if all(p.state in ("fenced", "done") for p in self.parts) else "copying"

    @property
    def futures(self):
        return [f for p in self.parts for f in p.futures]

    @property
    def buf(self):
        return self.parts[0].buf


class Uploader:
    """Stages the upload of blocks into textures; see the module docstring.

    begin(item, block, linear) starts one (a); advance() does (c) and (d) for the ones that
    are ready and returns the finished ones as (item, block, texture): the caller owns those
    textures. All of it on the calling (main) thread; `backend` makes the GL calls.
    """

    tick_max_s = 0.0  # the longest call recorded in `timings` since the start (never reset)

    def __init__(self, backend, workers=COPY_THREADS, log=None, pool_limit=MAX_POOL):
        self.backend = backend
        self.log = log  # called once with the reason when the path is given up
        self.pool_limit = pool_limit
        self.sync_reserve = (
            0  # warm buffers only upload_now may take (the pool holds this many more)
        )
        self.disabled = None  # reason, once the path is off (every later begin() says "off")
        self.entries = []  # in flight, oldest first
        self.pool = []
        self.started = 0
        self.finished = 0
        self.timings = deque(maxlen=20000)  # (what, seconds) of each begin / advance / cancel call
        self._workers = workers
        self._executor = None
        self._last_active = time.monotonic()
        self._cold_left = COLD_MAPS_PER_TICK  # buffers that may still be mapped for the first time

    # -- accounting -------------------------------------------------------------------------

    def pool_bytes(self):
        return sum(b.nbytes for b in self.pool)

    def pending_bytes(self):
        """Texture bytes of the uploads in flight (allocated, not yet in a volume)."""
        return sum(e.nbytes for e in self.entries if not e.sync)

    def busy(self, item):
        return any(e.item == item for e in self.entries)

    def max_tick_s(self):
        return max((s for _, s in self.timings), default=0.0)

    def _timed(self, what, t0):
        """Record how long a call took (`timings`) and keep the running maximum `tick_max_s`,
        which the trace reads (`max_tick_s` scans the whole deque)."""
        dt = time.perf_counter() - t0
        self.timings.append((what, dt))
        if dt > self.tick_max_s:
            self.tick_max_s = dt

    # -- stage a ----------------------------------------------------------------------------

    def begin(self, item, block, linear=True):
        """Start uploading `block`. Returns "started", "full" (not enough buffers free: try again
        later), "unsupported" (this block takes the stock upload) or "off" (path given up)."""
        if self.disabled:
            return "off"
        if not supported(block):
            return "unsupported"
        t0 = time.perf_counter()
        bufs = []
        tex = None
        entry = None
        try:
            self.backend.make_current()
            nz, ny, nx = block.shape
            ranges = split_planes(nz, ny * nx * block.dtype.itemsize)
            bufs = self._acquire_parts(len(ranges), part_bytes(block.shape, block.dtype.itemsize))
            if bufs is None:
                return "full"
            tex = self.backend.alloc_texture(block.shape, block.dtype, linear)
            entry = _Entry(
                item,
                block,
                tex,
                [_Part(b, z0, z1) for b, (z0, z1) in zip(bufs, ranges, strict=True)],
            )
            self.entries.append(entry)
            self._map_parts(entry)
            self.backend.check_error()
        except Unsupported:
            self._undo(entry, bufs, tex)
            return "unsupported"
        except Exception as e:
            self._undo(entry, bufs, tex)
            self._fail(f"allocating or mapping a buffer failed: {e!r}")
            return "off"
        self.started += 1
        self._last_active = time.monotonic()
        self._timed("begin", t0)
        return "started"

    def _undo(self, entry, bufs, tex):
        """Give back what a failed begin() took."""
        if entry is not None:
            if entry in self.entries:
                self.entries.remove(entry)
            for p in entry.parts:
                for f in p.futures:
                    try:
                        f.result()
                    except Exception:
                        pass
                try:
                    if p.state == "copying":
                        self.backend.unmap(p.buf.pbo)
                except Exception:
                    pass
        for b in bufs:
            b.busy = False
        try:
            if tex is not None:
                self.backend.delete_texture(tex)
        except Exception:
            pass

    def upload_now(self, item, block, linear=True):
        """Upload `block` now, on the calling (main) thread with the context current, through
        buffers that are free and were mapped before (so nothing is pinned, nothing allocated but
        the texture), the copy threads filling them: about 17 ms for a 453 MB channel, where the
        stock glTexImage3D takes 37 to 52. Returns the texture, which GL orders the next draw
        after; the entry stays in flight, flagged sync, until the fences signal, when advance()
        gives its buffers back (the texture is the caller's). None, with nothing changed, when this
        is not possible (path off, block not supported, not enough warm free buffers, GL error)."""
        if self.disabled or not supported(block):
            return None
        t0 = time.perf_counter()
        nz, ny, nx = block.shape
        itemsize = block.dtype.itemsize
        ranges = split_planes(nz, ny * nx * itemsize)
        nbytes = part_bytes(block.shape, itemsize)
        if sum(1 for b in self.pool if not b.busy and b.warm and b.nbytes == nbytes) < len(ranges):
            return None  # the reserve is warm buffers: not mapped ones would pin memory here
        tex = None
        entry = None
        bufs = []
        try:
            self.backend.make_current()
            bufs = self._acquire_parts(len(ranges), nbytes, sync=True)
            tex = self.backend.alloc_texture(block.shape, block.dtype, linear)
            entry = _Entry(
                item,
                block,
                tex,
                [_Part(b, z0, z1) for b, (z0, z1) in zip(bufs, ranges, strict=True)],
            )
            entry.sync = True
            self.entries.append(entry)
            self._map_parts(entry)
            if any(p.state != "copying" for p in entry.parts):
                raise RuntimeError("a warm buffer was not mapped")
            for f in entry.futures:
                f.result()
            for p in entry.parts:
                p.futures = []
                p.dst = None
                p.fence = self.backend.unmap_upload(
                    p.buf.pbo, tex, (p.z1 - p.z0, ny, nx), block.dtype, p.z0
                )
                p.state = "fenced"
                p.sent_at = time.monotonic()
            self.backend.check_error()
        except Exception:
            if entry is not None:
                for p in entry.parts:
                    if p.state == "fenced" and p.fence is not None:
                        try:
                            self.backend.delete_fence(p.fence)
                        except Exception:
                            pass
                        p.fence = None
                        p.state = "new"
            self._undo(entry, bufs, tex)
            try:
                self.backend.drain_errors()
            except Exception:
                pass
            return None
        self._last_active = time.monotonic()
        self._timed("sync", t0)
        return tex

    def _map_parts(self, entry):
        """Map the buffers of the entry's slabs not mapped yet and start copying into them: all
        that were mapped before, and of the buffers the driver has never pinned (big ones) as many
        as the tick has left; the rest follow at later ticks."""
        block = entry.block
        _, ny, nx = block.shape
        plane = ny * nx * block.dtype.itemsize
        for p in entry.parts:
            if p.state != "new":
                continue
            if not p.buf.warm and p.buf.nbytes >= COLD_MAP_MIN_BYTES:
                if self._cold_left <= 0:
                    return
                self._cold_left -= 1
            need = (p.z1 - p.z0) * plane
            dst = self.backend.map(p.buf.pbo, need)
            p.buf.warm = True
            p.dst = dst[:need].view(block.dtype).reshape((p.z1 - p.z0, ny, nx))
            p.state = "copying"
            p.futures = self._copy(p.dst, block[p.z0 : p.z1])

    def _copy(self, dst, src):
        """Futures of the slabs of src copied into dst by the worker threads."""
        if self._executor is None:
            self._executor = ThreadPoolExecutor(
                self._workers, thread_name_prefix="chimerax-ngff-copy"
            )
        n = max(1, min(COPY_SLABS, src.shape[0]))
        edges = [src.shape[0] * i // n for i in range(n + 1)]
        return [
            self._executor.submit(np.copyto, dst[a:b], src[a:b])
            for a, b in zip(edges, edges[1:], strict=False)
            if b > a
        ]

    def warm(self, nbytes, count=None):
        """Make (or take) one pool buffer of nbytes that was never mapped and map it once, so that
        the first upload does not wait for the driver to pin its memory. At most one per call, and
        not in a tick that mapped a big one already (0.3 ms per MB); free buffers of other sizes
        (another resolution level was shown before) make room. The pool holds `count` buffers of
        this size at most (default: all it may hold). True if it did one."""
        if self.disabled or self.pool_limit <= 0 or nbytes <= 0:
            return False
        room = self.pool_limit + self.sync_reserve
        count = room if count is None else min(count, room)
        big = nbytes >= COLD_MAP_MIN_BYTES
        if big and self._cold_left <= 0:
            return False  # a buffer was pinned this tick already: the next one waits
        t0 = time.perf_counter()
        try:
            self.backend.make_current()
            right = [b for b in self.pool if b.nbytes == nbytes]
            buf = next((b for b in right if not b.busy and not b.warm), None)
            if buf is None:
                if len(right) >= count:
                    return False
                while len(self.pool) >= room:
                    other = next((b for b in self.pool if not b.busy and b.nbytes != nbytes), None)
                    if other is None:
                        return False
                    self.pool.remove(other)
                    self.backend.delete_pbo(other.pbo)
                buf = _Buffer(self.backend.new_pbo(nbytes), nbytes)
                self.pool.append(buf)
            self._cold_left -= big
            self.backend.map(buf.pbo, nbytes)
            self.backend.unmap(buf.pbo)
            buf.warm = True
            self.backend.check_error()
        except Exception as e:
            self._fail(f"warming a buffer failed: {e!r}")
            return False
        self._timed("warm", t0)
        return True

    # -- stages c and d ---------------------------------------------------------------------

    def advance(self, starts=MAX_STARTS, ready=MAX_READY, group=None):
        """Move the uploads in flight on a stage: finished ones (every fence signalled) are returned
        as (item, block, texture), at most `ready` of them (with `group`, a function of the item,
        only those of the group of the first one: a time point at a time); slabs not mapped yet are
        mapped; copies that are done are sent to the GPU (those of at most `starts` blocks, and
        about SEND_BYTES of buffers)."""
        done = []
        done_group = None
        self._cold_left = COLD_MAPS_PER_TICK
        if not self.entries:
            return done
        t0 = time.perf_counter()
        try:
            self.backend.make_current()
            for e in self.entries:  # d: fences
                for p in e.parts:
                    if p.state != "fenced":
                        continue
                    if self.backend.fence_signalled(p.fence):
                        p.fence = None
                        p.state = "done"
                        self._release(p.buf)
                    elif time.monotonic() - p.sent_at > FENCE_TIMEOUT_S:
                        raise RuntimeError(
                            f"the GPU did not finish an upload in {FENCE_TIMEOUT_S:g} s"
                        )
            for e in list(self.entries):
                if e.sync and all(p.state == "done" for p in e.parts):
                    self.entries.remove(e)  # its buffers are back in the pool; the texture is drawn
                    self.finished += 1
                    continue
                if len(done) < ready and all(p.state == "done" for p in e.parts):
                    if group is not None:
                        if done and group(e.item) != done_group:
                            continue
                        done_group = group(e.item)
                    self.entries.remove(e)
                    self.finished += 1
                    done.append((e.item, e.block, e.texture))
            for e in self.entries:  # slabs whose buffers were not mapped yet
                self._map_parts(e)
            sent = []
            sent_bytes = 0
            for e in self.entries:  # c: copied -> unmap, texture sub image, fence
                for p in e.parts:
                    if p.state != "copying" or not all(f.done() for f in p.futures):
                        continue
                    if sent and sent_bytes + p.buf.nbytes > SEND_BYTES:
                        break  # the rest at the next tick (at least one buffer goes)
                    if e not in sent:
                        if len(sent) >= starts:
                            break
                        sent.append(e)
                    sent_bytes += p.buf.nbytes
                    for f in p.futures:
                        f.result()  # a failed copy raises here
                    p.futures = []
                    p.dst = None
                    p.fence = self.backend.unmap_upload(
                        p.buf.pbo,
                        e.texture,
                        (p.z1 - p.z0,) + e.block.shape[1:],
                        e.block.dtype,
                        p.z0,
                    )
                    p.state = "fenced"
                    p.sent_at = time.monotonic()
            self.backend.check_error()
        except Exception as e:
            self._fail(f"upload stage failed: {e!r}")
        self._timed("advance", t0)
        self._last_active = time.monotonic()
        return done

    # -- giving up and cleaning ---------------------------------------------------------------

    def discard(self, texture):
        """Delete a finished texture the caller does not use."""
        try:
            self.backend.make_current()
            self.backend.delete_texture(texture)
        except Exception as e:
            self._fail(f"deleting a texture failed: {e!r}")

    def cancel(self, keep):
        """Stop the uploads in flight whose item `keep(item)` does not accept; their textures are
        deleted and their buffers freed."""
        drop = [e for e in self.entries if not e.sync and not keep(e.item)]
        if drop:
            self._drop(drop)

    def _drop(self, entries):
        t0 = time.perf_counter()
        try:
            self.backend.make_current()
        except Exception:
            pass
        for e in entries:
            if e in self.entries:
                self.entries.remove(e)
            for p in e.parts:
                for f in p.futures:  # the workers must be done with the mapped memory
                    try:
                        f.result()
                    except Exception:
                        pass
                try:
                    if p.state == "copying":
                        self.backend.unmap(p.buf.pbo)
                    elif p.state == "fenced" and p.fence is not None:
                        self.backend.delete_fence(p.fence)
                except Exception:
                    pass
                p.dst = None
                p.fence = None
                if p.state != "done":  # a finished slab gave its buffer back already
                    self._release(p.buf)
            if e.sync:
                continue  # its texture is in a volume
            try:
                self.backend.delete_texture(e.texture)
            except Exception:
                pass
        self._timed("cancel", t0)

    def _fail(self, reason):
        """Give the path up: clean everything up, say why once."""
        first = self.disabled is None
        if first:
            self.disabled = reason
        self._drop(list(self.entries))
        self.free_pool()
        try:
            self.backend.drain_errors()
        except Exception:
            pass
        if first and self.log is not None:
            try:
                self.log(reason)
            except Exception:
                pass

    def close(self):
        self._drop(list(self.entries))
        self.free_pool()
        if self._executor is not None:
            self._executor.shutdown(wait=True)
            self._executor = None

    # -- the pool ---------------------------------------------------------------------------

    def _acquire_parts(self, n, nbytes, sync=False):
        """n free buffers of nbytes (marked busy), or None when the pool cannot give that many
        (those taken are given back). Unless `sync` (upload_now), no more than pool_limit buffers
        are busy at once: the buffers the pool holds above that (sync_reserve, once warmed) stay
        free for upload_now, and the uploads ahead have what they had without a reserve."""
        if not sync and sum(1 for b in self.pool if b.busy) + n > max(0, self.pool_limit):
            return None
        got = []
        try:
            for _ in range(n):
                b = self._acquire(nbytes)
                if b is None:
                    for g in got:
                        g.busy = False
                    return None
                b.busy = True
                got.append(b)
        except BaseException:
            for g in got:
                g.busy = False
            raise
        return got

    def _acquire(self, nbytes):
        """A free buffer of this size (made, or a free one of another size replaced), or None. A
        warm one first. New ones only while the pool holds fewer than pool_limit buffers (the sync
        reserve is never grown from here)."""
        free = [b for b in self.pool if not b.busy and b.nbytes == nbytes]
        if free:
            return max(free, key=lambda b: b.warm)  # a warm one first
        if len(self.pool) >= max(0, self.pool_limit):
            for b in self.pool:  # a free buffer of another size: replace it
                if not b.busy:
                    self.pool.remove(b)
                    self.backend.delete_pbo(b.pbo)
                    break
            else:
                return None
        b = _Buffer(self.backend.new_pbo(nbytes), nbytes)
        self.pool.append(b)
        return b

    def _release(self, buf):
        buf.busy = False
        buf.last_used = time.monotonic()

    def free_pool(self, only_idle=False):
        """Delete the free buffers (all of them unless only_idle: those not used for
        POOL_IDLE_S)."""
        now = time.monotonic()
        for b in list(self.pool):
            if b.busy or (only_idle and now - b.last_used < POOL_IDLE_S):
                continue
            self.pool.remove(b)
            try:
                self.backend.make_current()
                self.backend.delete_pbo(b.pbo)
            except Exception:
                pass

    def set_pool_limit(self, n, reserve=0):
        """Buffers the pool may hold, n for the uploads ahead and `reserve` more that only
        upload_now may use; free ones above that are deleted."""
        self.pool_limit = n
        self.sync_reserve = max(0, reserve)
        extra = len(self.pool) - max(0, n) - self.sync_reserve
        for b in [b for b in self.pool if not b.busy][: max(0, extra)]:
            self.pool.remove(b)
            try:
                self.backend.make_current()
                self.backend.delete_pbo(b.pbo)
            except Exception:
                pass

    def trim_pool(self):
        """Free the pool when nothing has been in flight for POOL_IDLE_S."""
        if self.pool and not self.entries and time.monotonic() - self._last_active > POOL_IDLE_S:
            self.free_pool(only_idle=True)

    def status(self):
        return (
            f"in flight={len(self.entries)} started={self.started} finished={self.finished} "
            f"pool={len(self.pool)}x{self.pool_bytes() // max(1, len(self.pool)) / 2**20:.0f} MB "
            f"max tick={self.max_tick_s() * 1000:.1f} ms"
            + (f" off: {self.disabled}" if self.disabled else "")
        )


# -- the OpenGL backend ----------------------------------------------------------------------


class GLBackend:
    """The GL calls of the stages, for the main view's context. Needs OpenGL 3.2 (map range,
    sync)."""

    def __init__(self, render):
        self.render = render
        self._storage = None  # glTexStorage3D usable? (looked up at the first allocation)

    def make_current(self):
        self.render.make_current()

    def check(self):
        """None if the calls the uploader needs exist, else why not."""
        try:
            from OpenGL import GL

            for name in (
                "glMapBufferRange",
                "glUnmapBuffer",
                "glFenceSync",
                "glClientWaitSync",
                "glDeleteSync",
                "glTexSubImage3D",
                "glBufferData",
            ):
                if not bool(getattr(GL, name, None)):
                    return f"OpenGL has no {name}"
        except Exception as e:
            return f"OpenGL is not usable: {e!r}"
        return None

    def alloc_texture(self, shape, dtype, linear):
        """A ChimeraX Texture with storage for shape (z, y, x) and no data, set up as
        Texture.fill_opengl_texture would for an array of this type."""
        from chimerax.graphics import Texture
        from OpenGL import GL

        dtype = np.dtype(dtype)
        if dtype.name == "uint8":
            iformat, tdtype = GL.GL_R8, GL.GL_UNSIGNED_BYTE
        elif dtype.name == "uint16":
            iformat, tdtype = GL.GL_R16, GL.GL_UNSIGNED_SHORT
        else:
            raise Unsupported(dtype.name)
        t = Texture(dimension=3, linear_interpolation=linear)
        nz, ny, nx = shape
        made = False
        if self.has_texture_storage():
            try:
                self._initialize_storage(t, (nx, ny, nz), iformat, linear)
                made = True
            except Exception:  # the driver refuses it: allocate as ChimeraX does from now on
                if t.id is not None:
                    t.delete_texture()
                self._storage = False
                self.drain_errors()
        if not made:
            try:
                t.initialize_texture((nx, ny, nz), GL.GL_RED, iformat, tdtype, 1)
            except BaseException:
                if t.id is not None:
                    t.delete_texture()
                raise
        t._array_shape = tuple(shape)
        t._numpy_dtype = dtype
        t._ngff_uploaded = True  # made by this module (tests and timing look for it)
        return t

    def has_texture_storage(self):
        """True when the context has immutable texture storage (glTexStorage3D): OpenGL 4.2 or
        GL_ARB_texture_storage."""
        if self._storage is None:
            self._storage = self._probe_texture_storage()
        return self._storage

    def _probe_texture_storage(self):
        try:
            from OpenGL import GL

            if not bool(getattr(GL, "glTexStorage3D", None)):
                return False
            version = (
                int(GL.glGetIntegerv(GL.GL_MAJOR_VERSION)),
                int(GL.glGetIntegerv(GL.GL_MINOR_VERSION)),
            )
            if version >= (4, 2):
                return True
            for i in range(int(GL.glGetIntegerv(GL.GL_NUM_EXTENSIONS))):
                name = GL.glGetStringi(GL.GL_EXTENSIONS, i)
                if name in (b"GL_ARB_texture_storage", "GL_ARB_texture_storage"):
                    return True
        except Exception:
            self.drain_errors()
        return False

    def _initialize_storage(self, t, size, iformat, linear):
        """What Texture.initialize_texture(size, GL_RED, iformat, type, 1) does for a 3-D texture
        (opengl.py), with glTexStorage3D for glTexImage3D: the storage is immutable and the driver
        commits it with the allocation, so the first glTexSubImage3D into it costs 0.05 ms, not the
        45 to 55 ms of the first one into a glTexImage3D texture. Nothing in ChimeraX specifies a
        texture again: Texture.fill_opengl_texture deletes the texture when the shape or type
        differs, and initialize_texture then makes a new one (opengl.py `fill_opengl_texture`)."""
        from OpenGL import GL

        t.id = tid = GL.glGenTextures(1)
        t.size = size
        t._check_maximum_texture_size(size)
        target = t.gl_target
        GL.glBindTexture(target, tid)
        try:
            GL.glTexStorage3D(target, 1, iformat, size[0], size[1], size[2])
            GL.glTexParameterfv(target, GL.GL_TEXTURE_BORDER_COLOR, (0, 0, 0, 0))
            for wrap in (GL.GL_TEXTURE_WRAP_S, GL.GL_TEXTURE_WRAP_T, GL.GL_TEXTURE_WRAP_R):
                GL.glTexParameteri(target, wrap, GL.GL_CLAMP_TO_BORDER)
            interpolation = GL.GL_LINEAR if linear else GL.GL_NEAREST
            GL.glTexParameteri(target, GL.GL_TEXTURE_MIN_FILTER, interpolation)
            GL.glTexParameteri(target, GL.GL_TEXTURE_MAG_FILTER, interpolation)
            GL.glTexParameteri(target, GL.GL_TEXTURE_SWIZZLE_G, GL.GL_RED)
            GL.glTexParameteri(target, GL.GL_TEXTURE_SWIZZLE_B, GL.GL_RED)
        finally:
            GL.glBindTexture(target, 0)

    def delete_texture(self, texture):
        texture.delete_texture()

    def new_pbo(self, nbytes):
        from OpenGL import GL

        pbo = GL.glGenBuffers(1)
        try:
            GL.glBindBuffer(GL.GL_PIXEL_UNPACK_BUFFER, pbo)
            GL.glBufferData(GL.GL_PIXEL_UNPACK_BUFFER, nbytes, None, GL.GL_STREAM_DRAW)
        finally:
            GL.glBindBuffer(GL.GL_PIXEL_UNPACK_BUFFER, 0)
        return pbo

    def delete_pbo(self, pbo):
        from OpenGL import GL

        GL.glDeleteBuffers(1, [pbo])

    def map(self, pbo, nbytes):
        """The buffer's memory, mapped for writing, as a 1-D uint8 array (valid until unmap)."""
        import ctypes

        from OpenGL import GL

        try:
            GL.glBindBuffer(GL.GL_PIXEL_UNPACK_BUFFER, pbo)
            ptr = GL.glMapBufferRange(
                GL.GL_PIXEL_UNPACK_BUFFER,
                0,
                nbytes,
                GL.GL_MAP_WRITE_BIT | GL.GL_MAP_INVALIDATE_BUFFER_BIT,
            )
        finally:
            GL.glBindBuffer(GL.GL_PIXEL_UNPACK_BUFFER, 0)
        addr = ptr if isinstance(ptr, int) else ctypes.cast(ptr, ctypes.c_void_p).value
        if not addr:
            raise RuntimeError("glMapBufferRange returned no memory")
        return np.frombuffer((ctypes.c_ubyte * nbytes).from_address(addr), dtype=np.uint8)

    def unmap(self, pbo):
        from OpenGL import GL

        try:
            GL.glBindBuffer(GL.GL_PIXEL_UNPACK_BUFFER, pbo)
            GL.glUnmapBuffer(GL.GL_PIXEL_UNPACK_BUFFER)
        finally:
            GL.glBindBuffer(GL.GL_PIXEL_UNPACK_BUFFER, 0)

    def unmap_upload(self, pbo, texture, shape, dtype, z0=0):
        """Unmap the buffer, copy it into the texture's planes z0 and up (the GPU does it; the call
        returns at once), and return a fence that signals when that is done."""
        from OpenGL import GL

        dtype = np.dtype(dtype)
        tdtype = GL.GL_UNSIGNED_BYTE if dtype.name == "uint8" else GL.GL_UNSIGNED_SHORT
        nz, ny, nx = shape
        target = GL.GL_TEXTURE_3D
        try:
            GL.glBindBuffer(GL.GL_PIXEL_UNPACK_BUFFER, pbo)
            if not GL.glUnmapBuffer(GL.GL_PIXEL_UNPACK_BUFFER):
                raise RuntimeError("the mapped buffer was lost (glUnmapBuffer returned false)")
            GL.glBindTexture(target, texture.id)
            GL.glPixelStorei(GL.GL_UNPACK_ALIGNMENT, 1)
            import ctypes

            GL.glTexSubImage3D(
                target, 0, 0, 0, z0, nx, ny, nz, GL.GL_RED, tdtype, ctypes.c_void_p(0)
            )
            GL.glBindTexture(target, 0)
        finally:
            GL.glBindBuffer(GL.GL_PIXEL_UNPACK_BUFFER, 0)
        return GL.glFenceSync(GL_SYNC_GPU_COMMANDS_COMPLETE, 0)

    def fence_signalled(self, fence):
        from OpenGL import GL

        r = GL.glClientWaitSync(fence, GL_SYNC_FLUSH_COMMANDS_BIT, 0)
        if r in (GL_ALREADY_SIGNALED, GL_CONDITION_SATISFIED):
            GL.glDeleteSync(fence)
            return True
        if r == GL_WAIT_FAILED:
            raise RuntimeError("glClientWaitSync failed")
        return False

    def delete_fence(self, fence):
        from OpenGL import GL

        GL.glDeleteSync(fence)

    def check_error(self):
        """Raise if OpenGL has an error flagged (PyOpenGL usually raises it at the call)."""
        from OpenGL import GL

        err = GL.glGetError()
        if err:
            self.drain_errors()
            raise RuntimeError(f"OpenGL error {err:#x}")

    def drain_errors(self):
        from OpenGL import GL

        for _ in range(16):
            try:
                if not GL.glGetError():
                    break
            except Exception:
                break
