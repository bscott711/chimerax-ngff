"""upload: the staged texture uploader (stage transitions, bounded in flight, pool and window
accounting, fallback) with a fake GL, and its use by the prefetcher."""

import sys
import threading
import time
import types
import weakref
from concurrent.futures import Future

import numpy as np
import pytest
from cxngff import upload

MAIN = threading.get_ident()


class FakeGL:
    """The GL calls of upload.GLBackend on numpy arrays. Records every call with the thread that
    made it, and can fail or delay on request."""

    def __init__(self, fence_polls=0):
        self.calls = []
        self.threads = set()
        self.pbos = {}  # id -> array (uint8, 1-D)
        self.mapped = set()
        self.textures = {}  # id -> array once uploaded, None before
        self.fences = {}  # id -> polls left
        self.fence_polls = fence_polls  # a fence needs this many polls before it signals
        self.next_id = 1
        self.fail = {}  # method name -> exception to raise
        self.error = 0
        self.pbo_creates = 0
        self.uploads = []  # (texture id, first plane, shape) of every glTexSubImage3D
        self.map_bytes = []  # bytes asked for at every map

    def _call(self, name, *args):
        self.calls.append(name)
        self.threads.add(threading.get_ident())
        if name in self.fail:
            raise self.fail[name]

    def _new(self):
        self.next_id += 1
        return self.next_id

    def make_current(self):
        self._call("make_current")

    def alloc_texture(self, shape, dtype, linear):
        self._call("alloc_texture")
        i = self._new()
        self.textures[i] = np.zeros(shape, dtype)  # what the GPU holds: nothing uploaded yet
        return types.SimpleNamespace(id=i, shape=tuple(shape), dtype=np.dtype(dtype), linear=linear)

    def delete_texture(self, texture):
        self._call("delete_texture")
        self.textures.pop(texture.id, None)

    def new_pbo(self, nbytes):
        self._call("new_pbo")
        self.pbo_creates += 1
        i = self._new()
        self.pbos[i] = np.zeros(nbytes, np.uint8)
        return i

    def delete_pbo(self, pbo):
        self._call("delete_pbo")
        del self.pbos[pbo]

    def map(self, pbo, nbytes):
        self._call("map")
        assert pbo not in self.mapped
        self.mapped.add(pbo)
        self.map_bytes.append((pbo, nbytes))
        return self.pbos[pbo]

    def unmap(self, pbo):
        self._call("unmap")
        assert pbo in self.mapped
        self.mapped.discard(pbo)

    def unmap_upload(self, pbo, texture, shape, dtype, z0=0):
        self._call("unmap_upload")
        assert pbo in self.mapped
        self.mapped.discard(pbo)
        n = int(np.prod(shape)) * np.dtype(dtype).itemsize
        self.textures[texture.id][z0 : z0 + shape[0]] = (
            self.pbos[pbo][:n].view(dtype).reshape(shape)
        )
        self.uploads.append((texture.id, z0, tuple(shape)))
        i = self._new()
        self.fences[i] = self.fence_polls
        return i

    def fence_signalled(self, fence):
        self._call("fence_signalled")
        if self.fences[fence] > 0:
            self.fences[fence] -= 1
            return False
        del self.fences[fence]
        return True

    def delete_fence(self, fence):
        self._call("delete_fence")
        self.fences.pop(fence, None)

    def check_error(self):
        self._call("check_error")
        if self.error:
            raise RuntimeError(f"OpenGL error {self.error:#x}")

    def drain_errors(self):
        self.error = 0


def block(seed=0, shape=(6, 5, 4), dtype=np.uint8):
    rng = np.random.default_rng(seed)
    return rng.integers(0, 250, shape).astype(dtype)


def finish_copies(up):
    for e in up.entries:
        for f in e.futures:
            f.result(timeout=5)


@pytest.fixture
def gl():
    return FakeGL()


@pytest.fixture
def up(gl):
    u = upload.Uploader(gl, workers=3, pool_limit=2)
    yield u
    u.close()


def run_until_done(up, n=1, ticks=20):
    got = []
    for _ in range(ticks):
        finish_copies(up)
        got.extend(up.advance())
        if len(got) >= n:
            break
    return got


# -- stages ----------------------------------------------------------------------------------------


def test_one_block_goes_through_the_stages_and_arrives_intact(gl, up):
    b = block(1)
    assert up.begin((0, 3), b) == "started"
    assert [e.state for e in up.entries] == ["copying"]
    assert gl.mapped and "alloc_texture" in gl.calls and "unmap_upload" not in gl.calls
    finish_copies(up)
    assert up.advance() == []  # tick: unmapped, sent to the GPU, fence inserted; not ready yet
    assert [e.state for e in up.entries] == ["fenced"] and not gl.mapped
    done = up.advance()  # next tick: the fence has signalled
    assert len(done) == 1 and up.entries == []
    item, got, texture = done[0]
    assert item == (0, 3) and got is b
    assert np.array_equal(gl.textures[texture.id], b)  # what the GPU has is the block
    assert texture.shape == b.shape and texture.dtype == b.dtype


class StrictFuture(Future):
    """A future whose result() must not be asked for before it is done (the uploader checks
    first)."""

    def result(self, timeout=None):
        assert self.done(), "asked for the result of a copy that is not finished"
        return super().result(timeout)


def test_the_copy_must_be_finished_before_the_unmap(gl, up, monkeypatch):
    pending = [StrictFuture(), StrictFuture()]
    monkeypatch.setattr(up, "_copy", lambda dst, src: pending)
    assert up.begin((0, 0), block()) == "started"
    for _ in range(3):
        assert up.advance() == []
    assert "unmap_upload" not in gl.calls and gl.mapped  # workers not done: stays mapped
    for f in pending:
        f.set_result(None)
    up.advance()
    assert "unmap_upload" in gl.calls and not gl.mapped


def test_a_fence_that_has_not_signalled_holds_the_texture(gl):
    gl = FakeGL(fence_polls=2)
    up = upload.Uploader(gl, workers=2, pool_limit=2)
    up.begin((0, 0), block())
    finish_copies(up)
    assert up.advance() == []  # sent
    assert up.advance() == [] and up.advance() == []  # fence polled twice, not signalled
    assert len(up.advance()) == 1
    up.close()


def test_a_tick_starts_at_most_as_many_uploads_as_allowed(gl):
    up = upload.Uploader(gl, workers=2, pool_limit=3)
    for t in range(3):
        assert up.begin((0, t), block(t)) == "started"
    finish_copies(up)
    up.advance(starts=2)
    assert sorted(e.state for e in up.entries) == ["copying", "fenced", "fenced"]
    up.close()


def test_a_tick_finishes_at_most_as_many_uploads_as_allowed(gl):
    up = upload.Uploader(gl, workers=2, pool_limit=3)
    for t in range(3):
        up.begin((0, t), block(t))
    finish_copies(up)
    up.advance(starts=3)
    assert len(up.advance(ready=2)) == 2 and len(up.entries) == 1
    up.close()


def test_a_16_bit_block_goes_through_too(gl, up):
    b = block(2, dtype=np.uint16)
    assert up.begin((1, 0), b) == "started"
    ((_, _, texture),) = run_until_done(up)
    assert np.array_equal(gl.textures[texture.id], b) and texture.dtype == np.uint16


def test_the_linear_flag_reaches_the_texture(gl, up):
    up.begin((0, 0), block(), linear=False)
    ((_, _, texture),) = run_until_done(up)
    assert texture.linear is False


# -- threads, references ---------------------------------------------------------------------------


def test_every_gl_call_is_made_by_the_calling_thread(gl, up):
    for t in range(4):
        while up.begin((0, t), block(t)) != "started":
            run_until_done(up)
    run_until_done(up, n=1)
    up.cancel(lambda item: False)
    assert gl.calls and gl.threads == {MAIN}  # the workers only copy memory


def test_the_block_is_held_while_the_workers_copy(gl, up):
    b = block(3)
    ref = weakref.ref(b)
    up.begin((0, 0), b)
    del b
    assert ref() is not None  # the uploader keeps it: the cache recycles arrays nobody holds
    ((_, got, _),) = run_until_done(up)
    del got
    assert ref() is None  # and lets go of it when the texture is ready


# -- bounded in flight, the pool -------------------------------------------------------------------


def test_in_flight_is_bounded_by_the_pool(gl, up):
    assert up.begin((0, 0), block(0)) == "started"
    assert up.begin((0, 1), block(1)) == "started"
    assert up.begin((0, 2), block(2)) == "full"  # two buffers, both busy
    assert len(up.entries) == 2
    run_until_done(up)
    assert up.begin((0, 2), block(2)) == "started"  # one came back


def test_buffers_are_reused_not_made_anew(gl, up):
    for t in range(8):
        while up.begin((0, t), block(t)) != "started":
            run_until_done(up)
    run_until_done(up, n=8)
    assert gl.pbo_creates <= 2 and len(up.pool) <= 2


def test_pool_bytes_and_pending_bytes(gl, up):
    b = block(0, shape=(8, 8, 8))
    up.begin((0, 0), b)
    up.begin((0, 1), b)
    assert up.pool_bytes() == 2 * b.nbytes and up.pending_bytes() == 2 * b.nbytes
    run_until_done(up, n=2)
    assert up.pending_bytes() == 0 and up.pool_bytes() == 2 * b.nbytes  # kept for the next ones


def test_a_free_buffer_of_another_size_is_replaced_when_the_pool_is_full(gl, up):
    for t in range(2):
        up.begin((0, t), block(t, shape=(4, 4, 4)))
    run_until_done(up, n=2)
    assert up.begin((0, 2), block(2, shape=(5, 5, 5))) == "started"
    assert up.begin((0, 3), block(3, shape=(5, 5, 5))) == "started"
    assert sorted(b.nbytes for b in up.pool) == [125, 125] and len(gl.pbos) == 2


def test_shrinking_the_limit_frees_free_buffers(gl, up):
    for t in range(2):
        up.begin((0, t), block(t))
    run_until_done(up, n=2)
    up.set_pool_limit(0)
    assert up.pool == [] and gl.pbos == {}
    assert up.begin((0, 5), block()) == "full"  # no buffer allowed: nothing started


def test_the_pool_is_freed_after_a_long_idle(gl, up, monkeypatch):
    up.begin((0, 0), block())
    run_until_done(up)
    up.trim_pool()
    assert up.pool  # just used
    monkeypatch.setattr(upload, "POOL_IDLE_S", 0.0)
    time.sleep(0.01)
    up.trim_pool()
    assert up.pool == [] and gl.pbos == {}


# -- a big block through several buffers -----------------------------------------------------------


@pytest.fixture
def parts(monkeypatch):
    """A block of 8 planes of 30 bytes (240 bytes) goes through buffers of at most 100 bytes: slabs
    of 3, 3 and 2 planes."""
    monkeypatch.setattr(upload, "MAX_PART_BYTES", 100)


def big(seed=0):
    return block(seed, shape=(8, 6, 5))


def test_the_planes_of_a_block_are_cut_into_slabs_of_equal_height(parts):
    assert upload.split_planes(8, 30) == [(0, 3), (3, 6), (6, 8)]
    assert upload.split_planes(3, 500) == [
        (0, 1),
        (1, 2),
        (2, 3),
    ]  # one plane is more than a buffer
    assert upload.split_planes(8, 10) == [(0, 8)]  # small: one buffer
    assert upload.split_planes(0, 10) == []
    assert upload.part_bytes((8, 6, 5), 1) == 90 and upload.part_count((8, 6, 5), 1) == 3
    assert (
        upload.part_bytes((8, 6, 5), 2) == 60 and upload.part_count((8, 6, 5), 2) == 8
    )  # 2 planes would be 120


def test_a_big_block_goes_through_several_buffers_and_arrives_intact(gl, parts):
    up = upload.Uploader(gl, workers=2, pool_limit=6)
    b = big(4)
    assert up.begin((0, 0), b) == "started"
    assert [len(e.parts) for e in up.entries] == [3]
    assert sorted(len(a) for a in gl.pbos.values()) == [90, 90, 90]  # no buffer over the limit
    ((_, got, texture),) = run_until_done(up)
    assert got is b and np.array_equal(gl.textures[texture.id], b)
    assert sorted(gl.uploads, key=lambda u: u[1]) == [
        (texture.id, 0, (3, 6, 5)),
        (texture.id, 3, (3, 6, 5)),
        (texture.id, 6, (2, 6, 5)),
    ]
    assert all(not buf.busy for buf in up.pool)  # every buffer came back
    up.close()


def test_a_texture_is_not_ready_before_the_last_buffer_is_through(gl, parts):
    gl = FakeGL(fence_polls=2)
    up = upload.Uploader(gl, workers=2, pool_limit=3)
    up.begin((0, 0), big())
    finish_copies(up)
    got = []
    for _ in range(3):
        got += up.advance()
    assert got == []  # fences not signalled yet
    assert len(run_until_done(up)) == 1
    up.close()


def test_the_pool_has_to_give_every_buffer_of_a_block_or_none(gl, parts):
    up = upload.Uploader(gl, workers=2, pool_limit=2)
    assert up.begin((0, 0), big()) == "full"  # three buffers needed, two allowed
    assert up.entries == [] and all(not b.busy for b in up.pool) and gl.textures == {}
    up.set_pool_limit(3)
    assert up.begin((0, 0), big()) == "started"
    assert up.begin((0, 1), big()) == "full"  # all three in use: none taken for this one
    assert sum(b.busy for b in up.pool) == 3
    up.close()


def test_a_buffer_the_driver_has_not_pinned_yet_is_mapped_once_a_tick(gl, parts, monkeypatch):
    monkeypatch.setattr(upload, "COLD_MAP_MIN_BYTES", 50)  # these buffers count as big
    up = upload.Uploader(gl, workers=2, pool_limit=3)
    b = big(5)
    assert up.begin((0, 0), b) == "started"
    assert [p.state for p in up.entries[0].parts] == ["copying", "new", "new"]
    assert len(gl.map_bytes) == 1
    finish_copies(up)
    up.advance()
    assert len(gl.map_bytes) == 2  # one more each tick
    ((_, _, texture),) = run_until_done(up)
    assert np.array_equal(gl.textures[texture.id], b)
    assert up.begin((0, 1), big(6)) == "started"  # the same buffers, mapped before: no waiting
    assert [p.state for p in up.entries[0].parts] == ["copying"] * 3
    up.close()


def test_without_the_limit_every_buffer_is_mapped_at_once(gl, parts):
    """The control for the one above: buffers that are small, or warm, are not held back."""
    up = upload.Uploader(gl, workers=2, pool_limit=3)
    up.begin((0, 0), big())
    assert [p.state for p in up.entries[0].parts] == ["copying"] * 3
    up.close()


def test_warm_leaves_the_buffer_for_a_later_tick_after_a_big_one(gl, monkeypatch):
    monkeypatch.setattr(upload, "COLD_MAP_MIN_BYTES", 50)
    up = upload.Uploader(gl, workers=2, pool_limit=3)
    assert up.warm(90)
    assert not up.warm(90)  # one pinned this tick
    up.advance()  # the next tick
    assert up.warm(90)
    up.close()


def test_a_tick_sends_about_a_budget_of_bytes_to_the_gpu(gl, parts, monkeypatch):
    monkeypatch.setattr(upload, "SEND_BYTES", 100)
    up = upload.Uploader(gl, workers=2, pool_limit=3)
    up.begin((0, 0), big())
    finish_copies(up)
    up.advance()
    assert [p.state for p in up.entries[0].parts].count("fenced") == 1  # 90 bytes: one buffer
    assert up.entries[0].state == "copying"
    ((_, _, texture),) = run_until_done(up, ticks=20)
    assert len(gl.uploads) == 3 and texture.id in gl.textures
    up.close()


def test_a_tick_sends_every_ready_buffer_of_a_block_when_the_budget_allows(gl, parts):
    up = upload.Uploader(gl, workers=2, pool_limit=3)
    up.begin((0, 0), big())
    finish_copies(up)
    up.advance()
    assert [p.state for p in up.entries[0].parts].count("fenced") == 3


def test_cancel_frees_a_block_that_is_in_several_stages(gl, parts, monkeypatch):
    monkeypatch.setattr(upload, "COLD_MAP_MIN_BYTES", 50)
    up = upload.Uploader(gl, workers=2, pool_limit=6)
    up.begin((0, 0), big())
    finish_copies(up)
    up.advance()  # first sent, second mapped, third not mapped yet
    states = [p.state for p in up.entries[0].parts]
    assert states[0] == "fenced" and states[2] == "new"  # sent, in between, not mapped yet
    up.cancel(lambda item: False)
    assert up.entries == [] and gl.textures == {} and not gl.mapped and gl.fences == {}
    assert all(not b.busy for b in up.pool)
    assert up.begin((0, 1), big()) == "started"
    up.close()


def test_a_buffer_freed_by_a_finished_slab_is_not_freed_again_by_a_cancel(gl, parts, monkeypatch):
    """A slab that has finished gave its buffer back, and another block may be using it now: the
    cancel of the block it belonged to must not mark the buffer free."""
    monkeypatch.setattr(upload, "SEND_BYTES", 100)  # one slab a tick
    up = upload.Uploader(gl, workers=2, pool_limit=5)
    up.begin((0, 0), big(1))
    finish_copies(up)
    up.advance()  # first slab sent
    up.advance()  # its fence has signalled: that slab is done, the second one is sent
    first = up.entries[0].parts[0]
    assert first.state == "done" and not first.buf.busy
    assert up.begin((0, 1), big(2)) == "started"  # takes the buffer the first slab gave back
    assert first.buf.busy
    up.cancel(lambda item: item == (0, 1))
    assert first.buf.busy  # still the other block's
    assert sorted(e.item for e in up.entries) == [(0, 1)]
    up.close()


def test_the_prefetcher_counts_the_buffers_of_a_block(prefetch, gl, parts):
    pf = make(prefetch, gl, pool=2)
    pf._requests = {0: (0, 1, "r")}
    pf._frame_bytes = 240
    pf._geometry = ((8, 6, 5), 1)
    assert pf._parts_per_block() == 3 and pf._part_bytes() == 90
    pf._warm_pool()
    assert [b.nbytes for b in pf._uploader.pool] == [90]


def test_the_pool_limit_follows_the_buffers_of_a_block(prefetch, gl, parts, monkeypatch):
    monkeypatch.setattr(prefetch, "free_video_memory", lambda render: None)
    pf = make(prefetch, gl, pool=1)
    pf._requests = {0: (0, 1, "r")}
    pf._frame_bytes = 240
    pf._geometry = ((8, 6, 5), 1)
    pf._gpu_cap = None
    pf._size_gpu_window()
    assert pf._pool_n >= 1 and pf._uploader.pool_limit == pf._pool_n * 3


def test_small_blocks_go_two_to_a_tick_and_big_ones_one():
    assert upload.per_tick(54 * 2**20) == 2  # half resolution
    assert upload.per_tick(13 * 2**20) == upload.MAX_PER_TICK == 2  # never more than two
    assert upload.per_tick(432 * 2**20) == 1
    assert upload.per_tick(10**12) == 1


# -- warming the pool ------------------------------------------------------------------------------


def test_warm_maps_each_new_buffer_once_up_to_the_pool_limit(gl, up):
    assert up.warm(100) and up.warm(100)
    assert not up.warm(100)  # two buffers allowed
    assert len(up.pool) == 2 and all(b.warm for b in up.pool) and not gl.mapped
    assert gl.calls.count("map") == 2 and gl.calls.count("unmap") == 2


def test_warm_replaces_free_buffers_of_another_size(gl, up):
    """The series was shown at a coarse level first: its small buffers must not keep the full
    resolution ones from being made and warmed."""
    assert up.warm(10) and up.warm(10)
    assert up.warm(500) and up.warm(500)  # each replaces one small one
    assert sorted(b.nbytes for b in up.pool) == [500, 500]
    assert len(gl.pbos) == 2  # the small ones were deleted
    assert not up.warm(500)  # both warm: nothing to do


def test_warm_leaves_busy_buffers_of_another_size_alone(gl, up):
    up.begin((0, 0), block(shape=(2, 2, 2)))
    up.begin((0, 1), block(shape=(2, 2, 2)))  # both buffers busy with small blocks
    assert not up.warm(500)
    assert len(up.pool) == 2 and all(b.nbytes == 8 for b in up.pool)


def test_an_upload_takes_a_warm_buffer_and_a_warmed_pool_makes_no_new_one(gl, up):
    up.warm(4 * 5 * 6)
    made = gl.pbo_creates
    assert up.begin((0, 0), block(shape=(6, 5, 4))) == "started"
    assert gl.pbo_creates == made and up.entries[0].buf.warm


def test_a_buffer_first_mapped_by_an_upload_counts_as_warm(gl, up):
    up.begin((0, 0), block())
    assert up.pool[0].warm
    run_until_done(up)
    assert up.warm(6 * 5 * 4) and not up.warm(6 * 5 * 4)  # the second buffer is warmed, no third


def test_warm_does_nothing_with_no_pool_allowed_or_after_giving_up(gl, up):
    up.set_pool_limit(0)
    assert not up.warm(100)
    up.set_pool_limit(2)
    up._fail("test")
    assert not up.warm(100)


def test_a_failing_warm_gives_the_path_up(gl, up):
    gl.fail["map"] = RuntimeError("no memory")
    assert not up.warm(100)
    assert up.disabled and gl.pbos == {}


def test_the_prefetcher_warms_a_buffer_of_the_size_of_a_block(prefetch, gl, monkeypatch):
    pf = make(prefetch, gl, pool=2)
    pf._requests = {0: (0, 1, "r")}
    pf._frame_bytes = 120
    pf._warm_pool()
    assert [b.nbytes for b in pf._uploader.pool] == [120] and pf._uploader.pool[0].warm


@pytest.mark.parametrize(
    "budget_blocks,most,expect",
    [(2, 3, 0), (3, 3, 0), (4, 3, 1), (7, 3, 1), (8, 3, 2), (12, 3, 3), (100, 3, 3), (100, 1, 1)],
)
def test_pool_size_leaves_room_for_textures(budget_blocks, most, expect):
    assert upload.pool_size(budget_blocks * 100, 100, most) == expect


def test_pool_size_of_nothing():
    assert upload.pool_size(1000, 0) == 0


# -- cancel ----------------------------------------------------------------------------------------


def test_cancel_frees_what_the_upload_held_in_every_stage(gl, up):
    up.begin((0, 0), block(0))  # copying (mapped)
    up.begin((0, 1), block(1))
    finish_copies(up)
    up.advance(starts=1)  # one of them sent
    assert sorted(e.state for e in up.entries) == ["copying", "fenced"]
    up.cancel(lambda item: False)
    assert up.entries == [] and gl.textures == {} and not gl.mapped and gl.fences == {}
    assert all(not b.busy for b in up.pool)
    assert up.begin((0, 2), block()) == "started"  # the buffers are usable again


def test_cancel_keeps_the_ones_still_wanted(gl, up):
    up.begin((0, 4), block(0))
    up.begin((0, 9), block(1))
    up.cancel(lambda item: item[1] == 4)
    assert [e.item for e in up.entries] == [(0, 4)]


def test_cancel_waits_for_the_workers_before_unmapping(gl, up, monkeypatch):
    f = Future()
    monkeypatch.setattr(up, "_copy", lambda dst, src: [f])
    up.begin((0, 0), block())
    threading.Timer(0.05, lambda: f.set_result(None)).start()
    up.cancel(lambda item: False)
    assert f.done() and gl.calls.index("unmap") > gl.calls.index("alloc_texture")


def test_discard_deletes_a_finished_texture(gl, up):
    up.begin((0, 0), block())
    ((_, _, texture),) = run_until_done(up)
    up.discard(texture)
    assert gl.textures == {}


# -- fallback --------------------------------------------------------------------------------------


def test_a_block_that_cannot_take_the_pbo_path_is_reported(gl, up):
    assert up.begin((0, 0), block(dtype=np.float32)) == "unsupported"
    assert up.begin((0, 0), block(shape=(4, 4, 4))[:, :, ::2]) == "unsupported"  # not contiguous
    assert up.begin((0, 0), np.zeros((0, 4, 4), np.uint8)) == "unsupported"
    assert up.begin((0, 0), np.zeros((4, 4), np.uint8)) == "unsupported"
    assert up.disabled is None and gl.calls == []  # nothing touched


def test_a_failed_allocation_gives_the_path_up_once_and_cleans_up(gl):
    said = []
    up = upload.Uploader(gl, workers=2, pool_limit=2, log=said.append)
    assert up.begin((0, 0), block()) == "started"
    gl.fail["alloc_texture"] = RuntimeError("out of memory")
    assert up.begin((0, 1), block()) == "off"
    assert up.disabled and len(said) == 1 and "out of memory" in said[0]
    assert up.entries == [] and gl.textures == {} and not gl.mapped and gl.pbos == {}
    assert up.begin((0, 2), block()) == "off"
    assert len(said) == 1  # said once
    up.close()


def test_an_unsupported_texture_type_in_the_backend_is_a_fallback_not_a_failure(gl, up):
    gl.fail["alloc_texture"] = upload.Unsupported("int8")
    assert up.begin((0, 0), block()) == "unsupported"
    assert up.disabled is None
    assert gl.mapped == set()


def test_a_gl_error_after_a_stage_gives_the_path_up_and_leaves_no_error(gl):
    said = []
    up = upload.Uploader(gl, workers=2, pool_limit=2, log=said.append)
    up.begin((0, 0), block())
    finish_copies(up)
    gl.error = 0x502
    assert up.advance() == []
    assert up.disabled and "0x502" in said[0]
    assert gl.error == 0  # drained
    assert up.entries == [] and gl.textures == {} and gl.pbos == {}
    up.close()


def test_a_failing_stage_keeps_the_textures_already_finished(gl):
    up = upload.Uploader(gl, workers=2, pool_limit=2, log=lambda why: None)
    up.begin((0, 0), block(0))
    finish_copies(up)
    up.advance()  # first sent
    up.begin((0, 1), block(1))
    finish_copies(up)
    gl.fail["unmap_upload"] = RuntimeError("lost")
    done = up.advance()  # first finishes; the second fails to send
    assert [d[0] for d in done] == [(0, 0)]
    assert up.disabled
    assert list(gl.textures) == [done[0][2].id]  # the finished one is the caller's, the rest gone
    up.close()


def test_a_fence_that_never_signals_gives_the_path_up(monkeypatch):
    gl = FakeGL(fence_polls=10**9)
    up = upload.Uploader(gl, workers=2, pool_limit=2, log=lambda why: None)
    up.begin((0, 0), block())
    finish_copies(up)
    up.advance()
    assert up.advance() == [] and up.disabled is None
    monkeypatch.setattr(upload, "FENCE_TIMEOUT_S", 0.0)
    time.sleep(0.01)
    assert up.advance() == []
    assert "did not finish" in up.disabled and gl.textures == {} and gl.pbos == {}


def test_a_failed_copy_gives_the_path_up(gl, up, monkeypatch):
    f = Future()
    f.set_exception(MemoryError("no"))
    monkeypatch.setattr(up, "_copy", lambda dst, src: [f])
    up.begin((0, 0), block())
    up.advance()
    assert up.disabled and up.entries == [] and gl.textures == {}


def test_close_leaves_nothing_behind(gl):
    up = upload.Uploader(gl, workers=2, pool_limit=2)
    up.begin((0, 0), block())
    up.begin((0, 1), block())
    assert up.begin((0, 2), block()) == "full"  # full: the pool holds two
    finish_copies(up)
    up.advance(starts=1)  # one sent, one still copying
    up.close()
    assert gl.textures == {}
    assert gl.pbos == {} and not gl.mapped and gl.fences == {}


def test_no_time_is_spent_in_a_tick_when_nothing_is_in_flight(gl, up):
    assert up.advance() == []
    assert gl.calls == []  # not even make_current


# -- handing a texture to ChimeraX -----------------------------------------------------------------


def test_claim_gives_the_texture_to_the_planes_that_hold_the_block():
    b = block()
    tex = object()
    assert upload.claim(b) is None and not upload.offered()
    with upload.offering(b, tex) as offer:
        assert upload.offered()
        assert upload.claim(b[:2]) is None  # another view
        assert upload.claim(block(9)) is None  # other values
        assert upload.claim(b) is tex and offer.taken
        assert upload.claim(b) is None  # given once
    assert not upload.offered() and upload.claim(b) is None


def test_claim_accepts_a_view_of_the_same_memory():
    b = block()
    with upload.offering(b, "tex"):
        assert upload.claim(b[:]) == "tex"  # same memory, shape, strides and type


def test_offer_is_cleared_when_building_the_planes_fails():
    with pytest.raises(ValueError):
        with upload.offering(block(), "tex"):
            raise ValueError
    assert not upload.offered()


def test_same_block_needs_same_memory_shape_and_type():
    b = block(shape=(4, 4, 4))
    assert upload.same_block(b, b) and upload.same_block(b, b[:])
    assert not upload.same_block(b, b.copy())
    assert not upload.same_block(b, b.view(np.int8))
    assert not upload.same_block(b, b[:2])
    assert not upload.same_block(b, "x")


# -- the prefetcher's use of it --------------------------------------------------------------------

GIB = 2**30


@pytest.fixture
def prefetch(monkeypatch):
    for name in ("chimerax", "chimerax.map_data", "chimerax.map_data.datacache"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    sys.modules["chimerax.map_data.datacache"].Data_Cache = type("Data_Cache", (), {})
    monkeypatch.delitem(sys.modules, "cxngff.prefetch", raising=False)
    import cxngff.prefetch as mod

    monkeypatch.delenv("CHIMERAX_NGFF_GPU_GB", raising=False)
    monkeypatch.delenv("CHIMERAX_NGFF_UPLOAD", raising=False)
    monkeypatch.setattr(upload, "TICK_BYTES", 1)  # one upload a tick, as for big blocks
    yield mod
    sys.modules.pop("cxngff.prefetch", None)


class Volume:
    def __init__(self, t):
        self.t = t
        self.display = False
        self.rendering_options = types.SimpleNamespace(linear_interpolation=True)
        self.texture = None
        self._image = types.SimpleNamespace(
            _use_3d_texture=True,
            _rendering_options=types.SimpleNamespace(colormap_on_gpu=True),
            _planes_3d=None,
            _texture_3d_planes=self._planes,
        )

    def _planes(self):
        """What Texture3dPlanes.__init__ does with a texture on offer."""
        planes = types.SimpleNamespace(_update_coloring=lambda: None, colormap=None, texture=None)
        offer = upload._offer
        if offer is not None and upload.claim(offer.block) is not None:
            planes.texture = offer.texture
        self._image._planes_3d = planes
        return planes

    def _update_image(self):
        return self._image

    def close_image(self):
        planes = self._image._planes_3d
        if planes is not None:
            planes.texture = None  # deleted with the planes
        self._image = None


class Series:
    def __init__(self, nt):
        self.maps = [Volume(t) for t in range(nt)]
        self.copied = []

    def copy_display_parameters(self, cur, t):
        self.copied.append(t)


def make(prefetch, up_gl, nt=6, cached=(), shown=(0,), gpu_frames=4, pool=2, cur=0):
    pf = prefetch.Prefetcher.__new__(prefetch.Prefetcher)
    pf.closed = False
    pf.nt = nt
    pf._cur = cur
    pf.series = [Series(nt), Series(nt)]
    pf._requests = {c: (0, 1, "r") for c in shown}
    pf._own_region = {0: "own", 1: "own"}
    pf._key = lambda c, t, region: (c, t, region)
    blocks = {}
    for _c in cached:
        pass
    pf.cache = types.SimpleNamespace(data=blocks)
    pf._empty = {}
    pf._wanted = list(range(nt))
    pf._hint = None
    pf.built = 0
    pf._frame_bytes = 100 * len(shown)
    pf._gpu_frames = gpu_frames
    pf._upload_ok = True
    pf._uploader = upload.Uploader(up_gl, workers=2, pool_limit=pool)
    pf._pool_n = pool
    pf.session = types.SimpleNamespace(
        main_view=types.SimpleNamespace(render=types.SimpleNamespace(make_current=lambda: None)),
        logger=types.SimpleNamespace(info=lambda m: None, warning=lambda m: None),
    )
    pf.direction = prefetch.schedule.Direction(nt)
    pf.ready_extra = [pf._uploaded]
    return pf


def put(pf, t, channels=(0,)):
    for c in channels:
        for region in ("r", "own"):
            pf.cache.data[(c, t, region)] = types.SimpleNamespace(value=block(t * 10 + c))


def finish(pf):
    for _ in range(10):
        if pf._uploader is None:
            break
        finish_copies(pf._uploader)
        pf._advance_uploads()
        if pf._uploader is None or not pf._uploader.entries:
            break


def test_the_upload_walks_the_time_points_in_player_order_and_installs_textures(
    prefetch, gl, monkeypatch
):
    monkeypatch.setattr(prefetch, "free_video_memory", lambda render: None)
    pf = make(prefetch, gl, pool=2)
    pf.series[0].maps[0].display = True
    for t in (1, 2, 3):
        put(pf, t)
    pf._upload_ahead()
    pf._upload_ahead()
    assert sorted(e.item for e in pf._uploader.entries) == [(0, 1), (0, 2)]  # one start per call
    pf._upload_ahead()
    assert len(pf._uploader.entries) == 2  # both buffers are in use: no third start
    finish(pf)
    for _ in range(4):
        pf._upload_ahead()
        finish(pf)
    for t in (1, 2, 3):
        planes = pf.series[0].maps[t]._image._planes_3d
        assert planes.texture is not None
        assert np.array_equal(gl.textures[planes.texture.id], pf.cache.data[(0, t, "r")].value)
    assert pf.built == 3 and pf.series[0].copied == [1, 2, 3]


def test_the_upload_stops_at_a_time_point_still_being_read(prefetch, gl, monkeypatch):
    monkeypatch.setattr(prefetch, "free_video_memory", lambda render: None)
    pf = make(prefetch, gl)
    pf.series[0].maps[0].display = True
    put(pf, 1)
    put(pf, 3)  # 2 is not in memory yet
    pf._upload_ahead()
    assert [e.item for e in pf._uploader.entries] == [(0, 1)]


def test_the_upload_needs_every_shown_channel_of_a_time_point_in_memory(prefetch, gl, monkeypatch):
    monkeypatch.setattr(prefetch, "free_video_memory", lambda render: None)
    pf = make(prefetch, gl, shown=(0, 1))
    pf.series[0].maps[0].display = pf.series[1].maps[0].display = True
    put(pf, 1, channels=(0,))  # channel 1 missing
    pf._upload_ahead()
    assert pf._uploader.entries == []
    put(pf, 1, channels=(1,))
    pf._upload_ahead()
    pf._upload_ahead()
    assert sorted(e.item for e in pf._uploader.entries) == [(0, 1), (1, 1)]


def test_the_upload_stays_inside_the_video_memory_window(prefetch, gl, monkeypatch):
    monkeypatch.setattr(prefetch, "free_video_memory", lambda render: None)
    pf = make(prefetch, gl, gpu_frames=2, pool=3)
    pf.series[0].maps[0].display = True
    for t in range(1, 5):
        put(pf, t)
    for _ in range(4):
        pf._upload_ahead()
        finish(pf)
    textured = [t for t in range(5) if prefetch.has_texture(pf.series[0].maps[t])]
    assert textured == [1]  # the shown one and one ahead


def test_the_upload_stops_when_free_video_memory_is_short(prefetch, gl, monkeypatch):
    monkeypatch.setattr(prefetch, "free_video_memory", lambda render: 10 * GIB)  # under the reserve
    pf = make(prefetch, gl)
    pf._resize_gpu = lambda now: None
    pf.series[0].maps[0].display = True
    put(pf, 1)
    pf._upload_ahead()
    assert pf._uploader.entries == []


def test_a_texture_for_a_block_that_was_evicted_is_deleted_not_installed(prefetch, gl, monkeypatch):
    monkeypatch.setattr(prefetch, "free_video_memory", lambda render: None)
    pf = make(prefetch, gl)
    pf.series[0].maps[0].display = True
    put(pf, 1)
    pf._upload_ahead()
    del pf.cache.data[(0, 1, "r")]  # evicted (and read again later): not this block any more
    finish(pf)
    assert gl.textures == {} and pf.built == 0
    assert not prefetch.has_texture(pf.series[0].maps[1])


def test_a_texture_the_volume_does_not_take_is_deleted_and_three_in_a_row_stop_the_path(
    prefetch, gl, monkeypatch
):
    monkeypatch.setattr(prefetch, "free_video_memory", lambda render: None)
    pf = make(prefetch, gl, pool=1)
    pf.series[0].maps[0].display = True
    # the volumes build their planes for another block than the one uploaded
    for v in pf.series[0].maps:
        v._image._texture_3d_planes = lambda: types.SimpleNamespace(
            _update_coloring=lambda: None, colormap=None, texture=None
        )
    for t in range(1, 5):
        put(pf, t)
    for _ in range(6):
        pf._guarded(pf._upload_ahead)
        for _ in range(4):
            finish_copies(pf._uploader) if pf._uploader else None
            pf._guarded(pf._advance_uploads)
    assert pf._upload_ok is False and pf._uploader is None
    assert gl.textures == {} and gl.pbos == {} and not gl.mapped
    assert pf.built == 0


def test_an_image_drawn_as_planes_turns_the_path_off(prefetch, gl, monkeypatch):
    monkeypatch.setattr(prefetch, "free_video_memory", lambda render: None)
    pf = make(prefetch, gl)
    pf.series[0].maps[0].display = True
    pf.series[0].maps[1]._image._use_3d_texture = False
    put(pf, 1)
    pf._upload_ahead()
    finish(pf)
    assert pf._upload_ok is False and gl.textures == {}


def test_a_gl_failure_turns_the_path_off_and_says_so_once(prefetch, gl, monkeypatch):
    said = []
    monkeypatch.setattr(prefetch, "free_video_memory", lambda render: None)
    pf = make(prefetch, gl)
    pf.session.logger.info = said.append
    pf._uploader.log = pf._upload_gave_up
    pf.series[0].maps[0].display = True
    put(pf, 1)
    gl.fail["alloc_texture"] = RuntimeError("boom")
    pf._guarded(pf._upload_ahead)
    assert pf._upload_ok is False and not pf._upload_active()
    assert len(said) == 1 and "boom" in said[0]
    pf._guarded(pf._upload_ahead)
    assert len(said) == 1


def test_trimming_the_window_cancels_uploads_outside_it(prefetch, gl, monkeypatch):
    monkeypatch.setattr(prefetch, "free_video_memory", lambda render: None)
    pf = make(prefetch, gl, gpu_frames=5, pool=3)
    pf.series[0].maps[0].display = True
    for t in (1, 2, 3):
        put(pf, t)
    pf._upload_ahead()
    pf._upload_ahead()
    assert len(pf._uploader.entries) == 2  # one start per call
    pf._gpu_frames = 2  # the window shrank: only time point 1 (and the shown one) stay
    pf._trim_images()
    assert [e.item for e in pf._uploader.entries] == [(0, 1)]
    assert len(gl.textures) == 1


# -- the gate's readiness --------------------------------------------------------------------------


def test_ready_waits_for_the_texture_when_the_upload_is_on(prefetch, gl):
    pf = make(prefetch, gl, shown=(0, 1))
    put(pf, 2, channels=(0, 1))
    pf._empty = {}
    assert pf._state(2) == "ready" and not pf._uploaded(2)
    pf.series[0].maps[2]._image._planes_3d = types.SimpleNamespace(texture=object())
    assert not pf._uploaded(2)  # channel 1 still missing
    pf.series[1].maps[2]._image._planes_3d = types.SimpleNamespace(texture=object())
    assert pf._uploaded(2)


def test_ready_does_not_wait_where_the_upload_does_not_apply(prefetch, gl):
    pf = make(prefetch, gl, shown=(0, 1))
    put(pf, 2, channels=(0, 1))
    assert not pf._uploaded(2)
    pf._gpu_frames = 1  # no room for a frame ahead
    assert pf._uploaded(2)
    pf._gpu_frames = 4
    pf._pool_n = 0  # no room for the buffers
    assert pf._uploaded(2)
    pf._pool_n = 2
    pf._upload_ok = False
    assert pf._uploaded(2)
    pf._upload_ok = True
    pf._wanted = [0, 1, 3]  # time point 2 is not one the upload keeps ready
    assert pf._uploaded(2)


def test_ready_does_not_wait_for_a_time_point_that_is_not_in_the_store(prefetch, gl):
    pf = make(prefetch, gl, shown=(0,))
    pf._empty = {(0, 2, "r"): 1.0, (0, 2, "own"): 1.0}
    assert pf._state(2) == "empty" and pf._uploaded(2)


def test_the_gate_check_is_part_of_ready(prefetch, gl):
    pf = make(prefetch, gl, shown=(0,))
    pf.closed = False
    put(pf, 2)
    assert not pf.ready(2)  # data is in, texture is not
    pf.series[0].maps[2]._image._planes_3d = types.SimpleNamespace(texture=object())
    assert pf.ready(2)


# -- the window counts the pool --------------------------------------------------------------------


def window(prefetch, monkeypatch, gl, cap, free=90 * GIB, frame=906 * 2**20, pool_made=True):
    pf = prefetch.Prefetcher.__new__(prefetch.Prefetcher)
    pf._gpu_cap = cap
    pf._frame_bytes = frame
    pf._requests = {0: (0, 1, "a"), 1: (0, 1, "b")}
    pf.series = []
    pf.session = types.SimpleNamespace(main_view=types.SimpleNamespace(render=object()))
    pf._uploader = upload.Uploader(gl, pool_limit=3) if pool_made else None
    monkeypatch.setattr(prefetch, "free_video_memory", lambda render: free)
    pf._size_gpu_window()
    return pf


def test_the_pool_is_taken_out_of_the_video_memory_budget(prefetch, monkeypatch, gl):
    pf = window(prefetch, monkeypatch, gl, cap=48 * GIB)
    block = pf._frame_bytes // 2
    assert pf._pool_n == 3 and pf._uploader.pool_limit == 3
    # the pool and the buffers held back for upload_now (one two-channel frame) are counted
    assert pf._uploader.sync_reserve == 2
    assert pf._gpu_frames == int((48 * GIB - 5 * block) // pf._frame_bytes)
    assert pf._upload_active()


def test_a_small_budget_has_no_pool_and_keeps_the_window_it_had(prefetch, monkeypatch, gl):
    pf = window(prefetch, monkeypatch, gl, cap=2 * GIB)  # CHIMERAX_NGFF_GPU_GB=2
    assert pf._pool_n == 0 and pf._gpu_frames == 2  # two time points as before, stock upload
    assert not pf._upload_active()
    assert pf._uploader.pool_limit == 0


def test_a_tiny_budget_still_gives_the_frame_on_screen(prefetch, monkeypatch, gl):
    pf = window(prefetch, monkeypatch, gl, cap=GIB // 2)
    assert pf._gpu_frames == 1 and pf._pool_n == 0 and not pf._upload_active()


def test_without_an_uploader_the_window_is_the_one_without_a_pool(prefetch, monkeypatch, gl):
    pf = window(prefetch, monkeypatch, gl, cap=48 * GIB, pool_made=False)
    assert pf._pool_n == 0 and pf._gpu_frames == int(48 * GIB // pf._frame_bytes)


def test_uploads_in_flight_count_as_textures(prefetch, monkeypatch, gl):
    pf = window(prefetch, monkeypatch, gl, cap=48 * GIB)
    b = block(0, shape=(8, 8, 8))
    pf._uploader.begin((0, 1), b)
    pf._requests = {0: (0, 1, "a")}
    pf._frame_bytes = 512
    assert pf._textured_bytes() == b.nbytes


def test_upload_is_on_unless_the_variable_says_no(prefetch, monkeypatch):
    assert prefetch.upload_enabled()
    for value in ("0", "off", "No", "false"):
        monkeypatch.setenv("CHIMERAX_NGFF_UPLOAD", value)
        assert not prefetch.upload_enabled()
    monkeypatch.setenv("CHIMERAX_NGFF_UPLOAD", "1")
    assert prefetch.upload_enabled()


def test_a_full_resolution_block_goes_through_buffers_of_at_most_96_mib():
    nz, plane = 463, 1536 * 637  # one 8-bit channel of the test store
    slabs = upload.split_planes(nz, plane)
    assert len(slabs) == 5 and slabs[0] == (0, 93) and slabs[-1][1] == nz
    assert max(z1 - z0 for z0, z1 in slabs) * plane <= 96 * 2**20
    assert upload.part_bytes((nz, 1536, 637), 1) == 93 * plane
    assert upload.part_count((nz, 1536, 637), 1) == 5
    assert upload.part_count((232, 768, 319), 1) == 1  # half resolution: one buffer, as before


# -- the per-tick send budget, in bytes ------------------------------------------------------------


def test_a_tick_sends_a_whole_full_resolution_channel_and_no_more_than_the_budget():
    """The budget (about 10 ms of the GPU's copying) is a little over a whole 8-bit channel of the
    test store, 5 buffers of 87 MiB, so one channel goes in a tick; not a channel and a bit."""
    part = upload.part_bytes((463, 1536, 637), 1)
    assert 5 * part <= upload.SEND_BYTES < 6 * part


def test_the_send_budget_is_in_bytes_and_a_block_goes_on_over_several_ticks(gl, parts, monkeypatch):
    monkeypatch.setattr(upload, "SEND_BYTES", 300)  # three buffers of 90 bytes are 270
    up = upload.Uploader(gl, workers=2, pool_limit=6)
    up.begin((0, 0), big(1))
    up.begin((1, 0), big(2))
    finish_copies(up)
    up.advance(starts=2)
    assert len(gl.uploads) == 3  # the first block's three buffers; the fourth would pass 300
    up.advance(starts=2)
    assert len(gl.uploads) == 6
    up.close()


def test_every_channel_of_a_time_point_can_start_in_a_tick():
    assert upload.per_tick(432 * 2**20) == 1  # one channel, a big block: as before
    assert upload.per_tick(432 * 2**20, channels=2) == 2
    assert upload.per_tick(906 * 2**20, channels=3) == 3
    assert upload.per_tick(13 * 2**20, channels=1) == upload.MAX_PER_TICK


def test_a_time_point_of_two_channels_starts_in_one_call(prefetch, gl, monkeypatch):
    monkeypatch.setattr(prefetch, "free_video_memory", lambda render: None)
    pf = make(prefetch, gl, shown=(0, 1), pool=4)
    pf.series[0].maps[0].display = pf.series[1].maps[0].display = True
    put(pf, 1, channels=(0, 1))
    pf._upload_ahead()
    assert sorted(e.item for e in pf._uploader.entries) == [(0, 1), (1, 1)]


def test_a_time_point_is_installed_per_tick_while_a_series_plays(prefetch, gl, monkeypatch):
    """Two time points ready at once: both are installed in an idle tick, one in a tick of play."""
    monkeypatch.setattr(prefetch, "free_video_memory", lambda render: None)
    monkeypatch.setattr(upload, "TICK_BYTES", 10**9)  # small blocks: two uploads a tick
    for playing in (False, True):
        gl = FakeGL()
        pf = make(prefetch, gl, shown=(0,), pool=4)
        pf.series[0].maps[0].display = True
        put(pf, 1)
        put(pf, 2)
        pf._upload_ahead()
        pf._upload_ahead()
        finish_copies(pf._uploader)
        pf._uploader.advance(starts=2)  # sent
        pf._uploader.advance(starts=2, ready=0)  # fences signalled: both are done, none taken
        if playing:
            pf.player_stepped()
        pf._advance_uploads()
        assert pf.built == (1 if playing else 2)
        pf._advance_uploads()
        assert pf.built == 2
        pf._uploader.close()


def test_advance_returns_the_finished_uploads_of_one_group_at_a_time(gl):
    up = upload.Uploader(gl, workers=2, pool_limit=4)
    for t in (1, 2):
        for c in (0, 1):
            up.begin((c, t), block(10 * t + c))
    finish_copies(up)
    up.advance(starts=4)
    first = up.advance(starts=4, ready=2, group=lambda item: item[1])
    assert sorted(item for item, _, _ in first) == [(0, 1), (1, 1)]  # time point 1 only
    second = up.advance(starts=4, ready=2, group=lambda item: item[1])
    assert sorted(item for item, _, _ in second) == [(0, 2), (1, 2)]
    up.close()


# -- the pool follows the biggest block of the shown channels --------------------------------------


class Grid:
    def __init__(self, level, itemsize):
        self.level = level
        self.value_type = np.dtype(f"uint{8 * itemsize}")


def replanned(prefetch, gl, monkeypatch, sizes, order=(0, 1)):
    """A prefetcher that has run _replan for shown channels with blocks of `sizes` (channel ->
    (shape z, y, x, itemsize)), then sized its video memory window."""
    pf = make(prefetch, gl, shown=order, pool=3)
    pf.on_view = None
    pf._loop = None
    pf._hint = None
    pf._explicit_budget = True
    pf._in_flight_big = 4
    pf.cap = 10**13
    pf._capacity = None
    pf._gpu_cap = 48 * GIB
    pf.cache = types.SimpleNamespace(
        used=0, spare_bytes=0, size=10**13, resize=lambda n: None, data={}
    )
    pf._own_bytes = lambda t: 0
    pf._requests = {}
    pf.series = [Series(6), Series(6)]
    monkeypatch.setattr(prefetch, "available_bytes", lambda: None)
    monkeypatch.setattr(prefetch, "free_video_memory", lambda render: 90 * GIB)

    def block_request(v, region):
        nz, ny, nx, itemsize = sizes[region]
        return Grid(region, itemsize), (0, 0, 0), (nx, ny, nz), (1, 1, 1)

    monkeypatch.setattr(prefetch, "block_request", block_request)
    pf._replan((0, tuple((c, True, c) for c in order)))
    pf._size_gpu_window()
    return pf


BIG = (463, 1536, 637, 1)  # a full-resolution 8-bit channel: 5 buffers
HALF = (232, 768, 319, 1)  # level 1: 1 buffer
BIG16 = (463, 1536, 637, 2)  # 16-bit: 10 buffers


@pytest.mark.parametrize("order", [(0, 1), (1, 0)])
def test_the_pool_limit_comes_from_the_biggest_block_whichever_channel_comes_last(
    prefetch, gl, monkeypatch, order
):
    sizes = {order[0]: BIG, order[1]: HALF}  # the biggest block first, or last
    pf = replanned(prefetch, gl, monkeypatch, sizes, order=order)
    assert pf._parts_per_block() == 5
    assert pf._uploader.pool_limit == pf._pool_n * 5 and pf._pool_n >= 1


def test_16_bit_blocks_with_a_channel_at_half_resolution_get_enough_buffers(
    prefetch, gl, monkeypatch
):
    """The case that held the player for the gate's 5 s on every frame: the limit came from the last
    channel's block (2 buffers) while the first needed 10."""
    pf = replanned(prefetch, gl, monkeypatch, {0: BIG16, 1: (232, 768, 319, 2)})
    up = pf._uploader
    assert up.pool_limit >= upload.part_count((463, 1536, 637), 2) == 10
    assert pf._stock_channels == set()
    block = np.zeros((463, 1536, 637), np.uint16)
    assert upload.part_count(block.shape, 2) <= up.pool_limit


def test_the_pool_is_warmed_with_the_buffers_of_the_biggest_block(prefetch, gl, monkeypatch):
    monkeypatch.setattr(upload, "COLD_MAP_MIN_BYTES", 10**12)  # no per-tick limit on pinning
    pf = replanned(prefetch, gl, monkeypatch, {0: BIG, 1: HALF})
    for _ in range(40):
        pf._warm_pool()
    big_buffer = upload.part_bytes((463, 1536, 637), 1)
    sizes = [b.nbytes for b in pf._uploader.pool]
    assert sizes == [big_buffer] * (pf._uploader.pool_limit + pf._uploader.sync_reserve)  # all
    # of them (the reserve of a frame too), all mapped once
    assert all(b.warm for b in pf._uploader.pool)
    made = gl.pbo_creates
    for _ in range(10):
        pf._warm_pool()
    assert gl.pbo_creates == made  # nothing is made anew at later ticks


def test_a_block_the_pool_can_never_hold_is_not_waited_for(prefetch, gl, parts, monkeypatch):
    monkeypatch.setattr(prefetch, "free_video_memory", lambda render: None)
    pf = make(prefetch, gl, shown=(0, 1), pool=3)
    pf.series[0].maps[0].display = pf.series[1].maps[0].display = True
    for c in (0, 1):
        for region in ("r", "own"):
            pf.cache.data[(c, 1, region)] = types.SimpleNamespace(
                value=big(c) if c == 0 else block(c)
            )
    pf._uploader.set_pool_limit(2)  # channel 0 needs three buffers, channel 1 one
    pf._upload_ahead()
    assert [e.item for e in pf._uploader.entries] == [(1, 1)]  # channel 1 went on
    assert pf._stock_channels == {0}
    pf.series[1].maps[1]._image._planes_3d = types.SimpleNamespace(texture=object())
    assert pf._uploaded(1)  # nothing to wait for: channel 0 takes the stock path, 1 has its texture
    pf.series[1].maps[1]._image._planes_3d = None
    assert not pf._uploaded(1)  # the control: channel 1's texture is still waited for


def test_a_block_that_waits_for_free_buffers_is_still_waited_for(prefetch, gl, parts, monkeypatch):
    """The control: a pool that can hold the block, only busy now, is not given up on."""
    monkeypatch.setattr(prefetch, "free_video_memory", lambda render: None)
    pf = make(prefetch, gl, shown=(0,), pool=3)
    pf.series[0].maps[0].display = True
    pf.cache.data[(0, 1, "r")] = types.SimpleNamespace(value=big(1))
    pf.cache.data[(0, 1, "own")] = pf.cache.data[(0, 1, "r")]
    pf._uploader.set_pool_limit(3)
    assert pf._uploader.begin((0, 5), big(2)) == "started"  # the three buffers are in use
    pf._upload_ahead()
    assert pf._stock_channels == set()
    assert not pf._uploaded(1)


def test_a_smaller_block_than_the_pool_limit_leaves_the_channel_on_the_uploader(prefetch, gl):
    pf = make(prefetch, gl)
    pf._geometries = {0: ((8, 6, 5), 1)}
    pf._stock_channels = {0}
    pf._update_stock_channels(3)
    assert pf._stock_channels == set()  # the pool limit grew to hold it


# -- glTexStorage3D for the textures ---------------------------------------------------------------


class FakeGLModule:
    """OpenGL.GL as far as GLBackend.alloc_texture uses it, recording the calls."""

    GL_R8, GL_R16 = 0x8229, 0x822A
    GL_UNSIGNED_BYTE, GL_UNSIGNED_SHORT = 0x1401, 0x1403
    GL_RED = 0x1903
    GL_MAJOR_VERSION, GL_MINOR_VERSION, GL_NUM_EXTENSIONS, GL_EXTENSIONS = 1, 2, 3, 4
    GL_TEXTURE_3D = 0x806F
    GL_TEXTURE_BORDER_COLOR = 5
    GL_TEXTURE_WRAP_S, GL_TEXTURE_WRAP_T, GL_TEXTURE_WRAP_R = 6, 7, 8
    GL_CLAMP_TO_BORDER = 9
    GL_LINEAR, GL_NEAREST = 10, 11
    GL_TEXTURE_MIN_FILTER, GL_TEXTURE_MAG_FILTER = 12, 13
    GL_TEXTURE_SWIZZLE_G, GL_TEXTURE_SWIZZLE_B = 14, 15

    def __init__(self, version=(3, 3), extensions=(), storage=True, storage_error=None):
        self.version = version
        self.extensions = [e.encode() for e in extensions]
        self.calls = []
        self.params = {}
        self.storage_error = storage_error
        if storage:
            self.glTexStorage3D = self._storage

    def glGetIntegerv(self, what):
        return {
            self.GL_MAJOR_VERSION: self.version[0],
            self.GL_MINOR_VERSION: self.version[1],
            self.GL_NUM_EXTENSIONS: len(self.extensions),
        }[what]

    def glGetStringi(self, what, i):
        return self.extensions[i]

    def glGenTextures(self, n):
        return 7

    def glBindTexture(self, target, tid):
        self.calls.append(("bind", tid))

    def glDeleteTextures(self, ids):
        self.calls.append(("delete", tuple(ids)))

    def glGetError(self):
        return 0

    def _storage(self, target, levels, iformat, w, h, d):
        if self.storage_error:
            raise self.storage_error
        self.calls.append(("storage", levels, iformat, w, h, d))

    def glTexParameterfv(self, target, name, value):
        self.params[name] = tuple(value)

    def glTexParameteri(self, target, name, value):
        self.params[name] = value


class FakeTexture:
    """chimerax.graphics.Texture: initialize_texture is what allocates the stock way."""

    stock_calls = []

    def __init__(self, data=None, dimension=2, linear_interpolation=True, **kw):
        self.id = None
        self.dimension = dimension
        self.linear_interpolation = linear_interpolation

    gl_target = FakeGLModule.GL_TEXTURE_3D

    def _check_maximum_texture_size(self, size):
        pass

    def initialize_texture(self, size, fmt, iformat, tdtype, ncomp):
        FakeTexture.stock_calls.append((size, iformat))
        self.id = 7

    def delete_texture(self):
        if self.id is not None:
            self.id = None


def backend(monkeypatch, **gl_args):
    gl = FakeGLModule(**gl_args)
    opengl = types.ModuleType("OpenGL")
    opengl.GL = gl
    graphics = types.ModuleType("chimerax.graphics")
    graphics.Texture = FakeTexture
    for name, mod in (
        ("OpenGL", opengl),
        ("OpenGL.GL", gl),
        ("chimerax", types.ModuleType("chimerax")),
        ("chimerax.graphics", graphics),
    ):
        monkeypatch.setitem(sys.modules, name, mod)
    FakeTexture.stock_calls = []
    return upload.GLBackend(render=None), gl


def test_textures_are_allocated_with_immutable_storage_where_the_context_has_it(monkeypatch):
    be, gl = backend(monkeypatch, version=(3, 3), extensions=["GL_ARB_texture_storage"])
    tex = be.alloc_texture((463, 1536, 637), np.uint8, True)
    assert ("storage", 1, gl.GL_R8, 637, 1536, 463) in gl.calls
    assert FakeTexture.stock_calls == []  # no glTexImage3D
    assert tex.id == 7 and tex.size == (637, 1536, 463) and tex._ngff_uploaded
    assert tex._array_shape == (463, 1536, 637) and tex._numpy_dtype == np.uint8
    # the parameters ChimeraX's own allocation sets
    assert gl.params[gl.GL_TEXTURE_MIN_FILTER] == gl.GL_LINEAR
    assert gl.params[gl.GL_TEXTURE_WRAP_R] == gl.GL_CLAMP_TO_BORDER
    assert (
        gl.params[gl.GL_TEXTURE_SWIZZLE_G] == gl.GL_RED
        and gl.params[gl.GL_TEXTURE_SWIZZLE_B] == gl.GL_RED
    )
    assert gl.params[gl.GL_TEXTURE_BORDER_COLOR] == (0, 0, 0, 0)
    assert ("bind", 0) == gl.calls[-1]  # left unbound


def test_16_bit_textures_and_nearest_interpolation(monkeypatch):
    be, gl = backend(monkeypatch, version=(4, 6))
    be.alloc_texture((4, 5, 6), np.uint16, False)
    assert ("storage", 1, gl.GL_R16, 6, 5, 4) in gl.calls
    assert gl.params[gl.GL_TEXTURE_MAG_FILTER] == gl.GL_NEAREST


def test_without_storage_in_the_context_the_texture_is_allocated_as_chimerax_does(monkeypatch):
    be, gl = backend(monkeypatch, version=(3, 3), extensions=["GL_ARB_other"])
    be.alloc_texture((4, 5, 6), np.uint8, True)
    assert FakeTexture.stock_calls == [((6, 5, 4), gl.GL_R8)]
    assert not [c for c in gl.calls if c[0] == "storage"]
    be2, gl2 = backend(monkeypatch, version=(4, 6), storage=False)  # no function at all
    be2.alloc_texture((4, 5, 6), np.uint8, True)
    assert FakeTexture.stock_calls == [((6, 5, 4), gl2.GL_R8)]


def test_a_driver_that_refuses_storage_is_asked_once(monkeypatch):
    be, gl = backend(monkeypatch, version=(4, 6), storage_error=RuntimeError("GL error"))
    be.alloc_texture((4, 5, 6), np.uint8, True)
    be.alloc_texture((4, 5, 6), np.uint8, True)
    assert len(FakeTexture.stock_calls) == 2  # both made the stock way
    assert ("delete", (7,)) not in gl.calls  # the failed one was deleted by the Texture itself
    assert be.has_texture_storage() is False


# -- play mode cancels the uploads of the idle time ------------------------------------------------


def test_the_first_move_of_a_player_cancels_the_uploads_outside_what_it_reaches(
    prefetch, gl, monkeypatch
):
    monkeypatch.setattr(prefetch, "free_video_memory", lambda render: None)
    monkeypatch.setattr(upload, "TICK_BYTES", 10**9)
    pf = make(prefetch, gl, nt=40, gpu_frames=30, pool=16)
    pf.series[0].maps[0].display = True
    pf._wanted = [*range(0, 9), 15, 16, 17]  # the next eight, and what the idle fill went on to
    for t in pf._wanted[1:]:
        put(pf, t)
    for _ in range(8):
        pf._upload_ahead()
    assert sorted(e.item[1] for e in pf._uploader.entries) == [*range(1, 9), 15, 16, 17]
    pf.player_stepped()
    pf._enter_play()
    assert sorted(e.item[1] for e in pf._uploader.entries) == list(range(1, 9))
    assert len(gl.textures) == 8  # the textures of the cancelled ones were deleted


def test_nothing_is_cancelled_when_no_series_plays(prefetch, gl, monkeypatch):
    monkeypatch.setattr(prefetch, "free_video_memory", lambda render: None)
    monkeypatch.setattr(upload, "TICK_BYTES", 10**9)
    pf = make(prefetch, gl, nt=40, gpu_frames=30, pool=8)
    pf.series[0].maps[0].display = True
    pf._wanted = [0, 15]
    put(pf, 15)
    pf._upload_ahead()
    pf._enter_play()  # no player ran: a call with nothing to cancel for
    assert [e.item for e in pf._uploader.entries] == [(0, 15)]


# -- a change of level leaves no texture of the old one in a volume ------------------------------

OLD_REGION = ((0, 0, 0), (7, 7, 7), (4, 4, 4))  # the level the series opened at (step 4)
NEW_REGION = ((0, 0, 0), (7, 7, 7), (1, 1, 1))  # `volume step 1`


class OldTexture:
    """A texture built for the old level, as the planes of a hidden volume still hold it."""

    def __init__(self):
        self.deleted = False

    def delete_texture(self):
        self.deleted = True


class LevelVolume(Volume):
    """A volume whose image was built at the old level, and updates its settings as ChimeraX's
    VolumeImage does: a change of step closes the planes (deleting their texture)."""

    def __init__(self, t, shown_region=OLD_REGION):
        super().__init__(t)
        self.region = shown_region
        self.old = OldTexture()
        self._image._planes_3d = types.SimpleNamespace(
            _update_coloring=lambda: None, colormap=None, texture=self.old
        )
        self._image._region_unaligned = shown_region
        self._image._rendering_options.full_region_on_gpu = True

    def _update_image(self):
        im = self._image
        if tuple(im._region_unaligned[2]) != tuple(self.region[2]):
            im._region_unaligned = self.region
            if im._planes_3d is not None:
                im._planes_3d.texture.delete_texture()
                im._planes_3d = None
        return im

    def close_image(self):
        planes = self._image._planes_3d
        if planes is not None:
            planes.texture.delete_texture()
        self._image = None


class LevelSeries(Series):
    def __init__(self, nt):
        self.maps = [LevelVolume(t) for t in range(nt)]
        self.copied = []

    def copy_display_parameters(self, cur, t):
        self.copied.append(t)
        self.maps[t].region = self.maps[cur].region


def level_pf(prefetch, gl, monkeypatch, nt=5):
    """A prefetcher whose time points 1.. were built (textures uploaded) at the old level, after
    which the shown volume was set to the new one."""
    monkeypatch.setattr(prefetch, "free_video_memory", lambda render: None)
    pf = make(prefetch, gl, nt=nt, pool=3)
    pf.series = [LevelSeries(nt), LevelSeries(nt)]
    pf.series[0].maps[0].display = True
    pf.series[0].maps[0].region = NEW_REGION
    pf._requests = {0: (0, (1, 1, 1), NEW_REGION)}
    for t in range(1, nt):
        pf.cache.data[(0, t, NEW_REGION)] = types.SimpleNamespace(value=block(t))
        pf.cache.data[(0, t, "own")] = pf.cache.data[(0, t, NEW_REGION)]
    return pf


def test_a_texture_of_the_old_level_is_replaced_by_one_of_the_new_level(prefetch, gl, monkeypatch):
    """Fails before the fix: the volumes counted as having a texture, so the full-resolution
    textures were never uploaded ahead and the old level's stayed in them."""
    pf = level_pf(prefetch, gl, monkeypatch)
    for _ in range(8):
        pf._upload_ahead()
        finish(pf)
    for t in (1, 2, 3):
        v = pf.series[0].maps[t]
        planes = v._image._planes_3d
        assert planes.texture is not v.old and v.old.deleted
        assert np.array_equal(
            gl.textures[planes.texture.id], pf.cache.data[(0, t, NEW_REGION)].value
        )
        assert v._image._region_unaligned == NEW_REGION
    assert pf.built >= 3


def test_a_shown_image_with_a_texture_of_the_old_level_is_not_built_yet(prefetch, gl, monkeypatch):
    """Fails before the fix: the shown volume's image still held its old texture until ChimeraX
    updated its settings, and counted as built."""
    pf = level_pf(prefetch, gl, monkeypatch)
    shown = pf.series[0].maps[0]
    assert not pf._shown_built()
    shown._update_image()
    shown._image._planes_3d = types.SimpleNamespace(texture=object())  # the new one, as drawn
    assert pf._shown_built()


def test_a_change_of_level_frees_the_textures_built_for_the_old_one(prefetch, gl, monkeypatch):
    """Fails before the fix: nothing freed them (they stayed in video memory until shown)."""
    sizes = {0: BIG, 1: HALF, OLD_REGION: BIG, NEW_REGION: HALF}
    pf = replanned(prefetch, gl, monkeypatch, sizes)
    pf.series = [LevelSeries(5), LevelSeries(5)]
    pf.series[0].maps[0].display = True
    pf._requests = {0: (0, (4, 4, 4), OLD_REGION)}
    in_flight = []
    pf._uploader.cancel = lambda keep: in_flight.append(keep((0, 1)))
    hidden = pf.series[0].maps[1:]
    pf._replan((0, ((0, True, NEW_REGION),)))
    assert all(v._image is None and v.old.deleted for v in hidden)
    assert pf.series[0].maps[0].old.deleted is False  # the shown one is ChimeraX's
    assert in_flight == [False]  # the uploads in flight were for the old level's blocks


def test_the_textures_stay_when_only_the_time_point_changes(prefetch, gl, monkeypatch):
    sizes = {0: BIG, 1: HALF, OLD_REGION: BIG}
    pf = replanned(prefetch, gl, monkeypatch, sizes)
    pf.series = [LevelSeries(5), LevelSeries(5)]
    pf.series[0].maps[0].display = True
    pf._requests = {0: (0, (4, 4, 4), OLD_REGION)}
    pf._replan((1, ((0, True, OLD_REGION),)))
    assert all(v._image is not None and not v.old.deleted for v in pf.series[0].maps)


# -- a miss of a block in memory goes through the buffers (upload_now) ------------------------------


def warmed(up, n=1, shape=(6, 5, 4)):
    for _ in range(n):
        assert up.warm(int(np.prod(shape)))
    up._cold_left = upload.COLD_MAPS_PER_TICK


def test_upload_now_with_a_warm_free_buffer_returns_the_texture_and_uploads_in_the_call(gl, up):
    warmed(up)
    b = block(1)
    tex = up.upload_now((0, 0), b)
    assert tex is not None
    assert gl.uploads == [(tex.id, 0, b.shape)]  # sent in the same call
    assert np.array_equal(gl.textures[tex.id], b)
    assert len(gl.fences) == 1 and gl.mapped == set()
    assert gl.threads == {MAIN}


def test_upload_now_passes_the_linear_flag_to_the_texture(gl, up):
    warmed(up)
    assert up.upload_now((0, 0), block(), linear=False).linear is False


def test_upload_now_with_no_warm_free_buffer_returns_none_and_maps_nothing(gl, up):
    maps = gl.calls.count("map")
    assert up.upload_now((0, 0), block()) is None  # no buffer at all
    up.begin((0, 0), block())  # a cold buffer, mapped by begin
    run_until_done(up)
    up.pool[0].warm = False
    assert up.upload_now((0, 1), block()) is None  # a buffer that was never mapped
    assert gl.calls.count("map") == maps + 1  # only begin's map
    assert gl.calls.count("alloc_texture") == 1 and len(gl.uploads) == 1
    assert [b.busy for b in up.pool] == [False]


def test_upload_now_leaves_buffers_of_another_size_and_busy_ones_alone(gl, up):
    warmed(up, shape=(2, 2, 2))
    assert up.upload_now((0, 0), block()) is None  # warm, but too small
    warmed(up)
    up.pool[-1].busy = True
    assert up.upload_now((0, 0), block()) is None
    assert gl.uploads == [] and gl.calls.count("alloc_texture") == 0


def test_the_buffers_of_upload_now_return_after_the_fence_signals_in_advance():
    gl = FakeGL(fence_polls=2)
    up = upload.Uploader(gl, workers=3, pool_limit=2)
    try:
        warmed(up)
        tex = up.upload_now((0, 0), block())
        buf = up.pool[0]
        assert buf.busy and up.entries and up.entries[0].sync
        for _ in range(2):
            assert up.advance() == []
            assert buf.busy and up.entries  # the fence has not signalled
        assert up.advance() == []  # signalled: the buffer is back, nothing handed on
        assert not buf.busy and up.entries == []
        assert tex.id in gl.textures  # the texture is the caller's
        assert up.pending_bytes() == 0
    finally:
        up.close()


def test_a_sync_texture_survives_cancel_and_close(gl, up):
    warmed(up)
    tex = up.upload_now((0, 0), block())
    up.cancel(lambda item: False)
    assert tex.id in gl.textures and up.entries
    up.close()
    assert tex.id in gl.textures and all(not b.busy for b in up.pool)


def test_upload_now_of_a_big_block_takes_a_buffer_per_slab(gl, up, parts):
    up.set_pool_limit(3)
    for _ in range(3):
        assert up.warm(90)
        up._cold_left = upload.COLD_MAPS_PER_TICK
    b = big(2)
    tex = up.upload_now((0, 0), b)
    assert tex is not None and len(gl.uploads) == 3
    assert np.array_equal(gl.textures[tex.id], b)
    assert up.upload_now((0, 1), b) is None  # no buffers left


def test_a_gl_error_in_upload_now_returns_none_and_leaves_the_pool_unchanged(gl, up):
    warmed(up)
    pool = list(up.pool)
    gl.error = 0x502
    assert up.upload_now((0, 0), block()) is None
    assert up.pool == pool and not up.pool[0].busy and up.entries == []
    assert gl.textures == {} and gl.mapped == set() and gl.fences == {}
    assert up.disabled is None
    assert up.upload_now((0, 0), block()) is not None  # the error was drained


def test_a_failing_unmap_upload_in_upload_now_returns_none_and_cleans_up(gl, up):
    warmed(up)
    gl.fail["unmap_upload"] = RuntimeError("lost")
    assert up.upload_now((0, 0), block()) is None
    assert not up.pool[0].busy and up.entries == [] and gl.textures == {} and gl.mapped == set()


def test_upload_now_does_nothing_once_the_path_is_off_or_for_other_types(gl, up):
    warmed(up)
    assert up.upload_now((0, 0), block(dtype=np.float32)) is None
    up._fail("test")
    assert up.upload_now((0, 0), block()) is None


def test_the_prefetcher_gives_upload_now_the_item_of_the_volume(prefetch, gl):
    pf = make(prefetch, gl, pool=2)
    warmed(pf._uploader)
    volume = pf.series[1].maps[3]
    tex = pf.upload_now(volume._image, block(), True)
    assert tex is not None and pf.sync_uploads == 1
    assert pf._uploader.entries[0].item == (1, 3)
    assert pf.upload_now(types.SimpleNamespace(), block(), True) is None  # not of this series
    assert pf.sync_uploads == 1


def test_the_prefetcher_does_not_upload_now_when_the_path_is_not_active(prefetch, gl):
    pf = make(prefetch, gl, pool=2)
    warmed(pf._uploader)
    volume = pf.series[0].maps[0]
    pf._pool_n = 0  # the forced small video memory budget: no pool
    assert pf.upload_now(volume, block(), True) is None
    pf._pool_n = 2
    pf.closed = True
    assert pf.upload_now(volume, block(), True) is None
    assert gl.uploads == [] and pf.sync_uploads == 0


# -- render.py: the planes take the texture of a miss ------------------------------------------------


class FakeImage3d:
    class BlendedImage:
        pass


def fake_planes(prefetchers, linear=True):
    data = block()
    data_obj = types.SimpleNamespace(
        file_type="ngff", matrix=lambda origin, size, step: data[: size[2], : size[1], : size[0]]
    )
    ir = types.SimpleNamespace(
        _rendering_options=types.SimpleNamespace(colormap_on_gpu=True, linear_interpolation=linear),
        _data=data_obj,
        _texture_region=((0, 0, 0), (3, 4, 5), (1, 1, 1)),
        _session=types.SimpleNamespace(
            ngff_prefetchers=prefetchers,
            main_view=types.SimpleNamespace(
                render=types.SimpleNamespace(make_current=lambda: None)
            ),
        ),
    )
    return types.SimpleNamespace(_image_render=ir, texture=None), data


def fake_texture(linear=True):
    return types.SimpleNamespace(
        linear_interpolation=linear,
        set_linear_interpolation=lambda v: None,
        unbind_texture=lambda: None,
    )


def test_render_installs_the_texture_of_a_miss_in_the_planes():
    from cxngff import render

    asked = []
    tex = fake_texture()

    def upload_now(volume, blk, linear):
        asked.append((volume, blk.shape, linear))
        return tex

    planes, data = fake_planes([types.SimpleNamespace(upload_now=upload_now)])
    assert render.upload_now(planes, FakeImage3d)
    assert planes.texture is tex and asked == [(planes._image_render, data.shape, True)]


def test_render_falls_back_to_stock_when_no_prefetcher_gives_a_texture():
    from cxngff import render

    none = types.SimpleNamespace(upload_now=lambda *a: None)
    planes, _ = fake_planes([none, none])
    assert not render.upload_now(planes, FakeImage3d) and planes.texture is None
    planes, _ = fake_planes([])
    assert not render.upload_now(planes, FakeImage3d)


def test_render_turns_the_path_off_after_three_failures(monkeypatch):
    from cxngff import render

    monkeypatch.setattr(render, "_sync_errors", 0)

    def boom(*a):
        raise RuntimeError("gl")

    planes, _ = fake_planes([types.SimpleNamespace(upload_now=boom)])
    for _ in range(3):
        assert not render.upload_now(planes, FakeImage3d)
    good = types.SimpleNamespace(upload_now=lambda *a: fake_texture())
    planes, _ = fake_planes([good])
    assert not render.upload_now(planes, FakeImage3d)  # off now: stock


# -- buffers held back for upload_now (the sync reserve) --------------------------------------------


def reserved(gl, limit=3, reserve=2, free=5):
    """Uploader with a pool of `free` warm free buffers of 90 bytes, limit/reserve as given."""
    up = upload.Uploader(gl, workers=2, pool_limit=limit)
    up.sync_reserve = reserve
    for _ in range(free):
        assert up.warm(90)
        up._cold_left = upload.COLD_MAPS_PER_TICK
    return up


def test_the_reserve_is_kept_from_begin_and_open_to_upload_now(gl, parts):
    up = reserved(gl)
    four, two = block(1, shape=(10, 6, 5)), block(2, shape=(6, 6, 5))
    assert upload.part_count(four.shape, 1) == 4 and upload.part_count(two.shape, 1) == 2
    assert up.begin((0, 0), four) == "full"  # 5 warm free: 4 taken would leave 1 of the 2
    assert up.entries == [] and all(not b.busy for b in up.pool) and gl.textures == {}
    tex = up.upload_now((0, 1), two)  # may take reserved ones
    assert tex is not None and np.array_equal(gl.textures[tex.id], two)
    assert sum(b.busy for b in up.pool) == 2
    up.close()


def test_begin_may_take_what_leaves_the_reserve(gl, parts):
    up = reserved(gl)
    assert up.begin((0, 0), block(1, shape=(6, 6, 5))) == "started"  # 2 of 5: 3 left
    assert up.begin((0, 1), block(2, shape=(6, 6, 5))) == "full"  # 2 more would leave 1
    assert sum(b.busy for b in up.pool) == 2
    up.close()


def test_begin_never_makes_a_buffer_beyond_the_pool_limit(gl, parts):
    up = reserved(gl, limit=2, reserve=2, free=0)
    assert up.begin((0, 0), block(1, shape=(6, 6, 5))) == "started"  # two new buffers
    assert up.begin((0, 1), block(2, shape=(6, 6, 5))) == "full"  # a third would grow the reserve
    assert len(up.pool) == 2 and gl.pbo_creates == 2
    up.close()


def test_begin_takes_a_warm_buffer_first_and_leaves_the_reserve_free(gl, parts):
    up = reserved(gl, limit=3, reserve=2, free=3)  # three warm buffers
    cold = upload._Buffer(gl.new_pbo(90), 90)
    up.pool.append(cold)
    assert up.begin((0, 0), block(1, shape=(6, 6, 5))) == "started"  # two warm ones, not the cold
    assert not cold.busy and sum(b.warm and b.busy for b in up.pool) == 2
    assert sum(1 for b in up.pool if not b.busy) == 2  # what is left is free for upload_now
    up.close()


def test_begin_may_use_every_buffer_up_to_the_limit_when_the_pool_holds_no_more(gl, parts):
    """Fails with a begin that holds `sync_reserve` warm buffers back from the pool itself: the
    pool held as many warm buffers as the limit (it is warmed above that only while idle) and the
    reserve was most of it, so a replay of a loop played from a cold pool uploaded ahead at about
    half of what it did without the reserve (cold100 pass 2: 8.8 fps, 244 holds, against 16.3)."""
    up = reserved(gl, limit=3, reserve=2, free=3)
    assert len(up.pool) == 3 and all(b.warm for b in up.pool)
    assert up.begin((0, 0), block(1, shape=(7, 6, 5))) == "started"  # three parts: all of them
    assert sum(b.busy for b in up.pool) == 3 and len(up.pool) == 3
    assert up.begin((0, 1), block(2, shape=(3, 6, 5))) == "full"  # the limit
    up.close()


def test_the_buffers_above_the_limit_stay_free_for_upload_now(gl, parts):
    up = reserved(gl, limit=3, reserve=2, free=5)
    assert up.begin((0, 0), block(1, shape=(7, 6, 5))) == "started"
    assert up.begin((0, 1), block(2, shape=(3, 6, 5))) == "full"  # the reserve is not for begin
    assert sum(1 for b in up.pool if not b.busy and b.warm) == 2
    tex = up.upload_now((0, 2), block(3, shape=(6, 6, 5)))
    assert tex is not None  # two parts: the reserve
    up.close()


def test_a_cold_pool_does_not_block_begin(gl, parts):
    up = reserved(gl, limit=3, reserve=2, free=0)
    assert up.begin((0, 0), block(1, shape=(6, 6, 5))) == "started"
    up.close()


def test_upload_now_still_needs_warm_buffers_with_a_reserve(gl, parts):
    up = reserved(gl, limit=3, reserve=2, free=1)
    assert up.upload_now((0, 0), block(1, shape=(6, 6, 5))) is None  # two needed, one warm
    assert up.pool and gl.pbo_creates == 1 and gl.uploads == []
    up.close()


def test_warm_brings_the_pool_to_the_limit_plus_the_reserve(gl, parts):
    up = upload.Uploader(gl, workers=2, pool_limit=3)
    up.set_pool_limit(3, 2)
    made = 0
    while up.warm(90):
        made += 1
        up._cold_left = upload.COLD_MAPS_PER_TICK
        assert made < 20
    assert made == 5 and len(up.pool) == 5 and all(b.warm for b in up.pool)
    up.close()


def test_set_pool_limit_with_a_reserve_keeps_the_reserve_and_frees_the_rest(gl, parts):
    up = reserved(gl, limit=3, reserve=2, free=5)
    up.set_pool_limit(2, 1)
    assert up.sync_reserve == 1 and len(up.pool) == 3
    up.set_pool_limit(2)
    assert up.sync_reserve == 0 and len(up.pool) == 2
    up.close()


def test_without_a_reserve_begin_takes_every_free_buffer(gl, parts):
    up = reserved(gl, limit=5, reserve=0, free=5)
    assert up.begin((0, 0), block(1, shape=(10, 6, 5))) == "started"  # 4 of 5
    assert up.begin((0, 1), block(2, shape=(2, 6, 5))) == "started"  # the fifth
    up.close()


def test_the_window_holds_back_a_frame_of_buffers_when_the_budget_is_big(prefetch, monkeypatch, gl):
    pf = window(prefetch, monkeypatch, gl, cap=48 * GIB)
    block_bytes = pf._frame_bytes // 2
    parts_per = pf._parts_per_block()
    assert pf._uploader.sync_reserve == 2 * parts_per
    assert pf._gpu_frames == int((48 * GIB - 5 * block_bytes) // pf._frame_bytes)  # pool + reserve
    assert pf._pool_n == 3


def test_a_budget_that_cannot_hold_the_reserve_and_two_frames_has_no_reserve(
    prefetch, monkeypatch, gl
):
    pf = window(prefetch, monkeypatch, gl, cap=2 * GIB)  # forced budget: no pool, no reserve
    assert pf._uploader.sync_reserve == 0
    # five blocks: a one-buffer pool and two frames fit, the reserve as well would leave one frame
    block_bytes = 906 * 2**20 // 2
    pf = window(prefetch, monkeypatch, gl, cap=5 * block_bytes + 1)
    assert pf._pool_n == 1 and pf._gpu_frames == 2 and pf._uploader.sync_reserve == 0


def test_the_prefetcher_warms_the_reserve_too(prefetch, gl, monkeypatch):
    monkeypatch.setattr(upload, "COLD_MAP_MIN_BYTES", 10**12)
    pf = replanned(prefetch, gl, monkeypatch, {0: BIG, 1: HALF})
    pf._uploader.set_pool_limit(pf._uploader.pool_limit, 2)
    for _ in range(60):
        pf._warm_pool()
    up = pf._uploader
    assert len(up.pool) == up.pool_limit + 2 and all(b.warm for b in up.pool)


def test_release_for_resize_leaves_only_the_shown_textures_and_no_buffers(
    prefetch, gl, monkeypatch
):
    monkeypatch.setattr(prefetch, "free_video_memory", lambda render: None)
    monkeypatch.setattr(prefetch, "_gl_finish", lambda: None)
    pf = make(prefetch, gl, pool=2)
    shown = gl.alloc_texture((2, 2, 2), np.uint8, True)  # a displayed volume's own texture
    pf.series[0].maps[0].display = True
    for t in (1, 2, 3):
        put(pf, t)
    pf._upload_ahead()
    pf._upload_ahead()  # two uploads in flight, each with a texture and its buffers
    assert pf._uploader.entries and len(gl.textures) > 1 and gl.pbos
    old = pf._uploader
    pf.release_for_resize()
    assert set(gl.textures) == {shown.id}
    assert gl.pbos == {} and not gl.mapped
    assert pf._uploader is None and pf._upload_ok
    pf._ensure_uploader(pf.session.main_view.render)
    assert isinstance(pf._uploader, upload.Uploader) and pf._uploader is not old
