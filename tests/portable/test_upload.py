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
    assert pf._gpu_frames == int((48 * GIB - 3 * block) // pf._frame_bytes)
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
