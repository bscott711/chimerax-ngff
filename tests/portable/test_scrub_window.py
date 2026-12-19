"""prefetch: the texture window of a drag (SCRUB_FRAMES in the order of the drag) and freeing
textures in a per-tick budget (no ChimeraX needed)."""

import sys
import types

import pytest


@pytest.fixture
def prefetch(monkeypatch):
    for name in ("chimerax", "chimerax.map_data", "chimerax.map_data.datacache"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    sys.modules["chimerax.map_data.datacache"].Data_Cache = type("Data_Cache", (), {})
    monkeypatch.delitem(sys.modules, "cxngff.prefetch", raising=False)
    import cxngff.prefetch as mod

    yield mod
    sys.modules.pop("cxngff.prefetch", None)


class Clock:
    def __init__(self, now=1000.0):
        self.now = now

    def __call__(self):
        return self.now


class Volume:
    """A volume with a texture: closing its image takes `cost` seconds of the fake clock."""

    def __init__(self, clock, cost, closed):
        self.display = False
        self._image = object()
        self._clock, self._cost, self._closed = clock, cost, closed

    def close_image(self):
        self._clock.now += self._cost
        self._image = None
        self._closed.append(self)


class Uploader:
    def __init__(self):
        self.cancels = []

    def cancel(self, keep):
        self.cancels.append(keep)


def make_prefetcher(prefetch, monkeypatch, nt=100, cur=0, gpu_frames=30, cost=0.010):
    clock = Clock()
    monkeypatch.setattr(prefetch.time, "monotonic", clock)
    closed = []
    pf = prefetch.Prefetcher.__new__(prefetch.Prefetcher)
    pf.closed = False
    pf.nt = nt
    pf._cur = cur
    pf.series = [
        types.SimpleNamespace(maps=[Volume(clock, cost, closed) for _ in range(nt)])
        for _ in range(2)
    ]
    pf._wanted = list(range(cur, cur + 60))
    pf._gpu_frames = gpu_frames
    pf._uploader = Uploader()
    pf._player_at = float("-inf")
    pf.direction = types.SimpleNamespace(playing=False)
    pf._idle_since = float("-inf")
    return pf, clock, closed


# -- the window of a drag ------------------------------------------------------------------------------


def test_the_window_while_scrubbing_is_scrub_frames_in_the_order_of_the_drag(prefetch, monkeypatch):
    pf, clock, _ = make_prefetcher(prefetch, monkeypatch, gpu_frames=40)
    pf._wanted = [50, 49, 48, 51, 47, *range(30, 46), *range(52, 90)]  # a drag backwards
    pf.scrub_stepped()
    window = pf._upload_window(clock.now)
    assert len(window) == prefetch.SCRUB_FRAMES == 24
    assert window == pf._wanted[:24]
    assert window[:3] == [50, 49, 48]


def test_the_scrub_window_ends_with_the_drag(prefetch, monkeypatch):
    pf, clock, _ = make_prefetcher(prefetch, monkeypatch, gpu_frames=40)
    pf.scrub_stepped()
    assert pf._scrubbing(clock.now)
    clock.now += prefetch.PLAYER_ACTIVE_S + 0.01
    assert not pf._scrubbing(clock.now)
    assert pf._upload_window(clock.now) == pf._wanted[:40]  # the whole video memory window


def test_a_drag_that_moved_one_way_is_still_the_scrub_window(prefetch, monkeypatch):
    pf, clock, _ = make_prefetcher(prefetch, monkeypatch, gpu_frames=40)
    pf.direction = types.SimpleNamespace(playing=True)  # three moves one way: _playing_now
    pf._idle_since = clock.now
    pf.scrub_stepped()
    assert pf._playing_now(clock.now)
    assert len(pf._upload_window(clock.now)) == prefetch.SCRUB_FRAMES


def test_a_player_keeps_the_play_span_whatever_the_slider_did(prefetch, monkeypatch):
    pf, clock, _ = make_prefetcher(prefetch, monkeypatch, gpu_frames=40)
    pf._loop = None
    pf.scrub_stepped()
    pf._player_at = clock.now
    assert pf._upload_window(clock.now) == pf._wanted[: 1 + prefetch.AHEAD_FRAMES]


def test_the_window_is_never_wider_than_the_video_memory_window(prefetch, monkeypatch):
    pf, clock, _ = make_prefetcher(prefetch, monkeypatch, gpu_frames=10)
    pf.scrub_stepped()
    assert pf._upload_window(clock.now) == pf._wanted[:10]


def test_drawing_ahead_is_due_while_scrubbing(prefetch, monkeypatch):
    pf, clock, _ = make_prefetcher(prefetch, monkeypatch)
    pf._draw_ahead = True
    pf._gate_waited = float("-inf")
    pf._idle_since = clock.now  # the camera moved just now
    assert not pf._drawing_ahead_due(clock.now)
    pf.scrub_stepped()
    assert pf._drawing_ahead_due(clock.now)
    clock.now += prefetch.PLAYER_ACTIVE_S + 0.01
    pf._idle_since = clock.now
    assert not pf._drawing_ahead_due(clock.now)


# -- freeing textures in a budget ----------------------------------------------------------------------


def textured(pf):
    return sum(1 for s in pf.series for v in s.maps if v._image is not None)


def test_trim_frees_one_image_a_call_when_each_close_is_over_the_budget(prefetch, monkeypatch):
    pf, clock, closed = make_prefetcher(prefetch, monkeypatch, nt=40, gpu_frames=3, cost=0.010)
    n = textured(pf)
    pf._trim_images()
    assert len(closed) == 1 and pf._trim_left is True
    assert textured(pf) == n - 1


def test_trim_finishes_over_later_ticks_with_68_closable(prefetch, monkeypatch):
    # 2 channels x 37 time points, the window (3 time points) and the shown one (in it) kept: 68
    pf, clock, closed = make_prefetcher(prefetch, monkeypatch, nt=37, gpu_frames=3, cost=0.010)
    assert textured(pf) - 2 * 3 == 68
    calls = 0
    while True:
        calls += 1
        before = len(closed)
        pf._trim_images()
        assert len(closed) == before + 1  # over the budget at the first close
        if not pf._trim_left:
            break
        assert calls < 100
    assert calls == 68 and len(closed) == 68
    assert textured(pf) == 6
    assert all(v not in closed for v in (pf.series[0].maps[0], pf.series[1].maps[2]))


def test_trim_frees_as_many_as_fit_the_budget(prefetch, monkeypatch):
    pf, clock, closed = make_prefetcher(prefetch, monkeypatch, nt=40, gpu_frames=3, cost=0.003)
    pf._trim_images()
    assert len(closed) == 3 and pf._trim_left is True  # 3 ms each: the third reaches 9 ms >= 8 ms
    while pf._trim_left:
        pf._trim_images()
    assert textured(pf) == 6


def test_trim_on_a_changed_tick_frees_one_image_a_channel(prefetch, monkeypatch):
    pf, clock, closed = make_prefetcher(prefetch, monkeypatch, nt=40, gpu_frames=3, cost=0.0005)
    pf._trim_images(changed=True)
    assert len(closed) == 2 and pf._trim_left is True  # two channels: what a step builds


def test_trim_while_scrubbing_frees_one_image_a_channel(prefetch, monkeypatch):
    pf, clock, closed = make_prefetcher(prefetch, monkeypatch, nt=40, gpu_frames=3, cost=0.0005)
    pf.scrub_stepped()
    pf._trim_images()
    assert len(closed) == 2 and pf._trim_left is True


def test_changed_ticks_in_a_row_keep_the_textures_at_the_window_and_a_step(prefetch, monkeypatch):
    # Two channels, a window of 2 time points; every tick is a step that builds both channels of
    # the next time point (the stock fill, no pool) and then trims on a changed tick.
    pf, clock, closed = make_prefetcher(prefetch, monkeypatch, nt=40, gpu_frames=2, cost=0.010)
    for s in pf.series:
        for v in s.maps:
            v._image = None
    window = 2
    for t in range(30):
        pf._cur = t
        pf._wanted = [t, t + 1]
        for s in pf.series:
            s.maps[t + 1]._image = object()  # the step's texture
        pf._trim_images(changed=True)
        assert textured(pf) <= 2 * window + 2, t
    assert textured(pf) <= 2 * window


def test_trim_leaves_the_flag_off_when_nothing_is_left(prefetch, monkeypatch):
    pf, clock, closed = make_prefetcher(prefetch, monkeypatch, nt=5, gpu_frames=5, cost=0.0005)
    pf._trim_left = True
    pf._trim_images()
    assert closed == [] and pf._trim_left is False


def test_trim_keeps_the_window_the_shown_and_the_displayed(prefetch, monkeypatch):
    pf, clock, closed = make_prefetcher(prefetch, monkeypatch, nt=10, cur=5, gpu_frames=2, cost=0.0)
    pf._wanted = [5, 6, 7, 8]
    pf.series[0].maps[9].display = True
    pf.series[1].maps[0]._image = None
    while True:
        pf._trim_images()
        if not pf._trim_left:
            break
    kept = {
        (c, t)
        for c, s in enumerate(pf.series)
        for t, v in enumerate(s.maps)
        if v._image is not None
    }
    assert kept == {(c, t) for c in (0, 1) for t in (5, 6)} | {(0, 9)}
    cancel = pf._uploader.cancels[-1]
    assert cancel((0, 6)) and not cancel((0, 8))


def test_a_tick_trims_what_is_left_without_a_resize(prefetch, monkeypatch):
    pf, clock, closed = make_prefetcher(prefetch, monkeypatch, nt=10, gpu_frames=2, cost=0.010)
    pf._trim_left = True
    pf._gpu_checked = clock.now  # not due
    pf._ahead_ok = True
    pf._draw_ahead = False
    pf._gate_waited = float("-inf")
    pf._upload_ok = False
    pf._warm_due = lambda changed: False
    pf._ensure_uploader = lambda render: None
    pf._advance_uploads = lambda: None
    pf._guarded = lambda f: f()
    pf._resize_gpu = lambda *a: pytest.fail("no resize expected")
    pf.session = types.SimpleNamespace(main_view=types.SimpleNamespace(render=object()))
    pf._manage_textures(False)
    assert len(closed) == 1 and pf._trim_left is True
