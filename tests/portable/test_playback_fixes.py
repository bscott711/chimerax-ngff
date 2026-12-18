"""The player's gate never waits for something that will not happen, does not hold while a movie
records, the Model Panel is left alone while an NGFF series plays, a loop over part of a series is
planned as a loop, the histogram of a block nobody counted is cheap, and the pool is not warmed
before the frame asked for is on screen (no ChimeraX needed)."""

import sys
import time
import types

import numpy as np
import pytest
from cxngff import player, schedule, stats, upload


class FakeCache:
    def __init__(self, keys=()):
        self.data = dict.fromkeys(keys, True)


@pytest.fixture
def prefetch(monkeypatch):
    for name in ("chimerax", "chimerax.map_data", "chimerax.map_data.datacache"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    sys.modules["chimerax.map_data.datacache"].Data_Cache = type("Data_Cache", (), {})
    monkeypatch.delitem(sys.modules, "cxngff.prefetch", raising=False)
    import cxngff.prefetch as mod

    monkeypatch.setattr(upload, "TICK_BYTES", 1)  # one upload a tick, as for big blocks

    yield mod
    sys.modules.pop("cxngff.prefetch", None)


def make_prefetcher(prefetch, shown=(0, 1), cached=(), nt=10, cur=2, upload_ok=True, gpu_frames=5):
    """A Prefetcher with no ChimeraX behind it: keys are (channel, t, region); every volume is
    one with no texture, so a time point read into memory still waits for its texture."""
    pf = prefetch.Prefetcher.__new__(prefetch.Prefetcher)
    pf.closed = False
    pf.nt = nt
    pf._cur = cur
    pf.series = [
        types.SimpleNamespace(
            maps=[types.SimpleNamespace(display=False, _image=None) for _ in range(nt)]
        )
        for _ in range(2)
    ]
    pf._requests = {c: (0, 1, "r") for c in shown}
    pf._own_region = {0: "own", 1: "own"}
    pf._key = lambda c, t, region: (c, t, region)
    pf.cache = FakeCache(cached)
    pf._empty = {}
    pf._wanted = list(range(nt))
    pf._hint = None
    pf._signature = "sig"
    pf.direction = prefetch.schedule.Direction(nt)
    pf._ahead_ok = pf._draw_ahead = True
    pf._upload_ok = upload_ok
    pf._uploader = object() if upload_ok else None
    pf._pool_n = 3
    pf._gpu_frames = gpu_frames
    pf._idle_since = 0.0
    pf.ready_extra = [pf._uploaded]
    return pf


def keys_of(t, channels=(0, 1)):
    return [k for c in channels for k in ((c, t, "r"), (c, t, "own"))]


# -- the gate never waits for a texture that will not come -----------------------------------------


def test_a_time_point_in_memory_waits_for_its_texture_while_the_path_works(prefetch):
    pf = make_prefetcher(prefetch, cached=keys_of(3))
    assert not pf.ready(3)  # the control: the textures are really waited for


@pytest.mark.parametrize("what", ["ahead_ok", "draw_ahead", "upload_off", "no_pool", "one_frame"])
def test_the_gate_does_not_wait_for_a_texture_when_the_path_is_off(prefetch, what):
    pf = make_prefetcher(prefetch, cached=keys_of(3))
    if what == "ahead_ok":
        pf._ahead_ok = False  # the outer except of _manage_textures turned drawing ahead off
    elif what == "draw_ahead":
        pf._draw_ahead = False  # 2-D planes or colours on the CPU
    elif what == "upload_off":
        pf._upload_ok = False  # the uploader failed
    elif what == "no_pool":
        pf._pool_n = 0
    else:
        pf._gpu_frames = 1
    assert pf.ready(3)


def test_the_gate_does_not_wait_for_a_texture_there_is_no_video_memory_for(prefetch):
    pf = make_prefetcher(prefetch, cached=keys_of(3))
    pf._no_room = True  # the last upload ahead found free video memory under the reserve
    assert pf.ready(3)
    pf._no_room = False  # an upload started since
    assert not pf.ready(3)


def test_a_time_point_outside_the_window_is_not_waited_for(prefetch):
    pf = make_prefetcher(prefetch, cached=keys_of(3), gpu_frames=2)
    pf._wanted = [2, 5, 3, 4]  # 3 is third: outside the video memory window of two
    assert pf.ready(3)


def test_waiting_for_a_texture_asks_for_the_uploads_whatever_the_camera_does(prefetch, monkeypatch):
    clock = Clock()
    clock.now = 100.0
    monkeypatch.setattr(prefetch, "time", clock)
    pf = make_prefetcher(prefetch, cached=keys_of(3))
    pf._idle_since = 100.0  # the camera moved just now, and the player has not shown 3 moves
    assert not pf._drawing_ahead_due(100.1)
    assert not pf.ready(3)  # the player waits for the texture of 3 ...
    assert pf._drawing_ahead_due(100.1)  # ... so the uploads are due
    later = 100.0 + prefetch.GATE_UPLOAD_S + 0.1
    pf._idle_since = later  # the camera moves on
    assert not pf._drawing_ahead_due(later)  # the gate has stopped asking


def test_the_gate_never_times_out_when_the_cache_cannot_hold_the_time_point(prefetch):
    """One time point fits (little memory, a small CHIMERAX_NGFF_PREFETCH_GB): nothing reads the
    awaited one, so the player must go on at once, as it does without the prefetcher."""
    pf = make_prefetcher(prefetch)
    pf._capacity = 1
    pf._wanted = [2]
    s0, s1 = pf.series
    p = types.SimpleNamespace(
        session=types.SimpleNamespace(ngff_prefetchers=[pf], logger=None), series=[s0, s1]
    )
    assert player.player_allows(p, 5, now=0.0)
    assert p.__dict__["_ngff_gate"].timed_out == 0
    assert pf._hint is None  # nothing was asked for that cannot come


def test_a_cache_that_holds_two_time_points_still_reads_the_awaited_one(prefetch):
    pf = make_prefetcher(prefetch)
    pf._capacity = 2
    pf._wanted = [2, 3]
    assert not pf.ready(7)
    assert pf._hint == 7 and pf._signature is None


def test_a_time_point_that_is_wanted_is_waited_for_whatever_the_capacity(prefetch):
    pf = make_prefetcher(prefetch)
    pf._capacity = 1
    pf._wanted = [2, 3]
    assert not pf.ready(3)


# -- the awaited time point is read at once --------------------------------------------------------


class Grid:
    def __init__(self, t):
        self.t = t


class Pool:
    def __init__(self):
        self.submitted = []

    def submit(self, fn, *args):
        self.submitted.append(args[0])
        return "future"


def reads_pending(prefetch, hint, nt=10):
    pf = make_prefetcher(prefetch, nt=nt)
    pf._pool = Pool()
    pf._take_out = lambda key: None
    pf._inflight = {("busy", i): "f" for i in range(4)}  # the reads already running
    pf._in_flight = 4
    pf._outs = {}
    pf._hint = hint
    pf._ahead_ok = False
    pf._take_results = lambda: False
    pf._collect_stats = lambda: None
    pf._want_stats = lambda: None
    pf._read_signature = lambda: pf._signature
    return pf


def test_the_awaited_time_point_is_read_whatever_is_in_flight(prefetch):
    pf = reads_pending(prefetch, hint=5)
    pf._todo = [(Grid(7), 0), (Grid(5), 1), (Grid(5), 0)]
    pf.tick()
    assert [k[0].t for k in pf._pool.submitted] == [5, 5]  # both of its blocks, now
    assert [k[0].t for k in pf._todo] == [7]


def test_a_far_jump_asks_for_its_time_point_even_when_the_schedule_wants_it(prefetch):
    """The player's own first move to a far time point: the plan wants it (the cache is big), but
    after the nineteen before it. Waiting for those held the player 5 s and then read it on the main
    thread."""
    pf = make_prefetcher(prefetch, nt=40, cur=0)
    pf._hint = None
    pf._in_flight = 4
    pf._wanted = list(range(1, 40))
    assert not pf.ready(20)
    assert pf._hint == 20 and pf._signature is None  # it is read next
    pf._signature, pf._hint = "x", None
    assert not pf.ready(2)  # the third is among the reads running already: nothing to change
    assert pf._signature == "x" and pf._hint is None


def test_the_read_list_puts_a_wanted_but_far_time_point_the_player_waits_for_first(prefetch):
    pf = make_prefetcher(prefetch, nt=40, cur=0, shown=(0,))
    pf._inflight = {}
    pf._outs = {}
    pf._wanted = list(range(1, 30))
    pf._hint = 20
    pf._build_todo()
    assert pf._todo[-1][1] == 20 and pf._todo[-1] == pf._key(0, 20, "r")  # pop() takes it first
    pf._hint = None
    pf._build_todo()
    assert pf._todo[-1] == pf._key(0, 1, "r")  # the plan's own order again


class Uploads:
    """An uploader that takes whatever it is given and says which (channel, t) it was given."""

    def __init__(self):
        self.started = []

    def busy(self, item):
        return item in self.started

    def begin(self, item, block, linear):
        self.started.append(item)
        return "started"


def uploads_pending(prefetch, monkeypatch, wanted):
    monkeypatch.setattr(prefetch, "free_video_memory", lambda render: None)
    monkeypatch.setattr(prefetch, "has_texture", lambda v: False)
    pf = make_prefetcher(
        prefetch, shown=(0,), cached=[k for t in wanted for k in keys_of(t, (0,))], nt=40, cur=0
    )
    pf.cache.data = {k: types.SimpleNamespace(value=object()) for k in pf.cache.data}
    pf._wanted = list(wanted)
    pf._gpu_frames = len(wanted)
    pf._uploader = Uploads()
    pf._frame_bytes = 1
    pf.session = types.SimpleNamespace(main_view=types.SimpleNamespace(render=None))
    for v in pf.series[0].maps:
        v.rendering_options = types.SimpleNamespace(linear_interpolation=True)
    return pf


def test_the_texture_the_player_waits_for_is_uploaded_before_the_ones_the_plan_reaches_first(
    prefetch, monkeypatch
):
    pf = uploads_pending(prefetch, monkeypatch, range(1, 30))
    assert not pf.ready(20)  # a jump: the player waits for 20 ...
    assert pf._awaited == 20
    pf._upload_ahead()
    assert pf._uploader.started == [(0, 20)]  # ... so its texture goes first, not after 1 to 19


def test_without_a_player_waiting_the_uploads_follow_the_plan(prefetch, monkeypatch):
    pf = uploads_pending(prefetch, monkeypatch, range(1, 30))
    pf._awaited = 20  # an old wait: the gate stopped asking
    pf._gate_waited = time.monotonic() - 10 * prefetch.GATE_UPLOAD_S
    pf._upload_ahead()
    assert pf._uploader.started == [(0, 1)]


def test_with_nobody_waiting_the_reads_in_flight_limit_holds(prefetch):
    pf = reads_pending(prefetch, hint=None)
    pf._todo = [(Grid(7), 0), (Grid(5), 1), (Grid(5), 0)]
    pf.tick()
    assert pf._pool.submitted == []


# -- no hold while a movie records -----------------------------------------------------------------


class Prefetcher:
    def __init__(self, series, answer):
        self.series, self.answer, self.closed = series, answer, False
        self.loops = []

    def ready(self, t):
        return self.answer

    def set_loop(self, loop):
        self.loops.append(loop)


def make_player(series, answer=False, movie=None, **extra):
    pf = Prefetcher(series, answer)
    session = types.SimpleNamespace(
        ngff_prefetchers=[pf], logger=types.SimpleNamespace(info=print, warning=print), movie=movie
    )
    p = types.SimpleNamespace(session=session, series=series, **extra)
    return p, pf


def test_the_gate_holds_a_player_that_is_not_recording():
    s = [object()]
    p, _ = make_player(s, movie=types.SimpleNamespace(is_recording=lambda: False))
    assert not player.player_allows(p, 4, now=0.0)  # the control


def test_the_gate_does_not_hold_while_movie_record_runs():
    s = [object()]
    p, _ = make_player(s, movie=types.SimpleNamespace(is_recording=lambda: True))
    assert player.player_allows(p, 4, now=0.0)  # a held frame would be repeated in the movie
    assert p.__dict__.get("_ngff_gate") is None  # and no wait was started


def test_the_gate_does_not_hold_while_the_slider_records():
    s = [object()]
    p, _ = make_player(s)
    p._ngff_slider_recording = True
    assert player.player_allows(p, 4, now=0.0)
    p._ngff_slider_recording = False
    assert not player.player_allows(p, 4, now=0.0)


def test_a_session_with_no_movie_at_all_is_held_as_before():
    p, _ = make_player([object()])
    del p.session.movie
    assert not player.player_allows(p, 4, now=0.0)


# -- the Model Panel is left alone while a series plays --------------------------------------------


class Clock:
    def __init__(self):
        self.now = 1000.0

    def monotonic(self):
        return self.now


class Triggers:
    def __init__(self):
        self.added = []

    def add_handler(self, name, func):
        self.added.append((name, func))
        return func


@pytest.fixture
def panel(monkeypatch):
    """chimerax.model_panel.tool.ModelPanel as a recording fake, with the player's patch applied."""
    calls = []

    class ModelPanel:
        def __init__(self):
            self._frame_drawn_handler = object()
            self.session = types.SimpleNamespace(triggers=Triggers())

        def _fill_tree(self, *, always_rebuild=False):
            calls.append(always_rebuild)
            return "stock"

    mod = types.ModuleType("chimerax.model_panel.tool")
    mod.ModelPanel = ModelPanel
    for name in ("chimerax", "chimerax.model_panel"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "chimerax.model_panel.tool", mod)
    clock = Clock()
    monkeypatch.setattr(player, "time", clock)
    monkeypatch.setattr(player, "_stepped", float("-inf"))
    player._install_panel()
    return ModelPanel(), calls, clock


def test_the_panel_refills_when_no_series_plays(panel):
    pn, calls, _ = panel
    assert pn._fill_tree(always_rebuild=True) == "stock"
    assert calls == [True]


def test_the_panel_is_not_refilled_while_a_series_plays(panel):
    pn, calls, clock = panel
    s = [object()]
    p, _ = make_player(s, answer=True)
    player.note_step(p)  # the player of an NGFF series took a step
    clock.now += 0.1
    assert pn._fill_tree(always_rebuild=True) is None  # it stays a 'new frame' handler
    assert calls == []
    player.note_step(p)
    clock.now += 0.4
    assert pn._fill_tree() is None and calls == []


def test_the_panel_refills_once_the_player_has_stopped(panel):
    pn, calls, clock = panel
    p, _ = make_player([object()], answer=True)
    player.note_step(p)
    assert pn._fill_tree() is None
    clock.now += player.PANEL_QUIET_S + 0.01
    assert pn._fill_tree(always_rebuild=True) == "stock"
    assert calls == [True]


def test_a_series_that_is_not_ngff_does_not_stop_the_panel(panel):
    pn, calls, _ = panel
    p = types.SimpleNamespace(session=types.SimpleNamespace(ngff_prefetchers=[]), series=[object()])
    player.note_step(p)  # no live prefetcher reads it
    assert pn._fill_tree() == "stock"


def test_a_direct_call_while_playing_leaves_a_handler_to_refill_later(panel):
    pn, calls, _ = panel
    p, _ = make_player([object()], answer=True)
    player.note_step(p)
    pn._frame_drawn_handler = None  # a click on a header: no handler is waiting
    assert pn._fill_tree() is None
    ((name, func),) = pn.session.triggers.added
    assert name == "new frame" and pn._frame_drawn_handler is func


def test_the_panel_is_held_from_the_moment_the_player_starts(panel):
    """The refill a step change left pending can run in the frame before the player's first move."""
    pn, calls, clock = panel
    p, _ = make_player([object()], answer=True)
    player.note_play(p)  # play() was called; next_time_cb has not run yet
    assert pn._fill_tree(always_rebuild=True) is None and calls == []
    clock.now += player.PANEL_QUIET_S + 0.01  # a player that never steps does not hold it for good
    assert pn._fill_tree(always_rebuild=True) == "stock"


def test_starting_a_series_that_is_not_ngff_does_not_hold_the_panel(panel):
    pn, calls, _ = panel
    p = types.SimpleNamespace(session=types.SimpleNamespace(ngff_prefetchers=[]), series=[object()])
    player.note_play(p)
    assert pn._fill_tree() == "stock"


def test_note_play_never_raises(panel):
    player.note_play(object())  # no session at all


def test_both_play_buttons_note_the_start(monkeypatch):
    """install() wraps Play_Series.play and the slider's play: each notes the start, then plays."""
    log = []

    class Play_Series:
        def play(self):
            log.append("player play")

        def change_time(self, t):
            pass

        def next_time_cb(self, *a):
            pass

    class MapSeriesSlider:
        _player = object()

        def play(self):
            log.append("slider play")

        def next_value_cb(self, *a):
            pass

    for name, attr, cls in (
        ("chimerax.map_series.play", "Play_Series", Play_Series),
        ("chimerax.map_series.slider", "MapSeriesSlider", MapSeriesSlider),
    ):
        mod = types.ModuleType(name)
        setattr(mod, attr, cls)
        monkeypatch.setitem(sys.modules, name, mod)
    for name in ("chimerax", "chimerax.map_series"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "chimerax.model_panel", None)  # no panel: _install_panel skips
    monkeypatch.setattr(player, "_installed", False)
    monkeypatch.setattr(player, "note_play", lambda pl, now=None: log.append(("note", pl)))
    player.install()
    p, s = Play_Series(), MapSeriesSlider()
    p.play()
    s.play()
    assert log == [("note", p), "player play", ("note", MapSeriesSlider._player), "slider play"]


# -- a loop over part of a series is planned as a loop ---------------------------------------------


def test_wanted_goes_round_the_loop_not_the_series():
    # a loop over 20..39 of 100: at 39 the next time point is 20, not 40
    w = schedule.wanted(39, 1, 100, 20, loop=(20, 39))
    assert w[:3] == [39, 20, 21]
    assert set(w) == set(range(20, 40))
    # without the loop it runs on past the end, and 20 is behind
    assert schedule.wanted(39, 1, 100, 20)[1] == 40


def test_the_loop_comes_before_the_rest_of_the_series():
    w = schedule.wanted(25, 1, 100, 30, loop=(20, 39))
    assert set(w[:20]) == set(range(20, 40)) and w[0] == 25
    assert w[20] == 19  # then the nearest of the rest, as before


def test_score_outside_the_loop_is_after_all_of_it():
    inside = [schedule.score(t, 30, 1, 100, loop=(20, 39)) for t in range(20, 40)]
    assert sorted(inside) == [float(i) for i in range(20)]
    assert schedule.score(60, 30, 1, 100, loop=(20, 39)) > max(inside)
    assert schedule.score(60, 30, 1, 100, loop=(20, 39)) < schedule.score(95, 30, 1, 100, (20, 39))


def test_a_loop_is_ignored_while_the_shown_time_point_is_outside_it():
    assert schedule.score(60, 50, 1, 100, loop=(20, 39)) == schedule.score(60, 50, 1, 100)


def test_the_wrap_of_a_loop_is_a_step_forward():
    d = schedule.Direction(100)
    loop = (20, 39)
    for t in (36, 37, 38, 39):
        d.update(t, loop)
    assert d.update(20, loop) == 1 and d.playing  # not a jump back by 19, which reads as a reversal
    assert d.update(21, loop) == 1 and d.playing


def test_without_the_loop_the_wrap_reverses_the_direction():
    d = schedule.Direction(100)
    for t in (36, 37, 38, 39):
        d.update(t)
    assert d.update(20) == -1  # the confusion the loop range removes


def test_the_loop_backwards():
    w = schedule.wanted(20, -1, 100, 20, loop=(20, 39))
    assert w[:3] == [20, 39, 38]


def test_set_loop_replans_only_for_a_real_loop(prefetch):
    pf = make_prefetcher(prefetch, nt=100)
    pf.set_loop((20, 39))
    assert pf._loop == (20, 39) and pf._signature is None
    pf._signature = "x"
    pf.set_loop((20, 39))
    assert pf._signature == "x"  # said again: no replan
    pf.set_loop((0, 99))  # the whole series is no loop
    assert pf._loop is None and pf._signature is None
    pf.set_loop((5, 3))
    assert pf._loop is None
    pf.set_loop((0, 40))
    assert pf._loop == (0, 40)
    pf.set_loop(None)
    assert pf._loop is None


def test_the_player_tells_the_prefetchers_its_loop():
    s = [object()]
    p, pf = make_player(s, loop=True, time_range=(20, 39, 1), play_direction="forward")
    player.note_step(p, loop=player.player_loop(p))
    assert pf.loops == [(20, 39)]
    p.loop = False
    assert player.player_loop(p) is None
    p.loop, p.play_direction = True, "oscillate"
    assert player.player_loop(p) is None  # it turns round: no loop
    slider = types.SimpleNamespace(loop=True, _bounce=False, value_range=(20, 39))
    assert player.slider_loop(slider) == (20, 39)
    slider._bounce = True
    assert player.slider_loop(slider) is None


# -- the histogram of a block nobody counted -------------------------------------------------------


def test_the_cheap_estimate_has_the_total_and_close_extremes():
    rng = np.random.default_rng(3)
    m = rng.integers(0, 250, (40, 300, 300)).astype(np.uint8)
    lo, hi, counts = stats.value_counts(m, limit=stats.APPROX_VOXELS // 8, exact_extent=False)
    assert counts.sum() == pytest.approx(m.size, rel=1e-6)
    assert 0 <= lo <= 3 and 246 <= hi <= 249  # of a sample, not the exact walk
    elo, ehi, ecounts = stats.value_counts(m)
    assert (elo, ehi) == (int(m.min()), int(m.max()))


def test_the_estimate_of_a_small_block_is_exact():
    m = np.arange(2000, dtype=np.uint16).reshape(10, 10, 20)
    assert stats.value_counts(m, limit=stats.APPROX_VOXELS, exact_extent=False)[:2] == (0, 1999)


class Future:
    def __init__(self, value=None, done=True):
        self.value, self._done = value, done
        self.waited = None

    def done(self):
        return self._done

    def result(self, timeout=None):
        self.waited = timeout
        if not self._done:
            raise TimeoutError
        return self.value


def stats_prefetcher(prefetch, monkeypatch, cheap="cheap"):
    monkeypatch.setattr(
        prefetch, "make_stats", lambda m, bins=10000, approx=False: cheap if approx else "exact"
    )
    pf = prefetch.Prefetcher.__new__(prefetch.Prefetcher)
    pf._stats = {}
    pf._stats_pending = {}
    pf.closed = False
    return pf


def test_the_prefetched_histogram_is_used_when_there_is_one(prefetch, monkeypatch):
    pf = stats_prefetcher(prefetch, monkeypatch)
    m = np.zeros((4, 4, 4), np.uint8)
    pf._set_stats(m, "prefetched")
    assert pf.stats_now(m) == "prefetched"


def test_a_histogram_being_counted_is_waited_for_not_computed_again(prefetch, monkeypatch):
    pf = stats_prefetcher(prefetch, monkeypatch)
    m = np.zeros((4, 4, 4), np.uint8)
    pf._stats_pending[id(m)] = (m, Future("counted"))
    assert pf.stats_now(m) == "counted"
    assert pf._stats_pending == {}


def test_a_histogram_not_counted_yet_gives_the_cheap_estimate_not_the_whole_walk(
    prefetch, monkeypatch
):
    pf = stats_prefetcher(prefetch, monkeypatch)
    m = np.zeros((4, 4, 4), np.uint8)
    slow = Future(done=False)
    pf._stats_pending[id(m)] = (m, slow)
    assert pf.stats_now(m) == "cheap"
    assert slow.waited == prefetch.STATS_WAIT_S  # it waited, but not for ever
    assert pf.stats_now(np.zeros((4, 4, 4), np.uint8)) == "cheap"  # nothing pending at all


def test_the_blocks_on_screen_are_counted_on_the_stats_thread(prefetch, monkeypatch):
    pf = stats_prefetcher(prefetch, monkeypatch)
    pf._requests = {0: (0, 1, "r")}
    pf._cur = 3
    pf._key = lambda c, t, region: (c, t, region)
    m = np.zeros((4, 4, 4), np.uint8)
    pf.cache = FakeCache()
    pf.cache.data[(0, 3, "r")] = types.SimpleNamespace(value=m)
    pf._stats_pool = pool = Pool()
    pf._want_stats()
    assert len(pool.submitted) == 1 and pool.submitted[0] is m and id(m) in pf._stats_pending
    pf._want_stats()
    assert len(pool.submitted) == 1  # once
    pf._stats_pending[id(m)] = (m, Future("exact"))
    pf._collect_stats()
    assert pf.stats_for(m) == "exact" and pf._stats_pending == {}
    pf._want_stats()
    assert len(pool.submitted) == 1  # has its histogram now


# -- warming the pool ------------------------------------------------------------------------------


def test_the_pool_is_not_warmed_on_the_tick_a_change_is_seen_nor_before_the_frame_is_on_screen(
    prefetch,
):
    pf = make_prefetcher(prefetch, shown=(0,), cached=())
    pf._cur = 1
    pf.direction = prefetch.schedule.Direction(10)
    assert not pf._warm_due(changed=False)  # the shown frame has no texture yet
    pf.series[0].maps[1]._image = types.SimpleNamespace(_planes_3d=types.SimpleNamespace(texture=1))
    assert pf._warm_due(changed=False)
    assert not pf._warm_due(changed=True)  # the tick of a change of level or time point
    pf._draw_ahead = False
    assert not pf._warm_due(changed=False)


def test_small_blocks_get_more_buffers_than_big_ones():
    assert upload.pool_size(100 * 2**30, 432 * 2**20) == 3
    assert upload.pool_size(100 * 2**30, 54 * 2**20) == upload.MAX_POOL_COUNT
    assert upload.pool_size(100 * 2**30, 54 * 2**20, 2) == 2  # an explicit limit stays


def test_blocks_read_at_once_follow_the_bytes(prefetch, monkeypatch):
    monkeypatch.delenv("CHIMERAX_NGFF_IN_FLIGHT", raising=False)
    assert prefetch.in_flight_small(54 * 2**20) == prefetch.IN_FLIGHT_MAX  # many small ones
    assert prefetch.in_flight_small(400 * 2**20) == 5  # 2 GiB of them
    assert prefetch.in_flight_small(10 * 2**30) == prefetch.IN_FLIGHT  # never fewer
    monkeypatch.setenv("CHIMERAX_NGFF_IN_FLIGHT", "6")
    assert prefetch.in_flight_small(54 * 2**20) == 6


# -- while a series plays: textures and reads only for what the player reaches next ----------------


def make_playing(pf):
    """The state of a prefetcher whose series is playing: three moves one way, the last just now."""
    pf.direction.streak = prefetch_streak(pf)
    pf._idle_since = time.monotonic()


def prefetch_streak(pf):
    return schedule.PLAYING_STREAK


def test_while_a_series_plays_only_the_next_few_textures_are_started(prefetch, monkeypatch):
    pf = uploads_pending(prefetch, monkeypatch, range(0, 30))
    pf.series[0].maps[0].display = True  # the shown time point
    make_playing(pf)
    for _ in range(40):
        pf._upload_ahead()
    started = sorted(t for _, t in pf._uploader.started)
    assert started == list(range(1, 1 + prefetch.AHEAD_FRAMES))


def test_a_series_nothing_moves_in_draws_the_whole_window_ahead(prefetch, monkeypatch):
    """The control: with the player stopped (nothing changed for IDLE_S) the window is not cut."""
    pf = uploads_pending(prefetch, monkeypatch, range(0, 30))
    pf.series[0].maps[0].display = True
    pf.direction.streak = schedule.PLAYING_STREAK
    pf._idle_since = time.monotonic() - 10 * prefetch.IDLE_S
    for _ in range(40):
        pf._upload_ahead()
    assert sorted(t for _, t in pf._uploader.started) == list(range(1, 30))


def test_the_textures_ahead_of_a_loop_stop_at_its_end(prefetch, monkeypatch):
    pf = uploads_pending(prefetch, monkeypatch, [2, 3, 4, 5, *range(6, 30)])
    pf._cur = 2
    pf.series[0].maps[2].display = True
    pf._loop = (2, 5)
    make_playing(pf)
    for _ in range(40):
        pf._upload_ahead()
    assert sorted(t for _, t in pf._uploader.started) == [3, 4, 5]  # not 6, 7, ... past the loop


def test_the_texture_the_gate_waits_for_is_started_even_outside_the_playing_window(
    prefetch, monkeypatch
):
    pf = uploads_pending(prefetch, monkeypatch, range(0, 30))
    pf.series[0].maps[0].display = True
    make_playing(pf)
    pf._ahead_ok = pf._draw_ahead = True
    pf._upload_active = lambda: True
    assert not pf.ready(20)  # a jump while playing: the gate waits for 20, beyond the window
    pf._upload_ahead()
    assert pf._uploader.started == [(0, 20)]


def in_memory(prefetch, ts, cur, channels=(0,)):
    pf = make_prefetcher(
        prefetch,
        shown=channels,
        cached=[k for t in ts for k in keys_of(t, channels)],
        nt=40,
        cur=cur,
    )
    pf._wanted = [cur, *range(cur + 1, 40)]
    pf._in_flight = prefetch.IN_FLIGHT_MAX
    return pf


def test_reads_in_flight_drop_while_playing_when_the_frames_ahead_are_in_memory(prefetch):
    ahead = range(3, 3 + prefetch.AHEAD_FRAMES + 1)
    pf = in_memory(prefetch, ahead, cur=2)
    assert pf._in_flight_limit() == prefetch.IN_FLIGHT_MAX  # not playing: all of them
    make_playing(pf)
    assert pf._in_flight_limit() == prefetch.IN_FLIGHT_QUIET


def test_reads_in_flight_stay_up_while_a_frame_the_player_reaches_soon_is_still_to_come(prefetch):
    ahead = [t for t in range(3, 3 + prefetch.AHEAD_FRAMES + 1) if t != 6]  # 6 is not in memory
    pf = in_memory(prefetch, ahead, cur=2)
    make_playing(pf)
    assert pf._in_flight_limit() == prefetch.IN_FLIGHT_MAX


def test_a_frame_beyond_the_playing_window_does_not_hold_the_reads_up(prefetch):
    pf = in_memory(prefetch, range(3, 3 + prefetch.AHEAD_FRAMES), cur=2)  # 11 is not there: too far
    make_playing(pf)
    assert pf._in_flight_limit() == prefetch.IN_FLIGHT_QUIET


def test_a_loop_shorter_than_the_window_is_judged_by_the_loop(prefetch):
    pf = in_memory(prefetch, [3, 4], cur=2)  # the loop is 2, 3, 4: the frames after it do not count
    pf._loop = (2, 4)
    make_playing(pf)
    assert pf._in_flight_limit() == prefetch.IN_FLIGHT_QUIET


def test_a_stopped_player_gets_all_its_reads_again(prefetch):
    pf = in_memory(prefetch, range(3, 3 + prefetch.AHEAD_FRAMES + 1), cur=2)
    make_playing(pf)
    pf._idle_since = time.monotonic() - 10 * prefetch.IDLE_S
    assert pf._in_flight_limit() == prefetch.IN_FLIGHT_MAX


def test_submit_starts_no_more_reads_than_the_quiet_limit_while_playing(prefetch):
    pf = reads_pending(prefetch, hint=None, nt=40)
    ahead = range(3, 3 + prefetch.AHEAD_FRAMES + 1)
    pf.cache.data = dict.fromkeys([k for t in ahead for k in keys_of(t, (0, 1))], True)
    pf._cur = 2
    pf._wanted = [2, *range(3, 40)]
    pf._in_flight = prefetch.IN_FLIGHT_MAX
    pf._inflight = {("busy", i): "f" for i in range(1)}
    pf._todo = [(Grid(t), 0) for t in range(30, 10, -1)]
    make_playing(pf)
    pf._submit()
    assert len(pf._pool.submitted) == prefetch.IN_FLIGHT_QUIET - 1  # one was running
    pf._pool.submitted.clear()
    running = len(pf._inflight)
    pf._pool.submitted.clear()
    pf._idle_since = time.monotonic() - 10 * prefetch.IDLE_S
    pf._submit()
    assert len(pf._pool.submitted) == prefetch.IN_FLIGHT_MAX - running  # stopped: all of them


# -- the collector ---------------------------------------------------------------------------------


@pytest.fixture
def collector(prefetch, monkeypatch):
    calls = []
    monkeypatch.setattr(prefetch.gc, "freeze", lambda: calls.append("freeze"))
    monkeypatch.setattr(prefetch.gc, "unfreeze", lambda: calls.append("unfreeze"))
    monkeypatch.setattr(prefetch, "_gc_owner", None)
    return calls


def test_the_collector_is_frozen_while_a_series_plays_and_thawed_after_it_stopped(
    prefetch, collector
):
    pf = make_prefetcher(prefetch)
    now = time.monotonic()
    pf._gc_while_playing(now)
    assert collector == []  # not playing: nothing frozen
    make_playing(pf)
    pf._gc_while_playing(time.monotonic())
    pf._gc_while_playing(time.monotonic())
    assert collector == ["freeze"]  # once
    pf._idle_since = time.monotonic() - prefetch.GC_THAW_S / 2
    pf._gc_while_playing(time.monotonic())
    assert collector == ["freeze"]  # stopped, but not for long yet
    pf._idle_since = time.monotonic() - 2 * prefetch.GC_THAW_S
    pf._gc_while_playing(time.monotonic())
    assert collector == ["freeze", "unfreeze"]
    pf._gc_while_playing(time.monotonic())
    assert collector == ["freeze", "unfreeze"]


def test_only_the_prefetcher_that_froze_the_collector_thaws_it(prefetch, collector):
    one, other = make_prefetcher(prefetch), make_prefetcher(prefetch)
    make_playing(one)
    one._gc_while_playing(time.monotonic())
    other._idle_since = time.monotonic() - 10 * prefetch.GC_THAW_S
    other._gc_while_playing(time.monotonic())
    assert collector == ["freeze"]  # the other one's idle time is not one's own series stopping


def test_closing_the_prefetcher_that_froze_the_collector_thaws_it(prefetch, collector):
    pf = make_prefetcher(prefetch)
    pf.session = types.SimpleNamespace(
        triggers=types.SimpleNamespace(remove_handler=lambda h: None)
    )
    pf._frame_handler = pf._close_handler = pf._quit_handler = None
    pf._inflight = {}
    pf._pool = types.SimpleNamespace(shutdown=lambda wait: None)
    pf._stats_pool = None
    pf._stats_pending = {}
    pf.cache = types.SimpleNamespace(data={}, groups={}, used=0, spare=[], spare_bytes=0)
    pf._outs = {}
    pf._stats = {}
    make_playing(pf)
    pf._gc_while_playing(time.monotonic())
    pf.close()
    assert collector == ["freeze", "unfreeze"]


# -- the pool is warmed only while nothing moves ---------------------------------------------------


def test_the_pool_is_not_warmed_while_the_series_moves(prefetch):
    pf = make_prefetcher(prefetch, shown=(0,), cached=())
    pf._cur = 1
    pf.series[0].maps[1]._image = types.SimpleNamespace(_planes_3d=types.SimpleNamespace(texture=1))
    assert pf._warm_due(changed=False)  # the control: nothing moves
    make_playing(pf)
    assert not pf._warm_due(changed=False)


# -- play mode from the player's first move --------------------------------------------------------


class Stepped(Prefetcher):
    def __init__(self, series, answer=True):
        super().__init__(series, answer)
        self.steps = 0

    def player_stepped(self):
        self.steps += 1


def test_the_player_tells_the_prefetcher_at_every_step():
    s = [object()]
    p, pf = make_player(s, answer=True)
    stepped = Stepped(s)
    p.session.ngff_prefetchers = [stepped]
    player.note_step(p, loop=(2, 9))
    player.note_step(p)
    assert stepped.steps == 2 and stepped.loops == [(2, 9), None]
    p.session.ngff_prefetchers = [pf]  # a prefetcher with no such method is left alone
    player.note_step(p)


def test_a_series_plays_from_the_players_first_move(prefetch):
    """Not after PLAYING_STREAK moves: the first three ticks of play ran with every read going."""
    ahead = range(3, 3 + prefetch.AHEAD_FRAMES + 1)
    pf = in_memory(prefetch, ahead, cur=2)
    assert pf.direction.streak == 0
    assert pf._in_flight_limit() == prefetch.IN_FLIGHT_MAX and not pf._playing_now(time.monotonic())
    pf.player_stepped()
    assert pf._playing_now(time.monotonic()) and pf._is_playing(time.monotonic())
    assert pf._in_flight_limit() == prefetch.IN_FLIGHT_QUIET  # quiet reads, at once
    assert pf._upload_window(time.monotonic()) == pf._gpu_wanted()[: 1 + prefetch.AHEAD_FRAMES]


def test_the_collector_is_frozen_at_the_players_first_move(prefetch, collector):
    pf = make_prefetcher(prefetch)
    pf._gc_while_playing(time.monotonic())
    assert collector == []
    pf.player_stepped()
    pf._gc_while_playing(time.monotonic())
    assert collector == ["freeze"]


def test_the_play_mode_ends_when_the_player_stops_running(prefetch, monkeypatch):
    clock = Clock()
    monkeypatch.setattr(prefetch, "time", clock)
    pf = in_memory(prefetch, range(3, 3 + prefetch.AHEAD_FRAMES + 1), cur=2)
    pf._idle_since = clock.now - 100
    pf.player_stepped()
    clock.now += prefetch.PLAYER_ACTIVE_S / 2
    pf.player_stepped()  # a player runs at every frame, held or not
    clock.now += prefetch.PLAYER_ACTIVE_S * 0.9
    assert pf._playing_now(clock.now)
    clock.now += prefetch.PLAYER_ACTIVE_S * 0.2
    assert not pf._playing_now(clock.now)  # nobody has run it since
    assert pf._in_flight_limit() == prefetch.IN_FLIGHT_MAX


def test_the_tick_after_the_first_step_cancels_the_idle_uploads_once(prefetch):
    pf = reads_pending(prefetch, hint=None)
    pf._todo = []
    pf._ahead_ok = True
    pf._manage_textures = lambda changed: None
    entered = []
    pf._enter_play = lambda: entered.append(1)
    pf.tick()
    assert entered == []  # nothing is playing
    pf.player_stepped()
    pf.player_stepped()
    pf.tick()
    pf.tick()
    assert entered == [1]  # on that move, once
    pf._player_at = float("-inf")  # the player stopped, and starts again later
    pf.player_stepped()
    pf.tick()
    assert entered == [1, 1]


# -- reads wait for the first image ----------------------------------------------------------------


def held_at_open(prefetch, textured=False):
    """A prefetcher just made (reads held until the first image), with reads to start."""
    pf = reads_pending(prefetch, hint=None)
    pf._inflight = {}
    pf._in_flight = prefetch.IN_FLIGHT_MAX
    pf._reads_held = True
    pf._born = time.monotonic()
    pf.session = types.SimpleNamespace(main_view=types.SimpleNamespace(render=object()))
    pf._todo = [(Grid(t), 0) for t in range(9, 2, -1)]
    if textured:
        show_image(pf)
    return pf


def show_image(pf):
    for c in pf._requests:
        pf.series[c].maps[pf._cur]._image = types.SimpleNamespace(
            _planes_3d=types.SimpleNamespace(texture=object())
        )


def test_no_read_starts_before_the_first_image_is_drawn(prefetch):
    pf = held_at_open(prefetch)
    pf.tick()
    pf.tick()
    assert pf._pool.submitted == [] and len(pf._todo) == 7
    show_image(pf)  # the first draw built the texture of the time point on screen
    pf.tick()
    assert len(pf._pool.submitted) > 0


def test_a_prefetcher_that_is_not_held_reads_at_the_first_tick(prefetch):
    """The control: the hold is the only thing that keeps the reads back."""
    pf = held_at_open(prefetch)
    pf._reads_held = False
    pf.tick()
    assert len(pf._pool.submitted) > 0


def test_the_wait_for_the_first_image_has_an_end(prefetch, monkeypatch):
    clock = Clock()
    monkeypatch.setattr(prefetch, "time", clock)
    pf = held_at_open(prefetch)
    pf._born = clock.now
    clock.now += prefetch.FIRST_IMAGE_WAIT_S - 0.1
    assert pf._hold_reads()
    clock.now += 0.2
    assert not pf._hold_reads() and not pf._reads_held  # an image that is not a texture


def test_nothing_is_held_for_a_session_without_graphics_or_a_shown_volume(prefetch):
    pf = held_at_open(prefetch)
    pf.session = types.SimpleNamespace(main_view=types.SimpleNamespace(render=None))
    assert not pf._hold_reads()
    pf = held_at_open(prefetch)
    pf._requests = {}
    assert not pf._hold_reads()


def test_small_blocks_get_the_full_in_flight_limit_at_once_after_the_first_image(
    prefetch, monkeypatch
):
    clock = Clock()
    monkeypatch.setattr(prefetch, "time", clock)
    pf = held_at_open(prefetch, textured=True)
    pf._born = clock.now
    assert not pf._hold_reads()  # the image is there: released now
    assert pf._in_flight_limit() == prefetch.IN_FLIGHT_MAX  # no ramp: the full limit at once
    pf._in_flight = prefetch.IN_FLIGHT_BIG  # big blocks are four anyway
    assert pf._in_flight_limit() == prefetch.IN_FLIGHT_BIG
