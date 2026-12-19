"""player: the scrub gate (a slider move never reads on the main thread) and the prefetcher's
questions it asks (no ChimeraX needed)."""

import sys
import types

import pytest
from cxngff import player

# -- scrub_choice ------------------------------------------------------------------------------


def test_choice_target_in_memory():
    assert player.scrub_choice(5, 2, {2, 5, 7}) == 5


def test_choice_nearest_below_and_above():
    assert player.scrub_choice(5, 0, {0, 3, 9}) == 3
    assert player.scrub_choice(5, 0, {0, 4, 9}) == 4
    assert player.scrub_choice(5, 9, {0, 6, 9}) == 6
    assert player.scrub_choice(5, 9, {0, 20}) == 0  # 5 from 0, 15 from 20


def test_choice_tie_goes_toward_shown():
    assert player.scrub_choice(5, 3, {3, 7}) == 3
    assert player.scrub_choice(5, 8, {3, 7}) == 7


def test_choice_nothing_ready_keeps_the_frame():
    assert player.scrub_choice(5, 2, set()) is None


# -- scrub_change with fake slider, player and prefetchers -----------------------------------------


class Logger:
    def __init__(self):
        self.lines = []

    def warning(self, text):
        self.lines.append(("warning", text))

    info = warning


class Triggers:
    def __init__(self):
        self.handlers = []

    def add_handler(self, name, func):
        assert name == "new frame"
        h = types.SimpleNamespace(func=func)
        self.handlers.append(h)
        return h

    def remove_handler(self, h):
        self.handlers.remove(h)

    def frame(self):
        for h in list(self.handlers):
            h.func("new frame", None)


class Series:
    def __init__(self, nt=10, shown=2):
        self.nt = nt
        self.last_shown_time = shown
        self.deleted = False

    def number_of_times(self):
        return self.nt


class Prefetcher:
    def __init__(self, series, have=()):
        self.series = series
        self.closed = False
        self.have = set(have)
        self.heads = []
        self.scrubbed = 0
        self.placeable = True

    def in_memory(self, t):
        return t in self.have

    def head_for(self, t):
        self.heads.append(t)

    def scrub_stepped(self):
        self.scrubbed += 1

    def _can_place(self, t):
        return self.placeable


class Slider:
    """What the wrapper asks of a MapSeriesSlider; `shown` is stock's record of what it showed."""

    def __init__(self, prefetchers, series, shown=2, movie=None):
        self.series = series
        self.triggers = Triggers()
        self.session = types.SimpleNamespace(
            ngff_prefetchers=prefetchers,
            logger=Logger(),
            triggers=self.triggers,
            movie=movie,
        )
        self._player = types.SimpleNamespace(
            session=self.session, series=series, current_time=shown
        )
        self.shown = []
        self.recording = False

    def stock(self, t, playing=False):
        self.shown.append(t)
        for s in self.series:
            s.last_shown_time = t


def setup(have=(2,), nt=10, shown=2):
    s = Series(nt, shown)
    pf = Prefetcher([s], have)
    return Slider([pf], [s], shown), pf, s


def change(slider, t, now=None):
    now = player.time.monotonic() if now is None else now  # the frame handler reads the clock
    return player.scrub_change(
        slider, t, lambda sl, x, playing=False: sl.stock(x, playing), now=now
    )


def test_a_target_in_memory_is_shown_as_stock_does():
    slider, pf, _ = setup(have={2, 5})
    change(slider, 5)
    assert slider.shown == [5] and pf.heads == []
    assert slider.triggers.handlers == []


def test_a_target_not_in_memory_shows_the_nearest_and_heads_for_it():
    slider, pf, _ = setup(have={2, 4, 9})
    change(slider, 6)
    assert pf.heads == [6]
    assert slider.shown == [4]
    assert pf.scrubbed == 1
    assert slider.__dict__["_ngff_scrub_target"] == 6
    assert len(slider.triggers.handlers) == 1
    change(slider, 7)  # drag goes on: the one handler stays, the target moves
    assert len(slider.triggers.handlers) == 1
    assert slider.__dict__["_ngff_scrub_target"] == 7


def test_the_shown_frame_stays_when_it_is_the_nearest():
    slider, pf, _ = setup(have={2})
    change(slider, 6)
    assert slider.shown == [] and pf.heads == [6]


def test_nothing_in_memory_keeps_the_frame():
    slider, pf, _ = setup(have=())
    change(slider, 6)
    assert slider.shown == []


def test_a_later_frame_with_the_target_ready_shows_it_and_removes_the_handler():
    slider, pf, _ = setup(have={2, 4})
    change(slider, 6)
    slider.triggers.frame()
    assert slider.shown == [4]  # nothing nearer yet
    pf.have.add(5)
    slider.triggers.frame()
    assert slider.shown == [4, 5]  # a nearer time point appeared
    assert slider.triggers.handlers
    pf.have.add(6)
    slider.triggers.frame()
    assert slider.shown == [4, 5, 6]
    assert slider.triggers.handlers == []
    assert "_ngff_scrub_target" not in slider.__dict__
    slider.triggers.frame()
    assert slider.shown == [4, 5, 6]


def test_the_handler_keeps_heading_for_the_target():
    slider, pf, _ = setup(have={2})
    change(slider, 6)
    slider.triggers.frame()
    slider.triggers.frame()
    assert pf.heads == [6, 6, 6]
    assert pf.scrubbed == 3


def test_every_prefetcher_must_have_the_target():
    s = Series()
    a, b = Prefetcher([s], {2, 6}), Prefetcher([s], {2})
    slider = Slider([a, b], [s])
    change(slider, 6)
    assert a.heads == [6] and b.heads == [6]
    assert slider.shown == []  # 6 is not in memory for b


def test_play_steps_go_to_stock_untouched():
    slider, pf, _ = setup(have={2})
    slider._player._ngff_stepping = True
    change(slider, 6)
    assert slider.shown == [6] and pf.heads == [] and pf.scrubbed == 0
    assert slider.triggers.handlers == []


def test_play_taking_over_drops_the_pending_target():
    slider, pf, _ = setup(have={2})
    change(slider, 6)
    slider._player._ngff_stepping = True
    slider.triggers.frame()
    assert slider.shown == [] and slider.triggers.handlers == []


def test_recording_goes_to_stock():
    slider, pf, _ = setup(have={2})
    slider.recording = True
    change(slider, 6)
    assert slider.shown == [6] and pf.heads == []
    slider.recording = False
    slider._player.__dict__["_ngff_slider_recording"] = True
    change(slider, 7)
    assert slider.shown == [6, 7]
    slider._player.__dict__["_ngff_slider_recording"] = False
    slider.session.movie = types.SimpleNamespace(is_recording=lambda: True)
    change(slider, 8)
    assert slider.shown == [6, 7, 8]


def test_no_live_prefetcher_goes_to_stock():
    s = Series()
    slider = Slider([], [s])
    change(slider, 6)
    assert slider.shown == [6]
    pf = Prefetcher([s], {2})
    pf.closed = True
    slider = Slider([pf], [s])
    change(slider, 6)
    assert slider.shown == [6]
    slider = Slider([], [s])
    slider._player = None
    change(slider, 6)
    assert slider.shown == [6]


def test_a_target_that_cannot_be_placed_goes_to_stock_once():
    slider, pf, _ = setup(have={2})
    pf.placeable = False
    change(slider, 6)
    assert slider.shown == []
    slider.triggers.frame()
    assert slider.shown == [6]
    assert slider.__dict__["_ngff_scrub_fallbacks"] == 1
    assert slider.triggers.handlers == []
    slider.triggers.frame()
    assert slider.shown == [6]


def test_a_target_pending_past_the_timeout_goes_to_stock_once(monkeypatch):
    slider, pf, _ = setup(have={2, 4})
    change(slider, 6, now=100.0)
    clock = {"t": 100.0 + player.GATE_TIMEOUT_S - 0.1}
    monkeypatch.setattr(player.time, "monotonic", lambda: clock["t"])
    slider.triggers.frame()
    assert slider.shown == [4]
    clock["t"] = 100.0 + player.GATE_TIMEOUT_S
    slider.triggers.frame()
    assert slider.shown == [4, 6]
    assert slider.__dict__["_ngff_scrub_fallbacks"] == 1
    slider.triggers.frame()
    assert slider.shown == [4, 6] and slider.triggers.handlers == []


def test_a_new_target_restarts_the_timeout(monkeypatch):
    slider, pf, _ = setup(have={2})
    change(slider, 6, now=100.0)
    change(slider, 7, now=104.0)
    monkeypatch.setattr(player.time, "monotonic", lambda: 100.0 + player.GATE_TIMEOUT_S + 0.5)
    slider.triggers.frame()
    assert 7 not in slider.shown
    assert "_ngff_scrub_fallbacks" not in slider.__dict__


def test_the_handler_goes_when_the_slider_closes():
    slider, pf, _ = setup(have={2})
    change(slider, 6)
    slider.session._map_series_sliders = []  # the slider's delete()
    slider.triggers.frame()
    assert slider.triggers.handlers == [] and slider.shown == []
    slider, pf, s = setup(have={2})
    change(slider, 6)
    s.deleted = True  # its series closed
    slider.triggers.frame()
    assert slider.triggers.handlers == [] and slider.shown == []


def test_a_failing_prefetcher_does_not_stop_the_slider_and_says_so_once():
    slider, pf, _ = setup(have={2})
    pf.in_memory = lambda t: 1 / 0
    change(slider, 6)
    change(slider, 7)
    assert slider.shown == [6, 7]
    warnings = [x for x in slider.session.logger.lines if x[0] == "warning"]
    assert len(warnings) == 1


def test_a_failing_handler_goes_and_says_so_once():
    slider, pf, _ = setup(have={2})
    change(slider, 6)
    pf.in_memory = lambda t: 1 / 0
    slider.triggers.frame()
    assert slider.triggers.handlers == []
    assert len(slider.session.logger.lines) == 1


def test_note_scrub_holds_the_panel_and_never_raises():
    slider, pf, _ = setup()
    player._stepped = float("-inf")
    player.note_scrub(slider._player, now=50.0)
    assert player._stepped == 50.0 and pf.scrubbed == 1
    player._stepped = float("-inf")
    player.note_scrub(types.SimpleNamespace(), now=50.0)  # no session: no raise
    assert player._stepped == float("-inf")
    player.note_scrub(Slider([], [Series()])._player, now=60.0)  # no prefetcher: no hold
    assert player._stepped == float("-inf")


# -- Prefetcher: in_memory, head_for, scrub_stepped, the gc check -----------------------------------


@pytest.fixture
def prefetch(monkeypatch):
    for name in ("chimerax", "chimerax.map_data", "chimerax.map_data.datacache"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    sys.modules["chimerax.map_data.datacache"].Data_Cache = type("Data_Cache", (), {})
    monkeypatch.delitem(sys.modules, "cxngff.prefetch", raising=False)
    import cxngff.prefetch as mod

    yield mod
    sys.modules.pop("cxngff.prefetch", None)


def make_prefetcher(prefetch, cached=(), nt=10, cur=2):
    pf = prefetch.Prefetcher.__new__(prefetch.Prefetcher)
    pf.closed = False
    pf.nt = nt
    pf._cur = cur
    pf.series = [types.SimpleNamespace(maps=[object()] * nt) for _ in range(2)]
    pf._requests = {c: (0, 1, "r") for c in (0, 1)}
    pf._own_region = {0: "own", 1: "own"}
    pf._key = lambda c, t, region: (c, t, region)
    pf.cache = types.SimpleNamespace(data=dict.fromkeys(cached, True))
    pf._empty = {}
    pf._wanted = list(range(nt))
    pf._hint = None
    pf._signature = "sig"
    pf._in_flight = 0
    return pf


def keys_of(t):
    return [k for c in (0, 1) for k in ((c, t, "r"), (c, t, "own"))]


def test_in_memory_needs_every_block_but_not_the_later_stages(prefetch):
    pf = make_prefetcher(prefetch, cached=keys_of(3))
    pf.ready_extra = [lambda t: False]
    assert pf.in_memory(3)
    assert not pf.in_memory(4)
    assert pf._hint is None  # asking steers nothing


def test_in_memory_for_the_shown_closed_unrequested_and_empty(prefetch):
    pf = make_prefetcher(prefetch)
    assert pf.in_memory(2)  # on screen
    pf._empty = {(0, 5, "r"): 1.0, (0, 5, "own"): 1.0, (1, 5, "r"): 1.0, (1, 5, "own"): 1.0}
    assert pf.in_memory(5)  # will not come: not in the store
    pf = make_prefetcher(prefetch)
    pf._requests = {}
    assert pf.in_memory(7)
    pf = make_prefetcher(prefetch)
    pf.closed = True
    assert pf.in_memory(7)


def test_head_for_hints_without_the_placement_check(prefetch):
    pf = make_prefetcher(prefetch)
    pf._wanted = [2, 3, 4]
    pf._can_place = lambda t: False
    pf.head_for(9)
    assert pf._hint == 9 and pf._signature is None


def test_scrub_stepped_freezes_gc_for_a_while_but_not_play_mode(prefetch, monkeypatch):
    calls = []
    monkeypatch.setattr(prefetch.gc, "freeze", lambda: calls.append("freeze"))
    monkeypatch.setattr(prefetch.gc, "unfreeze", lambda: calls.append("unfreeze"))
    monkeypatch.setattr(prefetch, "_gc_owner", None)
    pf = make_prefetcher(prefetch)
    pf._player_at = float("-inf")
    pf._idle_since = 0.0
    pf.direction = types.SimpleNamespace(playing=False)
    pf._play_pending = False
    assert pf._scrub_at == float("-inf")  # the class default: __new__-built prefetchers
    pf._gc_while_playing(100.0)
    assert calls == []
    monkeypatch.setattr(prefetch.time, "monotonic", lambda: 100.0)
    pf.scrub_stepped()
    assert pf._play_pending is False and pf._player_at == float("-inf")
    pf._gc_while_playing(100.0 + prefetch.PLAYER_ACTIVE_S - 0.01)
    assert calls == ["freeze"]
    pf._gc_while_playing(100.0 + prefetch.PLAYER_ACTIVE_S + 100.0)  # long idle: thawed
    assert calls == ["freeze", "unfreeze"]
