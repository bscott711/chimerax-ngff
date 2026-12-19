"""player: the gate that keeps the series player from reading on the main thread, and the
prefetcher's readiness check it asks (no ChimeraX needed)."""

import gc
import sys
import types

import pytest
from cxngff import player


class FakeCache:
    def __init__(self, keys=()):
        self.data = dict.fromkeys(keys, True)


class Prefetcher:
    """What the gate asks of a prefetcher, with a scriptable answer."""

    def __init__(self, series, answer=True):
        self.series = series
        self.answer = answer
        self.closed = False
        self.asked = []

    def ready(self, t):
        self.asked.append(t)
        if isinstance(self.answer, Exception):
            raise self.answer
        return self.answer


class Logger:
    def __init__(self):
        self.lines = []

    def info(self, text):
        self.lines.append(("info", text))

    def warning(self, text):
        self.lines.append(("warning", text))


def make_player(prefetchers, series):
    session = types.SimpleNamespace(ngff_prefetchers=prefetchers, logger=Logger())
    return types.SimpleNamespace(session=session, series=series)


# -- Gate ----------------------------------------------------------------------------------


def test_gate_lets_a_ready_time_point_through():
    g = player.Gate(timeout_s=5)
    assert g.allow(3, True, 0.0)
    assert g.timed_out == 0


def test_gate_holds_until_ready():
    g = player.Gate(timeout_s=5)
    assert not g.allow(3, False, 0.0)
    assert not g.allow(3, False, 1.0)
    assert g.allow(3, True, 1.5)  # it arrived
    assert not g.allow(4, False, 2.0)  # the next one is a new wait
    assert g.timed_out == 0


def test_gate_gives_up_after_the_timeout_and_starts_over():
    g = player.Gate(timeout_s=5)
    assert not g.allow(3, False, 100.0)
    assert not g.allow(3, False, 104.9)
    assert g.allow(3, False, 105.0)  # does not freeze the player
    assert g.timed_out == 1
    assert not g.allow(4, False, 105.1)  # the next time point gets its own full wait
    assert not g.allow(4, False, 109.0)
    assert g.allow(4, False, 110.2)
    assert g.timed_out == 2


def test_gate_a_new_target_restarts_the_timer():
    g = player.Gate(timeout_s=5)
    assert not g.allow(3, False, 0.0)
    assert not g.allow(7, False, 4.0)  # the user jumped: a different time point
    assert not g.allow(7, False, 8.0)
    assert g.allow(7, False, 9.0)


# -- which prefetchers --------------------------------------------------------------------


def test_prefetchers_for_matches_series_and_skips_closed():
    a, b, c = object(), object(), object()
    p1, p2, p3 = Prefetcher([a]), Prefetcher([b, c]), Prefetcher([a, b])
    p3.closed = True
    assert player.prefetchers_for([p1, p2, p3], [a]) == [p1]
    assert player.prefetchers_for([p1, p2, p3], [c]) == [p2]
    assert player.prefetchers_for([p1, p2, p3], [object()]) == []


# -- player_allows ---------------------------------------------------------------------------


def test_player_without_a_prefetcher_is_never_held():
    s = object()
    assert player.player_allows(make_player([], [s]), 5)
    assert player.player_allows(make_player([Prefetcher([object()], False)], [s]), 5)


def test_player_is_held_while_not_ready_then_released():
    s = object()
    pf = Prefetcher([s], answer=False)
    p = make_player([pf], [s])
    assert not player.player_allows(p, 5, now=0.0)
    assert not player.player_allows(p, 5, now=1.0)
    pf.answer = True
    assert player.player_allows(p, 5, now=1.1)
    assert pf.asked == [5, 5, 5]


def test_every_prefetcher_of_the_series_must_be_ready():
    s1, s2 = object(), object()
    a, b = Prefetcher([s1], True), Prefetcher([s2], False)
    p = make_player([a, b], [s1, s2])
    assert not player.player_allows(p, 2, now=0.0)
    b.answer = True
    assert player.player_allows(p, 2, now=0.1)


def test_timeout_falls_through_and_says_so_once():
    s = object()
    p = make_player([Prefetcher([s], False)], [s])
    assert not player.player_allows(p, 9, now=0.0)
    assert player.player_allows(p, 9, now=player.GATE_TIMEOUT_S + 0.1)
    assert not player.player_allows(p, 10, now=20.0)
    assert player.player_allows(p, 10, now=30.0)
    infos = [x for x in p.session.logger.lines if x[0] == "info"]
    assert len(infos) == 1 and "time point 9" in infos[0][1]


def test_a_failing_prefetcher_does_not_stop_the_player():
    s = object()
    p = make_player([Prefetcher([s], RuntimeError("boom"))], [s])
    assert player.player_allows(p, 1)
    assert player.player_allows(p, 2)
    warnings = [x for x in p.session.logger.lines if x[0] == "warning"]
    assert len(warnings) == 1


# -- Gate counters: holds by cause, waits (W0b B3) ----------------------------------------------


def test_gate_counts_holds_by_cause_and_waits():
    g = player.Gate(timeout_s=5.0)
    assert not g.allow(3, False, 0.0)
    g.hold("blocks")
    assert not g.allow(3, False, 0.1)
    g.hold("blocks")
    assert g.cause == "blocks"
    assert g.allow(3, True, 0.2) and g.cause is None
    assert not g.allow(4, False, 0.3)
    g.hold("texture")
    assert g.allow(4, True, 0.4)
    assert g.holds == {"blocks": 2, "texture": 1} and g.waits == 2 and g.timed_out == 0


def test_a_timeout_counts_once_and_is_not_a_hold():
    g = player.Gate(timeout_s=1.0)
    assert not g.allow(3, False, 0.0)
    g.hold("blocks")
    assert not g.allow(3, False, 0.5)
    g.hold("blocks")
    assert g.allow(3, False, 1.5)  # timed out: let through
    assert (g.timed_out, g.waits, g.holds["blocks"], g.cause) == (1, 1, 2, None)


def test_gates_are_registered_weakly():
    g = player.Gate()
    assert g in player.GATES
    del g
    gc.collect()
    assert all(isinstance(x, player.Gate) for x in player.GATES)


class Asked:
    """A prefetcher for player_allows that says no with a cause in `_why`."""

    def __init__(self, series, why):
        self.series, self.closed, self.why, self.answer = series, False, why, False

    def ready(self, t):
        if not self.answer:
            self._why = self.why
        return self.answer


def test_player_allows_counts_the_cause_of_the_first_prefetcher_that_says_no():
    s1, s2 = object(), object()
    a, b = Asked([s1], "blocks"), Asked([s2], "texture")
    p = types.SimpleNamespace(
        session=types.SimpleNamespace(ngff_prefetchers=[a, b], logger=None), series=[s1, s2]
    )
    assert not player.player_allows(p, 5, now=0.0)
    assert not player.player_allows(p, 5, now=0.1)
    a.answer = True
    assert not player.player_allows(p, 5, now=0.2)
    gate = p.__dict__["_ngff_gate"]
    assert gate.holds == {"blocks": 2, "texture": 1} and gate.waits == 1 and gate.cause == "texture"
    b.answer = True
    assert player.player_allows(p, 5, now=0.3)
    assert gate.cause is None


def test_a_prefetcher_without_a_cause_counts_as_blocks():
    s = object()
    pf = types.SimpleNamespace(series=[s], closed=False, ready=lambda t: False)
    p = types.SimpleNamespace(
        session=types.SimpleNamespace(ngff_prefetchers=[pf], logger=None), series=[s]
    )
    assert not player.player_allows(p, 1, now=0.0)
    assert p.__dict__["_ngff_gate"].holds == {"blocks": 1, "texture": 0}


# -- Prefetcher.ready --------------------------------------------------------------------------


@pytest.fixture
def prefetch(monkeypatch):
    for name in ("chimerax", "chimerax.map_data", "chimerax.map_data.datacache"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    sys.modules["chimerax.map_data.datacache"].Data_Cache = type("Data_Cache", (), {})
    monkeypatch.delitem(sys.modules, "cxngff.prefetch", raising=False)
    import cxngff.prefetch as mod

    yield mod
    sys.modules.pop("cxngff.prefetch", None)


def make_prefetcher(prefetch, shown=(0, 1), cached=(), nt=10, cur=2):
    """A Prefetcher with no ChimeraX behind it: keys are (channel, t, region), the region of a
    shown frame is "r" and of a not yet shown volume "own"."""
    pf = prefetch.Prefetcher.__new__(prefetch.Prefetcher)
    pf.closed = False
    pf.nt = nt
    pf._cur = cur
    pf.series = [types.SimpleNamespace(maps=[object()] * nt) for _ in range(2)]
    pf._requests = {c: (0, 1, "r") for c in shown}
    pf._own_region = {0: "own", 1: "own"}
    pf._key = lambda c, t, region: (c, t, region)
    pf.cache = FakeCache(cached)
    pf._empty = {}
    pf._wanted = list(range(nt))
    pf._hint = None
    pf._signature = "sig"
    pf.ready_extra = []
    pf.direction = prefetch.schedule.Direction(nt)
    return pf


def keys_of(t, channels=(0, 1)):
    return [k for c in channels for k in ((c, t, "r"), (c, t, "own"))]


def test_ready_needs_every_shown_channel(prefetch):
    pf = make_prefetcher(prefetch, cached=keys_of(3, (0,)))
    assert not pf.ready(3)  # channel 1 is missing
    pf = make_prefetcher(prefetch, cached=keys_of(3))
    assert pf.ready(3)


def test_ready_needs_the_volumes_own_region_block_too(prefetch):
    # ChimeraX reads the block of the volume's own region before it copies the shown one onto it
    pf = make_prefetcher(prefetch, cached=[(0, 3, "r"), (1, 3, "r")])
    assert not pf.ready(3)


def test_ready_ignores_channels_that_are_not_shown(prefetch):
    pf = make_prefetcher(prefetch, shown=(1,), cached=keys_of(3, (1,)))
    assert pf.ready(3)


def test_the_shown_time_point_and_a_closed_prefetcher_are_always_ready(prefetch):
    pf = make_prefetcher(prefetch)
    assert pf.ready(2)  # the one on screen
    pf.closed = True
    assert pf.ready(5)
    assert make_prefetcher(prefetch, shown=()).ready(5)  # nothing known to wait for


def test_a_time_point_known_to_be_empty_does_not_hold_the_player(prefetch):
    pf = make_prefetcher(prefetch, cached=keys_of(3, (0,)))
    pf._empty = {(1, 3, "r"): 1.0, (1, 3, "own"): 1.0}
    assert pf.ready(3)  # falls through to what ChimeraX does
    assert pf._state(3) == "empty"
    pf._empty = {(1, 3, "r"): 1.0}  # but the own-region block is still to come
    assert pf._state(3) == "wait" and not pf.ready(3)


def test_extra_checks_are_added_to_readiness(prefetch):
    pf = make_prefetcher(prefetch, cached=keys_of(3))
    uploaded = {3: False}
    pf.ready_extra.append(lambda t: uploaded[t])
    assert not pf.ready(3)
    uploaded[3] = True
    assert pf.ready(3)


def test_waiting_for_an_unwanted_time_point_makes_the_read_ahead_want_it(prefetch):
    pf = make_prefetcher(prefetch)
    pf._hint = None
    pf._wanted = [2, 3, 4]
    assert not pf.ready(9)  # a loop over part of the series wrapped round: not wanted
    assert pf._hint == 9 and pf._signature is None
    pf._signature = "replanned"
    assert not pf.ready(9)
    assert pf._signature == "replanned"  # told once, not at every frame
    pf._signature = "x"
    assert not pf.ready(4)  # wanted: nothing to change
    assert pf._signature == "x" and pf._hint == 9


def test_the_hint_goes_when_the_time_point_is_ready(prefetch):
    pf = make_prefetcher(prefetch, cached=keys_of(9))
    pf._hint = 9
    assert pf.ready(9)
    assert pf._hint is None


def test_with_hint_puts_the_awaited_time_point_next(prefetch):
    assert prefetch.with_hint([5, 6, 7, 4], None, 4) == [5, 6, 7, 4]
    assert prefetch.with_hint([5, 6, 7, 4], 6, 4) == [5, 6, 7, 4]  # already wanted
    assert prefetch.with_hint([5, 6, 7, 4], 12, 4) == [5, 12, 6, 7]  # capacity kept
    assert prefetch.with_hint([5], 12, 1) == [5]  # no room for it


def test_the_awaited_time_point_is_not_the_first_to_be_evicted(prefetch):
    pf = make_prefetcher(prefetch)
    pf._dir = 1
    pf._hint = None
    grid = types.SimpleNamespace(c=0, level=0, t=9)
    pf._requests = {0: (0, 1, "r")}
    far = pf._urgency((grid,))
    pf._hint = 9
    assert pf._urgency((grid,)) == 0.5 < far


class Series:
    """A MapSeries with volumes that can be given a texture; records what is built."""

    def __init__(self, nt):
        self.built = []
        self.maps = [types.SimpleNamespace(display=False, _image=None, t=t) for t in range(nt)]
        for v in self.maps:
            planes = types.SimpleNamespace(_update_coloring=lambda: None, colormap=None)
            v._image = types.SimpleNamespace(
                _use_3d_texture=True,
                _planes_3d=None,
                _rendering_options=types.SimpleNamespace(colormap_on_gpu=True),
                _texture_3d_planes=lambda planes=planes: planes,
            )
            v._update_image = lambda v=v: v._image  # the image is brought to the volume's settings

    def copy_display_parameters(self, cur, t):
        self.built.append(t)


def draw_ahead_prefetcher(prefetch, monkeypatch, cached, nt=6):
    monkeypatch.setattr(prefetch, "free_video_memory", lambda render: None)
    pf = make_prefetcher(prefetch, shown=(0,), cached=cached, nt=nt, cur=1)
    pf.series = [Series(nt), Series(nt)]
    pf.session = types.SimpleNamespace(
        main_view=types.SimpleNamespace(render=types.SimpleNamespace(make_current=lambda: None))
    )
    pf._frame_bytes = 1
    pf._gpu_frames = nt
    pf._draw_ahead = True
    pf.built = 0
    pf._wanted = [1, 2, 3, 4, 5, 0]
    return pf


def test_draw_ahead_builds_the_next_time_point_that_is_ready(prefetch, monkeypatch):
    pf = draw_ahead_prefetcher(prefetch, monkeypatch, cached=keys_of(2, (0,)))
    pf.series[0].maps[1].display = True  # the shown one
    pf._draw_one_ahead()
    assert pf.series[0].built == [2] and pf.built == 1


def test_draw_ahead_never_builds_past_a_time_point_still_being_read(prefetch, monkeypatch):
    """Time point 3 is next and not in memory yet: 4 is ready but the gate would not move to it
    before 3, so no main-thread time goes to its texture."""
    pf = draw_ahead_prefetcher(prefetch, monkeypatch, cached=keys_of(4, (0,)))
    pf.series[0].maps[1].display = True
    pf.series[0].maps[2]._image._planes_3d = types.SimpleNamespace(texture=object())  # has one
    pf._draw_one_ahead()
    assert pf.series[0].built == [] and pf.built == 0


def test_draw_ahead_skips_a_time_point_that_will_not_come(prefetch, monkeypatch):
    pf = draw_ahead_prefetcher(prefetch, monkeypatch, cached=keys_of(4, (0,)))
    pf.series[0].maps[1].display = True
    pf._empty = {(0, 2, "r"): 1.0, (0, 2, "own"): 1.0}  # not in the store
    pf.series[0].maps[3]._image._planes_3d = types.SimpleNamespace(texture=object())
    pf._draw_one_ahead()
    assert pf.series[0].built == [4]
