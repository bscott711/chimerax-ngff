"""Keep ChimeraX's series player from reading on the main thread.

The series player (the slider's Play button and `vseries play`) moves to the next time point
on every 'new frame' without asking whether it is ready. When the prefetcher has not read it
yet, ChimeraX reads it itself, on the main thread, and the window stops for 0.3 to 1.7 s.
install() gates the player: it moves to the next time point only when the prefetcher has every
shown channel's block of it (Prefetcher.ready); otherwise it keeps the frame on screen and
tries again on the next 'new frame', so playback runs as fast as the reads arrive and then
from memory. Not gated: moving the slider or typing a time (one read there is fine), series
without a live prefetcher (other formats, prefetch off), a movie being recorded (`movie record`,
the slider's Record button: every frame drawn is a frame of the movie, so a held frame would
repeat in it), and a time point not ready after GATE_TIMEOUT_S, which is then shown the way
ChimeraX does.

While an NGFF series plays, the Model Panel is not refilled (its refill rebuilds the whole
tree, 150 to 300 ms with the 200 volumes of a series, at every step that adds or closes an
image model); it refills once, as soon as the player has stopped (PANEL_QUIET_S). The hold starts
when the player is started, not at its first step: a refill left pending by the command that set
the display step would otherwise run in the frame before that step.

The decision logic (Gate, prefetchers_for, series_playing) does not use chimerax and is tested on
its own.
"""

import time

GATE_TIMEOUT_S = 5.0  # a time point not ready after this long is shown anyway
PANEL_QUIET_S = 0.5  # the player has stopped when it has not stepped for this long

_installed = False
_stepped = float("-inf")  # when a player of an NGFF series last took a step (monotonic seconds)


class Gate:
    """Decides, frame by frame, whether the player may move to time point t."""

    def __init__(self, timeout_s=GATE_TIMEOUT_S):
        self.timeout_s = timeout_s
        self.waiting = None  # time point the player is held for
        self.since = 0.0
        self.timed_out = 0  # time points let through because they did not come in time

    def allow(self, t, ready, now):
        """True to move to t. `ready`: its data is in memory. A t not ready is refused until
        timeout_s after it was first asked for."""
        if ready:
            self.waiting = None
            return True
        if self.waiting != t:
            self.waiting, self.since = t, now
            return False
        if now - self.since >= self.timeout_s:
            self.waiting = None
            self.timed_out += 1
            return True
        return False


def prefetchers_for(prefetchers, series):
    """The live prefetchers that read any of these map series."""
    mine = {id(s) for s in series}
    return [p for p in prefetchers if not p.closed and any(id(s) in mine for s in p.series)]


def recording(player):
    """True while a movie is being recorded from this player's session (`movie record`) or from
    the slider that drives it (its Record button)."""
    if player.__dict__.get("_ngff_slider_recording"):
        return True
    movie = getattr(player.session, "movie", None)
    return bool(movie is not None and movie.is_recording())


def player_loop(player):
    """(first, last) time points a Play_Series goes round, or None when it does not loop."""
    if not getattr(player, "loop", False) or getattr(player, "play_direction", "") == "oscillate":
        return None
    first, last = player.time_range[:2]
    return int(first), int(last)


def slider_loop(slider):
    """(first, last) time points the series slider goes round when it plays, or None."""
    if not getattr(slider, "loop", False) or getattr(slider, "_bounce", False):
        return None
    first, last = slider.value_range[:2]
    return int(first), int(last)


def note_step(player, now=None, loop=None):
    """Note that `player` took a step, if it plays an NGFF series (one with a live prefetcher), and
    tell the prefetchers which time points it goes round (`loop`, (first, last) or None) and that a
    player is running (from its first move: the prefetchers go to their play mode at once, not
    after a few moves); never raises."""
    global _stepped
    try:
        found = prefetchers_for(getattr(player.session, "ngff_prefetchers", ()), player.series)
        if found:
            _stepped = time.monotonic() if now is None else now
        for p in found:
            set_loop = getattr(p, "set_loop", None)
            if set_loop is not None:
                set_loop(loop)
            stepped = getattr(p, "player_stepped", None)
            if stepped is not None:
                stepped()
    except Exception:
        pass


def note_play(player, now=None):
    """Note that `player` was started (Play_Series.play, the slider's Play button), if it plays an
    NGFF series, so the Model Panel is held from this frame on. The panel's refill that a step
    change left pending is a 'new frame' handler registered before the player's, so it can run in
    the very frame before the player's first move, ahead of note_step (a 130-200 ms stall at the
    start of play); never raises."""
    global _stepped
    try:
        if prefetchers_for(getattr(player.session, "ngff_prefetchers", ()), player.series):
            _stepped = time.monotonic() if now is None else now
    except Exception:
        pass


def series_playing(now=None):
    """True while an NGFF series is playing: a player stepped less than PANEL_QUIET_S ago."""
    return (time.monotonic() if now is None else now) - _stepped < PANEL_QUIET_S


def player_allows(player, t, now=None):
    """Gate decision for `player` (a Play_Series) moving to time point t; never raises."""
    try:
        found = prefetchers_for(getattr(player.session, "ngff_prefetchers", ()), player.series)
        if not found or recording(player):
            return True
        gate = player.__dict__.get("_ngff_gate")
        if gate is None:
            gate = player.__dict__["_ngff_gate"] = Gate()
        ready = all(p.ready(t) for p in found)
        before = gate.timed_out
        allowed = gate.allow(t, ready, time.monotonic() if now is None else now)
        if gate.timed_out != before and not player.__dict__.get("_ngff_gate_told"):
            player.__dict__["_ngff_gate_told"] = True
            player.session.logger.info(
                f"NGFF: time point {t} was not read after {gate.timeout_s:g} s; showing it "
                "without waiting"
            )
        return allowed
    except Exception as e:  # never let the gate stop a player
        if not player.__dict__.get("_ngff_gate_failed"):
            player.__dict__["_ngff_gate_failed"] = True
            try:
                player.session.logger.warning(f"NGFF player gate stopped: {e!r}")
            except Exception:
                pass
        return True


def install():
    """Gate Play_Series (and the map series slider's Play button) once."""
    global _installed
    if _installed:
        return
    from chimerax.map_series.play import Play_Series

    stock_change = Play_Series.change_time
    stock_next = Play_Series.next_time_cb

    def change_time(self, t):
        if t is not None and self.__dict__.get("_ngff_stepping") and not player_allows(self, t):
            self._ngff_held = True  # keep the frame on screen; next_time_cb undoes its step
            return None
        return stock_change(self, t)

    def next_time_cb(self, *args):
        note_step(self, loop=player_loop(self))
        saved = (self.step, self.last_rendering_walltime, self._pause_count)
        self._ngff_stepping, self._ngff_held = True, False
        try:
            return stock_next(self, *args)
        finally:
            self._ngff_stepping = False
            if self._ngff_held:  # try again on the next frame, not after the pause
                self._ngff_held = False
                self.step, self.last_rendering_walltime, self._pause_count = saved

    stock_play = Play_Series.play

    def play(self, *args, **kw):
        note_play(self)
        return stock_play(self, *args, **kw)

    _install_slider()
    _install_panel()
    Play_Series.play = play
    Play_Series.change_time = change_time
    Play_Series.next_time_cb = next_time_cb
    _installed = True


def _install_panel():
    """Keep the Model Panel from refilling while an NGFF series plays."""
    try:
        from chimerax.model_panel.tool import ModelPanel
    except Exception:  # no Qt (nogui) or no panel
        return
    stock = ModelPanel._fill_tree

    def fill_tree(self, *args, **kw):
        if not series_playing():
            return stock(self, *args, **kw)
        # The refill is a 'new frame' handler that stays registered when this returns None, so it is
        # tried again at the next frame and runs once the player has stopped. A direct call (a
        # click on a header) has no handler waiting: leave one.
        if getattr(self, "_frame_drawn_handler", None) is None:
            self._frame_drawn_handler = self.session.triggers.add_handler(
                "new frame", lambda *a, ft=self._fill_tree: ft(always_rebuild=True)
            )
        return None

    ModelPanel._fill_tree = fill_tree


def _install_slider():
    """The slider steps its own value before it asks the player: undo that when it is held."""
    try:
        from chimerax.map_series.slider import MapSeriesSlider
    except Exception:  # no Qt (nogui): there is no slider
        return
    stock = MapSeriesSlider.next_value_cb
    stock_play = MapSeriesSlider.play

    def play(self, *args, **kw):
        player = getattr(self, "_player", None)
        if player is not None:
            note_play(player)
        return stock_play(self, *args, **kw)

    def next_value_cb(self, *args):
        player = getattr(self, "_player", None)
        if player is None:
            return stock(self, *args)
        saved = (self._last_shown_value, self._play_dir, self._loop_once)
        note_step(player, loop=slider_loop(self))
        player._ngff_stepping, player._ngff_held = True, False
        player._ngff_slider_recording = bool(getattr(self, "recording", False))
        try:
            return stock(self, *args)
        finally:
            player._ngff_stepping = False
            if player._ngff_held:
                player._ngff_held = False
                self._last_shown_value, self._play_dir, self._loop_once = saved
                self._pause_count = max(0, self.pause_frames - 1)  # next frame tries again
                if saved[0] is not None:  # put the slider back on the frame still shown
                    self._block_update = True
                    try:
                        self.value_box.setValue(saved[0])
                    finally:
                        self._block_update = False

    MapSeriesSlider.play = play
    MapSeriesSlider.next_value_cb = next_value_cb
