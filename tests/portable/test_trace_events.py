"""The trace's event hooks (W0b B4): a recording stand-in for the tracer sees `block`, `handed`,
`drop`, `evict`, `hold`, `step`, `scrub`, `scrub_choice`, `replan`, `plan_switch`, `tex_install`,
`tex_fill`, `sync_read`, `stats_now`, `decode_fallback` and `player` events, and with the trace off
(`trace.active is None`) records nothing. The hooks only read and count: no ChimeraX needed."""

import sys
import time
import types

import numpy as np
import pytest
from cxngff import player, render, trace
from test_player_gate import Prefetcher as GatePrefetcher
from test_player_gate import make_player
from test_prefetch_budget import make_planner
from test_prefetch_reuse import KB, Grid, prefetch  # noqa: F401  (prefetch is a fixture)
from test_prefetch_snapshot import cached, read, snap_prefetcher
from test_read_path import grid_module  # noqa: F401  (a fixture)
from test_scrub_gate import change, setup
from test_trace_counters import BLOCK, grid, planes  # noqa: F401  (fixtures)


class Rec:
    """What the hooks need of the tracer: `event`, `ts`, `t0`; it keeps what it was told."""

    def __init__(self):
        self.events = []
        self.t0 = time.perf_counter()

    def event(self, kind, /, **fields):
        self.events.append((kind, fields))

    def ts(self):
        return time.perf_counter() - self.t0

    def of(self, kind):
        return [f for k, f in self.events if k == kind]

    def kinds(self):
        return [k for k, _ in self.events]


@pytest.fixture
def rec(monkeypatch):
    r = Rec()
    monkeypatch.setattr(trace, "active", r)
    return r


class ReportGrid(Grid):
    """A grid whose read_ahead takes extra= and reports a read of 4 chunks, 1 missing, 700 bytes."""

    def read_ahead(self, origin, size, step, out=None, extra=None):
        m, complete = Grid.read_ahead(self, origin, size, step, out)
        if extra is not None:
            extra.update({"chunks": 4, "missing": 1, "bytes": 700})
        return m, complete


class EmptyGrid(Grid):
    def read_ahead(self, origin, size, step, out=None):
        return Grid.read_ahead(self, origin, size, step, out)[0], False


class BrokenGrid(Grid):
    def read_ahead(self, origin, size, step, out=None):
        raise OSError("gone")


def with_grid(pf, cls, t):
    """Time point t of pf reads through a `cls` grid."""
    g = cls(t)
    g.cache = pf.cache
    pf._grids[t] = g
    return g


# -- block, handed, drop ---------------------------------------------------------------------------


def test_a_read_gives_block_and_handed_with_the_report(prefetch, monkeypatch, rec):  # noqa: F811
    pf = snap_prefetcher(prefetch, monkeypatch)
    with_grid(pf, ReportGrid, 1)
    with_grid(pf, ReportGrid, 2)
    read(pf, 1, "r")
    read(pf, 2, "own")
    blocks, handed = rec.of("block"), rec.of("handed")
    assert rec.kinds() == ["block", "handed", "block", "handed"]
    b = blocks[0]
    assert (b["c"], b["t"], b["level"], b["kind"]) == (0, 1, 0, "shown")
    assert (b["enc_bytes"], b["dec_bytes"], b["chunks"], b["missing"]) == (700, KB, 4, 1)
    assert isinstance(b["thread"], str) and b["read_ms"] >= 0 and b["hist_ms"] >= 0
    assert b["start"] >= 0
    assert (blocks[1]["t"], blocks[1]["kind"]) == (2, "own")
    assert (handed[0]["c"], handed[0]["t"], handed[0]["level"], handed[0]["kind"]) == (
        0,
        1,
        0,
        "shown",
    )
    assert (handed[1]["t"], handed[1]["kind"]) == (2, "own")
    assert pf.block_stats[0][3] == 1400  # the bytes are counted whether or not they are traced


def test_the_encoded_bytes_are_counted_without_a_trace(prefetch, monkeypatch):  # noqa: F811
    pf = snap_prefetcher(prefetch, monkeypatch)
    with_grid(pf, ReportGrid, 1)
    read(pf, 1)
    assert pf.block_stats[0][3] == 700 and not pf._reports


def test_a_grid_that_cannot_report_leaves_the_bytes_and_chunks_null(prefetch, monkeypatch, rec):  # noqa: F811
    pf = snap_prefetcher(prefetch, monkeypatch)
    read(pf, 1)
    b = rec.of("block")[0]
    assert b["enc_bytes"] is None and b["chunks"] is None and b["missing"] is None


def test_a_block_read_in_a_pool_child_reports_its_bytes(prefetch, monkeypatch, rec):  # noqa: F811
    pf = snap_prefetcher(prefetch, monkeypatch)
    asked = []

    def pool_read(grid, origin, size, step, out, report=None):
        asked.append(grid.t)
        report.update({"chunks": 2, "missing": 0, "bytes": 55})
        m, _ = grid.read_ahead(origin, size, step, out=out)
        return m, True, None, 0.01, 0.0

    pf._decode = types.SimpleNamespace(ready=True, read=pool_read)
    read(pf, 1)
    b = rec.of("block")[0]
    assert asked == [1] and (b["enc_bytes"], b["chunks"], b["missing"]) == (55, 2, 0)
    assert b["read_ms"] == 10.0


def test_a_pool_that_cannot_serve_is_a_decode_fallback_and_the_read_goes_on(
    prefetch,
    monkeypatch,
    rec,  # noqa: F811
):
    pf = snap_prefetcher(prefetch, monkeypatch)

    def refuse(*a, **kw):
        raise prefetch.PoolUnavailable("/dev/shm is full")

    pf._decode = types.SimpleNamespace(ready=True, read=refuse)
    read(pf, 1)
    (fall,) = rec.of("decode_fallback")
    assert (fall["c"], fall["t"], fall["level"], fall["reason"]) == (0, 1, 0, "/dev/shm is full")
    assert rec.kinds() == ["decode_fallback", "block", "handed"]


def test_every_way_a_block_is_dropped_has_its_reason(prefetch, monkeypatch, rec):  # noqa: F811
    pf = snap_prefetcher(prefetch, monkeypatch)
    read(pf, 1)
    read(pf, 1)  # the key is in the cache already
    pf._wanted = [0, 1]
    read(pf, 3)  # not wanted any more
    with_grid(pf, EmptyGrid, 2)
    read(pf, 2)  # not written yet
    pf._wanted = [0, 1, 2, 3]
    with_grid(pf, BrokenGrid, 0)
    read(pf, 0)
    assert [(d["reason"], d["t"]) for d in rec.of("drop")] == [
        ("dup", 1),
        ("unwanted", 3),
        ("empty", 2),
        ("error", 0),
    ]
    assert [h["t"] for h in rec.of("handed")] == [1]
    assert [b["t"] for b in rec.of("block")] == [1, 1, 3, 2]  # an error has no timing


# -- evict ---------------------------------------------------------------------------------------------


def test_an_eviction_gives_an_event_with_its_cause(prefetch, rec):  # noqa: F811
    cache = cached(prefetch)
    cache.size = 2 * KB
    cache.reduce_use()
    (e,) = rec.of("evict")
    assert (e["c"], e["level"], e["cause"], e["bytes"]) == (0, 0, "reduce_use", KB)
    assert e["t"] == 3 and e["urgency"] == 3  # the farthest block (the score is the time point)
    assert cache.take_buffer((4, 16, 16), np.uint8, urgency=0) is not None
    assert [x["cause"] for x in rec.of("evict")] == ["reduce_use", "take_buffer"]
    cache.remove_key(next(iter(cache.data)))
    assert rec.of("evict")[-1]["cause"] == "other"


# -- hold ------------------------------------------------------------------------------------------------


def test_a_hold_episode_gives_one_event_when_the_wait_ends(rec):
    g = player.Gate(timeout_s=5)
    assert not g.allow(3, False, 10.0)
    g.hold("blocks")
    assert not g.allow(3, False, 10.5)
    g.hold("texture")
    assert rec.of("hold") == []  # still waiting
    assert g.allow(3, True, 12.0)
    (h,) = rec.of("hold")
    assert (h["t"], h["cause"], h["outcome"], h["ms"]) == (3, "texture", "allowed", 2000.0)
    assert h["since_ts"] == pytest.approx(rec.ts() - 2.0, abs=0.05)
    assert g.allow(4, True, 13.0) and len(rec.of("hold")) == 1  # nothing waited for: no episode


def test_a_timeout_and_a_change_of_target_end_an_episode_too(rec):
    g = player.Gate(timeout_s=5)
    g.allow(3, False, 0.0)
    g.hold("blocks")
    assert g.allow(3, False, 6.0)
    assert (rec.of("hold")[0]["outcome"], rec.of("hold")[0]["cause"]) == ("timeout", "blocks")
    g.allow(7, False, 7.0)
    g.allow(8, False, 8.0)
    h = rec.of("hold")[1]
    assert (h["t"], h["outcome"], h["cause"], h["ms"]) == (7, "retarget", "blocks", 1000.0)
    assert len(rec.of("hold")) == 2


def test_player_allows_gives_the_cause_the_prefetcher_named(rec):
    pf = GatePrefetcher(["s"], answer=False)
    pf._why = "texture"
    p = make_player([pf], ["s"])
    assert not player.player_allows(p, 5, now=0.0)
    pf.answer = True
    assert player.player_allows(p, 5, now=1.0)
    (h,) = rec.of("hold")
    assert (h["t"], h["cause"], h["outcome"]) == (5, "texture", "allowed")


# -- step, scrub, scrub choice ---------------------------------------------------------------------------


def test_a_scrub_gives_a_scrub_event_and_the_choice_it_made(rec):
    slider, pf, _ = setup(have={2, 4, 9})
    pf.trace_state = lambda t: (t in pf.have, False)
    change(slider, 6)
    (s,) = rec.of("scrub")
    assert s == {"t": 6, "from_t": 2, "source": "slider", "resident": False, "textured": False}
    (c,) = rec.of("scrub_choice")
    assert c == {"target": 6, "shown": 2, "choice": 4, "in_memory": [[2, 2], [4, 4], [9, 9]]}
    change(slider, 4)  # in memory: a scrub with nothing to choose
    assert rec.of("scrub")[1]["resident"] is True and len(rec.of("scrub_choice")) == 1
    change(slider, 7)  # not in memory: the choice is made again
    assert [c["target"] for c in rec.of("scrub_choice")] == [6, 7]


@pytest.fixture
def play_series(monkeypatch):
    """player.install on a stand-in for chimerax.map_series.play.Play_Series."""

    class Play_Series:
        def change_time(self, t):
            self.shown = t

        def next_time_cb(self, *a):
            return None

        def play(self, *a, **kw):
            return None

    play = types.ModuleType("chimerax.map_series.play")
    play.Play_Series = Play_Series
    pkg = types.ModuleType("chimerax.map_series")
    pkg.play = play
    top = types.ModuleType("chimerax")
    top.map_series = pkg
    for name, mod in (
        ("chimerax", top),
        ("chimerax.map_series", pkg),
        ("chimerax.map_series.play", play),
    ):
        monkeypatch.setitem(sys.modules, name, mod)
    monkeypatch.setattr(player, "_installed", False)
    player.install()
    return Play_Series


def test_a_step_the_gate_lets_through_gives_a_step_event_a_held_one_does_not(play_series, rec):
    series = [types.SimpleNamespace(last_shown_time=2)]
    pf = GatePrefetcher(series, answer=False)
    pf.trace_state = lambda t: (True, False)
    p = make_player([pf], series)
    ps = play_series()
    ps.session, ps.series, ps._ngff_stepping = p.session, series, True
    assert ps.change_time(3) is None and rec.of("step") == []  # held
    pf.answer = True
    ps.change_time(3)
    (s,) = rec.of("step")
    assert s == {"t": 3, "from_t": 2, "source": "player", "resident": True, "textured": False}
    assert [k for k in rec.kinds() if k != "step"] == ["hold"]  # the wait that this step ended


# -- prefetcher: replan, plan switch, install, stats, player ----------------------------------------------


def test_a_replan_gives_a_replan_event_and_a_switch_to_the_resident_plan(
    prefetch, monkeypatch, rec
):  # noqa: F811
    pf, sig = make_planner(prefetch, monkeypatch, capacity=81)
    pf._replan(sig)
    (r,) = rec.of("replan")
    assert (r["t"], r["dir"], r["reason"], r["capacity"]) == (50, pf._dir, "t", 81)
    assert r["shown"] == [[0, 0, [1, 1, 1]]] and r["limit_by"] == "cap" and r["avail"] is None
    assert rec.of("plan_switch") == [{"t": 50, "was": "wanted", "now": "resident", "capacity": 81}]
    pf._replan(sig)
    assert rec.of("replan")[1]["reason"] == "loop" and len(rec.of("plan_switch")) == 1
    pf._hint = 70
    pf._replan(sig)
    assert rec.of("replan")[2]["reason"] == "hint"
    pf._replan((51, sig[1]))
    assert rec.of("replan")[3]["reason"] == "t"


def test_an_install_gives_tex_install_with_whether_a_texture_was_built(prefetch):  # noqa: F811
    pf = prefetch.Prefetcher.__new__(prefetch.Prefetcher)
    pf.built = 0
    results = iter([True, False])

    def body(c, t, block, texture):
        if next(results):
            pf.built += 1

    pf._install_texture = body
    r = Rec()
    trace.active = r
    try:
        pf._install(1, 7, "block", "texture")
        pf._install(0, 8, "block", "texture")
    finally:
        trace.active = None
    got = r.of("tex_install")
    assert [(e["c"], e["t"], e["ok"]) for e in got] == [(1, 7, True), (0, 8, False)]
    assert all(e["ms"] >= 0 for e in got)


def test_stats_now_records_a_wait_or_an_estimate(prefetch, monkeypatch, rec):  # noqa: F811
    pf = prefetch.Prefetcher.__new__(prefetch.Prefetcher)
    pf._stats, pf._stats_pending = {}, {}
    monkeypatch.setattr(prefetch, "make_stats", lambda m, approx=False: "estimate")
    assert pf.stats_now(np.zeros(8, np.uint8)) == "estimate"
    assert rec.of("stats_now") == [{"wait_ms": 0.0, "approx": True}]


def test_the_first_step_of_a_player_gives_a_player_start(prefetch, rec):  # noqa: F811
    pf = prefetch.Prefetcher.__new__(prefetch.Prefetcher)
    pf.player_stepped()
    pf.player_stepped()  # already running
    assert rec.of("player") == [{"state": "start", "loop": None}]


# -- grid and render ---------------------------------------------------------------------------------------


def test_a_sync_read_gives_a_sync_read_event(grid, rec):  # noqa: F811
    m = grid.read_matrix(*BLOCK, None)
    (e,) = rec.of("sync_read")
    assert (e["c"], e["t"], e["level"], e["main"]) == (0, 0, 0, True)
    assert e["size"] == [37, 40, 13] and e["step"] == [1, 1, 1]
    assert e["dec_bytes"] == m.nbytes and e["ms"] > 0


def test_a_sync_read_that_fails_is_recorded_with_no_bytes(grid, monkeypatch, rec):  # noqa: F811
    monkeypatch.setattr(grid.image, "read_block", lambda *a, **k: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        grid.read_matrix(*BLOCK, None)
    assert rec.of("sync_read")[0]["dec_bytes"] is None


def test_the_stock_fill_gives_a_tex_fill_event_and_an_offered_texture_does_not(
    planes, monkeypatch, rec
):  # noqa: F811
    monkeypatch.setattr(render, "upload_now", lambda p, m: False)
    monkeypatch.setattr(render, "take_offered", lambda p, m: False)
    one = planes()
    one._image_render = types.SimpleNamespace(_data=types.SimpleNamespace(grid_id="L0 t=3 c=1"))
    one._fill_textures()
    (e,) = rec.of("tex_fill")
    assert e["name"] == "L0 t=3 c=1" and e["ms"] >= 0
    monkeypatch.setattr(render, "take_offered", lambda p, m: True)
    one._fill_textures()
    assert len(rec.of("tex_fill")) == 1


# -- negative control: with the trace off the hooks record nothing -----------------------------------------


def test_with_the_trace_off_nothing_is_recorded(prefetch, monkeypatch, planes, grid):  # noqa: F811
    ghost = Rec()  # made, but not installed: `active` stays None
    assert trace.active is None
    pf = snap_prefetcher(prefetch, monkeypatch)
    with_grid(pf, ReportGrid, 1)
    with_grid(pf, EmptyGrid, 2)
    read(pf, 1)
    read(pf, 1)
    read(pf, 2)
    cache = cached(prefetch)
    cache.size = 2 * KB
    cache.reduce_use()
    g = player.Gate(timeout_s=5)
    g.allow(3, False, 0.0)
    g.allow(3, True, 1.0)
    slider, spf, _ = setup(have={2, 4})
    change(slider, 6)
    grid.read_matrix(*BLOCK, None)
    pf2, sig = make_planner(prefetch, monkeypatch, capacity=81)
    pf2._replan(sig)
    assert (
        ghost.events == [] and pf.reads == 1 and pf.block_stats[0][3] == 1400
    )  # both reads of t=1
    assert cache.evict_n == 1 and g.holds == {"blocks": 0, "texture": 0}


def test_a_tracer_that_raises_does_not_break_the_read(prefetch, monkeypatch):  # noqa: F811
    class Broken(Rec):
        def event(self, kind, /, **fields):
            raise RuntimeError("full")

    pf = snap_prefetcher(prefetch, monkeypatch)
    trace.active = Broken()
    try:
        read(pf, 1)
    finally:
        trace.active = None
    assert pf.reads == 1 and 1 in {k[0].t for k in pf.cache.data}
