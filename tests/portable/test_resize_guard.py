"""resize_guard: one Guard per session, calling release_for_resize on every live prefetcher."""

import sys
import types
from types import SimpleNamespace

import pytest


@pytest.fixture
def rg(monkeypatch):
    monkeypatch.delenv("CHIMERAX_NGFF_RESIZE_GUARD", raising=False)
    import cxngff.resize_guard as mod

    return mod


class Log:
    def __init__(self):
        self.lines = []

    def info(self, msg):
        self.lines.append(msg)


_MAIN_WINDOW = object()


def make_session(is_gui=True, main_window=_MAIN_WINDOW):
    ui = SimpleNamespace(is_gui=is_gui, main_window=main_window)
    return SimpleNamespace(ui=ui, logger=Log())


class PF:
    def __init__(self, fail=False, closed=False):
        self.calls, self.fail, self.closed = [], fail, closed

    def release_for_resize(self, source="resize"):
        self.calls.append(source)
        if self.fail:
            raise RuntimeError("boom")


def test_env_off_makes_no_guard(rg, monkeypatch):
    monkeypatch.setenv(rg.ENV, "0")
    s = make_session()
    rg.register(s, PF())
    assert not hasattr(s, "_ngff_resize_guard")
    assert not rg.enabled()


def test_env_other_values_stay_on(rg, monkeypatch):
    monkeypatch.setenv(rg.ENV, "1")
    assert rg.enabled()


def test_not_gui_makes_no_guard(rg):
    s = make_session(is_gui=False)
    rg.register(s, PF())
    assert not hasattr(s, "_ngff_resize_guard")


def test_two_prefetchers_one_guard_installed_once(rg, monkeypatch):
    installs = []
    monkeypatch.setattr(rg.Guard, "_install_hooks", lambda self, mw: installs.append(mw))
    s = make_session()
    a, b = PF(), PF()
    rg.register(s, a)
    rg.register(s, b)
    g = s._ngff_resize_guard
    assert len(installs) == 1 and g.installed
    g.fire("x")
    assert a.calls == ["x"] and b.calls == ["x"]


def test_fire_skips_closed_and_survives_exception(rg):
    s = make_session()
    bad, good, shut = PF(fail=True), PF(), PF(closed=True)
    for pf in (bad, good, shut):
        rg.register(s, pf)
    s._ngff_resize_guard.fire("y", size=(1, 2))
    assert bad.calls == ["y"] and good.calls == ["y"] and shut.calls == []


def test_no_main_window_logs_once_and_installs_later(rg):
    s = make_session(main_window=None)
    rg.register(s, PF())
    rg.register(s, PF())
    g = s._ngff_resize_guard
    assert not g.installed
    assert s.logger.lines == ["NGFF: resize guard not installed: no main window yet"]
    s.ui.main_window = object()
    rg.register(s, PF())
    assert g.installed


def test_unregister_stops_calls(rg):
    s = make_session()
    a, b = PF(), PF()
    rg.register(s, a)
    rg.register(s, b)
    rg.unregister(s, a)
    s._ngff_resize_guard.fire("z")
    assert a.calls == [] and b.calls == ["z"]
    rg.unregister(make_session(), a)  # no guard: no error


def test_live(rg):
    s = make_session()
    a = PF()
    rg.register(s, a)
    g = s._ngff_resize_guard
    assert g.live()
    a.closed = True
    assert not g.live()
    rg.unregister(s, a)
    assert not g.live()


def test_try_stores_result_logs_and_continues(rg):
    g = rg.Guard(make_session())
    g._try("ok", lambda a, b: a + b, 1, 2)

    def bad():
        raise ValueError("nope")

    g._try("bad", bad)
    g._try("after", lambda: "fine")
    assert g.hooks == {"ok": 3, "after": "fine"}
    assert g.session.logger.lines == [
        "NGFF: resize guard hook bad not installed: ValueError('nope')"
    ]


def test_prefetcher_close_unregisters(monkeypatch):
    for name in ("chimerax", "chimerax.map_data", "chimerax.map_data.datacache"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    sys.modules["chimerax.map_data.datacache"].Data_Cache = type("Data_Cache", (), {})
    monkeypatch.delitem(sys.modules, "cxngff.prefetch", raising=False)
    import cxngff.prefetch as prefetch

    try:
        calls = []
        monkeypatch.setattr(
            prefetch.resize_guard, "unregister", lambda s, pf: calls.append((s, pf))
        )
        pf = prefetch.Prefetcher.__new__(prefetch.Prefetcher)
        pf.closed = False
        pf._frame_handler = pf._close_handler = pf._quit_handler = None
        pf.session = SimpleNamespace(triggers=SimpleNamespace(remove_handler=lambda h: None))
        pf._inflight = {}
        pf._pool = SimpleNamespace(shutdown=lambda wait=False: None)
        pf._decode = None
        pf._stats_pool = None
        pf._stats_pending = set()
        pf.cache = SimpleNamespace(data={}, groups={}, used=0, spare=set(), spare_bytes=0)
        pf._outs, pf._stats = {}, {}
        pf._uploader = None
        pf.close()
        assert calls == [(pf.session, pf)]
    finally:
        sys.modules.pop("cxngff.prefetch", None)


# --- Qt hooks (T14) ---


class FakeMW:
    def __init__(self, order, w=800, h=600, with_gw=True):
        self.order, self._w, self._h = order, w, h
        self.filters, self.resize_calls, self.geometry_calls = [], [], []
        if with_gw:
            self.graphics_window = SimpleNamespace(widget=FakeWidget())

    def width(self):
        return self._w

    def height(self):
        return self._h

    def resize(self, *a):
        self.order.append("orig")
        self.resize_calls.append(a)
        return "resize-ret"

    def setGeometry(self, *a):  # noqa: N802
        self.order.append("orig")
        self.geometry_calls.append(a)
        return "geom-ret"

    def installEventFilter(self, f):  # noqa: N802
        self.filters.append(f)


class FakeWidget:
    def __init__(self):
        self.filters = []

    def installEventFilter(self, f):  # noqa: N802
        self.filters.append(f)


class Sz:
    def __init__(self, w, h):
        self.w, self.h = w, h

    def width(self):
        return self.w

    def height(self):
        return self.h

    def __eq__(self, other):
        return (self.w, self.h) == (other.w, other.h)


class FakeEv:
    def __init__(self, typ, size, old):
        self._t, self._s, self._o = typ, size, old

    def type(self):
        return self._t

    def size(self):
        return self._s

    def oldSize(self):  # noqa: N802
        return self._o


@pytest.fixture
def fakeqt(monkeypatch):
    class Type:
        Resize = "Resize"
        Other = "Other"

    qtcore = types.ModuleType("Qt.QtCore")
    qtcore.QObject = type("QObject", (), {})
    qtcore.QEvent = SimpleNamespace(Type=Type)
    qt = types.ModuleType("Qt")
    qt.QtCore = qtcore
    monkeypatch.setitem(sys.modules, "Qt", qt)
    monkeypatch.setitem(sys.modules, "Qt.QtCore", qtcore)
    return qtcore


def wrapped(rg, **kw):
    order = []
    mw = FakeMW(order, **kw)
    g = rg.Guard(make_session(main_window=mw))
    pf = PF()
    pf.release_for_resize = lambda source="resize": (
        order.append(f"fire:{source}"),
        pf.calls.append(source),
    )[0]
    g.prefetchers.add(pf)
    g._install_hooks(mw)
    return g, mw, pf, order


def test_resize_fires_before_original_and_passes_through(rg, fakeqt):
    g, mw, pf, order = wrapped(rg)
    assert mw.resize(840, 640) == "resize-ret"
    assert order == ["fire:call", "orig"]
    assert mw.resize_calls == [(840, 640)]
    assert len(g.hooks["call"]) == 2


def test_resize_same_size_does_not_fire(rg, fakeqt):
    g, mw, pf, order = wrapped(rg)
    assert mw.resize(800, 600) == "resize-ret"
    assert order == ["orig"] and pf.calls == []


def test_resize_size_object_form(rg, fakeqt):
    g, mw, pf, order = wrapped(rg)
    mw.resize(Sz(900, 700))
    assert order == ["fire:call", "orig"]
    order.clear()
    mw.resize(Sz(800, 600))
    assert order == ["orig"]


def test_setgeometry_forms(rg, fakeqt):
    g, mw, pf, order = wrapped(rg)
    assert mw.setGeometry(0, 0, 900, 700) == "geom-ret"
    assert order == ["fire:call", "orig"]
    order.clear()
    rect = Sz(1000, 800)
    assert mw.setGeometry(rect) == "geom-ret"
    assert order == ["fire:call", "orig"]
    assert mw.geometry_calls == [(0, 0, 900, 700), (rect,)]
    order.clear()
    mw.setGeometry(5, 5, 800, 600)
    assert order == ["orig"]


def test_size_computation_error_still_calls_original(rg, fakeqt):
    g, mw, pf, order = wrapped(rg)
    assert mw.resize("junk") == "resize-ret"
    assert mw.setGeometry() == "geom-ret"
    assert order == ["orig", "orig"] and pf.calls == []


def test_fire_error_still_calls_original(rg, fakeqt):
    g, mw, pf, order = wrapped(rg)
    g.fire = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom"))
    assert mw.resize(900, 700) == "resize-ret"
    assert order == ["orig"]


def test_widget_filter_fires_on_size_change_only(rg, fakeqt):
    g, mw, pf, order = wrapped(rg)
    flt = g.hooks["widget"]
    R = fakeqt.QEvent.Type.Resize
    assert flt.eventFilter(mw, FakeEv(R, Sz(900, 700), Sz(800, 600))) is False
    assert pf.calls == ["widget"]
    assert flt.eventFilter(mw, FakeEv(R, Sz(900, 700), Sz(900, 700))) is False
    assert flt.eventFilter(mw, FakeEv("Other", Sz(1, 1), Sz(2, 2))) is False
    assert pf.calls == ["widget"]


def test_widget_filter_swallows_fire_error(rg, fakeqt):
    g, mw, pf, order = wrapped(rg)
    g.fire = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom"))
    R = fakeqt.QEvent.Type.Resize
    assert g.hooks["widget"].eventFilter(mw, FakeEv(R, Sz(9, 9), Sz(1, 1))) is False


def test_widget_filter_installed_on_both(rg, fakeqt):
    g, mw, pf, order = wrapped(rg)
    flt = g.hooks["widget"]
    assert mw.filters == [flt] and mw.graphics_window.widget.filters == [flt]


def test_widget_filter_without_graphics_window(rg, fakeqt):
    g, mw, pf, order = wrapped(rg, with_gw=False)
    assert mw.filters == [g.hooks["widget"]]


def test_qt_import_failure_keeps_call_hook(rg, monkeypatch):
    monkeypatch.setitem(sys.modules, "Qt", None)
    monkeypatch.setitem(sys.modules, "Qt.QtCore", None)
    order = []
    mw = FakeMW(order)
    s = make_session(main_window=mw)
    g = rg.Guard(s)
    g._install_hooks(mw)
    assert "call" in g.hooks and "widget" not in g.hooks
    assert "call" in g.hooks and "native" not in g.hooks and "xpoll" not in g.hooks
    # one log line per hook that needs Qt (widget, native, xpoll)
    assert len(s.logger.lines) == 3 and "hook widget not installed" in s.logger.lines[0]
    assert "hook native not installed" in s.logger.lines[1]
    assert "hook xpoll not installed" in s.logger.lines[2]


# --- native xcb filter (T13) ---


class NMW:
    """Main window with X ids: main 101, GL window 202."""

    def __init__(self, with_gw=True):
        self.graphics_window = (
            SimpleNamespace(winId=lambda: 202, widget=SimpleNamespace(size=lambda: Sz(640, 480)))
            if with_gw
            else None
        )

    def winId(self):  # noqa: N802
        return 101

    def width(self):
        return 800

    def height(self):
        return 600


@pytest.fixture
def fakenative(monkeypatch):
    state = SimpleNamespace(platform="xcb", installed=[], removed=[])
    qtcore = types.ModuleType("Qt.QtCore")
    qtcore.QAbstractNativeEventFilter = type("QAbstractNativeEventFilter", (), {})
    qtgui = types.ModuleType("Qt.QtGui")
    qtgui.QGuiApplication = SimpleNamespace(platformName=lambda: state.platform)
    qtwidgets = types.ModuleType("Qt.QtWidgets")
    qtwidgets.QApplication = SimpleNamespace(
        instance=lambda: SimpleNamespace(
            installNativeEventFilter=state.installed.append,
            removeNativeEventFilter=state.removed.append,
        )
    )
    qt = types.ModuleType("Qt")
    qt.QtCore, qt.QtGui, qt.QtWidgets = qtcore, qtgui, qtwidgets
    for name, m in (
        ("Qt", qt),
        ("Qt.QtCore", qtcore),
        ("Qt.QtGui", qtgui),
        ("Qt.QtWidgets", qtwidgets),
    ):
        monkeypatch.setitem(sys.modules, name, m)
    return state


def native_guard(rg, mw=None):
    mw = mw or NMW()
    g = rg.Guard(make_session(main_window=mw))
    fired = []
    g.fire = lambda source, size=None: fired.append((source, size))
    return g, mw, fired


def configure(window=101, w=900, h=700, rtype=22):
    """A 32-byte xcb_configure_notify_event_t; returns (buffer, address)."""
    import ctypes

    buf = ctypes.create_string_buffer(32)
    ctypes.c_uint8.from_address(ctypes.addressof(buf)).value = rtype
    ctypes.c_uint32.from_address(ctypes.addressof(buf) + 8).value = window
    ctypes.c_uint16.from_address(ctypes.addressof(buf) + 20).value = w
    ctypes.c_uint16.from_address(ctypes.addressof(buf) + 22).value = h
    return buf, ctypes.addressof(buf)


EV = b"xcb_generic_event_t"


def test_native_not_xcb_is_not_installed_and_silent(rg, fakenative):
    fakenative.platform = "wayland"
    g, mw, fired = native_guard(rg)
    g._try("native", g._install_native, mw)
    assert g.hooks == {"native": None} and fakenative.installed == []
    assert g.session.logger.lines == []


def test_native_main_new_size_fires_once(rg, fakenative):
    g, mw, fired = native_guard(rg)
    g._try("native", g._install_native, mw)
    flt = g.hooks["native"]
    assert fakenative.installed == [flt]
    buf, addr = configure(101, 900, 700)
    assert flt.nativeEventFilter(EV, addr) == (False, 0)
    assert fired == [("native", (900, 700))]
    assert flt.nativeEventFilter(EV, addr) == (False, 0)
    assert fired == [("native", (900, 700))]


def test_native_initial_size_is_not_new(rg, fakenative):
    g, mw, fired = native_guard(rg)
    flt = g._install_native(mw)
    buf, addr = configure(101, 800, 600)
    flt.nativeEventFilter(EV, addr)
    buf, addr = configure(202, 640, 480)
    flt.nativeEventFilter(EV, addr)
    assert fired == []


def test_native_gl_window_new_size_fires(rg, fakenative):
    g, mw, fired = native_guard(rg)
    flt = g._install_native(mw)
    buf, addr = configure(202, 700, 500)
    assert flt.nativeEventFilter(EV, addr) == (False, 0)
    assert fired == [("native", (700, 500))]


def test_native_without_graphics_window(rg, fakenative):
    g, mw, fired = native_guard(rg, NMW(with_gw=False))
    flt = g._install_native(mw)
    buf, addr = configure(202, 700, 500)
    flt.nativeEventFilter(EV, addr)
    assert fired == []


def test_native_ignored_events(rg, fakenative):
    g, mw, fired = native_guard(rg)
    flt = g._install_native(mw)
    buf, addr = configure(999, 900, 700)  # another window
    assert flt.nativeEventFilter(EV, addr) == (False, 0)
    buf2, addr2 = configure(101, 900, 700, rtype=12)  # another response type
    assert flt.nativeEventFilter(EV, addr2) == (False, 0)
    buf3, addr3 = configure(
        101, 900, 700, rtype=22 | 0x80
    )  # send_event bit is masked: still a ConfigureNotify
    buf4, addr4 = configure(101, 900, 700)
    assert flt.nativeEventFilter(b"windows_generic_MSG", addr4) == (False, 0)  # another event type
    assert flt.nativeEventFilter(EV, 0) == (False, 0)  # zero message
    assert fired == []
    assert flt.nativeEventFilter(EV, addr3) == (False, 0)
    assert fired == [("native", (900, 700))]


def test_native_fire_error_still_returns_false_0(rg, fakenative):
    g, mw, fired = native_guard(rg)
    flt = g._install_native(mw)
    g.fire = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom"))
    buf, addr = configure(101, 900, 700)
    assert flt.nativeEventFilter(EV, addr) == (False, 0)


def test_native_is_part_of_install_hooks(rg, fakenative, monkeypatch):
    monkeypatch.setattr(
        rg, "_load_xcb", lambda: FakeX(conn=None)
    )  # the real libxcb is never loaded
    g = rg.Guard(make_session(main_window=NMW()))
    g._install_hooks(NMW())
    assert g.hooks["native"] is not None and len(fakenative.installed) == 1


# --- per-frame X geometry poll (T15) ---


class FakeX:
    """Stands in for _load_xcb(): geometry answers come from a list (an Exception in it is
    raised)."""

    def __init__(self, conn="conn", sizes=()):
        self.conn, self.sizes = conn, list(sizes)
        self.geometry_calls, self.disconnected = [], []

    def connect(self):
        return self.conn

    def geometry(self, conn, window):
        self.geometry_calls.append((conn, window))
        r = self.sizes.pop(0)
        if isinstance(r, Exception):
            raise r
        return r

    def disconnect(self, conn):
        self.disconnected.append(conn)


class FakeTriggers:
    def __init__(self):
        self.added, self.removed = [], []

    def add_handler(self, name, fn):
        h = (name, fn)
        self.added.append(h)
        return h

    def remove_handler(self, h):
        self.removed.append(h)

    def run(self, name):
        for n, fn in list(self.added):
            if n == name and (n, fn) not in self.removed:
                fn(name, None)


def xpoll_guard(rg, monkeypatch, x, live=True):
    monkeypatch.setattr(rg, "_load_xcb", lambda: x)
    s = make_session(main_window=NMW())
    s.triggers = FakeTriggers()
    g = rg.Guard(s)
    fired = []
    g.fire = lambda source, size=None: fired.append((source, size))
    if live:
        g._pf = PF()  # the prefetchers set is weak: keep it alive
        g.prefetchers.add(g._pf)
    return g, s, fired


def test_xpoll_not_xcb_is_not_installed_and_silent(rg, fakenative, monkeypatch):
    fakenative.platform = "wayland"
    x = FakeX()
    g, s, fired = xpoll_guard(rg, monkeypatch, x)
    g._try("xpoll", g._install_xpoll, g.session.ui.main_window)
    assert g.hooks == {"xpoll": None} and s.triggers.added == [] and s.logger.lines == []


def test_xpoll_fires_once_on_changed_size(rg, fakenative, monkeypatch):
    x = FakeX(sizes=[(800, 600), (800, 600), (900, 700)])
    g, s, fired = xpoll_guard(rg, monkeypatch, x)
    g._try("xpoll", g._install_xpoll, g.session.ui.main_window)
    assert [n for n, _ in s.triggers.added] == ["new frame", "app quit"]
    assert g.hooks["xpoll"] == tuple(s.triggers.added)
    for _ in range(3):
        s.triggers.run("new frame")
    assert fired == [("xpoll", (900, 700))]
    assert x.geometry_calls == [("conn", 101)] * 3


def test_xpoll_without_live_prefetcher_does_not_poll(rg, fakenative, monkeypatch):
    x = FakeX(sizes=[(900, 700)])
    g, s, fired = xpoll_guard(rg, monkeypatch, x, live=False)
    g._install_xpoll(g.session.ui.main_window)
    s.triggers.run("new frame")
    assert x.geometry_calls == [] and fired == []


def test_xpoll_no_connection_logs_once_and_installs_nothing(rg, fakenative, monkeypatch):
    g, s, fired = xpoll_guard(rg, monkeypatch, FakeX(conn=None))
    g._try("xpoll", g._install_xpoll, g.session.ui.main_window)
    assert g.hooks == {} and s.triggers.added == []
    assert len(s.logger.lines) == 1 and "hook xpoll not installed" in s.logger.lines[0]
    assert "no X connection" in s.logger.lines[0]


def test_xpoll_geometry_error_does_not_escape(rg, fakenative, monkeypatch):
    x = FakeX(sizes=[RuntimeError("boom"), None, (900, 700)])
    g, s, fired = xpoll_guard(rg, monkeypatch, x)
    g._install_xpoll(g.session.ui.main_window)
    for _ in range(3):
        s.triggers.run("new frame")  # no exception; None is no change
    assert fired == [("xpoll", (900, 700))]


def test_close_x11_removes_everything_once(rg, fakenative, monkeypatch):
    x = FakeX()
    g, s, fired = xpoll_guard(rg, monkeypatch, x)
    g._try("native", g._install_native, g.session.ui.main_window)
    g._try("xpoll", g._install_xpoll, g.session.ui.main_window)
    flt = g.hooks["native"]
    g.close_x11()
    assert s.triggers.removed == list(s.triggers.added)
    assert fakenative.removed == [flt]
    assert x.disconnected == ["conn"]
    g.close_x11()
    assert (
        len(s.triggers.removed) == 2 and fakenative.removed == [flt] and x.disconnected == ["conn"]
    )


def test_app_quit_closes_x11(rg, fakenative, monkeypatch):
    x = FakeX()
    g, s, fired = xpoll_guard(rg, monkeypatch, x)
    g._install_xpoll(g.session.ui.main_window)
    s.triggers.run("app quit")
    assert x.disconnected == ["conn"] and len(s.triggers.removed) == 2


def test_close_x11_never_raises_and_works_before_install(rg):
    rg.Guard(make_session()).close_x11()
    x = FakeX()
    x.disconnect = lambda conn: (_ for _ in ()).throw(RuntimeError("boom"))
    g = rg.Guard(make_session())
    g.session.triggers = SimpleNamespace(
        remove_handler=lambda h: (_ for _ in ()).throw(RuntimeError("boom"))
    )
    g._x11 = (x, "conn", ("a", "b"))
    g.close_x11()
    assert g._x11 is None
