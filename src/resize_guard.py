"""resize_guard: free the textures of every prefetcher of a session just before a window resize.

ChimeraX moves the GPU textures when the drawable changes size, which freezes the window for
seconds when many time points hold a texture; releasing them first (Prefetcher.release_for_resize)
makes that move cheap. One Guard per session calls every live prefetcher when a hook fires.
CHIMERAX_NGFF_RESIZE_GUARD=0 turns it off. Hooks: see Guard.install."""

import os
import weakref
from types import SimpleNamespace

ENV = "CHIMERAX_NGFF_RESIZE_GUARD"


def enabled():
    return os.environ.get(ENV) != "0"


class Guard:
    """One per session (session._ngff_resize_guard): the live prefetchers and the installed
    hooks."""

    def __init__(self, session):
        self.session = session
        self.prefetchers = weakref.WeakSet()
        self.hooks = {}  # name -> the installed object
        self.installed = False
        self._warned = False

    def fire(self, source, size=None):
        """Release the textures of every live prefetcher; a failure of one does not stop the
        rest."""
        for pf in list(self.prefetchers):
            if getattr(pf, "closed", False):
                continue
            try:
                pf.release_for_resize(source)
            except Exception:
                pass

    def live(self):
        return any(not getattr(pf, "closed", False) for pf in list(self.prefetchers))

    def install(self):
        """Install the hooks on the main window; False (and nothing installed) before it exists."""
        mw = getattr(self.session.ui, "main_window", None)
        if mw is None:
            if not self._warned:
                self._warned = True
                self.session.logger.info("NGFF: resize guard not installed: no main window yet")
            return False
        self.installed = True
        self._install_hooks(mw)
        return True

    def _install_hooks(self, mw):
        self._try("call", self._wrap_calls, mw)
        self._try("widget", self._install_filter, mw)
        self._try("native", self._install_native, mw)
        self._try("xpoll", self._install_xpoll, mw)

    def _wrap_calls(self, mw):
        """Wrap mw.resize / mw.setGeometry: a programmatic resize moves the textures inside the
        C++ call, before any Qt event, so the guard fires first. Returns the two original bound
        methods."""
        guard = self
        orig_resize, orig_geometry = mw.resize, mw.setGeometry

        def before(size):
            try:
                if size is not None and size != (mw.width(), mw.height()):
                    guard.fire("call", size)
            except Exception:
                pass

        def resize(*a, **kw):
            try:
                size = (a[0], a[1]) if len(a) == 2 else (a[0].width(), a[0].height())
            except Exception:
                size = None
            before(size)
            return orig_resize(*a, **kw)

        def setGeometry(*a, **kw):  # noqa: N802
            try:
                size = (a[2], a[3]) if len(a) == 4 else (a[0].width(), a[0].height())
            except Exception:
                size = None
            before(size)
            return orig_geometry(*a, **kw)

        mw.resize, mw.setGeometry = resize, setGeometry
        return orig_resize, orig_geometry

    def _install_filter(self, mw):
        """Widget Resize filter on the main window and the graphics container: resizes made
        inside Qt (docking a tool). Returns the filter object (kept referenced in self.hooks)."""
        from Qt.QtCore import QEvent, QObject

        guard = self

        class _ResizeFilter(QObject):
            def eventFilter(self, obj, ev):  # noqa: N802
                try:
                    if ev.type() == QEvent.Type.Resize and ev.size() != ev.oldSize():
                        guard.fire("widget", (ev.size().width(), ev.size().height()))
                except Exception:
                    pass
                return False  # the event goes on

        flt = _ResizeFilter()
        gw = getattr(mw, "graphics_window", None)
        for o in (mw, getattr(gw, "widget", None)):
            if o is not None:
                o.installEventFilter(flt)
        return flt

    def _install_native(self, mw):
        """X11 only: a native event filter that fires on an xcb ConfigureNotify with a new size
        for the main window or the GL window (a window-manager resize: the X server resizes, the
        app learns from the event). It only reads the event. Returns the filter (kept referenced
        in self.hooks), or None when the platform is not xcb."""
        import ctypes

        from Qt.QtCore import QAbstractNativeEventFilter
        from Qt.QtGui import QGuiApplication
        from Qt.QtWidgets import QApplication

        if QGuiApplication.platformName() != "xcb":
            return None
        guard = self
        gw = getattr(mw, "graphics_window", None)
        ids = {int(mw.winId())}
        last = {int(mw.winId()): (mw.width(), mw.height())}
        if gw is not None:
            ids.add(int(gw.winId()))
            sz = gw.widget.size()
            last[int(gw.winId())] = (sz.width(), sz.height())

        class _Native(QAbstractNativeEventFilter):
            def nativeEventFilter(self, event_type, message):  # noqa: N802
                try:
                    if bytes(event_type) != b"xcb_generic_event_t":
                        return False, 0
                    addr = int(message)
                    if not addr or ctypes.c_uint8.from_address(addr).value & 0x7F != 22:
                        return False, 0  # not XCB_CONFIGURE_NOTIFY
                    # xcb_configure_notify_event_t: u8 response_type, u8 pad0, u16 sequence,
                    # u32 event, u32 window, u32 above_sibling, i16 x, i16 y, u16 width,
                    # u16 height
                    window = ctypes.c_uint32.from_address(addr + 8).value
                    size = (
                        ctypes.c_uint16.from_address(addr + 20).value,
                        ctypes.c_uint16.from_address(addr + 22).value,
                    )
                    if window in ids and last.get(window) != size:
                        last[window] = size
                        guard.fire("native", size)
                except Exception:
                    pass
                return False, 0  # the event goes on

        flt = _Native()
        QApplication.instance().installNativeEventFilter(flt)
        return flt

    def _install_xpoll(self, mw):
        """X11 only: before every frame ("new frame" fires before the draw) ask the X server for
        the main window's size on a private xcb connection and fire when it changed (a draw that
        comes before the window-manager's resize event reaches the app). Only reads X state.
        Returns the two trigger handlers (kept referenced in self.hooks), or None when the
        platform is not xcb."""
        from Qt.QtGui import QGuiApplication

        if QGuiApplication.platformName() != "xcb":
            return None
        x = _load_xcb()
        conn = x.connect()
        if conn is None:
            raise RuntimeError("no X connection")
        guard = self
        window = int(mw.winId())
        last = [(mw.width(), mw.height())]

        def new_frame(trigger_name=None, data=None):
            try:
                if not guard.live():
                    return
                size = x.geometry(conn, window)
                if size is not None and size != last[0]:
                    last[0] = size
                    guard.fire("xpoll", size)
            except Exception:
                pass

        def app_quit(trigger_name=None, data=None):
            guard.close_x11()

        triggers = self.session.triggers
        handlers = (
            triggers.add_handler("new frame", new_frame),
            triggers.add_handler("app quit", app_quit),
        )
        self._x11 = (x, conn, handlers)
        return handlers

    def close_x11(self):
        """Remove the poll's trigger handlers and the native filter, close the private X connection.
        Idempotent; never raises."""
        state, self._x11 = getattr(self, "_x11", None), None
        if state is None:
            return
        x, conn, handlers = state
        for h in handlers:
            try:
                self.session.triggers.remove_handler(h)
            except Exception:
                pass
        try:
            flt = self.hooks.get("native")
            if flt is not None:
                from Qt.QtWidgets import QApplication

                QApplication.instance().removeNativeEventFilter(flt)
        except Exception:
            pass
        try:
            x.disconnect(conn)
        except Exception:
            pass

    def _try(self, name, fn, *args):
        try:
            self.hooks[name] = fn(*args)
        except Exception as e:
            self.session.logger.info(f"NGFF: resize guard hook {name} not installed: {e!r}")


def _load_xcb():
    """libxcb through ctypes: connect() -> conn | None, geometry(conn, window) -> (w, h) | None,
    disconnect(conn). A private connection, so Qt's is not touched, and no Xlib: a process-global X
    error handler is never installed (errors come back as values from the reply call)."""
    import ctypes
    import ctypes.util

    xcb = ctypes.CDLL("libxcb.so.1")
    libc = ctypes.CDLL(ctypes.util.find_library("c") or "libc.so.6")

    class Cookie(ctypes.Structure):
        _fields_ = [("sequence", ctypes.c_uint)]

    xcb.xcb_connect.restype = ctypes.c_void_p
    xcb.xcb_connect.argtypes = [ctypes.c_char_p, ctypes.c_void_p]
    xcb.xcb_connection_has_error.argtypes = [ctypes.c_void_p]
    xcb.xcb_disconnect.restype = None
    xcb.xcb_disconnect.argtypes = [ctypes.c_void_p]
    xcb.xcb_get_geometry.restype = Cookie
    xcb.xcb_get_geometry.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    xcb.xcb_get_geometry_reply.restype = ctypes.c_void_p
    xcb.xcb_get_geometry_reply.argtypes = [ctypes.c_void_p, Cookie, ctypes.c_void_p]
    libc.free.restype = None
    libc.free.argtypes = [ctypes.c_void_p]

    def connect():
        conn = xcb.xcb_connect(None, None)
        if not conn:
            return None
        if xcb.xcb_connection_has_error(conn):
            xcb.xcb_disconnect(conn)
            return None
        return conn

    def geometry(conn, window):
        cookie = xcb.xcb_get_geometry(conn, window)
        err = ctypes.c_void_p()
        reply = xcb.xcb_get_geometry_reply(conn, cookie, ctypes.byref(err))
        if err.value:
            libc.free(err.value)
        if not reply:
            return None
        try:
            # xcb_get_geometry_reply_t: u8 response_type, u8 depth, u16 sequence, u32 length,
            # u32 root, i16 x, i16 y, u16 width, u16 height, ...
            return (
                ctypes.c_uint16.from_address(reply + 16).value,
                ctypes.c_uint16.from_address(reply + 18).value,
            )
        finally:
            libc.free(reply)

    return SimpleNamespace(connect=connect, geometry=geometry, disconnect=xcb.xcb_disconnect)


def register(session, pf):
    if not enabled() or not getattr(session.ui, "is_gui", False):
        return
    guard = getattr(session, "_ngff_resize_guard", None)
    if guard is None:
        guard = session._ngff_resize_guard = Guard(session)
    if not guard.installed:
        guard.install()
    guard.prefetchers.add(pf)


def unregister(session, pf):
    guard = getattr(session, "_ngff_resize_guard", None)
    if guard is not None:
        guard.prefetchers.discard(pf)
