"""open command entry point for OME-Zarr stores."""

import os
import threading
import time

# Initial image levels: "auto" keeps ChimeraX's histogram-based levels, "omero" uses
# each channel's OMERO window as a linear ramp from start (dark) to end (full).
# This is an internal switch for comparing the two looks; the environment variable
# CHIMERAX_NGFF_LEVELS=auto|omero overrides it.
INITIAL_LEVELS = "auto"


def levels_mode():
    mode = os.environ.get("CHIMERAX_NGFF_LEVELS", "").strip().lower() or INITIAL_LEVELS
    return mode if mode in ("auto", "omero") else "auto"


def projection_mode():
    """"mip" (default) or "blend", from CHIMERAX_NGFF_PROJECTION."""
    mode = os.environ.get("CHIMERAX_NGFF_PROJECTION", "").strip().lower()
    return mode if mode in ("mip", "blend") else "mip"


def gpu_colormap():
    """Colour on the GPU unless CHIMERAX_NGFF_GPU_COLORMAP is 0/false/no/off."""
    value = os.environ.get("CHIMERAX_NGFF_GPU_COLORMAP", "").strip().lower()
    return value not in ("0", "false", "no", "off")


def display_bits():
    """8 (default) or 16 (values as stored), from CHIMERAX_NGFF_DISPLAY_BITS."""
    return 16 if os.environ.get("CHIMERAX_NGFF_DISPLAY_BITS", "").strip() == "16" else 8


def open_ngff(session, path, file_name, series=None, bits=None, homeview=None, align=None):
    """Open an OME-Zarr store (a local folder or an s3:// URL) as volumes; returns (models,
    status message).

    Unsigned 16-bit data is shown as 8-bit (value >> a per-channel shift) unless bits=16 (or
    CHIMERAX_NGFF_DISPLAY_BITS=16): half the memory and half the bytes to the GPU, so twice
    as many time points stay resident. The camera starts at the lab's home view (the one napari
    opens with; see homeview.py) unless homeview=false or CHIMERAX_NGFF_HOME_VIEW=0. A channel alignment saved
    beside the store by opym (see alignment.py) moves the channels it lists, unless align=false or
    CHIMERAX_NGFF_ALIGN=0 (local stores only: over S3 the sidecar is not read). An S3 store is
    also mirrored to the lab's shared scratch cache in the background when that is usable
    (see cache.py; one log line says why when it is not).
    """
    from chimerax.core.errors import UserError

    from . import storage
    from .grid import image_grids, show_full_region
    from .ngff import NGFFError, open_image
    from .storage import StorageError
    from .store import ZarrError, no_hugepage_stalls

    no_hugepage_stalls()
    from .render import install as install_direct_upload
    install_direct_upload()
    from .player import install as install_player_gate
    try:
        install_player_gate()
    except Exception as e:  # the player then reads on the main thread, as ChimeraX does
        session.logger.warning(f"NGFF: the player is not held for reads: {e!r}")
    if bits not in (None, 8, 16):
        raise UserError(f"bits must be 8 or 16, not {bits}")
    remote = storage.is_url(path)
    try:
        path = storage.normalize(path) if remote else (path.rstrip("/") or "/")
        image = open_image(path, series=series)
        from . import alignment
        if remote:  # opym reads the sidecar from a local folder only
            align_note = ("channel alignment sidecar is not read for S3 stores"
                          if alignment.enabled(align) else None)
        else:
            align_note = alignment.safe_apply_to_image(image, path, alignment.enabled(align))
        grids, warnings = image_grids(image, levels=levels_mode(), projection=projection_mode(),
                                      gpu_colormap=gpu_colormap(), bits=bits or display_bits())
    except (NGFFError, ZarrError, StorageError) as e:
        raise UserError(str(e)) from None

    name = (file_name or "").rstrip("/") or storage.basename(path)
    for w in warnings:
        session.logger.warning(f"{name}: {w}")
    if align_note:
        session.logger.info(f"{name}: {align_note}")

    from chimerax.map.volume import Volume, open_grids
    with _deferred_volume_updates(session):
        models, _ = open_grids(session, grids, name)
        volumes = [v for m in models for v in m.all_models() if isinstance(v, Volume)]
        show_full_region(volumes)
    from . import homeview as home
    if home.enabled(homeview):
        home.schedule(session, models)
    from .prefetch import start
    mirror = _start_mirror(session, path, image, models, name) if remote else None
    start(session, models, on_view=mirror.planner.set_view if mirror else None)
    return models, describe(image, name)


def cache_note(status):
    """The one log line about the shared cache when it cannot be used fully (None when it can)."""
    if status.mode == "off":
        return f"scratch cache is off ({status.reason}); reading straight from S3"
    if status.mode == "ro":
        return (f"scratch cache is read-only for you ({status.reason}): data already in it is "
                "used, nothing is written or filled")
    return None


def _start_mirror(session, url, image, models, name):
    """Mirror an S3 store to the shared scratch cache in the background; None when the cache is
    off or read-only (one log line says why).

    The planner is told which level and time point are shown (the prefetcher calls set_view when
    they change), so the fill fetches what the viewer needs next first. A failure here never
    stops the open: it is logged once and the store is read straight from S3.
    """
    from . import cache

    status = cache.cache_status()
    note = cache_note(status)
    if note is not None:
        session.logger.info(f"{name}: {note}")
        return None
    from . import fill
    from .prefetch import shown_view

    try:
        level, t = shown_view(models)
        planner = fill.NGFFPlanner(image, level=level, t=t)
        mirror = cache.start_mirror(url, None, planner)
    except Exception as e:
        session.logger.warning(f"{name}: scratch mirror not started: {type(e).__name__}: {e}")
        return None
    if mirror is None:
        return None
    _MirrorWatch(session, mirror, models, name)
    return mirror


class _MirrorWatch:
    """Logs the mirror's start and end, and stops it when its models are closed or ChimeraX quits.

    The log lines come from a small thread that waits on the mirror (nothing is polled per frame);
    ChimeraX objects are only touched on the main thread (session.ui.thread_safe).
    """

    def __init__(self, session, mirror, models, name):
        self.session = session
        self.mirror = mirror
        self.models = list(models)
        self.name = name
        triggers = session.triggers
        self._handlers = [triggers.add_handler("remove models", self._on_models_closed)]
        try:
            self._handlers.append(triggers.add_handler("app quit", lambda *_: self.stop()))
        except Exception:
            pass
        threading.Thread(target=self._wait, name="ngff-mirror-log", daemon=True).start()

    def _log(self, level, text):
        log = getattr(self.session.logger, level)
        try:
            self.session.ui.thread_safe(log, text)
        except Exception:
            pass

    def _wait(self):
        mirror, name = self.mirror, self.name
        try:
            mirror.wait_listed()
            deadline = time.monotonic() + 10.0  # the totals are set just after the listing
            while (not mirror.done and mirror.progress().objects_total == 0
                   and time.monotonic() < deadline):
                time.sleep(0.02)
            if mirror.error is not None:
                self._log("warning", f"{name}: scratch mirror failed, reading straight from S3: "
                                     f"{_short(mirror.error)}")
                return
            if mirror.done and mirror.state == "stopped":
                return
            noted = mirror.fill_note
            if noted:  # the fill runs in this process, not in child processes
                self._log("info", f"{name}: {noted}")
            p0 = mirror.progress()
            where = mirror.store.cache_root
            self._log("info", f"{name}: mirroring to {where}: {p0.objects_total} objects, "
                              f"{p0.bytes_total / 1e9:.2f} GB ({mirror.initial_objects} "
                              "already there)")
            mirror.wait_fill()  # not the eviction sweep that may follow the fill
            if mirror.state == "stopped":
                return
            if mirror.fill_note and mirror.fill_note != noted:  # a child died during the fill
                self._log("warning", f"{name}: {mirror.fill_note}")
            seconds = max(mirror.seconds, 1e-3)
            p1 = mirror.progress()
            if mirror.error is not None:
                self._log("warning", f"{name}: scratch mirror failed, reading straight from S3: "
                                     f"{_short(mirror.error)}")
                return
            fetched = mirror.fetched_bytes
            text = (f"{name}: mirror complete, {p1.objects_done} of {p1.objects_total} objects, "
                    f"{fetched / 1e9:.2f} GB fetched in {seconds:.1f} s "
                    f"({fetched / 1e6 / seconds:.0f} MB/s)")
            if fetched == 0 and not mirror.failed:
                text = (f"{name}: mirror up to date, all {p1.objects_total} objects "
                        f"({p1.bytes_total / 1e9:.2f} GB) are on scratch")
            if mirror.failed:
                self._log("warning", f"{text}; {mirror.failed} objects could not be fetched "
                                     f"(last error: {mirror.last_error})")
            else:
                self._log("info", text)
            if mirror.store.write_errors:
                self._log("warning", f"{name}: {mirror.store.write_errors} objects could not be "
                                     f"written to {where} (disk full or no permission?); they "
                                     "are read from S3 each time")
            rejected = getattr(mirror.store, "rejected_bodies", 0)
            if rejected:
                self._log("warning", f"{name}: {rejected} objects read from S3 failed their MD5 "
                                     "check when they were to be written to the cache; they were "
                                     "not cached and are read from S3 again")
        except Exception as e:  # never raise into the log loop
            self._log("warning", f"{name}: scratch mirror log stopped: {_short(e)}")

    def _on_models_closed(self, trigger, closed):
        gone = set(closed)
        if any(m in gone for m in self.models):
            self.stop(block=False)  # closing a model must not wait for the fill threads

    def stop(self, block=True):
        triggers = self.session.triggers
        for h in self._handlers:
            try:
                triggers.remove_handler(h)
            except Exception:
                pass
        self._handlers = []
        if block:
            self.mirror.stop()
        else:  # the threads are joined (up to 2 s) off the main thread
            threading.Thread(target=self.mirror.stop, name="ngff-mirror-stop", daemon=True).start()


def _short(e):
    return f"{type(e).__name__}: {e}"


class _deferred_volume_updates:
    """Open as in interactive use, where volume drawings update when they are drawn.

    In scripts (.cxc files, --script) ChimeraX updates each volume's drawing as soon
    as its region is set, which reads the data of every hidden time point of a series
    while it opens. With the flag cleared only shown volumes are read: ChimeraX's
    volume update manager still updates them when the open command finishes.
    """

    def __init__(self, session):
        self.session = session
        self.saved = None

    def __enter__(self):
        flag = getattr(self.session, "in_script", None)
        if flag:
            try:
                self.session.in_script = type(flag)()  # a fresh, unset flag
                self.saved = flag
            except Exception:
                self.saved = None
        return self

    def __exit__(self, *exc):
        if self.saved is not None:
            self.session.in_script = self.saved
        return False


def describe(image, name):
    """One-line summary for the log: shape, levels, time points, channels, voxel size."""
    nx, ny, nz = image.level_size(0)
    sx, sy, sz = image.level_step(0)
    unit = image.unit or "(no unit)"
    parts = [f"Opened {name}"]
    if image.series is not None:
        parts[0] += f" series {image.series}"
    version = f"OME-NGFF {image.version}" if image.version else "zarr array"
    parts.append(version)
    parts.append(f"size {nx} x {ny} x {nz}")
    parts.append(f"{len(image.levels)} level{'s' if len(image.levels) != 1 else ''}")
    frames = f"{image.nt} time point{'s' if image.nt != 1 else ''}"
    if image.nt > 1 and image.time_step is not None and image.time_unit:
        frames += f" (time step {image.time_step:g} {image.time_unit})"
    parts.append(frames)
    labels = [ch.label for ch in image.channels if ch.label]
    chans = f"{image.nc} channel{'s' if image.nc != 1 else ''}"
    if labels:
        chans += " (" + ", ".join(labels) + ")"
    parts.append(chans)
    parts.append(f"voxel size {sx:g} x {sy:g} x {sz:g} {unit}")
    parts.append(str(image.levels[0].array.dtype.newbyteorder("=").name))
    if image.display_shifts and any(sh is not None for sh in image.display_shifts):
        shown = ", ".join(f"{ch.label or f'channel {c}'} / {2 ** sh}"
                          for c, (ch, sh) in enumerate(zip(image.channels, image.display_shifts)))
        parts.append(f"shown as 8-bit (values {shown})")
    return ", ".join(parts)
