"""Channel alignment: the sidecar `<name>.align.json` that opym writes (`opym.align.sidecar`, `opym-register`, the aligner widget).

Pure Python (no ChimeraX import) so the portable tests run it. Finding, reading and validating the file is opym's
(`opym.align.sidecar.load_for_store`; the contract is the same one argus-desktop's napari_open.py reads): the file sits next
to `<name>.ome.zarr`; when the user could not save there a per-user private file is read instead, only when no file sits beside
the data and only when its `store` field names this store. What stays here is ChimeraX's mapping: the store's own unit to
micrometres and back, and the (z, y, x) micrometres of the file to the (x, y, z) volume origin of a channel.
`shift_um` is (z, y, x) micrometres ADDED to a channel's positions, which here moves the channel's volume origin. A file
for a differently shaped store, or of another version, is ignored.
opym is imported when a store is read, not here, so an old opym in ChimeraX never stops the bundle from loading.
"""

import os

_UM_PER_UNIT = {"micrometer": 1.0, "micron": 1.0, "um": 1.0, "µm": 1.0, "nanometer": 1e-3, "nm": 1e-3,
                "millimeter": 1e3, "mm": 1e3}


def read_alignment(store_path, size_xyz, step_xyz, unit, n_channels):
    """({channel: (x, y, z) offset in the axes' own units}, note) for a store; ({}, note) when there is none to use.

    size_xyz and step_xyz are level 0's voxel counts and sizes, in x, y, z order as ChimeraX uses.
    """
    from opym.align import sidecar

    found = sidecar.locate(store_path)
    if found is None:
        return {}, None
    path, kind = found
    # The file's voxel_um is micrometres; compare in the store's own unit.
    per_unit = _UM_PER_UNIT.get((unit or "micrometer").lower())
    if per_unit is None:
        return {}, f"{path}: the store's unit {unit!r} is not a length unit opym knows; ignored"
    nx, ny, nz = size_xyz
    sx, sy, sz = step_xyz
    try:
        record = sidecar.load_for_store(store_path, (nz, ny, nx), (sz * per_unit, sy * per_unit, sx * per_unit))
        shifts = sidecar.shift_um_by_channel(record)
    except sidecar.AlignmentError as e:
        why = str(e)
        return {}, (why if why.startswith(str(path)) else f"{path}: {why}") + "; ignored"
    offsets = {c: (dx / per_unit, dy / per_unit, dz / per_unit)
               for c, (dz, dy, dx) in shifts.items() if 0 <= c < n_channels and (dx or dy or dz)}
    method = record.get("method", "?")
    how = f"private to you, {method}" if kind == "private" else method
    return offsets, f"channel alignment from {path} ({how})"


def apply_to_image(image, store_path, enabled=True):
    """Set image.channel_offsets from the sidecar; returns a note for the log (or None)."""
    image.channel_offsets = {}
    if not enabled:
        return None
    offsets, note = read_alignment(store_path, image.level_size(0), image.level_step(0), image.unit, image.nc)
    image.channel_offsets = offsets
    if offsets:
        shown = ", ".join(f"{image.channels[c].label or f'channel {c}'} by ({x:+.3f}, {y:+.3f}, {z:+.3f})"
                          for c, (x, y, z) in sorted(offsets.items()))
        return f"{note}: shifted {shown} {image.unit or ''} (x, y, z)".replace("  ", " ")
    return note


def safe_apply_to_image(image, store_path, enabled=True):
    """`apply_to_image`, but an alignment that cannot be used (an opym too old to have `opym.align`, or any
    other failure) gives a note and leaves the image unaligned: it never stops a store from opening."""
    try:
        return apply_to_image(image, store_path, enabled)
    except Exception as e:  # deliberate: alignment is optional, opening is not
        image.channel_offsets = {}
        return f"channel alignment skipped ({type(e).__name__}: {e}); opened unaligned"


def enabled(option=None):
    """The `align` open option, else CHIMERAX_NGFF_ALIGN (0/false/no/off disable it); default on."""
    if option is not None:
        return bool(option)
    return os.environ.get("CHIMERAX_NGFF_ALIGN", "").strip().lower() not in ("0", "false", "no", "off")
