"""Hand a time point's data to OpenGL as it is, instead of copying it plane by plane.

ChimeraX builds the 3-D texture of an image by looping over its z planes, each fetched from
the data cache and copied into a new array (a single-threaded copy of 882 MB per channel at
full resolution, about 0.2 s). With the colour map on the GPU the planes are the raw values,
so the stacked array is just the block of data ChimeraX already holds: for the whole volume,
the very array the prefetcher read. install() lets NGFF volumes upload that block directly.
Everything else keeps ChimeraX's own code.

A texture the prefetcher uploaded ahead through a pixel-unpack buffer (upload.py) is installed
the same way: while it builds the volume's Texture3dPlanes the prefetcher offers the finished
texture, and the wrapper of _fill_textures lets the planes keep it (when it holds the very block
the planes would upload) instead of uploading the block again. When none is on offer and the
block is in memory, the prefetcher uploads it at once through its warm buffers (upload_now),
which the copy threads fill faster than the stock glTexImage3D runs; stock otherwise.
"""

import time

from . import trace as _trace

_installed = False
_sync_errors = 0  # failures of the upload at a miss; the path is off after _SYNC_MAX_ERRORS
_SYNC_MAX_ERRORS = 3


def install():
    """Wrap Texture3dPlanes._texture_3d_data once; other data formats are unaffected."""
    global _installed
    if _installed:
        return
    from chimerax.map import image3d

    stock = image3d.Texture3dPlanes._texture_3d_data

    def texture_3d_data(self):
        block = _direct_block(self, image3d)
        return stock(self) if block is None else block

    stock_fill = image3d.Texture3dPlanes._fill_textures

    def fill_textures(self):
        if take_offered(self, image3d):
            _trace.COUNTS.offered_n += 1
        elif not upload_now(self, image3d):
            t0 = time.perf_counter()
            try:
                stock_fill(self)
            finally:
                dt = time.perf_counter() - t0
                counts = _trace.COUNTS
                counts.stock_fill_n += 1
                counts.stock_fill_s += dt
                tr = _trace.active
                if tr is not None:
                    tr.event("tex_fill", name=_grid_id(self), ms=round(1000 * dt, 3))

    image3d.Texture3dPlanes._texture_3d_data = texture_3d_data
    image3d.Texture3dPlanes._fill_textures = fill_textures
    _installed = True


def _grid_id(planes):
    try:
        return planes._image_render._data.grid_id
    except Exception:
        return None


def take_offered(planes, image3d):
    """Give `planes` the texture the prefetcher has on offer when it holds their block; True if
    they now have it (their old texture, if any, is deleted), False to fill them as usual."""
    from . import upload

    if not upload.offered():
        return False
    block = _direct_block(planes, image3d)
    texture = None if block is None else upload.claim(block)
    if texture is None:
        return False
    _install_texture(planes, texture)
    return True


def upload_now(planes, image3d):
    """Build the texture of `planes` now through a prefetcher's warm pixel-unpack buffers (the
    copy threads fill them), when the block is in memory and one of the session's prefetchers can;
    True if `planes` now have it, False to fill them as usual. Failures fall back to stock, and
    turn this off after _SYNC_MAX_ERRORS."""
    global _sync_errors
    if _sync_errors >= _SYNC_MAX_ERRORS:
        return False
    ir = planes._image_render
    prefetchers = getattr(ir._session, "ngff_prefetchers", None)
    if not prefetchers:
        return False
    texture = None
    try:
        block = _direct_block(planes, image3d)
        if block is None:
            return False
        linear = bool(ir._rendering_options.linear_interpolation)
        for prefetcher in prefetchers:
            texture = prefetcher.upload_now(ir, block, linear)
            if texture is not None:
                break
    except Exception:
        _sync_errors += 1
        return False
    if texture is None:
        return False
    _install_texture(planes, texture)
    return True


def _install_texture(planes, texture):
    """Make `texture` the texture of `planes` (with the interpolation the image asks for), deleting
    the one they had."""
    ir = planes._image_render
    linear = bool(ir._rendering_options.linear_interpolation)
    if texture.linear_interpolation != linear:
        texture.set_linear_interpolation(linear)
        texture.unbind_texture()
    old = planes.texture
    planes.texture = texture
    if old is not None and old is not texture:
        ir._session.main_view.render.make_current()
        old.delete_texture()


def _direct_block(planes, image3d):
    """The 3-D array the stock loop would build, or None when it must be left to ChimeraX."""
    ir = planes._image_render
    if isinstance(ir, image3d.BlendedImage) or not ir._rendering_options.colormap_on_gpu:
        return None
    if getattr(ir._data, "file_type", None) != "ngff":
        return None
    ijk_min, ijk_max, ijk_step = ir._texture_region
    z = 2
    kstep = ijk_step[z]
    k0 = kstep * (ijk_min[z] // kstep)
    k1 = kstep * (ijk_max[z] // kstep)
    planes_z = (k1 - k0 + kstep) // kstep
    origin = (ijk_min[0], ijk_min[1], k0)
    size = (ijk_max[0] - ijk_min[0] + 1, ijk_max[1] - ijk_min[1] + 1, k1 - k0 + 1)
    m = ir._data.matrix(origin, size, ijk_step)
    nx = (size[0] + ijk_step[0] - 1) // ijk_step[0]
    ny = (size[1] + ijk_step[1] - 1) // ijk_step[1]
    if m.ndim != 3 or tuple(m.shape) != (planes_z, ny, nx):
        return None
    return m
