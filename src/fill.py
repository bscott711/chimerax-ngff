"""Fill order for the scratch mirror: which object the viewer wants next.

This module must not import chimerax or ngff.py (the portable tests run it outside ChimeraX).

A planner tells the fill engine (cache.Mirror) how to order the objects of one image:

  group(key)   a hashable class of the key, or None when it cannot be placed (those go last)
  rank(group)  a tuple; smaller is fetched first; it follows the current view
  subscribe(callback)   callback() is called (on any thread, no lock held) after set_view
  list_prefixes()       optional: the key prefixes of the arrays, the one on screen first; the
                        engine lists those in parallel and starts fetching before the listing
                        of the whole store is done

NGFFPlanner builds this from an ngff.Image. The order, nearest first:

  1. metadata (zarr.json, .zarray, .zgroup, .zattrs, .zmetadata)
  2. the on-screen set: the current level, the current time point, every channel
  3. the current level from the playhead forward to the last time point, then wrapping to the
     start
  4. the other levels, coarsest first, each in the same time order
  5. anything that cannot be placed (other series, stray files)

An object key is placed by the array it lies under (the level's store key prefix) and the time
index in its chunk key; shards that hold several time points count as the first of them.
"""

import re
import threading

from .storage import METADATA_NAMES

_DIGITS = re.compile(r"\d+")
META = ("meta",)


class NGFFPlanner:
    """Planner for one ngff.Image. set_view(level, t) may be called from any thread."""

    def __init__(self, image, root_key=None, level=0, t=0):
        self.nt = max(1, int(image.nt))
        self._lock = threading.Lock()
        self._listeners = []
        self._view = (int(level), int(t))
        self._levels = []  # (prefix, k, ndim, t_axis, time chunk length)
        voxels = []
        for k, lv in enumerate(image.levels):
            arr = lv.array
            prefix = getattr(arr, "_prefix", None)
            if prefix is None:
                prefix = "/".join(p for p in ((root_key or "").strip("/"), lv.path.strip("/")) if p)
            t_axis = image.t_axis
            tlen = 1
            if t_axis is not None:
                tlen = int(arr.chunks[t_axis])
                shard = getattr(arr, "_shard", None)
                if shard:
                    tlen *= int(shard["per_shard"][t_axis])
            self._levels.append((prefix.strip("/"), k, arr.ndim, t_axis, max(1, tlen)))
            n = 1
            for s in arr.shape:
                n *= int(s)
            voxels.append(n)
        # Longest prefix first, so a level nested in another's folder is matched correctly.
        self._levels.sort(key=lambda row: -len(row[0]))
        order = sorted(range(len(voxels)), key=lambda k: (voxels[k], -k))
        self._coarse_rank = {k: i for i, k in enumerate(order)}  # 0 = coarsest
        self._tlen = {row[1]: row[4] for row in self._levels}

    # -- the view ----------------------------------------------------------------

    @property
    def view(self):
        with self._lock:
            return self._view

    def set_view(self, level, t):
        """The viewer now shows this level and time point; queued work is re-ordered."""
        with self._lock:
            self._view = (int(level), int(t))
            listeners = list(self._listeners)
        for callback in listeners:
            callback()

    def subscribe(self, callback):
        with self._lock:
            self._listeners.append(callback)

    def list_prefixes(self):
        """Key prefixes of the level arrays: the level on screen first, then the others coarsest
        first (the order they should be listed in)."""
        cur_level = self.view[0]
        rows = sorted(
            self._levels, key=lambda row: (row[1] != cur_level, self._coarse_rank[row[1]])
        )
        return [row[0] for row in rows if row[0]]

    # -- the planner interface -----------------------------------------------------

    def group(self, key):
        """("meta",), (level, time chunk index), or None for a key that cannot be placed."""
        if key.rpartition("/")[2] in METADATA_NAMES:
            return META
        for prefix, k, ndim, t_axis, _tlen in self._levels:
            if prefix and not key.startswith(prefix + "/"):
                continue
            rel = key[len(prefix) + 1 :] if prefix else key
            digits = _DIGITS.findall(rel)
            if len(digits) != ndim:
                return None
            return (k, int(digits[t_axis]) if t_axis is not None else 0)
        return None

    def rank(self, group):
        """Sort key of a group for the current view (smaller first)."""
        if group == META:
            return (0,)
        k, tc = group
        cur_level, cur_t = self.view
        tlen = self._tlen[k]
        lo, hi = tc * tlen, tc * tlen + tlen
        if k == cur_level and lo <= cur_t < hi:
            return (1,)
        ahead = (lo - cur_t) % self.nt  # the playhead forward, then from the start
        if k == cur_level:
            return (2, ahead)
        return (3, self._coarse_rank[k], ahead)
