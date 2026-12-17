"""Fill order for the scratch mirror: which object the viewer wants next.

This module must not import chimerax or ngff.py (the portable tests run it outside ChimeraX).

A planner tells the fill engine (cache.Mirror) how to order the objects of one image:

  group(key)   a hashable class of the key, or None when it cannot be placed (those go last)
  rank(group)  a tuple; smaller is fetched first; it follows the current view
  subscribe(callback)   callback() is called (on any thread, no lock held) after set_view
  list_prefixes()       optional: the key prefixes of the arrays, the one on screen first; the
                        engine lists those in parallel and starts fetching before the listing
                        of the whole store is done
  shown_prefix()        optional: the key prefix (trailing "/") that holds every chunk of the time
                        point on screen, or None; the engine lists it first on a cold open
  group_rule()          optional: a JSON-able rule from which fillworker.make_grouper(rule) gives
                        the same group(key); the fill children place every listed key with it, so
                        the viewer's process does no per-key work (without it the engine calls
                        group(key) itself)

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

import threading

from .fillworker import make_grouper
from .storage import METADATA_NAMES

META = ("meta",)


class NGFFPlanner:
    """Planner for one ngff.Image. set_view(level, t) may be called from any thread."""

    def __init__(self, image, root_key=None, level=0, t=0):
        self.nt = max(1, int(image.nt))
        self._lock = threading.Lock()
        self._listeners = []
        self._view = (int(level), int(t))
        self._levels = []  # (prefix, k, ndim, t_axis, time chunk length)
        self._keyfns = {}  # level -> the array's chunk index -> key function, when it has one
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
            keyfn = getattr(arr, "_key", None)
            if callable(keyfn):
                self._keyfns[k] = keyfn
            n = 1
            for s in arr.shape:
                n *= int(s)
            voxels.append(n)
        # Longest prefix first, so a level nested in another's folder is matched correctly.
        self._levels.sort(key=lambda row: -len(row[0]))
        order = sorted(range(len(voxels)), key=lambda k: (voxels[k], -k))
        self._coarse_rank = {k: i for i, k in enumerate(order)}  # 0 = coarsest
        self._tlen = {row[1]: row[4] for row in self._levels}
        self._rule = {
            "meta": sorted(METADATA_NAMES),
            "meta_group": list(META),
            "levels": [
                [prefix, k, ndim, t_axis] for prefix, k, ndim, t_axis, _tlen in self._levels
            ],
        }
        self._group = make_grouper(self._rule)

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

    def group_rule(self):
        """The rule the fill children place keys with (see the module docstring)."""
        return self._rule

    def shown_prefix(self):
        """The key prefix (with a trailing "/") under which every chunk key of the on-screen time
        point of the current level lies: only when time is the first axis and the array's chunk
        keys have "/" as separator (v3 default "c/<t>/..." and v2 "<t>/..."); a layout that
        keeps a time point in one file name ("<t>.0.0") or time further in has none: None."""
        level, t = self.view
        row = next((r for r in self._levels if r[1] == level), None)
        keyfn = self._keyfns.get(level)
        if row is None or keyfn is None:
            return None
        prefix, _k, ndim, t_axis, tlen = row
        if not prefix or t_axis != 0 or ndim < 2:
            return None
        tc = max(0, min(t, self.nt - 1)) // tlen
        try:
            rel = keyfn((tc,) + (0,) * (ndim - 1))
        except Exception:
            return None
        parts = rel.split("/")
        j = len(parts) - ndim  # the segment of the time index; the other axes follow, each its own
        if j < 0 or parts[j] != str(tc) or any(p != "0" for p in parts[j + 1 :]):
            return None
        return prefix + "/" + "/".join(parts[: j + 1]) + "/"

    def group(self, key):
        """("meta",), (level, time chunk index), or None for a key that cannot be placed."""
        return self._group(key)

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
