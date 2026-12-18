"""Drop the chunk files of some time points from the page cache, so the next read of them is cold.

Plain Python, no ChimeraX (run with `python3 -I`):
  python3 -I tests/chimerax/evict.py <store.ome.zarr> --level 0 --t 40-59 [--series 0] [--dry-run]

Calls posix_fadvise(POSIX_FADV_DONTNEED) on every chunk file of the given level at the given
time points, all channels. The files are opened read-only and never written. DONTNEED only drops
clean pages of this machine's page cache (for NFS, the client's cache); it cannot touch the
server's. Whether it makes the next read cold on a given filesystem is for the caller to measure.

--t is a time point, a range (40-59, both ends included) or a comma list (3,40-42). --level is
the index into the multiscale datasets (0 = full resolution). --series picks the bioformats2raw
series (default 0). Understands zarr v2 stores: bioformats2raw layout (series folders under the
root) or a plain multiscale group, `.zarray` `dimension_separator` "." (default) or "/", any axis
order with a t axis. Refuses (exit 2, nothing touched) what it cannot parse: zarr v3 (zarr.json),
missing metadata, no t axis, a level or time point out of range, a bad separator.
Prints `EVICT files=<n> bytes=<n> missing=<n>` (missing: chunks absent from disk, e.g. never
written). Exit 0 on success.
"""

import argparse
import itertools
import json
import os
import sys


class Refused(Exception):
    pass


def read_json(path):
    try:
        with open(path) as f:
            return json.load(f)
    except FileNotFoundError:
        raise Refused(f"{path} not found") from None
    except (OSError, ValueError) as e:
        raise Refused(f"cannot read {path}: {e}") from None


def parse_times(text):
    times = []
    for part in text.split(","):
        part = part.strip()
        try:
            if "-" in part:
                a, b = part.split("-", 1)
                a, b = int(a), int(b)
                if b < a:
                    raise ValueError
                times.extend(range(a, b + 1))
            else:
                times.append(int(part))
        except ValueError:
            raise Refused(f"bad time range {text!r}: use N, A-B or a comma list") from None
    if not times or min(times) < 0:
        raise Refused(f"bad time range {text!r}")
    return sorted(set(times))


def find_group(store, series):
    """Folder that holds the multiscales metadata: the bioformats2raw series or the root."""
    if os.path.exists(os.path.join(store, "zarr.json")):
        raise Refused("zarr v3 store (zarr.json): only zarr v2 is understood")
    root = read_json(os.path.join(store, ".zattrs"))
    if "bioformats2raw.layout" in root:
        names = None
        ome = os.path.join(store, "OME", ".zattrs")
        if os.path.exists(ome):
            names = read_json(ome).get("series")
        if names is not None and series not in names:
            raise Refused(f"series {series!r} not in {names}")
        group = os.path.join(store, series)
        if not os.path.isdir(group):
            raise Refused(f"series folder {group} not found")
        return group, read_json(os.path.join(group, ".zattrs"))
    return store, root


def level_array(group, attrs, level):
    ms = attrs.get("multiscales")
    if not isinstance(ms, list) or not ms or not isinstance(ms[0], dict):
        raise Refused("no multiscales metadata")
    ms = ms[0]
    datasets = ms.get("datasets")
    if not isinstance(datasets, list) or not datasets:
        raise Refused("multiscales has no datasets")
    if not 0 <= level < len(datasets):
        raise Refused(f"level {level} out of range (store has {len(datasets)} levels)")
    path = datasets[level].get("path") if isinstance(datasets[level], dict) else None
    if not isinstance(path, str) or not path or path.startswith("/") or ".." in path.split("/"):
        raise Refused(f"bad dataset path {path!r}")
    axes = ms.get("axes")
    names = None
    if isinstance(axes, list):
        names = [a.get("name") if isinstance(a, dict) else a for a in axes]
    arr_dir = os.path.join(group, path)
    za = read_json(os.path.join(arr_dir, ".zarray"))
    if za.get("zarr_format") != 2:
        raise Refused(f"zarr_format {za.get('zarr_format')!r}: only zarr v2 is understood")
    shape, chunks = za.get("shape"), za.get("chunks")
    ok = (
        isinstance(shape, list)
        and isinstance(chunks, list)
        and len(shape) == len(chunks)
        and all(isinstance(n, int) and n >= 0 for n in shape)
        and all(isinstance(n, int) and n > 0 for n in chunks)
    )
    if not ok:
        raise Refused("bad shape/chunks in .zarray")
    sep = za.get("dimension_separator", ".")
    if sep not in (".", "/"):
        raise Refused(f"dimension_separator {sep!r} is not '.' or '/'")
    if names is None or len(names) != len(shape):
        raise Refused("axes missing or not matching the array's dimensions")
    if "t" not in names:
        raise Refused("no t axis")
    return arr_dir, names, shape, chunks, sep


def chunk_paths(arr_dir, names, shape, chunks, sep, times):
    """Every chunk file of the given time points (all other axes), in key order."""
    ti = names.index("t")
    for t in times:
        if t >= shape[ti]:
            raise Refused(f"time point {t} out of range (store has {shape[ti]})")
    counts = [-(-shape[i] // chunks[i]) for i in range(len(shape))]
    for t in times:
        # t is one chunk index per chunk of size chunks[ti]: time point t is in chunk
        # t // chunks[ti]
        ranges = [range(n) for n in counts]
        ranges[ti] = [t // chunks[ti]]
        for idx in itertools.product(*ranges):
            yield sep.join(str(i) for i in idx)


def evict(store, level, times, series="0", dry_run=False):
    group, attrs = find_group(store, series)
    arr_dir, names, shape, chunks, sep = level_array(group, attrs, level)
    keys = list(chunk_paths(arr_dir, names, shape, chunks, sep, times))
    # chunks[t] > 1 would make a file hold several time points; each file is listed once
    keys = list(dict.fromkeys(keys))
    files = size = missing = 0
    for key in keys:
        path = os.path.join(arr_dir, *key.split("/")) if sep == "/" else os.path.join(arr_dir, key)
        try:
            fd = os.open(path, os.O_RDONLY)
        except FileNotFoundError:
            missing += 1
            continue
        try:
            size += os.fstat(fd).st_size
            files += 1
            if not dry_run:
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(fd)
    return files, size, missing


def main(argv):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("store")
    p.add_argument("--level", type=int, required=True)
    p.add_argument("--t", required=True, help="time point, A-B range or comma list")
    p.add_argument("--series", default="0")
    p.add_argument("--dry-run", action="store_true", help="count the files, do not advise")
    a = p.parse_args(argv)
    try:
        times = parse_times(a.t)
        files, size, missing = evict(
            a.store.rstrip("/") or "/", a.level, times, a.series, a.dry_run
        )
    except Refused as e:
        print(f"EVICT refused: {e}", file=sys.stderr)
        return 2
    print(
        f"EVICT files={files} bytes={size} missing={missing} level={a.level} t={a.t}"
        f"{' (dry run)' if a.dry_run else ''}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
