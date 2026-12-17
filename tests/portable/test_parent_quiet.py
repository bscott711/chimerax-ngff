"""The viewer's process stays quiet while it reads (T16): the fill children check and place every
listed key, report objects done in batches, and the cold open lists the time point on screen first;
the eviction sweep is a child process.

  - fillworker.make_grouper against a copy of the planner's original rule;
  - the planner's shown_prefix for the key layouts that have one (and None for the rest);
  - the B and E lines of a child, driven by hand;
  - what the parent no longer does per key (safe_key, planner.group), with the in-process engine as
    the control that does;
  - the listing order and no key twice in the manifest or the queue;
  - the eviction child: same report as evict() in this process, the roots the parent has open
    (also one opened while it walks), cancel, the book-keeping file with the last duration.
Everything runs against the stand-in S3 server on 127.0.0.1 with fake keys, in tmp_path.
"""

import json
import os
import re
import stat
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import unquote

import pytest
import test_fillworker
from cachekit import ACCESS, BUCKET, SECRET, _reset
from cxngff import cache, fill, fillworker, storage, store
from test_cache import (
    IMG,
    fill_store,
    have,
    make_image,
    mdir,
    open_mirror,
    plain_image,
    source_keys,
    stamp,
    tree,
    url_of,
    wait_for,
)
from test_deferred_write import hold_the_next_sweep, running_sweeps
from test_fillworker import SCRIPT, Child, clean_env, etag_of, leaks, put

children = test_fillworker.children  # the fixture, under the name the tests ask for

pytestmark = pytest.mark.usefixtures("isolated")  # conftest.py: fake AWS keys, no cache variables
LINUX = os.path.isdir("/proc/self")
FIFO = pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="needs a FIFO to hold the child")

# ---------------------------------------------------------------------------
# The group rule

DIGITS = re.compile(r"\d+")


def reference_group(levels, meta_names, key):
    """The planner's rule as it was before the children took it over (a copy, to compare with)."""
    if key.rpartition("/")[2] in meta_names:
        return ("meta",)
    for prefix, k, ndim, t_axis in levels:
        if prefix and not key.startswith(prefix + "/"):
            continue
        rel = key[len(prefix) + 1 :] if prefix else key
        digits = DIGITS.findall(rel)
        if len(digits) != ndim:
            return None
        return (k, int(digits[t_axis]) if t_axis is not None else 0)
    return None


ODD_KEYS = [
    "",
    "/",
    "x",
    "other/0/0/0/0/0/0",
    f"{IMG}",
    f"{IMG}/",
    f"{IMG}/0",
    f"{IMG}/0/",
    f"{IMG}/0/1/2/3/4/5/6",
    f"{IMG}/0/1/2/3/4",
    f"{IMG}/0/a/b/c/d/e",
    f"{IMG}/0/007/2/3/4/5",
    f"{IMG}/0/99999999999999999999/0/0/0/0",
    f"{IMG}/0/.zarray",
    f"{IMG}/.zattrs",
    f"{IMG}/.zgroup/x",
    f"{IMG}/1/1/0/0/0/0",
    f"{IMG}/2/3/1/3/7/7",
    f"{IMG}/9/0/0/0/0/0",
    f"{IMG}x/0/0/0/0/0/0",
    "ünï/çødé/0/0/0/0/0",
]


def test_the_childs_group_rule_is_the_planners_original_rule(bucket, server, cdir, monkeypatch):
    make_image(bucket)
    im = plain_image(url_of(), monkeypatch)
    p = fill.NGFFPlanner(im, root_key=IMG)
    rule = json.loads(json.dumps(p.group_rule()))  # as it goes through the header
    grouper = fillworker.make_grouper(rule)
    levels = [tuple(row) for row in rule["levels"]]
    keys = ODD_KEYS + source_keys(bucket)
    assert len(set(keys)) > 40
    for key in keys:
        want = reference_group(levels, set(rule["meta"]), key)
        assert grouper(key) == want == p.group(key), key
    assert grouper(f"{IMG}/0/3/1/0/1/1") == (0, 3) and grouper(f"{IMG}/.zattrs") == fill.META


# ---------------------------------------------------------------------------
# The time point on screen


def stub_image(arrays, t_axis=0, nt=16):
    levels = []
    for k, arr in enumerate(arrays):
        levels.append(SimpleNamespace(path=str(k), array=arr))
    return SimpleNamespace(nt=nt, t_axis=t_axis, levels=levels)


def stub_array(prefix, key, ndim=5, tlen=1, per_shard=None):
    shard = {"per_shard": per_shard} if per_shard else None
    return SimpleNamespace(
        _prefix=prefix,
        _key=key,
        ndim=ndim,
        shape=(16, 3, 4, 4, 4),
        chunks=(tlen, 1, 4, 4, 4),
        _shard=shard,
    )


def test_the_time_point_on_screen_has_a_prefix_when_the_chunk_keys_have_slashes():
    v2 = stub_array("s.zarr/0", store._v2_key("/"))
    p = fill.NGFFPlanner(stub_image([v2, stub_array("s.zarr/1", store._v2_key("/"))]), level=0, t=3)
    assert p.shown_prefix() == "s.zarr/0/3/"
    p.set_view(1, 12)
    assert p.shown_prefix() == "s.zarr/1/12/"
    v3 = stub_array("s.zarr/0", store._v3_default_key("/"))
    p = fill.NGFFPlanner(stub_image([v3]), level=0, t=15)
    assert p.shown_prefix() == "s.zarr/0/c/15/"
    p.set_view(0, 0)
    assert p.shown_prefix() == "s.zarr/0/c/0/"
    # time chunks of 4 (or shards of 4 time points): the folder of the chunk that holds the
    # time point
    p = fill.NGFFPlanner(
        stub_image([stub_array("s.zarr/0", store._v3_default_key("/"), tlen=4)]), t=9
    )
    assert p.shown_prefix() == "s.zarr/0/c/2/"
    sharded = stub_array("s.zarr/0", store._v3_default_key("/"), tlen=1, per_shard=(4, 1, 1, 1, 1))
    p = fill.NGFFPlanner(stub_image([sharded]), t=9)
    assert p.shown_prefix() == "s.zarr/0/c/2/"


def test_a_layout_with_no_folder_for_a_time_point_has_no_prefix():
    for name, arr, t_axis in [
        ("v2 with dots", stub_array("s.zarr/0", store._v2_key(".")), 0),
        ("v3 with dots", stub_array("s.zarr/0", store._v3_default_key(".")), 0),
        ("time not first", stub_array("s.zarr/0", store._v2_key("/")), 2),
        ("no t axis", stub_array("s.zarr/0", store._v2_key("/")), None),
        (
            "no key function",
            SimpleNamespace(**{**vars(stub_array("s.zarr/0", None)), "_key": None}),
            0,
        ),
        ("array at the root", stub_array("", store._v2_key("/")), 0),
    ]:
        p = fill.NGFFPlanner(stub_image([arr], t_axis=t_axis), level=0, t=3)
        assert p.shown_prefix() is None, name


def test_the_real_image_names_its_time_point(bucket, server, cdir, monkeypatch):
    make_image(bucket)
    p = fill.NGFFPlanner(plain_image(url_of(), monkeypatch), root_key=IMG, level=1, t=2)
    assert p.shown_prefix() == f"{IMG}/1/2/"
    assert all(p.group(k) == (1, 2) for k in source_keys(bucket, f"{IMG}/1/2/"))
    assert source_keys(bucket, f"{IMG}/1/2/")  # and the prefix is not empty


# ---------------------------------------------------------------------------
# The B and E lines


def test_the_child_places_the_keys_of_a_page_in_batches(bucket, server, tmp_path, children):
    make_image(bucket)
    put(bucket, f"{IMG}/0/.ngfftmp.1", b"x")  # a name the cache reserves: listed, never fetched
    put(bucket, f"{IMG}/stray.bin", b"s")
    rule = fill.NGFFPlanner(open_image_of(bucket), root_key=IMG).group_rule()
    c = Child(server, tmp_path / "base", rule=rule)
    children.append(c)
    c.find("H")
    c.send(f"L - {IMG}/")
    c.find(f"Y {IMG}/")
    keys = source_keys(bucket, f"{IMG}/")
    listed = c.listed()
    assert sorted(listed) == keys  # every key of the page, once
    grouper = fillworker.make_grouper(rule)
    by_key = {}
    for b in c.batches():
        assert len(b["k"]) == len(b["s"]) == len(b["e"])
        for k in b["k"]:
            by_key[k] = b["g"]
    for key in keys:
        if key.endswith(".ngfftmp.1"):
            assert by_key[key] == "x"
        else:
            want = grouper(key)
            assert by_key[key] == (None if want is None else list(want)), key
    assert by_key[f"{IMG}/stray.bin"] is None  # the rule cannot place it
    # a batch has one group: the keys of a time point come together
    assert len(c.batches()) < len(keys)
    assert all(
        len({tuple(by_key[k]) if isinstance(by_key[k], list) else by_key[k] for k in b["k"]}) == 1
        for b in c.batches()
    )
    assert listed[f"{IMG}/stray.bin"] == (1, etag_of(bucket / IMG / "stray.bin"))


def open_image_of(bucket):
    from cxngff.ngff import open_image

    return open_image(url_of())  # NGFF_CACHE_DIR is "": the plain S3 store


def test_the_child_reports_objects_done_in_batches(bucket, server, tmp_path, children):
    base = tmp_path / "base"
    objs = [put(bucket, f"k/{i:03d}", bytes([i % 250]) * 50) for i in range(300)]
    c = Child(server, base, threads=8)
    children.append(c)
    c.find("H")
    for i, p in enumerate(objs):
        c.send(f"I 50 {etag_of(p)} k/{i:03d}")
    c.wait_done(300)
    done = c.done()
    assert sorted(d[0] for d in done) == [f"k/{i:03d}" for i in range(300)]
    assert all(d[1] == 50 and d[2] == 1 for d in done)
    lines = c.count("E ")
    assert lines < 300 // 4, lines  # a line for many objects, not for each
    assert c.count("D ") == 0
    assert tree(base / "k") == {f"{i:03d}": bytes([i % 250]) * 50 for i in range(300)}


def test_one_object_done_is_reported_within_a_fraction_of_a_second(
    bucket, server, tmp_path, children
):
    p = put(bucket, "one", b"1" * 10)
    c = Child(server, tmp_path / "base")
    children.append(c)
    c.find("H")
    t0 = time.monotonic()
    c.send(f"I 10 {etag_of(p)} one")
    c.wait_done(1, timeout=2)
    assert time.monotonic() - t0 < 1.0
    assert c.done() == [["one", 10, 1]]


# ---------------------------------------------------------------------------
# What the parent no longer does per key


def cold_mirror(mp, cdir, procs, view=(0, 0)):
    """The planner for the image and the environment of one cold open: a fresh cache folder next
    to cdir, NGFF_CACHE_FILL_PROCS=procs. mp is a monkeypatch context."""
    im = plain_image(url_of(), mp)
    planner = fill.NGFFPlanner(im, root_key=IMG, level=view[0], t=view[1])
    _reset()
    mp.setenv("NGFF_CACHE_DIR", f"{cdir}-{procs}")
    mp.setenv("NGFF_CACHE_FILL_PROCS", str(procs))
    return planner


def test_the_parent_does_no_safe_key_and_no_planner_group_per_listed_key(
    bucket, server, cdir, monkeypatch
):
    make_image(bucket, nt=6)
    keys = source_keys(bucket, IMG + "/")
    counts = {}
    for procs in (2, 0):
        with monkeypatch.context() as mp:
            planner = cold_mirror(mp, cdir, procs)
            calls = {"safe": 0, "group": 0}
            real_safe, real_group = cache.safe_key, fill.NGFFPlanner.group

            def safe(key, real_safe=real_safe, calls=calls):
                calls["safe"] += 1
                return real_safe(key)

            def group(self, key, real_group=real_group, calls=calls):
                calls["group"] += 1
                return real_group(self, key)

            mp.setattr(cache, "safe_key", safe)
            mp.setattr(fill.NGFFPlanner, "group", group)
            _st, m = open_mirror(url_of(), planner)
            assert m.wait(30) and m.state == "done" and m.failed == 0
            assert tree(mdir(Path(f"{cdir}-{procs}"), server) / IMG) == tree(bucket / IMG)
            counts[procs] = calls
            _reset()
    assert counts[2] == {"safe": 0, "group": 0}, counts  # the children placed every key
    assert counts[0]["safe"] >= len(keys) and counts[0]["group"] >= len(keys), counts  # control


def test_the_childs_placement_gives_the_in_process_queue(bucket, server, cdir, monkeypatch):
    make_image(bucket, nt=5)
    (bucket / IMG / "extra").mkdir()
    (bucket / IMG / "extra" / "readme.bin").write_bytes(b"stray")
    put(bucket, f"{IMG}/0/.ngfftmp.9", b"reserved")
    queues = {}
    for procs in (2, 0):
        with monkeypatch.context() as mp:
            planner = cold_mirror(mp, cdir, procs)
            mp.setattr(cache.Mirror, "_feed", lambda self: None)  # nothing leaves the queue
            mp.setattr(cache.Mirror, "_work", lambda self: None)
            st, key = storage.resolve(url_of())
            m = cache.start_mirror(st, key, planner)
            try:
                assert m.wait_listed(10)
                with m._qlock:
                    groups = {g: sorted(dq) for g, dq in m._groups.items() if dq}
                    queues[procs] = (groups, dict(m._pending), list(m._order))
                with m._plock:
                    counted = (list(m._counts), len(m._known))
                queues[procs] += (counted, dict(st._roots[IMG].manifest.entries))
            finally:
                m.stop()
                _reset()
    assert queues[2][0] == queues[0][0]  # the same keys in the same groups
    assert queues[2][1] == queues[0][1] and queues[2][2] == queues[0][2]  # pending, order
    assert queues[2][3] == queues[0][3] and queues[2][4] == queues[0][4]  # counts, manifest
    groups = queues[2][0]
    assert None in groups and fill.META in groups  # the stray file and the metadata are placed
    assert not any(f"{IMG}/0/.ngfftmp.9" in v for v in groups.values())  # the reserved name waits
    assert f"{IMG}/0/.ngfftmp.9" in queues[2][4]  # but it is in the manifest, as in process


def test_the_parent_takes_the_done_lines_in_batches(bucket, server, cdir, monkeypatch):
    make_image(bucket, nt=8)
    calls = []
    real = cache.Mirror._child_done

    def counting(self, child, items):
        calls.append(len(items))
        return real(self, child, items)

    monkeypatch.setattr(cache.Mirror, "_child_done", counting)
    _st, m = open_mirror(url_of())
    assert m.wait(30) and m.state == "done" and m.failed == 0
    n = len(source_keys(bucket, IMG + "/"))
    assert sum(calls) == n and m.progress().objects_done == n
    assert len(calls) < n / 2, calls  # fewer calls than objects
    assert m.fetched_objects == n and m.fetched_bytes == sum(
        len(v) for v in tree(bucket / IMG).values()
    )


# ---------------------------------------------------------------------------
# An object the viewer is fetching is not fetched twice


def chunk_of(bucket):
    return next(k for k in source_keys(bucket, f"{IMG}/0/") if "/.z" not in k)


def test_the_fill_leaves_an_object_to_the_viewer_that_is_fetching_it(
    bucket, server, cdir, monkeypatch
):
    make_image(bucket)
    k = chunk_of(bucket)
    st, key = storage.resolve(url_of())
    flight = cache._Flight()  # the viewer's fetch of k: in the table until its file is written
    st._inflight[k] = flight
    m = cache.start_mirror(st, key, None)
    try:
        total = len(source_keys(bucket, IMG + "/"))
        wait_for(lambda: m.progress().objects_done == total - 1, 20, "everything but that object")
        time.sleep(0.3)
        assert k not in server.gets and not m.done  # still waiting for the viewer
        assert not os.path.exists(st.path_of(k))
        st._drop(k, flight)  # the viewer's write was dropped: no file, no flight
        assert m.wait(20) and m.state == "done" and m.failed == 0
        assert server.gets[k] == 1  # now the fill fetches it
        assert (mdir(cdir, server) / k).read_bytes() == (bucket / k).read_bytes()
        assert m.progress().objects_done == total
    finally:
        m.stop()


def test_an_object_the_viewer_has_written_is_found_by_the_fill_not_fetched(
    bucket, server, cdir, monkeypatch
):
    make_image(bucket)
    k = chunk_of(bucket)
    st, key = storage.resolve(url_of())
    flight = cache._Flight()
    st._inflight[k] = flight
    m = cache.start_mirror(st, key, None)
    try:
        total = len(source_keys(bucket, IMG + "/"))
        wait_for(lambda: m.progress().objects_done == total - 1, 20, "everything but that object")
        st._ensure_dir(os.path.dirname(st.path_of(k)))
        cache.write_atomic(st.path_of(k), (bucket / k).read_bytes())  # the viewer's writer is done
        st._drop(k, flight)
        assert m.wait(20) and m.state == "done" and m.failed == 0
        assert k not in server.gets  # one download was enough
        assert m.progress().objects_done == total and m.initial_objects >= 1
    finally:
        m.stop()


# ---------------------------------------------------------------------------
# The listing order, and no key twice


def list_prefixes_asked(server):
    out = []
    for _method, path in server.requests:
        m = re.search(r"[?&]prefix=([^&]*)", path)
        if m and "list-type" in path:
            out.append(unquote(m.group(1)))
    return out


@pytest.mark.parametrize("procs", [1, 0])
def test_a_cold_open_lists_the_time_point_on_screen_first(bucket, server, cdir, monkeypatch, procs):
    make_image(bucket, nt=6)
    monkeypatch.setattr(cache, "LIST_WORKERS", 1)  # one listing request at a time: the order shows
    with monkeypatch.context() as mp:
        planner = cold_mirror(mp, cdir, procs, view=(0, 4))
        server.reset_counters()
        _st, m = open_mirror(url_of(), planner)
        assert m.wait(30) and m.state == "done" and m.failed == 0
        asked = list_prefixes_asked(server)
        shown = f"{IMG}/0/4/"
        # the root's own files, then the shown time point, then every array whole
        assert asked[:3] == [f"{IMG}/", shown, f"{IMG}/0/"], asked
        assert set(asked[3:]) == {f"{IMG}/1/", f"{IMG}/2/"}, asked
        # no key twice in the manifest or the queue, though the array listing returns the shown
        # ones again
        keys = source_keys(bucket, IMG + "/")
        assert sorted(m._root.manifest.entries) == keys
        assert m.progress().objects_total == len(keys) == m.progress().objects_done
        assert len(m._known) == len(keys)
        assert tree(mdir(Path(f"{cdir}-{procs}"), server) / IMG) == tree(bucket / IMG)
        _reset()


@pytest.mark.parametrize("shown_first", [True, False])
def test_the_fill_starts_on_the_time_point_on_screen_when_the_listing_is_slow(
    bucket, server, cdir, monkeypatch, shown_first
):
    make_image(bucket, nt=8)
    monkeypatch.setattr(cache, "LIST_WORKERS", 1)
    monkeypatch.setattr(cache.Mirror, "GATE_TIMEOUT", 0.7)
    monkeypatch.setenv("NGFF_CACHE_FILL_CONNECTIONS", "2")
    if not shown_first:  # the control: a planner with no folder for the time point
        monkeypatch.setattr(fill.NGFFPlanner, "shown_prefix", lambda self: None)
    with monkeypatch.context() as mp:
        planner = cold_mirror(mp, cdir, 1, view=(0, 6))
        server.reset_counters()
        server.max_page = 7  # pages of 7 keys: tp 6 is far down the array's listing
        server.list_delay = 0.25
        _st, m = open_mirror(url_of(), planner)
        assert m.wait(60) and m.state == "done" and m.failed == 0
        chunks = [k for k in server.get_order if planner.group(k) not in (fill.META, None)]
        first = planner.group(chunks[0])
        if shown_first:
            assert first == (0, 6), chunks[:3]  # what the viewer shows comes first
        else:
            assert first == (0, 0), chunks[:3]  # the listing order: time point 0 first
        _reset()


# ---------------------------------------------------------------------------
# The eviction child


def two_stores(bucket, server, cdir):
    """a.zarr (old) and b.zarr (recent), filled; nothing open."""
    fill_store(bucket, server, "a.zarr")
    fill_store(bucket, server, "b.zarr")
    stamp(cdir, server, "a.zarr", 30)
    stamp(cdir, server, "b.zarr", 1)


def test_the_eviction_child_does_what_evict_does_in_this_process(bucket, server, cdir):
    two_stores(bucket, server, cdir)
    host = cache.host_dir(server.endpoint)
    report = cache._Sweep(str(cdir), cache.max_bytes(), cache.max_days()).run()
    assert report["stores"] == [f"{host}/{BUCKET}/a.zarr"]
    assert not have(cdir, server, "a.zarr") and have(cdir, server, "b.zarr")
    assert tree(mdir(cdir, server) / "b.zarr") == tree(bucket / "b.zarr")
    assert report["bytes_freed"] > 0 and report["seconds"] >= 0 and report["bytes_left"] > 0
    # the same data, evicted in this process, gives the same report
    two_stores_again(bucket, server, cdir)
    mine = cache.evict(str(cdir), cache.max_bytes(), cache.max_days())
    assert {k: v for k, v in report.items() if k != "seconds"} == mine


def two_stores_again(bucket, server, cdir):
    _reset()
    fill_store(bucket, server, "a.zarr")
    stamp(cdir, server, "a.zarr", 30)
    stamp(cdir, server, "b.zarr", 1)


def test_the_child_sweeps_with_the_limits_it_is_given(bucket, server, cdir):
    two_stores(bucket, server, cdir)
    stamp(cdir, server, "a.zarr", 3)
    stamp(cdir, server, "b.zarr", 2)
    report = cache._Sweep(str(cdir), 0, 14.0).run()  # a cap of 0 bytes: both go (oldest first)
    assert [s.rsplit("/", 1)[1] for s in report["stores"]] == ["a.zarr", "b.zarr"]
    assert not have(cdir, server, "a.zarr") and not have(cdir, server, "b.zarr")


@pytest.fixture
def sweeps():
    """The eviction children a test started by hand; any that is still there (a test that failed
    while the child waits on its FIFO) is killed."""
    made = []
    yield made
    for proc in made:
        if proc.poll() is None:
            proc.kill()
        proc.wait()
        proc.stdout.close()


def sweep_child(cdir, sweeps, header_extra=None, env=None):
    header = {"cache_root": str(cdir), "limit_bytes": 0, "limit_days": 14.0, "open": []}
    header.update(header_extra or {})
    proc = subprocess.Popen(
        [sys.executable, "-I", str(SCRIPT), "evict"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        env=env if env is not None else clean_env(),
    )
    sweeps.append(proc)
    proc.stdin.write((json.dumps(header) + "\n").encode())
    proc.stdin.flush()
    return proc


def release_fifo(fifo):
    """Let a walk that waits on the FIFO go on (an empty document is no manifest)."""
    end = time.monotonic() + 10
    while time.monotonic() < end:
        try:
            fd = os.open(fifo, os.O_WRONLY | os.O_NONBLOCK)
        except OSError:
            time.sleep(0.02)
            continue
        os.write(fd, b"{}")
        os.close(fd)
        return
    raise AssertionError("nobody opened the FIFO")


def held_book(cdir, server):
    book = cdir / cache.BOOK / "stores" / cache.host_dir(server.endpoint) / BUCKET / "held"
    book.mkdir(parents=True)
    os.mkfifo(book / "manifest.json")
    return book / "manifest.json"


def lines_of(proc):
    return [
        json.loads(x[2:]) if x[:1] in "RU" else x
        for x in proc.stdout.read().decode().split("\n")
        if x
    ]


@FIFO
def test_a_root_the_parent_opens_while_the_child_walks_is_not_evicted(bucket, server, cdir, sweeps):
    two_stores(bucket, server, cdir)
    stamp(cdir, server, "a.zarr", 100)
    stamp(cdir, server, "b.zarr", 100)
    fifo = held_book(cdir, server)
    host = cache.host_dir(server.endpoint)
    proc = sweep_child(cdir, sweeps, {"open": [[str(cdir), host, BUCKET, "a.zarr"]]})
    assert proc.stdout.readline() == b"H\n"  # it walks now, and waits on the FIFO
    # this one was opened after the child began: told on the pipe
    proc.stdin.write(("A " + json.dumps([str(cdir), host, BUCKET, "b.zarr"]) + "\n").encode())
    proc.stdin.flush()
    time.sleep(0.2)
    release_fifo(fifo)
    out = lines_of(proc)
    assert proc.wait(10) == 0
    report = next(x for x in out if isinstance(x, dict))
    assert report["stores"] == [] and not report.get("cancelled")  # both are open: neither goes
    assert tree(mdir(cdir, server) / "a.zarr") == tree(bucket / "a.zarr")
    assert tree(mdir(cdir, server) / "b.zarr") == tree(bucket / "b.zarr")
    os.unlink(fifo)  # the control: with no root open both go
    assert len(cache.evict(str(cdir), 0, 14.0)["stores"]) == 2


@FIFO
@pytest.mark.parametrize("how", ["Q", "EOF", "SIGTERM"])
def test_a_cancelled_sweep_removes_nothing_by_size_or_age(bucket, server, cdir, sweeps, how):
    two_stores(bucket, server, cdir)
    stamp(cdir, server, "a.zarr", 100)
    stamp(cdir, server, "b.zarr", 100)
    fifo = held_book(cdir, server)
    before = (book_file(cdir).read_bytes(), os.stat(book_file(cdir)).st_mtime)
    proc = sweep_child(cdir, sweeps)
    assert proc.stdout.readline() == b"H\n"
    if how == "Q":
        proc.stdin.write(b"Q\n")
        proc.stdin.flush()
    elif how == "EOF":
        proc.stdin.close()
    else:
        proc.send_signal(15)
    time.sleep(0.2)
    release_fifo(fifo)
    out = lines_of(proc)
    assert proc.wait(10) == 0
    report = next(x for x in out if isinstance(x, dict))
    assert report["cancelled"] is True and report["stores"] == []
    assert tree(mdir(cdir, server) / "a.zarr") == tree(bucket / "a.zarr")
    assert tree(mdir(cdir, server) / "b.zarr") == tree(bucket / "b.zarr")
    assert (
        book_file(cdir).read_bytes(),
        os.stat(book_file(cdir)).st_mtime,
    ) == before  # no duration


@FIFO
@pytest.mark.skipif(not LINUX, reason="reads /proc")
def test_the_eviction_child_runs_at_low_priority_and_holds_no_secret(bucket, server, cdir, sweeps):
    two_stores(bucket, server, cdir)
    fifo = held_book(cdir, server)
    proc = sweep_child(cdir, sweeps)
    assert proc.stdout.readline() == b"H\n"
    with open(f"/proc/{proc.pid}/stat") as f:
        nice = int(f.read().rpartition(")")[2].split()[16])
    assert nice >= 10, nice
    assert leaks(proc.pid, [SECRET, ACCESS]) == []  # no credentials, no AWS_* name
    release_fifo(fifo)
    proc.stdin.close()
    lines_of(proc)
    assert proc.wait(10) == 0


@FIFO
@pytest.mark.skipif(not LINUX, reason="reads /proc")
def test_the_parent_gives_the_sweep_child_no_credentials(bucket, server, cdir):
    make_image(bucket, "a.zarr")
    fill_store(bucket, server, "a.zarr")
    os.unlink(cdir / cache.BOOK / "evicted")
    release = hold_the_next_sweep(cdir, server)
    try:
        _reset()
        _st, m = open_mirror(url_of("a.zarr"))
        wait_for(running_sweeps, 10, "the eviction child")
        pid = running_sweeps()[0].proc.pid
        assert leaks(pid, [SECRET, ACCESS]) == []
    finally:
        release()
    assert m.wait(30)


def test_a_sweep_child_that_does_not_start_is_swept_on_a_thread(
    bucket, server, cdir, monkeypatch, tmp_path
):
    two_stores(bucket, server, cdir)
    fake = tmp_path / "fake-python"
    fake.write_text("#!/bin/sh\nexit 3\n")
    fake.chmod(0o755)
    monkeypatch.setattr(cache, "_fill_python", lambda: str(fake))
    assert cache._Sweep(str(cdir), 10**12, 14.0).run() is None  # nothing started: the caller sweeps
    monkeypatch.setattr(cache, "_fill_python", lambda: None)
    assert cache._Sweep(str(cdir), 10**12, 14.0).run() is None
    _reset()
    os.unlink(cdir / cache.BOOK / "evicted")
    stamp(cdir, server, "a.zarr", 30)
    _st, m = open_mirror(url_of("b.zarr"))
    assert m.wait(30)
    wait_for(lambda: m.evicted is not None, 10, "the sweep on a thread")
    assert not have(cdir, server, "a.zarr") and "seconds" in m.evicted


# ---------------------------------------------------------------------------
# The interval


def book_file(cdir):
    return cdir / cache.BOOK / "evicted"


def test_a_sweep_records_how_long_it_took_in_the_shared_book_keeping(bucket, server, cdir):
    two_stores(bucket, server, cdir)
    path = book_file(cdir)
    cache.run_sweep(str(cdir))
    doc = json.loads(path.read_text())
    assert set(doc) == {"seconds", "at"} and 0 <= doc["seconds"] < 60
    mode = stat.S_IMODE(os.stat(path).st_mode)
    assert mode == 0o660, oct(mode)  # explicit, whatever the umask
    assert stat.S_IMODE(os.stat(path.parent).st_mode) == 0o2770
    assert [f for f in os.listdir(path.parent) if cache.TMP_MARK in f] == []  # atomic: no temp left
    assert cache._last_sweep_seconds(str(path)) == doc["seconds"]


def test_the_next_sweep_waits_ten_times_the_last_ones_duration(tmp_path):
    root = tmp_path / "c"
    (root / cache.BOOK).mkdir(parents=True)
    path = root / cache.BOOK / "evicted"
    now = time.time()

    def set_file(seconds, age):
        path.write_text(json.dumps({"seconds": seconds, "at": now - age}))
        os.utime(path, (now - age, now - age))

    set_file(20, 601)  # a quick sweep: the plain interval applies
    assert cache._evict_due(str(root), 600) is True
    set_file(20, 500)
    assert cache._evict_due(str(root), 600) is False
    set_file(480, 3000)  # an 8-minute sweep: not again for 80 minutes ...
    assert cache._evict_due(str(root), 600) is False
    set_file(480, 4799)
    assert cache._evict_due(str(root), 600) is False
    set_file(480, 4801)  # ... and then it is
    assert cache._evict_due(str(root), 600) is True
    assert time.time() - os.stat(path).st_mtime < 5  # the start is recorded (for the others)
    assert (
        cache._last_sweep_seconds(str(path)) == 480
    )  # and the last duration is kept until the end
    for junk in (b"", b"not json", b'{"seconds": "x"}', b'{"seconds": -4}', b"[1]"):
        path.write_bytes(junk)
        os.utime(path, (now - 601, now - 601))
        assert cache._last_sweep_seconds(str(path)) == 0.0
        assert cache._evict_due(str(root), 600) is True  # an empty or odd file is the old marker
    os.unlink(path)
    assert cache._evict_due(str(root), 600) is True and path.exists()
    assert cache._evict_due(str(root), 600) is False


def test_a_mirror_start_does_not_sweep_again_right_after_a_slow_sweep(bucket, server, cdir):
    fill_store(bucket, server, "c.zarr")
    two_stores(bucket, server, cdir)
    path = book_file(cdir)
    for seconds, swept in ((400, False), (20, True)):  # 1000 s ago: past 600 s, not past 10 x 400 s
        stamp(cdir, server, "a.zarr", 30)
        path.write_text(json.dumps({"seconds": seconds, "at": time.time() - 1000}))
        os.utime(path, (time.time() - 1000, time.time() - 1000))
        _reset()
        _st, m = open_mirror(url_of("c.zarr"))  # warm: nothing is fetched, no sweep at the end
        assert m.wait(30) and m.fetched_objects == 0
        wait_for(lambda: not any(t.name == "ngff-evict" for t in threading.enumerate()), 10)
        assert have(cdir, server, "a.zarr") is not swept, seconds
        if not swept:
            assert cache._last_sweep_seconds(str(path)) == 400.0  # untouched by the skipped sweep
