"""The fill's child processes (src/fillworker.py, started by cache.Mirror).

  - the pipe protocol, driven by hand against the stand-in S3 server: listing, fetching, skipping,
    gone, failed, the cap, and the end;
  - files written atomically (temp name, fchmod, rename), 0660 in 2770 folders, never through a
    link;
  - no secret in a child's command line or environment, and no AWS_* name there (with a negative
    control: the same check finds a secret that is put there);
  - stop on Q, EOF and SIGTERM within a second and no temp file left; a killed parent ends the
    child;
  - the in-process engine as the fallback: no interpreter, a child that does not start or never says
    hello, a child that dies mid-fill, NGFF_CACHE_FILL_PROCS=0;
  - what the child engine does for the parent: no per-key lstat, a held-back fill under the cap;
    the in-process engine's workers wait on a condition and do not poll.
Everything runs against the stand-in S3 server on 127.0.0.1 with fake keys, in tmp_path.
"""

import io
import json
import os
import signal
import stat
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest
from cachekit import ACCESS, SECRET, _reset
from cxngff import cache, fillworker, storage
from test_cache import IMG, make_image, mdir, open_mirror, source_keys, tree, url_of, wait_for

pytestmark = pytest.mark.usefixtures("isolated")  # conftest.py: fake AWS keys, no cache variables

SCRIPT = Path(__file__).resolve().parents[2] / "src" / "fillworker.py"
LINUX = os.path.isdir("/proc/self")


def clean_env():
    return {k: v for k, v in os.environ.items() if not k.startswith("AWS_")}


class Child:
    """A fillworker.py process driven by hand: its stdout lines are collected as they come."""

    def __init__(
        self, server, base, threads=2, secret=SECRET, env=None, rule=None, cache_root=None
    ):
        if cache_root is None:
            Path(base).mkdir(parents=True, exist_ok=True)
        header = {
            "endpoint": server.endpoint,
            "region": "us-east-1",
            "bucket": server.bucket,
            "base": str(base),
            "threads": threads,
            "list_threads": 2,
            "timeout": 5,
            "access_key": ACCESS,
            "secret_key": secret,
            "session_token": None,
        }
        if rule is not None:
            header["group_rule"] = rule
        if cache_root is not None:
            header["cache_root"] = str(cache_root)
        self.proc = subprocess.Popen(
            [sys.executable, "-I", str(SCRIPT)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            env=env if env is not None else clean_env(),
        )
        self.lines = []
        self._cond = threading.Condition()
        threading.Thread(target=self._read, daemon=True).start()
        self.send(json.dumps(header))

    def _read(self):
        for raw in self.proc.stdout:
            with self._cond:
                self.lines.append(raw.decode().rstrip("\n"))
                self._cond.notify_all()
        with self._cond:
            self.lines.append("EOF")
            self._cond.notify_all()

    def send(self, text):
        self.proc.stdin.write((text + "\n").encode())
        self.proc.stdin.flush()

    def find(self, prefix, timeout=10):
        """The first collected line that starts with prefix (waits for it)."""
        end = time.monotonic() + timeout
        with self._cond:
            while True:
                for line in self.lines:
                    if line.startswith(prefix):
                        return line
                left = end - time.monotonic()
                if left <= 0:
                    raise AssertionError(f"no {prefix!r} line in {self.lines}")
                self._cond.wait(left)

    def count(self, prefix):
        with self._cond:
            return sum(1 for line in self.lines if line.startswith(prefix))

    def done(self):
        """[key, nbytes, fetched] of every object reported in the E lines so far."""
        with self._cond:
            lines = [line for line in self.lines if line.startswith("E ")]
        return [item for line in lines for item in json.loads(line[2:])]

    def wait_done(self, n, timeout=10):
        end = time.monotonic() + timeout
        while len(self.done()) < n:
            if time.monotonic() > end:
                raise AssertionError(f"fewer than {n} objects done: {self.done()}")
            time.sleep(0.01)

    def batches(self):
        """The B lines so far as dicts, in order."""
        with self._cond:
            lines = [line for line in self.lines if line.startswith("B ")]
        return [json.loads(line[2:]) for line in lines]

    def listed(self):
        """{key: (size, etag)} of every key of the B lines so far."""
        return {
            k: (s, e)
            for b in self.batches()
            for k, s, e in zip(b["k"], b["s"], b["e"], strict=True)
        }

    def wait_count(self, prefix, n, timeout=10):
        end = time.monotonic() + timeout
        with self._cond:
            while sum(1 for line in self.lines if line.startswith(prefix)) < n:
                left = end - time.monotonic()
                if left <= 0:
                    raise AssertionError(f"fewer than {n} {prefix!r} lines in {self.lines}")
                self._cond.wait(left)

    def close(self):
        try:
            self.proc.stdin.close()
        except OSError:
            pass
        try:
            self.proc.wait(5)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait()


@pytest.fixture
def children():
    made = []
    yield made
    for c in made:
        c.close()


def put(bucket, name, data):
    path = bucket / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def etag_of(path):
    import hashlib

    return hashlib.md5(path.read_bytes()).hexdigest()


def alive(pid):
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    try:
        with open(f"/proc/{pid}/stat") as f:  # a zombie is gone as far as anyone cares
            return f.read().rpartition(")")[2].split()[0] != "Z"
    except OSError:
        return False


def temps(root):
    return [f for f in tree(root) if cache.TMP_MARK in f]


# ---------------------------------------------------------------------------
# The protocol


def test_the_child_lists_fetches_skips_and_reports_over_its_pipes(
    bucket, server, tmp_path, children
):
    base = tmp_path / "base"
    x = put(bucket, "a/x", b"x" * 1000)
    y = put(bucket, "a/sub/y", b"y" * 10)
    put(bucket, "b/z", b"z")
    c = Child(server, base)
    children.append(c)
    c.find("H")
    # a listing with the delimiter: the keys of the folder and its sub-folders, page by page
    c.send("L / a/")
    c.find("Y a/")
    assert c.listed() == {"a/x": (1000, etag_of(x))} and "V a/sub/" in c.lines
    assert "g" not in c.batches()[0]  # no group_rule: the parent places the keys
    assert c.lines.index("Z a/") > c.lines.index("V a/sub/")  # a page ends with Z
    c.send("L - a/")  # no delimiter: everything below
    c.wait_count("Y a/", 2)
    assert c.listed() == {"a/x": (1000, etag_of(x)), "a/sub/y": (10, etag_of(y))}
    # fetching: the file lands in the mirror, byte for byte, and is reported
    c.send(f"I 1000 {etag_of(x)} a/x")
    c.wait_done(1)
    assert c.done() == [["a/x", 1000, 1]]
    assert (base / "a" / "x").read_bytes() == x.read_bytes()
    assert (
        stat.S_IMODE((base / "a" / "x").stat().st_mode),
        stat.S_IMODE((base / "a").stat().st_mode),
    ) == (
        0o660,
        0o2770,
    )
    gets = dict(server.gets)
    c.send(f"I 1000 {etag_of(x)} a/x")  # already there with that size: skipped, no GET
    c.wait_done(2)
    assert c.done()[1] == ["a/x", 1000, 0] and server.gets == gets
    c.send("I 5 - nothing/here")  # gone from S3
    c.find("G nothing/here")
    c.send("I 10 - ../x")  # a key that could leave the mirror
    assert "unsafe" in json.loads(c.find('F ["../x"')[2:])[1]
    c.send("I 7 - a/sub/y")  # the listing says 7, S3 has 10: refused after one more try
    text = json.loads(c.find('F ["a/sub/y"')[2:])[1]
    assert "bad download" in text and "10 bytes, the listing says 7" in text
    assert not (base / "a" / "sub" / "y").exists() and not temps(base)
    c.proc.stdin.write(b"this is not a command\n")  # a line the child does not know is ignored
    c.send("Q")
    assert c.proc.wait(5) == 0
    assert c.lines[-2].startswith("X ") and c.lines[-1] == "EOF"


def test_a_failed_listing_task_is_reported_with_its_prefix(bucket, server, tmp_path, children):
    c = Child(server, tmp_path / "base")
    children.append(c)
    c.find("H")
    server.fail_503 = 10_000  # every try of the listing fails
    c.send("L - a/")
    line = c.find("U ")
    server.fail_503 = 0
    prefix, text = json.loads(line[2:])
    assert prefix == "a/" and "server error" in text and "503" in text


def test_the_cap_holds_the_child_back_and_lets_it_go(bucket, server, tmp_path, children):
    base = tmp_path / "base"
    objs = [put(bucket, f"k/{i}", bytes([i]) * 100) for i in range(6)]
    c = Child(server, base, threads=2)
    children.append(c)
    c.find("H")
    c.send("C 0")  # pause
    for i, p in enumerate(objs):
        c.send(f"I 100 {etag_of(p)} k/{i}")
    time.sleep(0.6)
    assert c.done() == [] and server.gets == {}
    c.send("C 1")
    c.wait_done(6)
    assert tree(base / "k") == {str(i): bytes([i]) * 100 for i in range(6)}


# ---------------------------------------------------------------------------
# Files


def worker_in_process(server, base):
    Path(base).mkdir(parents=True, exist_ok=True)
    return fillworker.Worker(
        {
            "endpoint": server.endpoint,
            "bucket": server.bucket,
            "base": str(base),
            "threads": 1,
            "access_key": ACCESS,
            "secret_key": SECRET,
        },
        io.BytesIO(),
    )


@pytest.mark.parametrize("mask", [0o077, 0o000])
def test_a_file_is_written_to_a_temp_name_and_renamed_0660_in_2770_folders(
    bucket, server, tmp_path, monkeypatch, mask
):
    base = tmp_path / "base"
    w = worker_in_process(server, base)
    path = os.path.join(str(base), "p", "q", "obj")
    seen = {}
    real = os.replace

    def spy(src, dst):  # the moment before the rename: the whole object is in the temp file
        seen["src"], seen["dst"] = src, dst
        seen["mode"] = stat.S_IMODE(os.stat(src).st_mode)
        seen["data"] = Path(src).read_bytes()
        seen["final_exists"] = os.path.exists(dst)
        return real(src, dst)

    old = os.umask(mask)
    try:
        monkeypatch.setattr(os, "replace", spy)
        assert w.write(path, b"0123456789" * 100)
    finally:
        os.umask(old)
    assert seen["dst"] == path and not seen["final_exists"]
    name = os.path.basename(seen["src"])
    assert name.startswith("obj" + cache.TMP_MARK) and f".{os.getpid()}." in name
    assert seen["mode"] == 0o660 and seen["data"] == b"0123456789" * 100
    assert Path(path).read_bytes() == b"0123456789" * 100 and not temps(base)
    for d in (base / "p", base / "p" / "q"):
        assert stat.S_IMODE(d.stat().st_mode) == 0o2770
    assert stat.S_IMODE(Path(path).stat().st_mode) == 0o660


def test_a_write_never_follows_a_link_out_of_the_mirror(bucket, server, tmp_path):
    base = tmp_path / "base"
    outside = tmp_path / "outside"
    outside.mkdir()
    base.mkdir()
    (base / "link").symlink_to(outside)
    w = worker_in_process(server, base)
    assert not w.write(os.path.join(str(base), "link", "obj"), b"data")  # a failed write, counted
    assert list(outside.iterdir()) == [] and not temps(base)
    (base / "afile").write_bytes(b"")
    assert not w.write(os.path.join(str(base), "afile", "obj"), b"data")  # no folder to write in
    assert not temps(base)


def test_a_folder_pruned_under_the_child_is_made_again(bucket, server, tmp_path):
    base = tmp_path / "base"
    w = worker_in_process(server, base)
    path = os.path.join(str(base), "p", "obj")
    assert w.write(path, b"one")
    os.unlink(path)
    os.rmdir(base / "p")  # another process evicted the folder: the child still believes in it
    assert w.write(path, b"two") and Path(path).read_bytes() == b"two"


def test_a_bucket_folder_pruned_before_the_child_writes_is_made_up_to_the_cache_root(
    bucket, server, tmp_path, children
):
    """Another process's eviction prunes <host>/<bucket> when it removes the bucket's last store;
    the child must not fail every write of the fill for that."""
    root = tmp_path / "cache"
    root.mkdir()
    base = root / "host_9000" / "bkt"  # not there: pruned (the parent made it before the spawn)
    x = put(bucket, "a/x", b"x" * 100)
    c = Child(server, base, cache_root=root)
    children.append(c)
    c.find("H")
    c.send(f"I 100 {etag_of(x)} a/x")
    c.wait_done(1)
    assert c.done() == [["a/x", 100, 1]] and c.count("M ") == 0, c.lines
    assert (base / "a" / "x").read_bytes() == x.read_bytes()
    for d in (root / "host_9000", base, base / "a"):
        assert stat.S_IMODE(d.stat().st_mode) == 0o2770, d
    assert not temps(root)
    c.send("Q")
    assert c.proc.wait(5) == 0


def test_the_child_is_told_the_cache_root(bucket, server, cdir, monkeypatch):
    make_image(bucket)
    headers = []
    real = cache._FillChild.send

    def spy(self, text):
        if text.startswith("{"):
            headers.append(json.loads(text))
        return real(self, text)

    monkeypatch.setattr(cache._FillChild, "send", spy)
    _st, m = open_mirror(url_of())
    assert m.wait(30) and m.state == "done"
    assert headers and all(h["cache_root"] == str(cdir) for h in headers), headers
    assert all(h["base"].startswith(str(cdir) + os.sep) for h in headers)


# ---------------------------------------------------------------------------
# Secrets


def leaks(pid, secrets):
    """What of `secrets` is in the process's command line or environment, and the AWS_* names."""
    found = []
    with open(f"/proc/{pid}/cmdline", "rb") as f:
        cmdline = f.read()
    with open(f"/proc/{pid}/environ", "rb") as f:
        environ = f.read()
    for s in secrets:
        if s.encode() in cmdline:
            found.append(f"cmdline has {s[:6]}...")
        if s.encode() in environ:
            found.append(f"environ has {s[:6]}...")
    found += [
        f"environ name {e.split(b'=')[0].decode()}"
        for e in environ.split(b"\0")
        if e.startswith(b"AWS_")
    ]
    return found


@pytest.mark.skipif(not LINUX, reason="reads /proc")
def test_a_secret_in_a_command_line_or_environment_is_found_by_the_check():
    """The negative control of the next test: the check does report what it is looking for."""
    token = "TESTTOKEN/zyxwvutsrqponmlkjihg"
    env = dict(clean_env(), AWS_SECRET_ACCESS_KEY=SECRET, AWS_SESSION_TOKEN=token)
    p = subprocess.Popen(
        [sys.executable, "-I", "-c", "import time; time.sleep(30)", SECRET], env=env
    )
    try:

        def started():  # until the exec: before it the process still shows its parent's data
            with open(f"/proc/{p.pid}/cmdline", "rb") as f:
                return b"time.sleep" in f.read()

        wait_for(started, 10, "the process to start")
        found = leaks(p.pid, [SECRET, token])
    finally:
        p.kill()
        p.wait()
    assert "cmdline has TESTSE..." in found and "environ has TESTSE..." in found
    assert "environ has TESTTO..." in found
    assert (
        "environ name AWS_SECRET_ACCESS_KEY" in found and "environ name AWS_SESSION_TOKEN" in found
    )


@pytest.mark.skipif(not LINUX, reason="reads /proc")
def test_no_secret_in_a_fill_childs_command_line_or_environment(bucket, server, cdir, monkeypatch):
    make_image(bucket)
    server.delay = 0.2  # the fill is still running while the children are looked at
    monkeypatch.setenv("AWS_SESSION_TOKEN", "TESTTOKEN/zyxwvutsrqponmlkjihg")
    monkeypatch.setenv("CHIMERAX_NGFF_S3_TIMEOUT", "30")  # other settings do reach the child
    st, key = storage.resolve(url_of())
    # the stand-in signs without a session token: take the token away from the client again, but
    # keep it in the parent's environment, which is what the children must not inherit
    st.client.credentials.session_token = None
    m = cache.start_mirror(st, key)
    try:
        wait_for(lambda: len(m._children) == 2, 10, "both children")
        pids = [c.proc.pid for c in m._children]
        for pid in pids:
            assert leaks(pid, [SECRET, "TESTTOKEN/zyxwvutsrqponmlkjihg"]) == []
            with open(f"/proc/{pid}/environ", "rb") as f:
                assert b"CHIMERAX_NGFF_S3_TIMEOUT=30" in f.read()
            with open(f"/proc/{pid}/cmdline", "rb") as f:
                assert f.read().split(b"\0")[:2] == [os.fsencode(sys.executable), b"-I"]
        wait_for(lambda: server.gets, 10, "the first GET")  # they really are filling
    finally:
        m.stop()
    for pid in pids:
        wait_for(lambda pid=pid: not alive(pid), 5, "the child to be gone")


def test_a_childs_messages_never_hold_the_secret(bucket, server, tmp_path):
    base = tmp_path / "base"
    w = worker_in_process(server, base)
    err = RuntimeError(f"boom {SECRET} and again {SECRET}")
    assert SECRET not in w.message(err) and "***" in w.message(err)
    w.secrets = []  # negative control: with nothing to hide the check would fail
    assert SECRET in w.message(err)


def test_a_wrong_secret_gives_an_error_without_the_secret(bucket, server, tmp_path, children):
    make_image(bucket)
    wrong = "WRONGSECRET/zyxwvutsrqponmlkjihgfedcba9876543210"
    c = Child(server, tmp_path / "base", secret=wrong)
    children.append(c)
    c.find("H")
    c.send("I 10 - " + IMG + "/.zgroup")
    text = c.find("F ")
    assert "access refused" in text and wrong not in text and SECRET not in text
    c.send("L - " + IMG + "/")
    text = c.find("U ")
    assert "access refused" in text and wrong not in text and SECRET not in text


# ---------------------------------------------------------------------------
# Stopping


@pytest.mark.parametrize("how", ["Q", "EOF", "SIGTERM"])
def test_the_child_stops_within_a_second_and_leaves_no_temp_file(bucket, server, tmp_path, how):
    base = tmp_path / "base"
    objs = [put(bucket, f"k/{i}", os.urandom(2000)) for i in range(12)]
    server.delay = 0.3
    c = Child(server, base, threads=3)
    try:
        c.find("H")
        for i, p in enumerate(objs):
            c.send(f"I 2000 {etag_of(p)} k/{i}")
        wait_for(lambda: len(server.get_order) >= 3, 5, "the first GETs")
        t0 = time.monotonic()
        if how == "Q":
            c.send("Q")
        elif how == "EOF":
            c.proc.stdin.close()
        else:
            c.proc.send_signal(signal.SIGTERM)
        assert c.proc.wait(5) == 0
        assert time.monotonic() - t0 < 1.0 + 0.5, time.monotonic() - t0
    finally:
        c.close()
    assert not temps(base)
    done = [k for k in tree(base)]
    assert len(done) < 12  # it stopped taking work; and what was written is whole
    for rel in done:
        assert (base / rel).read_bytes() == (bucket / rel).read_bytes()


def test_the_child_does_not_wait_for_a_server_that_never_answers(bucket, server, tmp_path):
    base = tmp_path / "base"
    p = put(bucket, "k/0", b"abc")
    c = Child(server, base)
    try:
        c.find("H")
        server.hang = True
        c.send(f"I 3 {etag_of(p)} k/0")
        wait_for(lambda: server.requests, 5, "the request")
        t0 = time.monotonic()
        c.send("Q")
        assert c.proc.wait(5) == 0
        assert time.monotonic() - t0 < fillworker.JOIN_WAIT + 0.7
    finally:
        server.hang = False
        c.close()
    assert not temps(base)


LAUNCHER = r"""
import json, os, subprocess, sys, time
p = subprocess.Popen([sys.executable, "-I", sys.argv[1]], stdin=subprocess.PIPE,
                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
p.stdin.write((sys.argv[2] + "\n").encode()); p.stdin.flush()
print(p.pid, flush=True)
time.sleep(60)
"""


@pytest.mark.skipif(not LINUX, reason="reads /proc")
def test_a_killed_parent_ends_the_child(bucket, server, tmp_path):
    header = json.dumps(
        {
            "endpoint": server.endpoint,
            "bucket": server.bucket,
            "base": str(tmp_path),
            "threads": 2,
            "access_key": ACCESS,
            "secret_key": SECRET,
        }
    )
    launcher = subprocess.Popen(
        [sys.executable, "-c", LAUNCHER, str(SCRIPT), header], stdout=subprocess.PIPE
    )
    pid = int(launcher.stdout.readline())
    try:
        wait_for(lambda: alive(pid), 5, "the child")
        time.sleep(0.5)  # it is up and listening
        launcher.kill()
        launcher.wait()
        t0 = time.monotonic()
        wait_for(lambda: not alive(pid), 3, "the child to see EOF and exit")
        assert time.monotonic() - t0 < 2.0
    finally:
        launcher.kill()
        if alive(pid):
            os.kill(pid, signal.SIGKILL)


# ---------------------------------------------------------------------------
# Falling back to the in-process engine


def filled_in_process(bucket, server, cdir, m, note):
    assert m.wait(30) and m.state == "done" and m.failed == 0, (m.state, m.error, m.last_error)
    assert m._children == [] and note in (m.fill_note or ""), m.fill_note
    assert tree(mdir(cdir, server) / IMG) == tree(bucket / IMG)
    assert m.progress().objects_done == len(source_keys(bucket, IMG + "/"))


def test_without_an_interpreter_the_fill_runs_in_process_and_says_so(
    bucket, server, cdir, monkeypatch
):
    make_image(bucket)
    monkeypatch.setattr(cache, "_fill_python", lambda: None)
    _st, m = open_mirror(url_of())
    filled_in_process(bucket, server, cdir, m, "no Python interpreter")


def test_the_interpreter_is_found_under_sys_prefix_when_the_launcher_is_not_python(
    tmp_path, monkeypatch
):
    prefix = tmp_path / "prefix"
    (prefix / "bin").mkdir(parents=True)
    v = sys.version_info
    exe = prefix / "bin" / f"python{v[0]}.{v[1]}"
    exe.write_text("#!/bin/sh\n")
    exe.chmod(0o755)
    with monkeypatch.context() as mp:
        mp.setattr(sys, "prefix", str(prefix))
        mp.setattr(sys, "executable", str(tmp_path / "ChimeraX"))
        assert cache._fill_python() == str(exe)
        exe.unlink()
        assert cache._fill_python() is None
    assert cache._fill_python() == sys.executable  # a plain Python is used as it is


def fake_python(tmp_path, body):
    path = tmp_path / "fake-python"
    path.write_text("#!/bin/sh\n" + body)
    path.chmod(0o755)
    return str(path)


@pytest.mark.skipif(not LINUX, reason="shell script as interpreter, /proc")
def test_a_child_that_exits_at_once_means_the_in_process_engine(
    bucket, server, cdir, tmp_path, monkeypatch
):
    make_image(bucket)
    monkeypatch.setattr(cache, "_fill_python", lambda: fake_python(tmp_path, "exit 3\n"))
    _st, m = open_mirror(url_of())
    filled_in_process(bucket, server, cdir, m, "not started")


@pytest.mark.skipif(not LINUX, reason="shell script as interpreter, /proc")
def test_a_child_that_never_says_hello_is_killed_and_the_in_process_engine_is_used(
    bucket, server, cdir, tmp_path, monkeypatch
):
    make_image(bucket)
    pidfile = tmp_path / "pid"
    monkeypatch.setattr(
        cache,
        "_fill_python",
        lambda: fake_python(tmp_path, f"echo $$ > {pidfile}\nexec sleep 60\n"),
    )
    monkeypatch.setattr(cache, "HELLO_TIMEOUT", 0.5)
    t0 = time.monotonic()
    _st, m = open_mirror(url_of(), wait=False)
    assert m.wait(30)
    filled_in_process(bucket, server, cdir, m, "not started")
    assert time.monotonic() - t0 < 10
    pid = int(pidfile.read_text())
    wait_for(lambda: not alive(pid), 5, "the silent child to be killed")


def test_procs_0_is_the_in_process_engine(bucket, server, cdir, monkeypatch):
    make_image(bucket)
    monkeypatch.setenv("NGFF_CACHE_FILL_PROCS", "0")
    assert cache.fill_procs() == 0
    _st, m = open_mirror(url_of())
    filled_in_process(bucket, server, cdir, m, "NGFF_CACHE_FILL_PROCS=0")


def test_the_settings():
    assert cache.fill_procs({}) == 2
    assert cache.fill_procs({"NGFF_CACHE_FILL_PROCS": "3"}) == 3
    assert cache.fill_procs({"NGFF_CACHE_FILL_PROCS": "0"}) == 0
    assert cache.fill_procs({"NGFF_CACHE_FILL_PROCS": "junk"}) == 2


def test_a_child_that_dies_mid_fill_hands_the_rest_to_the_in_process_engine(
    bucket, server, cdir, monkeypatch
):
    make_image(bucket, nt=8)
    server.delay = 0.05
    monkeypatch.setenv("NGFF_CACHE_FILL_CONNECTIONS", "4")
    _st, m = open_mirror(url_of())
    wait_for(lambda: len(server.get_order) >= 6, 10, "the fill under way")
    victim = m._children[0].proc
    victim.kill()
    assert m.wait(60), m.progress()
    assert m.state == "done" and m.failed == 0, (m.error, m.last_error)
    assert "exited" in (m.fill_note or ""), m.fill_note
    assert tree(mdir(cdir, server) / IMG) == tree(bucket / IMG)
    p = m.progress()
    assert p.objects_done == p.objects_total == len(source_keys(bucket, IMG + "/"))
    wait_for(lambda: victim.poll() is not None, 5)


def test_a_child_that_dies_while_listing_hands_the_listing_over_too(
    bucket, server, cdir, monkeypatch
):
    make_image(bucket)
    server.list_delay = 0.6
    _st, m = open_mirror(url_of(), wait=False)
    wait_for(lambda: len(m._children) == 2, 10, "the children")
    for c in list(m._children):
        c.proc.kill()
    assert m.wait_listed(30) and m.wait(60), (m.state, m.error)
    assert m.state == "done" and m.failed == 0, (m.error, m.last_error)
    assert m.error is None and tree(mdir(cdir, server) / IMG) == tree(bucket / IMG)
    keys = source_keys(bucket, IMG + "/")
    assert m.progress().objects_total == len(keys)
    st, _ = storage.resolve(url_of())
    assert st.list(IMG + "/0/") == source_keys(bucket, IMG + "/0/")  # the manifest is complete


def kill_and_settle(children):
    """Kill the children and wait until each one's reader has finished (its _child_gone call
    has returned)."""
    for c in children:
        c.proc.kill()
    for c in children:
        c.reader.join(10)
        assert c.dead and not c.reader.is_alive()


def test_a_child_that_dies_before_the_parent_uses_children_still_falls_back(
    bucket, server, cdir, monkeypatch
):
    """Dead after its hello and before _use_children is set: _child_gone found nothing to do."""
    make_image(bucket)
    real = cache.Mirror._spawn_children

    def spawn_then_kill(self):
        ok = real(self)
        assert ok and not self._use_children
        kill_and_settle(self._children)
        return ok

    monkeypatch.setattr(cache.Mirror, "_spawn_children", spawn_then_kill)
    _st, m = open_mirror(url_of(), wait=False)
    assert m.wait_listed(20) and m.wait(30), (m.state, m.error, m.fill_note)
    assert m.state == "done" and m.failed == 0 and m.error is None
    assert "exited" in (m.fill_note or ""), m.fill_note
    assert tree(mdir(cdir, server) / IMG) == tree(bucket / IMG)


def test_a_child_that_dies_between_the_listers_making_and_its_start_hands_the_listing_over(
    bucket, server, cdir, monkeypatch
):
    make_image(bucket)
    real = cache._Lister.__init__

    def made_then_children_die(self, mirror, old, entries):
        real(self, mirror, old, entries)
        assert self.remote and mirror._lister is None  # not assigned yet: _fall_back cannot
        kill_and_settle(list(mirror._children))  # reach it
        assert not mirror._use_children  # _fall_back has run

    monkeypatch.setattr(cache._Lister, "__init__", made_then_children_die)
    _st, m = open_mirror(url_of(), wait=False)
    assert m.wait_listed(20) and m.wait(30), (m.state, m.error, m.fill_note)
    assert m.state == "done" and m.failed == 0 and m.error is None
    assert "exited" in (m.fill_note or ""), m.fill_note
    assert tree(mdir(cdir, server) / IMG) == tree(bucket / IMG)
    assert m.progress().objects_total == len(source_keys(bucket, IMG + "/"))


# ---------------------------------------------------------------------------
# The parent's side


def test_the_parent_makes_no_per_key_lstat_when_children_fill(
    bucket, server, cdir, monkeypatch, engine
):
    make_image(bucket)
    _st, m = open_mirror(url_of())
    assert m.wait(30) and m.state == "done"
    keys = source_keys(bucket, IMG + "/")
    _reset()  # a warm open: everything is on disk, and so is the manifest
    server.reset_counters()
    # something is missing and something has the wrong size: the child finds both itself
    missing = mdir(cdir, server) / keys[0]
    missing.unlink()
    short = mdir(cdir, server) / keys[1]
    short.write_bytes(short.read_bytes()[:-1])
    calls = []
    real = cache.MirrorStore.cached_ok

    def counting(self, full, size):
        calls.append(full)
        return real(self, full, size)

    monkeypatch.setattr(cache.MirrorStore, "cached_ok", counting)
    _st2, m2 = open_mirror(url_of())
    assert m2.wait(30) and m2.state == "done" and m2.failed == 0
    assert set(server.gets) == {keys[0], keys[1]}
    assert tree(mdir(cdir, server) / IMG) == tree(bucket / IMG)
    if engine == "child":
        assert calls == []  # not one lstat in the parent: the children looked
        assert m2.initial_objects == len(keys) - 2  # and said which were there already
    else:
        assert len(calls) >= len(keys)  # the control: the in-process engine looks at every key
        assert m2.initial_objects == len(keys) - 2


def test_children_listing_gives_the_same_manifest_as_listing_in_process(
    bucket, server, cdir, monkeypatch
):
    make_image(bucket)
    server.max_page = 7
    manifests = {}
    for mode in ("2", "0"):
        _reset()
        monkeypatch.setenv("NGFF_CACHE_FILL_PROCS", mode)
        monkeypatch.setenv("NGFF_CACHE_DIR", str(cdir) + mode)
        st, key = storage.resolve(url_of())
        m = cache.start_mirror(st, key)
        assert m.wait(30) and m.state == "done" and m.error is None
        manifests[mode] = dict(st._roots[IMG].manifest.entries)
        assert st._roots[IMG].manifest.complete
    assert manifests["2"] == manifests["0"] and len(manifests["2"]) > 20


def test_the_cap_pauses_the_children_while_the_viewer_reads(bucket, server, cdir, monkeypatch):
    make_image(bucket)
    monkeypatch.setattr(cache, "FILL_CHILD_BUSY_CAP", 0)
    st, key = storage.resolve(url_of())
    st._fg_active = 1  # the viewer is reading
    m = cache.start_mirror(st, key, None)
    try:
        assert m.wait_listed(10)
        time.sleep(0.8)
        assert server.gets == {} and not m.done  # listed and queued, nothing fetched
        assert m.progress().objects_total > 0 and m.progress().objects_done == 0
        st._leave_fg()  # the viewer is done: the fill goes
        assert m.wait(30) and m.state == "done" and m.failed == 0
        assert tree(mdir(cdir, server) / IMG) == tree(bucket / IMG)
    finally:
        st._fg_active = 0
        m.stop()


def test_the_cap_gives_the_children_a_share_while_the_viewer_reads(
    bucket, server, cdir, monkeypatch
):
    make_image(bucket)
    monkeypatch.setattr(cache, "FILL_CHILD_BUSY_CAP", 2)
    monkeypatch.setenv("NGFF_CACHE_FILL_CONNECTIONS", "8")
    server.delay = 0.15
    st, key = storage.resolve(url_of())
    st._fg_active = 1
    m = cache.start_mirror(st, key, None)
    try:
        wait_for(lambda: len(server.get_order) >= 4, 20, "some GETs")
        times = sorted(server.get_times)
        # two children share a cap of 2 (one request each): a GET takes 0.15 s, so at most 2 can
        # start in any 0.1 s window (8 connections would start 8 at once)
        for i in range(len(times) - 3):
            assert times[i + 2] - times[i] > 0.1, times
        st._leave_fg()
        assert m.wait(60) and m.state == "done"
    finally:
        st._fg_active = 0
        m.stop()


def test_in_process_workers_wait_on_a_condition_and_do_not_poll(bucket, server, cdir, monkeypatch):
    make_image(bucket)
    monkeypatch.setenv("NGFF_CACHE_FILL_PROCS", "0")
    calls = []
    real = cache.Mirror._take_slot

    def counting(self):
        calls.append(time.monotonic())
        return real(self)

    monkeypatch.setattr(cache.Mirror, "_take_slot", counting)
    st, key = storage.resolve(url_of())
    st._fg_active = 1  # the viewer reads: the fill is held to FILL_BUSY_CAP requests ...
    monkeypatch.setattr(cache, "FILL_BUSY_CAP", 0)  # ... which here is none at all
    m = cache.start_mirror(st, key, None, connections=8)
    try:
        assert m.wait_listed(10)
        calls.clear()
        time.sleep(1.0)
        # 8 workers held back for a second: a 5 ms poll makes about 1600 calls, waiting on the
        # condition (woken by the end of a read or of a request) makes a handful
        assert len(calls) < 100, len(calls)
        assert server.gets == {}
        t0 = time.monotonic()
        st._leave_fg()  # the viewer is done; the workers wake, wait out the hold-off, and go
        wait_for(lambda: server.gets, 5, "the fill to go on")
        assert time.monotonic() - t0 < 1.0
        assert m.wait(30) and m.state == "done" and m.failed == 0
    finally:
        st._fg_active = 0
        m.stop()
