"""External freeze watchdog for one ChimeraX harness run.

Plain Python, no ChimeraX (run with `python3 -I`):
  python3 -I tests/chimerax/watchdog.py STACKS [--threshold 1.5] [--wait-start 600]

STACKS is the stacks file a harness run writes when NGFF_FREEZE_STACKS is set (faulthandler, all
threads). The same run rewrites STACKS.beat in place every 100 ms from the main thread, as one
fixed-width line "<pid> <time.time()>". The watchdog reads the pid and the beat time from it and,
while the beat is older than --threshold seconds, sends SIGUSR1 to that pid (at most once per
second) so faulthandler dumps every thread's stack into STACKS, and logs what /proc and
nvidia-smi say about the process at that moment.

Derived paths:
  STACKS.beat          read: pid and last beat time
  STACKS.stop          read: the caller touches it after the run; the watchdog then ends
  STACKS.freeze.log    appended: one block per signal sent while the beat is stale (per-thread
                       state, VmRSS, VmHWM, vmstat counters, nvidia-smi), one line per stale
                       episode (start, end, length)
  STACKS.baseline.log  appended: a short block every 5 s while the beat is fresh (RSS, vmstat
                       counters, nvidia-smi)

Ends (exit 0) when STACKS.stop exists, when the process is gone, or when no beat file appeared
within --wait-start seconds. Prints a one-line summary (stale episodes, longest stale seconds).

Safety: it signals only the pid named in the beat file, and only if /proc/<pid>/comm or
/proc/<pid>/cmdline looks like ChimeraX or python. It never kills anything.
"""

import argparse
import os
import re
import signal
import subprocess
import sys
import time

SYSCALLS = {
    0: "read",
    1: "write",
    3: "close",
    5: "fstat",
    7: "poll",
    8: "lseek",
    9: "mmap",
    10: "mprotect",
    11: "munmap",
    12: "brk",
    16: "ioctl",
    17: "pread64",
    18: "pwrite64",
    19: "readv",
    20: "writev",
    23: "select",
    25: "mremap",
    28: "madvise",
    35: "nanosleep",
    44: "sendto",
    45: "recvfrom",
    46: "sendmsg",
    47: "recvmsg",
    61: "wait4",
    72: "fcntl",
    74: "fsync",
    75: "fdatasync",
    202: "futex",
    217: "getdents64",
    230: "clock_nanosleep",
    232: "epoll_wait",
    257: "openat",
    262: "newfstatat",
    270: "pselect6",
    271: "ppoll",
    281: "epoll_pwait",
    285: "fallocate",
    295: "preadv",
    441: "epoll_pwait2",
}
FD_FIRST = {0, 1, 16, 17, 18, 19, 20, 74, 75, 285, 295, 8, 72, 217, 45, 44, 47, 46, 3, 5}
VMSTAT_KEYS = (
    "allocstall_",
    "compact_stall",
    "pgscan_direct",
    "pgsteal_direct",
    "thp_fault_alloc",
    "pswpin",
    "pswpout",
)
TICK = 0.2  # seconds between beat checks
SIGNAL_EVERY = 1.0  # at most one SIGUSR1 per this many seconds while stale
BASELINE_EVERY = 5.0


def stamp(t=None):
    t = time.time() if t is None else t
    return time.strftime("%H:%M:%S", time.localtime(t)) + f".{int((t % 1) * 1000):03d}"


def read(path, limit=200000):
    try:
        with open(path, errors="replace") as f:
            return f.read(limit)
    except Exception as e:  # noqa: BLE001
        return f"<{type(e).__name__}: {e}>"


def alive(pid):
    s = read(f"/proc/{pid}/stat")
    if s.startswith("<"):
        return False
    m = re.search(r"\) (\S)", s)
    return bool(m) and m.group(1) not in ("Z", "X")


def read_beat(path):
    """(pid, beat time) from the beat file, or None while it is missing, empty or half-written."""
    m = re.match(r"\s*(\d+) (\d+\.\d+)\s*$", read(path, 128))
    return (int(m.group(1)), float(m.group(2))) if m else None


def looks_signalable(pid):
    comm = read(f"/proc/{pid}/comm", 64).strip().lower()
    cmdline = read(f"/proc/{pid}/cmdline", 4096).replace("\0", " ").lower()
    return any(w in text for text in (comm, cmdline) for w in ("chimerax", "python"))


def thread_line(pid, tid, with_syscall):
    s = read(f"/proc/{pid}/task/{tid}/stat")
    m = re.match(r"(\d+) \((.*)\) (\S) (.*)", s, re.S)
    if not m:
        return f"  tid {tid}: {s.strip()}"
    f = m.group(4).split()
    # fields after the state: ppid(0) pgrp session tty tpgid flags minflt(6) cminflt majflt(8)
    # cmajflt utime(10) ..
    utime, stime = int(f[10]), int(f[11])
    minflt, majflt = int(f[6]), int(f[8])
    cpu = f[35] if len(f) > 35 else "?"
    wchan = read(f"/proc/{pid}/task/{tid}/wchan", 128).strip()
    out = (
        f"  tid {tid} {m.group(2)!r} state={m.group(3)} utime={utime} stime={stime} "
        f"minflt={minflt} majflt={majflt} cpu={cpu} wchan={wchan}"
    )
    if with_syscall:
        sc = read(f"/proc/{pid}/task/{tid}/syscall", 256).strip()
        out += f" syscall=[{sc}]"
        parts = sc.split()
        try:
            nr = int(parts[0])
            name = SYSCALLS.get(nr, f"nr{nr}")
            args = [int(a, 16) for a in parts[1:7]]
            out += f" ({name})"
            if nr in FD_FIRST or nr == 9:
                fd = args[0] if nr != 9 else args[4]
                if nr == 9 and fd >= 2**31:
                    fd = -1
                if 0 <= fd < 100000:
                    try:
                        out += f" fd{fd}->{os.readlink(f'/proc/{pid}/fd/{fd}')}"
                    except OSError as e:
                        out += f" fd{fd}->?{e.strerror}"
            if nr == 202:
                out += f" futex_addr={args[0]:#x} op={args[1] & 0x7F} val={args[2]:#x}"
        except (ValueError, IndexError):
            pass
    return out


def status_line(pid):
    keys = ("VmRSS", "RssAnon", "RssFile", "RssShmem", "VmSwap", "VmHWM", "Threads")
    d = {}
    for ln in read(f"/proc/{pid}/status").splitlines():
        k, _, v = ln.partition(":")
        if k in keys:
            d[k] = v.strip()
    return " ".join(f"{k}={d.get(k, '?')}" for k in keys)


def vmstat_line():
    d = []
    for ln in read("/proc/vmstat").splitlines():
        k, _, v = ln.partition(" ")
        if any(k.startswith(p) for p in VMSTAT_KEYS):
            d.append(f"{k}={v}")
    return " ".join(d)


def run_cmd(cmd, timeout=6):
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return (r.stdout + r.stderr).strip()
    except subprocess.TimeoutExpired:
        return f"<timeout {timeout}s: {' '.join(cmd)}>"
    except Exception as e:  # noqa: BLE001
        return f"<{type(e).__name__}: {e}>"


def block(pid, title, f, threads=True):
    f.write(f"=== {title} wall={stamp()} epoch={time.time():.3f}\n")
    if threads:
        task_dir = f"/proc/{pid}/task"
        tids = sorted(int(t) for t in os.listdir(task_dir)) if os.path.isdir(task_dir) else []
        for tid in tids:
            f.write(thread_line(pid, tid, with_syscall=True) + "\n")
    f.write(f"status: {status_line(pid)}\n")
    f.write("vmstat: " + vmstat_line() + "\n")
    f.write("nvidia-smi:\n" + run_cmd(["nvidia-smi"]) + "\n")
    f.flush()


def size(p):
    return os.path.getsize(p) if os.path.exists(p) else 0


def wait_for_beat(beat, stop, wait_start):
    """The pid in the beat file once it appears; None if the stop file or timeout comes first."""
    t0 = time.time()
    while True:
        if os.path.exists(stop):
            return None
        b = read_beat(beat)
        if b:
            return b[0]
        if time.time() - t0 > wait_start:
            return None
        time.sleep(TICK)


def watch(pid, stacks, threshold, flog, blog):
    """Returns (stale episodes, longest stale seconds)."""
    beat, stop = stacks + ".beat", stacks + ".stop"
    episodes = 0
    longest = 0.0
    ep_t0 = None  # beat time at which the current stale episode started
    last_signal = 0.0
    last_base = 0.0
    last_age = 0.0
    dump_no = 0

    def end_episode(t_end):
        nonlocal ep_t0, longest
        length = t_end - ep_t0
        longest = max(longest, length)
        flog.write(
            f"##### episode {episodes} over: start {stamp(ep_t0)} end {stamp(t_end)} "
            f"length {length:.2f} s\n"
        )
        flog.flush()
        ep_t0 = None

    while True:
        if os.path.exists(stop):
            break
        if not alive(pid):
            flog.write(f"process {pid} gone at {stamp()}\n")
            break
        b = read_beat(beat)
        t = time.time()
        if b is not None and b[0] == pid:
            last_age = t - b[1]
            if last_age > threshold:
                if ep_t0 is None:
                    episodes += 1
                    dump_no = 0
                    ep_t0 = b[1]
                    last_signal = 0.0
                    flog.write(
                        f"\n##### episode {episodes} stale since {stamp(b[1])} "
                        f"(age {last_age:.2f} s)\n"
                    )
                if t - last_signal >= SIGNAL_EVERY:
                    dump_no += 1
                    last_signal = t
                    before = size(stacks)
                    flog.write(
                        f"--- episode {episodes} dump {dump_no} at {stamp()} "
                        f"beat_age={last_age:.2f} s stacks bytes before={before}\n"
                    )
                    try:
                        os.kill(pid, signal.SIGUSR1)
                    except ProcessLookupError:
                        pass
                    time.sleep(0.15)
                    after = size(stacks)
                    for _ in range(10):
                        time.sleep(0.05)
                        a2 = size(stacks)
                        if a2 == after:
                            break
                        after = a2
                    flog.write(
                        f"stacks bytes after={after} (this dump = bytes {before}..{after})\n"
                    )
                    block(pid, f"stale episode {episodes} dump {dump_no}", flog)
            else:
                if ep_t0 is not None:
                    end_episode(t)
                if t - last_base >= BASELINE_EVERY:
                    last_base = t
                    block(pid, "baseline", blog, threads=False)
        flog.flush()
        time.sleep(TICK)
    if ep_t0 is not None:
        end_episode(time.time())  # the run ended while the beat was still stale
    return episodes, longest


def main():
    ap = argparse.ArgumentParser(
        description="Watch a ChimeraX harness beat file and dump stacks while it is stale."
    )
    ap.add_argument("stacks", help="the faulthandler stacks file (NGFF_FREEZE_STACKS) of the run")
    ap.add_argument(
        "--threshold", type=float, default=1.5, help="beat age in seconds that counts as stale"
    )
    ap.add_argument(
        "--wait-start",
        type=float,
        default=600.0,
        help="seconds to wait for the beat file to appear",
    )
    a = ap.parse_args()
    beat, stop = a.stacks + ".beat", a.stacks + ".stop"

    pid = wait_for_beat(beat, stop, a.wait_start)
    if pid is None:
        print(
            f"watchdog: no beat file {beat} (stop file or {a.wait_start:.0f} s timeout first); "
            "nothing to watch"
        )
        return 0
    with open(a.stacks + ".freeze.log", "a") as flog, open(a.stacks + ".baseline.log", "a") as blog:
        comm = read(f"/proc/{pid}/comm", 64).strip()
        flog.write(f"watchdog armed pid={pid} comm={comm!r} threshold={a.threshold} at {stamp()}\n")
        flog.flush()
        if not looks_signalable(pid):
            flog.write("process does not look like ChimeraX or python: no signals will be sent\n")
            print(
                f"watchdog: pid {pid} ({comm}) does not look like ChimeraX or python; not watching"
            )
            return 0
        episodes, longest = watch(pid, a.stacks, a.threshold, flog, blog)
    print(f"watchdog: pid {pid}: {episodes} stale episode(s), longest stale {longest:.2f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
