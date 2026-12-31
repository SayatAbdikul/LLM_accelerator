#!/usr/bin/env python3
"""Run a list of jobs, several at a time, each through sup.py on its own idle CPU.

usage: pool.py QUEUE_NAME JOBS.json

JOBS.json: [{"name": ..., "cmd": [...], "timeout": seconds, "after": [names], "group": str or null,
             "disk": transient bytes, "ram": bytes, "env": {...}, "core": "P" | "E" | absent}, ...]
"after" may name a job of another queue; it is pending until that job's sup.py record exists.

Rules
- At most MAX jobs across every pool instance (file $SCRATCH/pool/MAX, re-read before each start; default 4).
- A CPU is taken only if it is idle (and, for a performance core, its sibling thread is idle too), so no job that
  somebody else started shares a core with ours.  Reservations are lock files in $SCRATCH/pool/cpu, so several
  pool instances cooperate.  If nothing of ours is running anywhere and no CPU is idle, one job starts on the least
  busy CPU (the earlier single-job behaviour).
- A job starts only if counted disk, less the run files that exist right now, plus the transient estimates of
  every running job of every queue, plus its own estimate stays under 7.5e9 bytes, and MemAvailable stays above
  its RAM estimate + 12 GiB.
- Jobs start in list order.  (Version 1, kept as pool_v1.py, measured CPU load once per waiting job; with a long
  list a core that became free went to whichever job was being examined at that moment, and its disk projection
  did not include jobs of other queue instances.  Both are fixed here: one load measurement per core class per
  pass, and the transient estimate of each running job is stored in its CPU lock for every queue to read.)
- A job whose "after" job failed or was not run is not run.  After a failure in a group, jobs of that group that
  have not started are not run (the failed branch stops; other groups continue).
- Every job gets its own sup.py record (runs/NAME.json, logs/NAME.log, ledger.csv).  Status: pool/QUEUE_NAME.tsv.
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

PKG = Path(os.environ["PKG"]); SCRATCH = Path(os.environ["SCRATCH"]); PYTHON = os.environ["PYTHON"]
LOCKS = SCRATCH / "pool" / "cpu"
MAXFILE = SCRATCH / "pool" / "MAX"
STOP = SCRATCH / "pool" / "STOP"
PRIOR_BYTES = 5_617_730
DISK_LIMIT = 7_500_000_000
TRANSIENT_DIRS = [SCRATCH / "s4" / "gpt2" / "tmp"]     # where the section 4 jobs keep program images and dumps
RAM_RESERVE = 12 * 1024 ** 3
P_PAIRS = [(2 * k, 2 * k + 1) for k in range(8)]
E_CORES = list(range(16, 24))


def cpu_busy(interval=2.0):
    def snap():
        out = {}
        for line in open("/proc/stat"):
            if line.startswith("cpu") and line[3].isdigit():
                f = line.split(); v = list(map(int, f[1:9]))
                out[int(f[0][3:])] = (sum(v), v[3] + v[4])
        return out
    a = snap(); time.sleep(interval); b = snap()
    return {c: 100.0 * (1 - (b[c][1] - a[c][1]) / max(1, b[c][0] - a[c][0])) for c in a}


def alive(pid):
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def held():
    """CPU id -> job tag, for CPUs reserved by live pool instances; stale locks (dead owner) are removed."""
    out = {}
    for f in LOCKS.glob("*"):
        try:
            owner, tag = f.read_text().split()[:2]
            owner = int(owner)
        except (ValueError, OSError):
            continue
        if alive(owner):
            out[int(f.name)] = tag
        else:
            f.unlink(missing_ok=True)
    return out


def declared():
    """job tag -> transient disk estimate, for every running job of every queue instance (from the CPU locks;
    a lock written by version 1 has no estimate, so one is taken from the job name)."""
    out = {}
    for f in LOCKS.glob("*"):
        try:
            fields = f.read_text().split()
            owner, tag = int(fields[0]), fields[1]
        except (ValueError, OSError, IndexError):
            continue
        if not alive(owner):
            continue
        if len(fields) > 2:
            out[tag] = int(fields[2])
        else:
            out[tag] = 1_400_000_000 if "_b16_" in tag else (800_000_000 if "_b1_" in tag else 1_000_000_000)
    return out


def transient_now():
    out = subprocess.run(["du", "-s", "-B1", *[str(d) for d in TRANSIENT_DIRS if d.exists()]],
                         capture_output=True, text=True).stdout
    return sum(int(line.split()[0]) for line in out.splitlines() if line.strip())


def reserve(cpus, tag, disk=0):
    done = []
    for c in cpus:
        try:
            fd = os.open(LOCKS / str(c), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            for d in done:
                (LOCKS / str(d)).unlink(missing_ok=True)
            return False
        os.write(fd, f"{os.getpid()} {tag} {int(disk)}\n".encode()); os.close(fd)
        done.append(c)
    return True


def release(cpus):
    for c in cpus:
        (LOCKS / str(c)).unlink(missing_ok=True)


def pick(nothing_running, tag, core=None, disk=0):
    """Return (cpu to pin to, cpus reserved, description) or None.  core="P" accepts a performance core only
    (for a job with a fixed per-step time limit), core="E" an efficiency core only."""
    busy = cpu_busy()
    taken = held()
    for a, b in sorted(P_PAIRS if core != "E" else [], key=lambda p: busy[p[0]] + busy[p[1]]):
        if a in taken or b in taken or max(busy[a], busy[b]) >= 15:
            continue
        if reserve((a, b), tag, disk):
            return a, (a, b), "performance core, both threads idle"
    for c in sorted(E_CORES if core != "P" else [], key=lambda c: busy[c]):
        if c in taken or busy[c] >= 15:
            continue
        if reserve((c,), tag, disk):
            return c, (c,), "efficiency core, idle"
    if nothing_running and not taken and core is None:
        c = min((c for c in busy), key=lambda c: busy[c])
        if reserve((c,), tag, disk):
            return c, (c,), "least busy CPU (none idle)"
    return None


def counted_disk():
    out = subprocess.run(["du", "-s", "-B1", str(SCRATCH), str(PKG)], capture_output=True, text=True).stdout
    return PRIOR_BYTES + sum(int(line.split()[0]) for line in out.splitlines() if line.strip())


def mem_available():
    for line in open("/proc/meminfo"):
        if line.startswith("MemAvailable"):
            return int(line.split()[1]) * 1024
    return 0


def external_state(name):
    """ok / failed / pending / unknown for a job of another queue: its sup.py record if it has finished, else its
    line in that queue's status file."""
    rec = PKG / "runs" / f"{name}.json"
    if rec.exists():
        try:
            r = json.loads(rec.read_text())
        except ValueError:
            return "pending"                                   # being written
        return "ok" if r.get("exit_code") == 0 and not r.get("killed") else "failed"
    seen = []                                                  # the name may be listed by an earlier queue as well
    for tsv in (PKG / "pool").glob("*.tsv"):
        for line in tsv.read_text().splitlines()[1:]:
            f = line.split("\t")
            if f[0] == name:
                seen.append(f[1])
    if any(x in ("waiting", "running", "ok") for x in seen):
        return "pending"
    return "failed" if seen else "unknown"


def limit():
    try:
        return max(1, int(MAXFILE.read_text().split()[0]))
    except (OSError, ValueError, IndexError):
        return 4


def main():
    queue, jobs_file = sys.argv[1], Path(sys.argv[2])
    jobs = json.loads(jobs_file.read_text())
    names = [j["name"] for j in jobs]
    assert len(names) == len(set(names)), "duplicate job names"
    for j in jobs:
        assert not (PKG / "runs" / f"{j['name']}.json").exists(), f"run name already used: {j['name']}"
        for a in j.get("after", []):
            assert a in names or external_state(a) != "unknown", f"unknown dependency {a}"
    LOCKS.mkdir(parents=True, exist_ok=True)
    status_path = PKG / "pool" / f"{queue}.tsv"
    status_path.parent.mkdir(parents=True, exist_ok=True)
    assert not status_path.exists(), f"queue name already used: {queue}"
    state = {n: "waiting" for n in names}          # waiting | running | ok | failed | not run: ...
    running = {}                                   # name -> (Popen, cpus, started)
    failed_groups = set()
    by_name = {j["name"]: j for j in jobs}

    def write():
        lines = ["job\tstate\tcpu\twall_seconds\tgroup"]
        for j in jobs:
            n = j["name"]
            lines.append(f"{n}\t{state[n]}\t{by_name[n].get('_cpu', '')}\t{by_name[n].get('_wall', '')}\t{j.get('group') or ''}")
        tmp = status_path.with_suffix(".partial"); tmp.write_text("\n".join(lines) + "\n"); tmp.replace(status_path)

    def dependency(name):
        """ok / failed / pending for an 'after' entry, which may be a job of an earlier queue."""
        if name in state:
            s = state[name]
            return "ok" if s == "ok" else ("pending" if s in ("waiting", "running") else "failed")
        return external_state(name)

    write()
    last_note = ""
    while True:
        # collect finished jobs
        for n, (proc, cpus, started) in list(running.items()):
            rc = proc.poll()
            if rc is None:
                continue
            release(cpus)
            del running[n]
            state[n] = "ok" if rc == 0 else f"failed (exit {rc})"
            by_name[n]["_wall"] = round(time.monotonic() - started)
            if rc != 0 and by_name[n].get("group"):
                failed_groups.add(by_name[n]["group"])
            print(time.strftime("%T"), n, state[n], flush=True)
            write()
        # settle jobs that can no longer run
        for j in jobs:
            n = j["name"]
            if state[n] != "waiting":
                continue
            deps = [dependency(a) for a in j.get("after", [])]
            if "failed" in deps:
                state[n] = "not run: a job it depends on failed"
            elif j.get("group") and j["group"] in failed_groups:
                state[n] = "not run: an earlier job of this schedule failed"
            elif STOP.exists():
                state[n] = "not run: stop file present"
        write()
        waiting = [j for j in jobs if state[j["name"]] == "waiting"]
        if not waiting and not running:
            break
        # start at most one job per pass: the first ready job, in list order, that can be admitted now
        ready = [j for j in waiting if all(dependency(a) == "ok" for a in j.get("after", []))]
        note = ""
        started_one = False
        blocked = set()                                # core classes found without an idle CPU in this pass
        base = (counted_disk() - transient_now() + sum(declared().values())) if ready else 0
        for j in ready:
            kind = j.get("core") or "any"
            if kind in blocked:
                continue
            taken = held()
            ours_anywhere = bool(taken) or bool(running)
            if len(set(taken.values())) >= limit():
                note = "at the job limit"
                break
            disk = base + j.get("disk", 0)
            if disk > DISK_LIMIT and ours_anywhere:
                note = note or f"waiting for disk ({disk / 1e9:.2f} GB projected for {j['name']})"
                continue
            if disk > DISK_LIMIT:
                state[j["name"]] = f"not run: would exceed the disk plan ({disk / 1e9:.2f} GB projected)"
                write()
                continue
            if mem_available() < j.get("ram", 0) + RAM_RESERVE:
                note = note or "waiting for memory"
                continue
            choice = pick(not ours_anywhere, f"{queue}:{j['name']}", j.get("core"), j.get("disk", 0))
            if choice is None:
                note = note or ("waiting for an idle CPU" + (f" ({j['name']} needs a {j['core']} core)" if j.get("core") else ""))
                if j.get("core"):
                    blocked.add(kind)                          # later jobs of this class wait too: list order holds
                    continue                                   # a later job may accept the other core type
                break                                          # no idle CPU of any kind
            cpu, cpus, kind = choice
            if len(set(held().values())) > limit():            # another queue instance started a job meanwhile
                release(cpus)
                note = "at the job limit"
                break
            cmd = [PYTHON, str(PKG / "scripts" / "sup.py"), j["name"], "--cpu", str(cpu)]
            if j.get("timeout"):
                cmd += ["--timeout", str(j["timeout"])]
            cmd += ["--"] + [str(x) for x in j["cmd"]]
            env = dict(os.environ, **{k: str(v) for k, v in j.get("env", {}).items()})
            proc = subprocess.Popen(cmd, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
            running[j["name"]] = (proc, cpus, time.monotonic())
            state[j["name"]] = "running"
            by_name[j["name"]]["_cpu"] = f"{cpu} ({kind})"
            print(time.strftime("%T"), j["name"], "started on CPU", cpu, f"({kind})", flush=True)
            write()
            started_one = True
            break
        if started_one:
            time.sleep(5)
            continue
        if note and note != last_note:
            print(time.strftime("%T"), note, flush=True)
        last_note = note
        time.sleep(20)
    write()
    print(status_path.read_text())
    sys.exit(0 if all(s == "ok" for s in state.values()) else 1)


if __name__ == "__main__":
    main()
