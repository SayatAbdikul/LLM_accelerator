#!/usr/bin/env python3
"""Run one job in its own session, pinned to one CPU. Sample the session's resident memory (summed, and
per program name) and the counted disk use, stop the job if the disk limit is passed, and write a JSON record.

Memory: "peak_session_rss_bytes" is the largest sum over all processes of the job alive at the same moment
(Python and the simulator together); "peak_rss_by_name" is the largest sum per program name, each at its own
moment.  Sampled twice a second, so short spikes can be missed.

usage: sup.py NAME [--cpu auto|N] [--timeout S] -- command [args...]
"""
import argparse, json, os, signal, subprocess, sys, time
from pathlib import Path

PKG = Path(os.environ["PKG"]); SCRATCH = Path(os.environ["SCRATCH"])
PRIOR_BYTES = int(os.environ["PRIOR_BYTES"])   # earlier additions of this task still on disk (see env.sh)
PLAN_CAP = 8_000_000_000           # the task's limit for this PC
HARD_CAP = 8_000_000_000           # stop the job before the limit is exceeded
PAGE = os.sysconf("SC_PAGE_SIZE")
P_CORES = [(2 * k, 2 * k + 1) for k in range(8)]   # i9-12900K: CPUs 0-15 are the performance cores


def cpu_busy(interval=1.0):
    def snap():
        out = {}
        for line in open("/proc/stat"):
            if line.startswith("cpu") and line[3].isdigit():
                f = line.split(); v = list(map(int, f[1:9]))
                out[int(f[0][3:])] = (sum(v), v[3] + v[4])
        return out
    a = snap(); time.sleep(interval); b = snap()
    return {c: 100.0 * (1 - (b[c][1] - a[c][1]) / max(1, b[c][0] - a[c][0])) for c in a}


def pick_cpu(wait=1800):
    """A performance core with both threads idle.  The machine is shared, so wait for one (up to `wait` seconds)
    rather than take an efficiency core, which is too slow for the 124M runs; after the wait, the least busy
    performance core.  (Until 08c_tiny_cross this fell back to an idle efficiency core at once.)"""
    t0 = time.monotonic()
    while True:
        busy = cpu_busy()
        idle_pairs = [p for p in P_CORES if max(busy[p[0]], busy[p[1]]) < 15]
        waited = round(time.monotonic() - t0)
        if idle_pairs:
            pair = min(idle_pairs, key=lambda p: busy[p[0]] + busy[p[1]])
            return pair[0], {"kind": "P-core, both threads idle", "waited_s": waited,
                             "busy_percent": [round(busy[c], 1) for c in pair]}
        if waited >= wait:
            pair = min(P_CORES, key=lambda p: busy[p[0]] + busy[p[1]])
            return pair[0], {"kind": "P-core, least busy (none idle)", "waited_s": waited,
                             "busy_percent": [round(busy[c], 1) for c in pair]}
        time.sleep(15)


def session_rss(sid):
    """Resident bytes of every process in the session, by program name."""
    names = {}
    for pid in os.listdir("/proc"):
        if not pid.isdigit():
            continue
        try:
            stat = open(f"/proc/{pid}/stat").read()
            if int(stat[stat.rindex(")") + 2:].split()[3]) != sid:
                continue
            name = stat[stat.index("(") + 1:stat.rindex(")")]
            names[name] = names.get(name, 0) + int(open(f"/proc/{pid}/statm").read().split()[1]) * PAGE
        except (OSError, ValueError):
            continue
    return names


def disk_bytes():
    out = subprocess.run(["du", "-s", "-B1", str(SCRATCH), str(PKG)], capture_output=True, text=True).stdout
    return PRIOR_BYTES + sum(int(line.split()[0]) for line in out.splitlines() if line.strip())


def swap_used():
    m = {l.split(":")[0]: int(l.split()[1]) * 1024 for l in open("/proc/meminfo")}
    return m["SwapTotal"] - m["SwapFree"]


def harness_sha256():
    """Digest of the wrapper file ($HARNESS) at the moment the job starts; a copy of each version is kept."""
    import hashlib
    f = Path(os.environ.get("HARNESS", ""))
    if not f.is_file():
        return None
    data = f.read_bytes(); digest = hashlib.sha256(data).hexdigest()
    copy = PKG / "wrapper_versions" / f"{f.stem}.{digest[:16]}.py"   # the exact file each job ran with
    copy.parent.mkdir(exist_ok=True)
    if not copy.exists():
        copy.write_bytes(data)
    return digest

def main():
    argv = sys.argv[1:]
    if "--" not in argv:
        sys.exit(__doc__)
    split = argv.index("--")
    ap = argparse.ArgumentParser()
    ap.add_argument("name"); ap.add_argument("--cpu", default="auto"); ap.add_argument("--timeout", type=float)
    a = ap.parse_args(argv[:split])
    cmd = argv[split + 1:]
    record_path, log_path = PKG / "runs" / f"{a.name}.json", PKG / "logs" / f"{a.name}.log"
    if record_path.exists() or log_path.exists():
        sys.exit(f"refusing to reuse the run name {a.name}")
    cpu, choice = (pick_cpu() if a.cpu == "auto" else (int(a.cpu), {"kind": "fixed", "busy_percent": None}))
    before = disk_bytes()
    if before > HARD_CAP:
        sys.exit(f"disk already above the hard cap: {before}")
    rec = dict(name=a.name, argv=cmd, cwd=os.getcwd(), cpu=cpu, cpu_choice=choice, loadavg_start=os.getloadavg(),
               started=time.strftime("%Y-%m-%dT%H:%M:%S%z"), disk_before=before, swap_used_before=swap_used(),
               plan_cap=PLAN_CAP, hard_cap=HARD_CAP, harness_sha256=harness_sha256())
    t0 = time.monotonic(); peak_rss = 0; by_name = {}; peak_disk = before; killed = None; last_disk = 0.0
    with open(log_path, "w") as log:
        p = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
                             preexec_fn=lambda: os.sched_setaffinity(0, {cpu}))
        while p.poll() is None:
            names = session_rss(p.pid)
            peak_rss = max(peak_rss, sum(names.values()))
            for name, value in names.items():
                by_name[name] = max(by_name.get(name, 0), value)
            now = time.monotonic()
            if now - last_disk > 20:
                last_disk = now; peak_disk = max(peak_disk, disk_bytes())
                if peak_disk > HARD_CAP:
                    killed = "disk limit"
            if a.timeout and now - t0 > a.timeout:
                killed = "timeout"
            if killed:
                os.killpg(p.pid, signal.SIGTERM); time.sleep(5)
                try: os.killpg(p.pid, signal.SIGKILL)
                except ProcessLookupError: pass
                break
            time.sleep(0.5)
        rc = p.wait()
    after = disk_bytes(); peak_disk = max(peak_disk, after)
    rec.update(exit_code=rc, killed=killed, wall_seconds=round(time.monotonic() - t0, 3), peak_session_rss_bytes=peak_rss,
               peak_rss_by_name=dict(sorted(by_name.items(), key=lambda kv: -kv[1])[:8]), disk_after=after, disk_peak_sampled=peak_disk, over_plan_cap=peak_disk > PLAN_CAP,
               swap_used_after=swap_used(), loadavg_end=os.getloadavg(), finished=time.strftime("%Y-%m-%dT%H:%M:%S%z"))
    record_path.write_text(json.dumps(rec, indent=2) + "\n")
    with open(PKG / "ledger.csv", "a") as f:
        if f.tell() == 0:
            f.write("finished,name,exit_code,killed,wall_seconds,peak_session_rss_bytes,disk_before,disk_peak_sampled,disk_after,cpu\n")
        f.write(",".join(str(x) for x in (rec["finished"], a.name, rc, killed or "", rec["wall_seconds"], peak_rss,
                                           before, peak_disk, after, cpu)) + "\n")
    print(f"{a.name}: exit {rc}{' KILLED ' + killed if killed else ''}, {rec['wall_seconds']} s, peak RSS {peak_rss/2**20:.0f} MiB, "
          f"disk {after/1e9:.3f} GB (peak {peak_disk/1e9:.3f} GB), cpu {cpu}")
    sys.exit(rc if not killed else 99)


if __name__ == "__main__":
    main()
