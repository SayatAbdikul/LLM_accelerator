#!/usr/bin/env python3
"""Builds the compact results package and its ZIP from the results folder.

Only small records go in: reports, tables, comparisons, the wrapper, the scripts, logs and hashes.  Left out:
weights, program images, data dumps, stored logits, caches and instruction streams, token ids, and every machine
path (replaced by placeholders such as <scratch>).  The script fails if a path, the user name or the host name is
left anywhere.

usage (after `source scripts/env.sh`): 70_package.py VERIFY_DIR SUMMARY_DIR [EARLY_DIR]
"""
import getpass
import hashlib
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import zipfile
from pathlib import Path

E = os.environ
SCRATCH, PKG, EXP, EXP4 = (Path(E[k]) for k in ("SCRATCH", "PKG", "EXP", "EXP4"))
NAME = "taccel_stream_gemv_gpt2_124m_20270101"
STAGE = SCRATCH / "stage" / NAME
ZIP = PKG / f"{NAME}.zip"
HOME, USER, HOST = str(Path.home()), getpass.getuser(), socket.gethostname()
SESSION = str(SCRATCH.parent)
REPLACE = [(E["SRC"], "<tree>"), (E["SCRATCH"], "<scratch>"), (SESSION, "<session-scratch>"),
           (str(Path(SESSION).parent.parent), "<session-scratch-root>"), (E["PKG"], "<results>"),
           (E["EARLIER"], "<prefetch-results>"), (E["VARATTN"], "<varattn-results>"), (E["ARCHIVE"], "<pc-results-20261230>"), (E["REPO"], "<repo>"),
           (E["PYTHON"], "<python>"), (str(Path(E["PYTHON"]).parents[2]), "<python-env>"),
           (f"{HOME}/workspace/oss-cad-suite", "<oss-cad-suite>"), (HOME, "<home>")]


def token_list(key, value):
    """A list of token ids (tokens, next_tokens, argmax, ...): replaced by its count and digest."""
    flat = value
    while isinstance(flat, list) and flat and isinstance(flat[0], list):
        flat = [x for row in flat for x in row]
    return (("token" in key.lower() or key == "argmax") and isinstance(value, list)
            and all(isinstance(x, int) and not isinstance(x, bool) for x in flat))


def clean_text(text: str) -> str:
    for old, new in REPLACE:
        text = text.replace(old, new)
    text = re.sub("/" + r"tmp/claude-\d+/[-\w]+/[-\w]+/tasks", "<session-tasks>", text)
    text = text.replace(USER, "<user>") if len(USER) > 3 else text
    return text.replace(HOST, "<host>") if len(HOST) > 3 else text


def clean_json(value):
    if isinstance(value, dict):
        out = {}
        for k, v in value.items():
            if k == "logits" and isinstance(v, list):               # the simulator's own copy of the logits row
                out[k] = {"removed": "logits values", "count": len(v),
                          "sha256_of_json_list": hashlib.sha256(json.dumps(v, separators=(",", ":")).encode()).hexdigest()}
            elif token_list(k, v):
                flat = v
                while flat and isinstance(flat[0], list):
                    flat = [x for row in flat for x in row]
                out[k] = {"removed": "token ids", "count": len(flat)}
                if len(flat) >= 8:                  # a digest of a few ids could be undone by trying every id
                    out[k]["sha256_of_json_list"] = hashlib.sha256(json.dumps(v, separators=(",", ":")).encode()).hexdigest()
            else:
                out[k] = clean_json(v)
        return out
    if isinstance(value, list):
        return [clean_json(v) for v in value]
    return clean_text(value) if isinstance(value, str) else value


def put(src, rel):
    """Copy one text file into the package, cleaned."""
    src, dst = Path(src), STAGE / rel
    if not src.is_file() and E.get("ALLOW_MISSING"):          # only for trying the script before the runs end
        return print("missing, left out:", rel)
    dst.parent.mkdir(parents=True, exist_ok=True)
    if src.suffix == ".json":
        dst.write_text(json.dumps(clean_json(json.loads(src.read_text())), indent=1, sort_keys=True) + "\n")
    else:
        dst.write_text(clean_text(src.read_text(errors="replace")))


def put_tree(src, rel, pattern="*", skip=()):
    for f in sorted(Path(src).rglob(pattern)):
        if f.is_file() and not any(s in f.name for s in skip):
            put(f, Path(rel) / f.relative_to(src))


def main():
    verify, summary = Path(sys.argv[1]), Path(sys.argv[2])
    early = Path(sys.argv[3]) if len(sys.argv) > 3 else None
    if STAGE.exists():
        shutil.rmtree(STAGE)
    STAGE.mkdir(parents=True)
    # results
    put(verify / "steps.csv", "results/steps.csv")
    put(verify / "comparison.json", "results/comparison.json")
    put(verify.parent / "simulator_memory.json", "results/simulator_memory.json")
    put_tree(summary, "results/driver_summary")
    if early and early.is_dir():
        put(early / "verify" / "steps.csv", "results/early_blocks_1_3/steps.csv")
        put(early / "verify" / "comparison.json", "results/early_blocks_1_3/comparison.json")
    for f in sorted((PKG / "results").glob("*")) if (PKG / "results").is_dir() else []:
        put(f, f"results/{f.name}")
    # records of the experiment (no stored outputs: *.bin and *.z stay behind), per memory speed
    put_tree(EXP / "plan", "records/plan", "*.json")
    for work, rel in ((EXP, "records/interval1"), (EXP4, "records/interval4")):
        for part in ("steps", "attempts", "observed"):
            put_tree(work / part, f"{rel}/{part}", "*.json")
    put(EXP / "ref_b1" / "reference.json", "records/software_history/reference.json")
    for name in ("setup.json", "scales.json"):
        put(EXP / "model" / name, f"records/model/{name}")
    for name in ("record.json", "runner.json"):
        put(PKG / "replay_earlier" / name, f"records/replay_earlier/{name}")
    # the kept paired replay: its records only (the program images, dumps and the simulator stay on the PC)
    put_tree(PKG / "kept_replay", "records/kept_replay", "*.json")
    put(PKG / "kept_replay" / "README.md", "records/kept_replay/README.md")
    # how it was run
    for f in sorted((PKG / "wrapper").glob("*.py")):
        put(f, f"wrapper/{f.name}")
    put_tree(PKG / "scripts", "scripts", "*", skip=("__pycache__", ".pyc"))
    put_tree(PKG / "setup", "setup")
    put_tree(PKG / "selftest", "selftest")
    put_tree(PKG / "wrapper_versions", "wrapper_versions")
    put_tree(PKG / "host", "host")
    put_tree(PKG / "runs", "resources/runs", "*.json")
    put_tree(PKG / "logs", "resources/logs", "*.log")
    put(PKG / "ledger.csv", "resources/ledger.csv")
    put(PKG / "logs" / "simulator_memory.jsonl", "resources/simulator_memory.jsonl")
    for name in ("REPORT.md", "COMMANDS.md"):
        put(PKG / name, name)
    # nothing personal, nothing heavy
    bad = []
    # a path from the file system root (not a folder of that name below a placeholder), the user, the host, a mail address
    roots = r"(?<![\w>.-])/(?:home|tmp|Users|root|mnt|media|var|opt)/"
    pattern = re.compile(roots + "|" + "|".join(re.escape(x) for x in (USER, HOST, "@" + "gmail") if len(x) > 3))
    for f in sorted(STAGE.rglob("*")):
        if f.is_file():
            assert f.suffix not in (".bin", ".z", ".pt", ".raw", ".npy", ".safetensors"), f
            for i, line in enumerate(f.read_text(errors="replace").splitlines(), 1):
                m = pattern.search(line)
                if m:
                    bad.append(f"{f.relative_to(STAGE)}:{i}: {m.group()}")

    def token_lists(value, where):
        if isinstance(value, dict):
            for k, v in value.items():
                if token_list(k, v) or (k == "logits" and isinstance(v, list)):
                    bad.append(f"{where}: token ids or logits under {k}")
                token_lists(v, where)
        elif isinstance(value, list):
            for v in value:
                token_lists(v, where)
    for f in sorted(STAGE.rglob("*.json")):
        token_lists(json.loads(f.read_text()), f.relative_to(STAGE))
    # outside JSON: no run of eight or more integers in brackets, except the list of positions
    runs = re.compile(r"\[\s*\d+(?:\s*,\s*\d+){7,}\s*\]")
    for f in sorted(STAGE.rglob("*")):
        if f.is_file() and f.suffix not in (".json", ".jsonl"):
            for m in runs.finditer(f.read_text(errors="replace")):
                if {int(x) for x in re.findall(r"\d+", m.group())} - {0, 1, 2, 62, 63, 254, 255, 510, 511}:
                    bad.append(f"{f.relative_to(STAGE)}: integer list {m.group()[:60]}")
    if bad:
        print("\n".join(bad[:40]))
        sys.exit(f"{len(bad)} places still hold a path, a name or token ids")
    files = sorted(f for f in STAGE.rglob("*") if f.is_file())
    sums = "".join(f"{hashlib.sha256(f.read_bytes()).hexdigest()}  {f.relative_to(STAGE).as_posix()}\n" for f in files)
    (STAGE / "SHA256SUMS").write_text(sums)
    if ZIP.exists():
        ZIP.unlink()
    with zipfile.ZipFile(ZIP, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for f in sorted(f for f in STAGE.rglob("*") if f.is_file()):
            info = zipfile.ZipInfo(f"{NAME}/{f.relative_to(STAGE).as_posix()}", date_time=(2027, 1, 1, 0, 0, 0))
            info.compress_type, info.external_attr = zipfile.ZIP_DEFLATED, 0o644 << 16
            z.writestr(info, f.read_bytes(), compresslevel=9)
    # read the ZIP back: every member equals its file, and SHA256SUMS verifies inside a fresh extraction
    check = SCRATCH / "stage" / "check"
    if check.exists():
        shutil.rmtree(check)
    with zipfile.ZipFile(ZIP) as z:
        assert z.testzip() is None
        z.extractall(check)
    out = subprocess.run(["sha256sum", "-c", "--quiet", "SHA256SUMS"], cwd=check / NAME, capture_output=True, text=True)
    assert out.returncode == 0, out.stdout + out.stderr
    shutil.rmtree(check)
    size = sum(f.stat().st_size for f in files)
    print(f"{len(files) + 1} files, {size} bytes unpacked")
    print(f"ZIP {ZIP} {ZIP.stat().st_size} bytes sha256 {hashlib.sha256(ZIP.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    main()
