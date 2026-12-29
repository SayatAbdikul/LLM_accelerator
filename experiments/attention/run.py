"""Run isolated query-key experiments, leaving the checkout and ordinary builds intact."""

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SOURCES = [
    "rtl/common",
    "rtl/verilator/Makefile",
    "rtl/verilator/run_program.cpp",
    "rtl/verilator/include",
    "software/taccel",
    "software/tools",
]


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def prepare(out):
    if ROOT == out or ROOT in out.parents:
        raise SystemExit("Choose a new work directory outside the checkout.")
    subprocess.run(
        ["git", "diff", "--quiet", "HEAD", "--", *SOURCES], cwd=ROOT, check=True
    )
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    (out / "results").mkdir()
    src = out / "scratch/src"
    for rel in git("ls-files", "--", *SOURCES).splitlines():
        dest = src / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / rel, dest)
    with (HERE / "pilot.patch").open("rb") as stream:
        subprocess.run(
            ["patch", "-s", "-f", "-F", "0", "-p1"], cwd=src, stdin=stream, check=True
        )
    for path in [*HERE.glob("*.py"), HERE / "controller.sh", HERE / "qkt.cpp"]:
        if path.name != "run.py":
            shutil.copyfile(path, out / path.name)
    (out / "revision").write_text(git("rev-parse", "HEAD") + "\n")
    print("Prepared", out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action",
        choices=[
            "prepare",
            "controller",
            "inputs",
            "software",
            "build",
            "pairs",
            "all",
            "check",
        ],
    )
    parser.add_argument("work", type=Path)
    args = parser.parse_args()
    out = args.work.resolve()
    if not __debug__ or os.environ.get("PYTHONOPTIMIZE"):
        raise SystemExit("The checks require Python assertions.")
    if args.action == "prepare":
        prepare(out)
        return
    if (out / "revision").read_text().strip() != git("rev-parse", "HEAD"):
        raise SystemExit("Source revision changed. Prepare a new directory.")
    subprocess.run(
        ["git", "diff", "--quiet", "HEAD", "--", *SOURCES], cwd=ROOT, check=True
    )
    env = dict(
        os.environ,
        OPENBLAS_NUM_THREADS="1",
        VECLIB_MAXIMUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        NUMEXPR_NUM_THREADS="1",
        MAKEFLAGS="-j1",
        PYTHON=sys.executable,
        PYTHONDONTWRITEBYTECODE="1",
        TMPDIR=str(out / "scratch"),
        PYTHONPATH=str(out / "scratch/src/software"),
    )

    def run(*cmd, **settings):
        subprocess.run(cmd, env={**env, **settings}, cwd=ROOT, check=True)

    def script(name, *args, **settings):
        run(sys.executable, "-B", out / name, *args, **settings)

    action = args.action
    if action == "controller":
        run("sh", out / "controller.sh")
    elif action == "inputs":
        script("streams.py")
        script("check_inputs.py")
    elif action == "software":
        script("graphs.py")
        script("tiny.py", "stock", PYTHONPATH=str(ROOT / "software"))
        script("tiny.py", "software")
        script("trim.py")
    elif action == "build":
        run(
            "make",
            "-j1",
            "-C",
            out / "scratch/src/rtl/verilator",
            "run_program_synth",
            "DRAM_SIZE_124M=16777216",
        )
    elif action in ("pairs", "all"):
        script("blocks.py", action)
        script("compare.py")
    elif action == "check":
        script("check.py")
        script("compare.py")


if __name__ == "__main__":
    main()
