#!/usr/bin/env python3
"""Exact stand-in for `patch -s -f -F 0 -p1` (patch on stdin, tree in the current directory).

GNU patch 2.7.6 rejects a hunk whose trailing context is shorter than its leading context unless the hunk sits at the
end of the file (zero fuzz).  This tool keeps the zero-fuzz rule and drops only that end-of-file inference:
  * every hunk's old text (context and removed lines) must occur in its file exactly once, byte for byte,
    so the result cannot depend on which patch program is used;
  * the hunks are then applied by `git apply` (no fuzz, exact whitespace);
  * afterwards every hunk's new text must be present at its site and nowhere else has changed.
Any other command line, any ambiguity or any mismatch is an error.
"""
import re, subprocess, sys
from pathlib import Path

def fail(msg):
    print("apply_exact:", msg, file=sys.stderr); sys.exit(1)

def parse(text):
    """Hunk bodies are read by the line counts in their @@ headers; inside a hunk an empty line is a blank
    context line whose single space was stripped (GNU patch and git read it the same way)."""
    files, cur, hunk, need_old, need_new = [], None, None, 0, 0
    for line in text.split("\n"):
        if hunk is not None and (need_old or need_new):
            tag, body = (line[0], line[1:]) if line else (" ", "")
            if tag == "\\": fail("'no newline at end of file' markers are not supported")
            if tag not in " -+": fail(f"unexpected line in hunk: {line!r}")
            if tag in " -": hunk["old"].append(body); need_old -= 1
            if tag in " +": hunk["new"].append(body); need_new -= 1
            if need_old < 0 or need_new < 0: fail(f"hunk longer than its header says: {hunk['header']}")
        elif line.startswith("--- "):
            cur, hunk = None, None
        elif line.startswith("+++ "):
            name = line[4:].split("\t")[0]
            if not name.startswith("b/"): fail(f"unexpected target {name!r}")
            cur = {"path": name[2:], "hunks": []}; files.append(cur); hunk = None
        elif line.startswith("@@"):
            if cur is None: fail("hunk before file header")
            m = re.match(r"@@ -\d+(?:,(\d+))? \+\d+(?:,(\d+))? @@", line)
            if not m: fail(f"bad hunk header {line!r}")
            need_old, need_new = int(m.group(1) or 1), int(m.group(2) or 1)
            hunk = {"old": [], "new": [], "header": line}; cur["hunks"].append(hunk)
        elif line.strip():
            fail(f"unparsed patch line {line!r}")
    if need_old or need_new: fail("patch ends inside a hunk")
    return files

def sites(lines, block):
    n = len(block)
    return [i for i in range(len(lines) - n + 1) if lines[i:i + n] == block]

def main():
    if sys.argv[1:] != ["-s", "-f", "-F", "0", "-p1"]:
        fail(f"unsupported arguments {sys.argv[1:]!r}")
    raw = sys.stdin.buffer.read()
    files = parse(raw.decode("utf-8"))
    if not files: fail("no files in patch")
    plan = []
    for f in files:
        before = Path(f["path"]).read_text().split("\n")
        last = -1
        for k, h in enumerate(f["hunks"], 1):
            found = sites(before, h["old"])
            if len(found) != 1: fail(f"{f['path']} hunk {k}: old text occurs {len(found)} times, need exactly 1")
            if found[0] <= last: fail(f"{f['path']} hunk {k}: out of order")
            last = found[0] + len(h["old"]) - 1
            plan.append((f["path"], k, found[0], h))
        f["before"] = before
    done = subprocess.run(["git", "apply", "-p1", "--whitespace=nowarn", "-"], input=raw)
    if done.returncode: fail(f"git apply exit {done.returncode}")
    for f in files:
        after = Path(f["path"]).read_text().split("\n")
        expect, pos = [], 0
        for path, k, at, h in [p for p in plan if p[0] == f["path"]]:
            expect += f["before"][pos:at] + h["new"]; pos = at + len(h["old"])
        expect += f["before"][pos:]
        if after != expect: fail(f"{f['path']}: result differs from exact application")
    for path, k, at, h in plan:
        print(f"apply_exact: {path} hunk {k} applied at line {at + 1} (unique site, exact context)", file=sys.stderr)

if __name__ == "__main__":
    main()
