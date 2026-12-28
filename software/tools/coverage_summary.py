#!/usr/bin/env python3
"""Per-source-file summary of Verilator coverage data (``make coverage``).

Reads one or more Verilator coverage files (the ``.dat`` written by
``VerilatedCovContext::write`` / ``verilator_coverage --write``) and prints,
per RTL source file:

  lines   source lines that carry a line/branch coverage point, hit / total.
          A line counts as hit when at least one point on it has a non-zero
          count -- the same rule ``verilator_coverage --write-info`` uses for
          its ``DA:`` records, so the two can be compared directly.
  branch  branch arms (if / else / ?: points), hit / total. Verilator 5.037
          types these points ``branch``; newer releases type them ``line`` with
          the comment ``if`` / ``else``, so they are recognized by either.
  toggle  toggle points (one per signal bit; per bit and direction with newer
          Verilator releases), hit / total.

"Hit" means count > 0. ``verilator_coverage``'s own "Total coverage" line uses
a threshold of 10 by default, so it is lower than the numbers printed here.

A point is identified by its source position (file, line, column, kind,
comment). The instances and parameterizations of a module, and the benches a
file is reached from, are therefore merged: a line or bit is hit if any
instance in any bench hit it.

Source files that are compiled into the models but are not design code (bench
wrappers, the bound assertion checker) are named with ``--exclude``: they are
listed separately and stay out of the totals and the rankings.

This is a report, not a gate: there is no threshold. The exit status is
non-zero only when there is nothing to report (missing/unreadable/empty data),
so that an empty report cannot be mistaken for a successful run.

Standard library only.
"""

from __future__ import annotations

import argparse
import fnmatch
import sys
from pathlib import Path

# Verilator writes short key names; accept the long spellings as well.
_KEY_ALIASES = {
    "filename": "f",
    "lineno": "l",
    "column": "n",
    "type": "t",
    "comment": "o",
    "hier": "h",
    "linescov": "S",
}
_LINE_KINDS = ("line", "branch")
_BRANCH_COMMENTS = ("if", "else", "elsif", "cond_then", "cond_else")


class CoverageDataError(Exception):
    pass


def _parse_point(body: str) -> dict[str, str]:
    """``\\x01key\\x02value\\x01key\\x02value...`` -> dict with short keys."""
    fields: dict[str, str] = {}
    for item in body.split("\x01"):
        if not item:
            continue
        key, sep, value = item.partition("\x02")
        if not sep:
            raise CoverageDataError(f"malformed key/value item {item!r}")
        fields[_KEY_ALIASES.get(key, key)] = value
    return fields


def _kind(fields: dict[str, str]) -> str:
    kind = fields.get("t")
    if kind:
        return kind
    page = fields.get("page", "")  # e.g. v_toggle/<module>
    if page.startswith("v_") and "/" in page:
        return page[2:page.index("/")]
    return "unknown"


def _expand_lines(fields: dict[str, str]) -> set[int]:
    """Source lines a line/branch point stands for: its own line plus the
    ``S`` list (``163-166,168``)."""
    lines = set()
    if fields.get("l", "").isdigit() and int(fields["l"]) > 0:
        lines.add(int(fields["l"]))
    for part in fields.get("S", "").split(","):
        part = part.strip()
        if not part:
            continue
        lo, sep, hi = part.partition("-")
        try:
            first = int(lo)
            last = int(hi) if sep else first
        except ValueError as exc:
            raise CoverageDataError(f"malformed line list {fields.get('S')!r}") from exc
        lines.update(range(first, last + 1))
    return lines


def _display_name(filename: str) -> str:
    """``../common/src/fp32/fp32_add.sv`` -> ``common/src/fp32/fp32_add.sv``."""
    parts = [p for p in Path(filename).parts if p not in ("..", ".", "/")]
    return "/".join(parts) if parts else filename


class FileCoverage:
    __slots__ = ("lines", "branch", "toggle", "other")

    def __init__(self) -> None:
        self.lines: dict[int, int] = {}      # source line -> max count
        self.branch: dict[tuple, int] = {}   # point identity -> summed count
        self.toggle: dict[tuple, int] = {}
        self.other: dict[str, int] = {}      # kind -> number of points (not reported)


def load(paths: list[Path]) -> tuple[dict[str, FileCoverage], int]:
    """Return ({source file: FileCoverage}, number of point records read)."""
    files: dict[str, FileCoverage] = {}
    records = 0
    for path in paths:
        try:
            raw = path.read_bytes()
        except OSError as exc:
            raise CoverageDataError(f"cannot read {path}: {exc}") from exc
        for lineno, line in enumerate(raw.decode("latin-1").splitlines(), 1):
            if not line.startswith("C '"):
                continue  # header ("# SystemC::Coverage-3") and anything unknown
            end = line.rfind("' ")
            try:
                if end < 3:
                    raise ValueError("no count")
                count = int(line[end + 2:])
                fields = _parse_point(line[3:end])
            except (ValueError, CoverageDataError) as exc:
                raise CoverageDataError(f"{path}:{lineno}: {exc}") from exc
            records += 1
            filename = fields.get("f")
            if not filename:
                continue
            cov = files.setdefault(_display_name(filename), FileCoverage())
            kind = _kind(fields)
            ident = (fields.get("l"), fields.get("n"), fields.get("o"))
            if kind == "toggle":
                cov.toggle[ident] = cov.toggle.get(ident, 0) + count
            elif kind in _LINE_KINDS:
                for src_line in _expand_lines(fields):
                    cov.lines[src_line] = max(cov.lines.get(src_line, 0), count)
                if kind == "branch" or fields.get("o") in _BRANCH_COMMENTS:
                    cov.branch[ident] = cov.branch.get(ident, 0) + count
            else:
                cov.other[kind] = cov.other.get(kind, 0) + 1
    return files, records


def _hit_total(counts: dict) -> tuple[int, int]:
    return sum(1 for c in counts.values() if c > 0), len(counts)


def _pct(hit: int, total: int) -> str:
    return f"{100.0 * hit / total:5.1f}%" if total else "    - "


def _cell(hit: int, total: int) -> str:
    return f"{hit:>7d}/{total:<7d} {_pct(hit, total)}"


def _filelist_sources(filelist: Path) -> list[str]:
    names = []
    for line in filelist.read_text().splitlines():
        line = line.split("#", 1)[0].split("//", 1)[0].strip()
        if line and not line.startswith(("+", "-")):
            names.append(line)
    return names


def is_excluded(name: str, exclude: list[str]) -> bool:
    return any(fnmatch.fnmatchcase(name, pattern) for pattern in exclude)


def render(files: dict[str, FileCoverage], records: int, sources: list[Path],
           filelist: Path | None, least: int, exclude: list[str] | None = None) -> str:
    exclude = exclude or []
    rows = []
    excluded_rows = []
    for name in sorted(files):
        cov = files[name]
        row = (name, _hit_total(cov.lines), _hit_total(cov.branch), _hit_total(cov.toggle))
        (excluded_rows if is_excluded(name, exclude) else rows).append(row)
    width = max([len(r[0]) for r in rows + excluded_rows] + [len("TOTAL")])
    head = f"{'file':<{width}}  {'lines hit/total':>22}  {'branch arms hit/total':>22}  {'toggle pts hit/total':>22}"
    out = []
    out.append("TACCEL RTL coverage summary")
    out.append("data: " + ", ".join(str(p) for p in sources))
    out.append(f"point records read: {records}; source files with coverage points: {len(rows)}"
               + (f" (+ {len(excluded_rows)} excluded, listed after the rankings)" if excluded_rows else ""))
    out.append("hit = count > 0; instances/parameterizations/benches merged per source position")
    out.append("")
    out.append(head)
    out.append("-" * len(head))
    totals = [[0, 0], [0, 0], [0, 0]]
    for name, *cells in rows:
        for acc, (hit, total) in zip(totals, cells):
            acc[0] += hit
            acc[1] += total
        out.append(f"{name:<{width}}  " + "  ".join(_cell(h, t) for h, t in cells))
    out.append("-" * len(head))
    out.append(f"{'TOTAL':<{width}}  " + "  ".join(_cell(h, t) for h, t in totals))

    def ranking(title: str, index: int) -> None:
        ranked = [r for r in rows if r[index][1] > 0]
        ranked.sort(key=lambda r: (r[index][0] / r[index][1], -r[index][1], r[0]))
        out.append("")
        out.append(f"{min(least, len(ranked))} least-covered files by {title}:")
        for name, *cells in ranked[:least]:
            hit, total = cells[index - 1]
            out.append(f"  {_pct(hit, total)}  {hit:>7d}/{total:<7d}  {name}")

    ranking("line coverage", 1)
    ranking("toggle coverage", 3)

    if excluded_rows:
        out.append("")
        out.append("not in the table, the TOTAL or the rankings above (--exclude "
                   + " ".join(exclude) + "):")
        for name, *cells in excluded_rows:
            out.append(f"{name:<{width}}  " + "  ".join(_cell(h, t) for h, t in cells))

    other: dict[str, int] = {}
    for cov in files.values():
        for kind, n in cov.other.items():
            other[kind] = other.get(kind, 0) + n
    if other:
        out.append("")
        out.append("point kinds present but not tabulated: "
                   + ", ".join(f"{k} ({n})" for k, n in sorted(other.items())))

    if filelist is not None:
        covered = {Path(name).name for name in files}
        missing = [s for s in _filelist_sources(filelist) if Path(s).name not in covered]
        out.append("")
        out.append(f"files in {filelist} with NO coverage point in the data "
                   f"(not elaborated by any bench, or nothing instrumentable): {len(missing)}")
        for name in missing:
            out.append(f"  {name}")
    return "\n".join(out) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("dat", nargs="+", type=Path, help="Verilator coverage .dat file(s)")
    ap.add_argument("--out", type=Path, help="also write the report to this file")
    ap.add_argument("--filelist", type=Path,
                    help="design filelist (core.f); list its files that have no coverage point")
    ap.add_argument("--least", type=int, default=15, help="length of the least-covered lists")
    ap.add_argument("--exclude", action="append", default=[], metavar="GLOB",
                    help="source files (as named in the table, e.g. 'common/src/tb/*') that are "
                         "not design code: listed separately, not in the totals; repeatable")
    args = ap.parse_args(argv)

    try:
        files, records = load(args.dat)
        if records == 0:
            raise CoverageDataError("no coverage points in " + ", ".join(map(str, args.dat)))
        if not any(cov.lines or cov.toggle for name, cov in files.items()
                   if not is_excluded(name, args.exclude)):
            raise CoverageDataError("coverage data has no line or toggle points"
                                    + (" outside the excluded files" if args.exclude else ""))
        if args.filelist is not None and not args.filelist.is_file():
            raise CoverageDataError(f"filelist not found: {args.filelist}")
    except CoverageDataError as exc:
        print(f"coverage_summary: ERROR: {exc}", file=sys.stderr)
        return 2

    report = render(files, records, args.dat, args.filelist, args.least, args.exclude)
    sys.stdout.write(report)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(report)
    return 0


if __name__ == "__main__":
    sys.exit(main())
