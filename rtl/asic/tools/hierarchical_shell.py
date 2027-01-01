#!/usr/bin/env python3
"""Map only the core control/interconnect shell, with explicit unimplemented holes.

No ASIC binding, macro timing, functional equivalence or full-chip claim is made.
The unchanged core filelist is elaborated before six exact boundary instances
and the optional GEMV engine are replaced in a generated RTLIL copy. Real
decode, control, engine arbitration and sram_subsystem routing remain.
All external commands use block_flow's serial sampled RSS/disk/cleanup guard.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import shutil
import sys

ROOT = Path(__file__).resolve().parents[3]
SPEC = importlib.util.spec_from_file_location("shell_block_flow", Path(__file__).with_name("block_flow.py"))
flow = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(flow)
TOP = "taccel_top"
MAX_ARTIFACT_BYTES = 256 * 2**20
MEMORIES = {"u_sram.u_abuf": 8192, "u_sram.u_wbuf": 16384, "u_sram.u_accum": 4096}
ENGINES = {"u_sfu": "sfu_engine", "u_helper": "blocking_helper_engine",
           "u_systolic": "systolic_controller"}
GEMV = {"g_gemv.u_gemv": "gemv_controller"}
BASE_PARAMETERS = {"SFU_SYNTH_MODE": 1, "HELPER_SYNTH_MODE": 1,
                   "SYSTOLIC_ARCH_MODE": 1, "SYS_DMA_OVERLAP": 1,
                   # Preserve the original three-engine physical baseline.
                   "GEMV_ENABLE": 0, "STREAM_GEMV_ENABLE": 0}


def write_json(path: Path, value: dict) -> None:
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def read_bounded(path: Path) -> str:
    if not path.is_file() or path.is_symlink() or path.stat().st_size > MAX_ARTIFACT_BYTES:
        raise ValueError(f"missing, symlinked or oversized generated artifact: {path}")
    return path.read_text()


def integer(value: str) -> int:
    """Parse only known, nonnegative RTLIL/JSON parameter constants."""
    if re.fullmatch(r"\d+", value):
        return int(value)
    match = re.fullmatch(r"(\d+)'([01]+)", value)
    if match and int(match[1]) == len(match[2]):
        return int(match[2], 2)
    raise ValueError(f"unsupported/unknown parameter constant: {value}")


def identifier(value: str) -> str:
    if not value or re.search(r"\s", value) or value[0] not in "\\$":
        raise ValueError(f"unsupported RTLIL identifier: {value!r}")
    return value[1:] if value.startswith("\\") else value


def parse_rtlil(text: str) -> dict:
    """Read canonical write_rtlil module boundaries, ports, parameters and cells.

    Process bodies are deliberately opaque, never interpreted or lowered here.
    Unknown header forms fail rather than guessing widths or specialization.
    """
    modules, attrs, current, cell = {}, {}, None, None
    lines = text.splitlines(keepends=True)
    for index, raw in enumerate(lines):
        line = raw.rstrip("\n")
        if current is None:
            if line.startswith("attribute "):
                _, key, value = line.split(maxsplit=2)
                attrs[identifier(key)] = value
            elif line.startswith("module "):
                name = identifier(line.split()[1])
                if name in modules:
                    raise ValueError("duplicate RTLIL module")
                hdlname = json.loads(attrs["hdlname"]) if "hdlname" in attrs else name
                current = {"name": name, "hdl_name": hdlname, "attributes": attrs,
                           "parameters": {}, "ports": {}, "wires": {}, "cells": {},
                           "start": index, "parameter_lines": [], "port_lines": []}
                attrs = {}
            elif line and not line.startswith(("#", "autoidx ")):
                raise ValueError(f"unsupported RTLIL top-level statement: {line}")
            continue
        if line == "end":
            if cell is not None:
                raise ValueError("unterminated RTLIL cell")
            current["end"] = index + 1
            modules[current["name"]] = current
            current = None
        elif line.startswith("  parameter "):
            fields = line.split()
            if fields[1] == "signed":
                fields.pop(1)
            if len(fields) != 3:
                raise ValueError("unsupported RTLIL module parameter")
            key = identifier(fields[1])
            if key in current["parameters"]:
                raise ValueError("duplicate parameter")
            current["parameters"][key] = integer(fields[2])
            current["parameter_lines"].append(raw)
        elif line.startswith("  wire "):
            fields = line.split()[1:]
            name = identifier(fields.pop())
            info = {"width": 1, "offset": 0, "upto": 0, "signed": 0}
            while fields:
                key = fields.pop(0)
                if key in ("upto", "signed"):
                    info[key] = 1
                elif key in ("width", "offset", "input", "output", "inout") and fields:
                    value = int(fields.pop(0))
                    if key in ("input", "output", "inout"):
                        if "direction" in info or value <= 0:
                            raise ValueError("invalid/duplicate port direction")
                        info["direction"], info["port_id"] = key, value
                    else:
                        info[key] = value
                else:
                    raise ValueError(f"unsupported wire declaration: {line}")
            if info["width"] <= 0 or name in current["wires"]:
                raise ValueError("invalid/duplicate wire")
            current["wires"][name] = info
            if "direction" in info:
                current["ports"][name] = {k: v for k, v in info.items() if k != "port_id"}
                current["port_lines"].append(raw)
        elif line.startswith("  cell "):
            fields = line.split()
            if cell is not None or len(fields) != 3:
                raise ValueError("unsupported RTLIL cell header")
            name = identifier(fields[2])
            if name in current["cells"]:
                raise ValueError("duplicate cell")
            cell = {"type": identifier(fields[1]), "connections": {}}
            current["cells"][name] = cell
        elif cell is not None and line == "  end":
            cell = None
        elif cell is not None and line.startswith("    connect "):
            _, port, signal = line.split(maxsplit=2)
            port = identifier(port)
            if port in cell["connections"]:
                raise ValueError("duplicate cell port connection")
            cell["connections"][port] = signal
    if current is not None or not modules:
        raise ValueError("empty or incomplete RTLIL")
    return modules


def signal_width(signal: str, wires: dict) -> int:
    tokens = signal.split()
    width, depth = 0, 0
    while tokens:
        token = tokens.pop(0)
        if token == "{":
            depth += 1
        elif token == "}":
            depth -= 1
            if depth < 0:
                raise ValueError("invalid signal concatenation")
        elif re.fullmatch(r"\d+'[01xz-]+", token):
            count, bits = token.split("'")
            if int(count) != len(bits):
                raise ValueError("invalid signal constant width")
            width += int(count)
        else:
            name = identifier(token)
            if name not in wires:
                raise ValueError("unknown connected wire")
            count = wires[name]["width"]
            if tokens and tokens[0].startswith("["):
                match = re.fullmatch(r"\[(-?\d+)(?::(-?\d+))?\]", tokens.pop(0))
                if not match:
                    raise ValueError("invalid signal slice")
                first, last = int(match[1]), int(match[2] or match[1])
                low = wires[name]["offset"]
                if min(first, last) < low or max(first, last) >= low + count:
                    raise ValueError("signal slice outside wire")
                count = abs(first - last) + 1
            width += count
    if depth or not width:
        raise ValueError("empty/unbalanced connected signal")
    return width


def memory_ports(depth: int) -> dict:
    widths = {"clk": 1, "a_en": 1, "a_we": 1, "a_addr": depth.bit_length() - 1,
              "a_wdata": 128, "a_rdata": 128, "b_en": 1,
              "b_addr": depth.bit_length() - 1, "b_rdata": 128}
    return {name: {"direction": "output" if name.endswith("rdata") else "input",
                   "width": width, "offset": 0, "upto": 0, "signed": 0}
            for name, width in widths.items()}


def gemv_ports() -> dict:
    inputs = {"clk": 1, "rst_n": 1, "dispatch": 1, "tile_n": 6, "tile_k": 2,
              "query_base": 16, "key_base": 16, "score_base": 16,
              "query_data": 128, "key_data": 128}
    outputs = {"busy": 1, "read_en": 1, "query_row": 16, "key_row": 16,
               "write_en": 1, "score_row": 16, "score_data": 128, "obs_phase": 3}
    return {name: {"direction": direction, "width": width, "offset": 0, "upto": 0, "signed": 0}
            for direction, ports in (("input", inputs), ("output", outputs)) for name, width in ports.items()}


def top_ports() -> dict:
    inputs = {"clk": 1, "rst_n": 1, "start": 1, "m_axi_ar_ready": 1,
              "m_axi_r_data": 128, "m_axi_r_resp": 2, "m_axi_r_valid": 1,
              "m_axi_r_last": 1, "m_axi_aw_ready": 1, "m_axi_w_ready": 1,
              "m_axi_b_resp": 2, "m_axi_b_valid": 1}
    outputs = {"done": 1, "fault": 1, "fault_code": 4, "m_axi_ar_addr": 56,
               "m_axi_ar_valid": 1, "m_axi_ar_len": 8, "m_axi_ar_size": 3,
               "m_axi_ar_burst": 2, "m_axi_r_ready": 1, "m_axi_aw_addr": 56,
               "m_axi_aw_len": 8, "m_axi_aw_size": 3, "m_axi_aw_burst": 2,
               "m_axi_aw_valid": 1, "m_axi_w_data": 128, "m_axi_w_strb": 16,
               "m_axi_w_valid": 1, "m_axi_w_last": 1, "m_axi_b_ready": 1}
    return {name: {"direction": direction, "width": width, "offset": 0, "upto": 0, "signed": 0}
            for direction, ports in (("input", inputs), ("output", outputs)) for name, width in ports.items()}


def inventory(modules: dict, parameters: dict) -> dict:
    if TOP not in modules or modules[TOP]["ports"] != top_ports():
        raise ValueError("core AXI/control interface mismatch")
    if modules[TOP]["parameters"] != parameters:
        raise ValueError("actual top parameters differ from requested explicit parameters")
    boundaries, traversed = [], {}
    engines = ENGINES | GEMV if parameters["GEMV_ENABLE"] else ENGINES
    # Reject a misplaced or disabled GEMV engine even if it is fully implemented.
    allowed = set(ENGINES.values()) | set(GEMV.values()) | {"sram_dp"}

    def visit(name: str, path: str, ancestors: tuple):
        if name in ancestors:
            raise ValueError("recursive module hierarchy")
        module = modules[name]
        hdl = module["hdl_name"]
        if hdl in allowed:
            expected = engines.get(path, "sram_dp" if path in MEMORIES else None)
            if hdl != expected:
                raise ValueError(f"unexpected excluded boundary: {path}/{hdl}")
            if not module["ports"] or module["attributes"].get("blackbox", "0") != "0":
                raise ValueError("boundary interface missing or already blackboxed")
            if hdl == "sram_dp":
                if module["parameters"] != {"DATA_W": 128, "DEPTH": MEMORIES[path]}:
                    raise ValueError("SRAM geometry mismatch")
                if module["ports"] != memory_ports(MEMORIES[path]):
                    raise ValueError("SRAM port contract mismatch")
            elif hdl == "gemv_controller":
                if module["parameters"] or module["ports"] != gemv_ports():
                    raise ValueError("GEMV engine contract mismatch")
            else:
                parameter = {"sfu_engine": "SFU_SYNTH_MODE", "blocking_helper_engine": "HELPER_SYNTH_MODE",
                             "systolic_controller": "SYSTOLIC_ARCH_MODE"}[hdl]
                if module["parameters"].get(parameter) != parameters[parameter]:
                    raise ValueError("engine mode mismatch")
                if not {"clk", "rst_n", "dispatch"} <= module["ports"].keys():
                    raise ValueError("engine control interface missing")
            boundaries.append({"instance": path, "module": name, "hdl_name": hdl,
                               "parameters": module["parameters"], "ports": module["ports"],
                               "area_um2": None, "timing": None})
            return
        if module["attributes"].get("blackbox", "0") != "0":
            raise ValueError("unlisted blackbox in real shell")
        if path == "u_ctrl" and module["parameters"].get("GEMV_ENABLE") != parameters["GEMV_ENABLE"]:
            raise ValueError("control unit GEMV mode mismatch")
        traversed[path or TOP] = hdl
        for cell_name, cell in module["cells"].items():
            child = cell["type"]
            if child not in modules:
                if child.startswith("$") and not child.startswith(("$paramod", "$abstract")):
                    continue  # Built-in RTLIL operators, not physical mapped cells.
                raise ValueError(f"unknown elaborated cell: {child}")
            child_module = modules[child]
            for port, info in child_module["ports"].items():
                connection = cell["connections"].get(port)
                if connection is None or re.fullmatch(r"\{\s*\}", connection):
                    if info["direction"] == "output":
                        continue  # Source-level intentionally unused output.
                    raise ValueError("missing input port connection")
                if signal_width(connection, module["wires"]) != info["width"]:
                    raise ValueError("elaborated cell interface width mismatch")
            if cell["connections"].keys() - child_module["ports"].keys():
                raise ValueError("unknown cell port connection")
            visit(child, f"{path}.{cell_name}".lstrip("."), (*ancestors, name))

    visit(TOP, "", ())
    expected_paths = set(engines) | set(MEMORIES)
    if len(boundaries) != len(expected_paths) or {b["instance"] for b in boundaries} != expected_paths:
        raise ValueError(f"expected exactly {len(expected_paths)} excluded instances, including three memories")
    if len({b["module"] for b in boundaries}) != len(expected_paths):
        raise ValueError("excluded specializations are not distinct")
    if traversed.get("u_sram") != "sram_subsystem":
        raise ValueError("real SRAM subsystem routing was not retained")
    for path, hdl in {"u_fetch": "fetch_unit", "u_decode": "decode_unit", "u_ctrl": "control_unit",
                      "u_regfile": "register_file", "u_dma": "dma_engine"}.items():
        if traversed.get(path) != hdl:
            raise ValueError(f"real control/interconnect partition missing: {path}")
    return {"boundaries": sorted(boundaries, key=lambda b: b["instance"]),
            "retained_hierarchy": traversed, "parameters": parameters,
            "logical_memory_bytes": sum(MEMORIES.values()) * 16, "top_ports": modules[TOP]["ports"]}


def abstract_rtlil(text: str, modules: dict, contract: dict) -> tuple[str, list]:
    lines, proof, replacements = text.splitlines(keepends=True), [], {}
    for boundary in contract["boundaries"]:
        module = modules[boundary["module"]]
        start, end = module["start"], module["end"]
        original = "".join(lines[start:end])
        stub = ("attribute \\blackbox 1\n" + lines[start] +
                "".join(module["parameter_lines"] + module["port_lines"]) + "end\n")
        proof.append({"module": module["name"], "original_body_sha256": hashlib.sha256(original.encode()).hexdigest(),
                      "blackbox_body_sha256": hashlib.sha256(stub.encode()).hexdigest()})
        replacements[start] = (end, stub)
    result, index = [], 0
    while index < len(lines):
        if index in replacements:
            index, stub = replacements[index]
            result.append(stub)
        else:
            result.append(lines[index])
            index += 1
    return "".join(result), proof


def json_ports(module: dict) -> dict:
    return {name: {"direction": port["direction"], "width": len(port["bits"]),
                   "offset": port.get("offset", 0), "upto": port.get("upto", 0),
                   "signed": port.get("signed", 0)} for name, port in module["ports"].items()}


def validate_mapped(mapped: dict, contract: dict, liberty: str, lef: str) -> dict:
    modules = mapped["modules"]
    if TOP not in modules or json_ports(modules[TOP]) != contract["top_ports"]:
        raise ValueError("mapped top interface changed")
    top = modules[TOP]
    if top.get("memories") or top.get("processes"):
        raise ValueError("unlowered shell memory/process")
    excluded = {b["instance"]: b for b in contract["boundaries"]}
    allowed_types = {b["module"] for b in contract["boundaries"]}
    for boundary in excluded.values():
        definition = modules.get(boundary["module"], {})
        if int(definition.get("attributes", {}).get("blackbox", "0"), 2) != 1:
            raise ValueError("excluded module is not an explicit blackbox")
        if definition.get("cells") or definition.get("memories") or definition.get("processes"):
            raise ValueError("excluded module retains an implementation")
        if json_ports(definition) != boundary["ports"]:
            raise ValueError("excluded module interface changed")
    lib_areas, lef_areas = flow.liberty_areas(liberty), flow.lef_areas(lef)
    counts, seen = Counter(), set()
    for name, cell in top["cells"].items():
        typ = cell["type"]
        if name in excluded:
            boundary = excluded[name]
            if typ != boundary["module"]:
                raise ValueError("excluded instance type changed")
            seen.add(name)
            for port, info in boundary["ports"].items():
                bits = cell.get("connections", {}).get(port, [])
                # Only the three original engines have intentionally unused
                # outputs. Check every GEMV output, including obs_phase.
                if not bits and info["direction"] == "output" and name in ENGINES:
                    continue
                if len(bits) != info["width"]:
                    raise ValueError("mapped boundary connection width changed")
                if any(bit in ("x", "z") for bit in bits):
                    raise ValueError("undefined mapped boundary connection")
                if info["direction"] == "output" and any(not isinstance(bit, int) for bit in bits):
                    raise ValueError("boundary output replaced by constant")
            if cell.get("connections", {}).keys() - boundary["ports"].keys():
                raise ValueError("unexpected mapped boundary port")
            for port in cell.get("connections", {}):
                if cell.get("port_directions", {}).get(port) != boundary["ports"][port]["direction"]:
                    raise ValueError("mapped boundary port direction changed or missing")
        else:
            if typ in allowed_types or typ.startswith("$") or not typ.startswith("sky130_fd_sc_hd__"):
                raise ValueError(f"unlisted unknown/generic/excluded cell: {name}/{typ}")
            if typ not in lib_areas or typ not in lef_areas:
                raise ValueError("mapped standard cell missing physical/library view")
            if not math.isfinite(lib_areas[typ]) or lib_areas[typ] <= 0 or abs(lib_areas[typ] - lef_areas[typ]) > max(1e-4, lib_areas[typ] * 1e-5):
                raise ValueError("mapped standard-cell Liberty/LEF area mismatch")
            counts[typ] += 1
    if seen != set(excluded) or not counts:
        raise ValueError("missing excluded instances or empty mapped shell")
    for name, module in modules.items():
        if name != TOP and name not in allowed_types and name not in lib_areas:
            raise ValueError("unexpected module remains in mapped output")
    return {"mapped_standard_cell_counts": dict(sorted(counts.items())),
            "mapped_shell_standard_cell_area_um2": sum(lib_areas[k] * v for k, v in counts.items()),
            "excluded_instance_count": len(seen), "logical_memory_bytes": contract["logical_memory_bytes"],
            "area_scope": f"mapped control/interconnect standard cells only; all {len(seen)} boundary areas unknown"}


def source_paths(root: Path) -> tuple[list[Path], list[Path]]:
    src, filelist = root / "rtl/common/src", root / "rtl/common/filelists/core.f"
    paths = []
    for raw in filelist.read_text().splitlines():
        entry = raw.strip()
        if not entry or entry.startswith("#"):
            continue
        path = (src / entry).resolve(strict=True)
        if not path.is_relative_to(src.resolve()) or path.suffix != ".sv" or path in paths:
            raise ValueError("unsafe/duplicate core filelist entry")
        paths.append(path)
    if not paths:
        raise ValueError("empty core filelist")
    # Pin the literal include closure too, not only files passed on the command
    # line. Reject unresolved/macro-generated include names rather than hiding
    # an unrecorded compiler input in an implicit search directory.
    closure, pending = set(paths), list(paths)
    include_dirs = [src / "include", src / "systolic", src]
    while pending:
        owner = pending.pop()
        for line in owner.read_text().splitlines():
            if not re.match(r"\s*`include\b", line):
                continue
            match = re.fullmatch(r'\s*`include\s+"([^"\n]+)"\s*(?://.*)?', line)
            if not match:
                raise ValueError("unsupported nonliteral include directive")
            candidates = [directory / match[1] for directory in [owner.parent, *include_dirs]]
            existing = [p.resolve() for p in candidates if p.is_file()]
            if not existing or not existing[0].is_relative_to(src.resolve()):
                raise ValueError("missing/escaping source include")
            if len(set(existing)) > 1:
                raise ValueError("ambiguous source include search path")
            included = existing[0]
            if included not in closure:
                closure.add(included)
                pending.append(included)
    pins = sorted(closure) + [filelist, Path(__file__).resolve(), Path(flow.__file__).resolve()]
    return paths, pins


def verify_pins(pins: dict) -> None:
    for name, expected in pins.items():
        if flow.digest(Path(name)) != expected:
            raise RuntimeError(f"pinned input changed: {name}")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--liberty", type=Path, required=True)
    parser.add_argument("--cell-lef", type=Path, required=True)
    parser.add_argument("--corner", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--fetch-buffer", type=int, choices=(0, 1), default=0)
    parser.add_argument("--gemv-enable", type=int, choices=(0, 1), default=BASE_PARAMETERS["GEMV_ENABLE"],
                        help="include GEMV control and steering, excluding the vector engine itself")
    parser.add_argument("--dram-size", type=int, default=1 << 24)
    parser.add_argument("--abc-delay-ps", type=int, default=30000)
    parser.add_argument("--min-free-gib", type=int, default=20)
    parser.add_argument("--max-rss-gib", type=int, default=8, help="sampled aggregate tool RSS limit")
    parser.add_argument("--timeout-seconds", type=int, default=300, help="per external command, not whole campaign")
    args = parser.parse_args(argv)
    if args.dram_size <= 0 or args.dram_size >= 2**31 or args.abc_delay_ps <= 0 or args.timeout_seconds <= 0:
        parser.error("positive bounded DRAM size, ABC target and timeout required")
    if args.min_free_gib <= 0 or args.max_rss_gib <= 0:
        parser.error("positive disk and memory limits required")
    limits = {"max_rss_bytes": args.max_rss_gib * 2**30, "min_free_bytes": args.min_free_gib * 2**30}
    out = args.out.resolve()
    if out.exists():
        parser.error("output must be a new directory; no overwrites")
    parent = out.parent
    while not parent.exists():
        parent = parent.parent
    if shutil.disk_usage(parent).free < limits["min_free_bytes"]:
        parser.error(f"less than {args.min_free_gib} GiB free on actual output filesystem")
    out.mkdir(parents=True, exist_ok=False)
    report = {"schema_version": 1, "stage": "partial_shell_mapping", "status": "error",
              "physical_gate_passed": False, "full_chip_area_um2": None, "timing": None,
              "scope": "core taccel_top only; not ASIC pad/reset wrapper or functional equivalence",
              "memory_binding": "unchanged default source dispatch, abstracted before memory lowering",
              "source_sha256": {}, "generated_input_sha256": {}, "stages": {},
              "pdk": "sky130hd", "corner": args.corner,
              "constraints": {"clock_objective_ns": 30, "abc_delay_ps": args.abc_delay_ps,
                              "sta_performed": False},
              "resource_limits": {**limits, "timeout_seconds_per_command": args.timeout_seconds}}
    exit_code, pins = 1, {}
    try:
        sources, inputs = source_paths(ROOT)
        lib, lef = args.liberty.resolve(strict=True), args.cell_lef.resolve(strict=True)
        lib_text, lef_text = lib.read_text(), lef.read_text()
        if not re.search(r'library\s*\(\s*"?sky130_fd_sc_hd__', lib_text):
            raise ValueError("requires explicit SKY130HD standard-cell library")
        if not re.search(r'time_unit\s*:\s*"1ns"', lib_text) or not re.search(
                r'capacitive_load_unit\s*\(\s*1(?:\.0+)?\s*,\s*(?:"pf"|pf)\s*\)', lib_text):
            raise ValueError("supported library units are explicitly 1ns and 1pf")
        if not flow.liberty_areas(lib_text) or not flow.lef_areas(lef_text):
            raise ValueError("empty Liberty/LEF inventory")
        tools = {name: Path(shutil.which(name) or "").resolve(strict=True) for name in ("sv2v", "yosys")}
        if any(not path.is_file() for path in tools.values()):
            raise ValueError("missing tool executable")
        report["source_sha256"] = {str(p): flow.digest(p) for p in inputs}
        report["input_sha256"] = {str(p): flow.digest(p) for p in (lib, lef, *tools.values())}
        pins = report["source_sha256"] | report["input_sha256"]
        parameters = BASE_PARAMETERS | {"FETCH_BUFFER_ENABLE": args.fetch_buffer, "DRAM_SIZE": args.dram_size,
                                        "GEMV_ENABLE": args.gemv_enable}
        report["requested_parameters"] = parameters

        def generated(path: Path, text: str):
            with path.open("x") as stream:
                stream.write(text)
                stream.flush()
                os.fsync(stream.fileno())
            report["generated_input_sha256"][str(path)] = flow.digest(path)

        def run_stage(name: str, command: list[str]):
            verify_pins(pins | report["generated_input_sha256"])
            metrics = flow.run(command, out / f"{name}.log", args.timeout_seconds, **limits)
            report["stages"][name] = metrics
            if metrics.get("exit_code") != 0 or metrics.get("status") != "passed":
                raise RuntimeError("external command did not pass its resource guard")
            verify_pins(pins | report["generated_input_sha256"])

        for name in tools:
            run_stage(f"{name}-version", [str(tools[name]), "--version" if name == "sv2v" else "-V"])
        converted = out / "source.v"
        src = ROOT / "rtl/common/src"
        run_stage("sv2v", [str(tools["sv2v"]), "-DSFU_SYNTH_NO_DPI", "--top=taccel_top",
                            "-I", str(src / "include"), "-I", str(src / "systolic"), "-I", str(src),
                            *map(str, sources), "-w", str(converted)])
        read_bounded(converted)
        report["generated_input_sha256"][str(converted)] = flow.digest(converted)
        elaborated = out / "elaborated.il"
        setup = out / "elaborate.ys"
        generated(setup, f"read_verilog {flow.quoted(converted)}\n" +
                  "chparam " + " ".join(f"-set {k} {v}" for k, v in parameters.items()) + f" {TOP}\n" +
                  f"hierarchy -check -top {TOP}\nwrite_rtlil {flow.quoted(elaborated)}\n")
        run_stage("elaborate", [str(tools["yosys"]), "-s", str(setup)])
        full_text = read_bounded(elaborated)
        report["generated_input_sha256"][str(elaborated)] = flow.digest(elaborated)
        modules = parse_rtlil(full_text)
        contract = inventory(modules, parameters)
        report["actual_parameters"] = modules[TOP]["parameters"]
        report["hierarchy_contract"] = contract
        partial_text, proof = abstract_rtlil(full_text, modules, contract)
        partial = out / "partial.il"
        generated(partial, partial_text)
        del full_text, partial_text, modules
        report["abstraction_proof"] = proof
        mapping = out / "map.ys"
        generated(mapping, f"""read_rtlil {flow.quoted(partial)}
hierarchy -check -top {TOP}
proc
opt
check -assert
# Preserve source attributes without generating nonphysical $scopeinfo cells.
# Do not waive these or any generic cells in the final mapped inventory.
flatten -noscopeinfo
synth -top {TOP} -noabc
dfflibmap -liberty {flow.quoted(lib)}
abc -liberty {flow.quoted(lib)} -D {args.abc_delay_ps}
clean
read_liberty -lib {flow.quoted(lib)}
hierarchy -check -top {TOP}
check -assert
select -assert-none t:$_*
stat -liberty {flow.quoted(lib)}
write_verilog -noattr -noexpr {flow.quoted(out / 'mapped.v')}
write_json {flow.quoted(out / 'mapped.json')}
""")
        run_stage("map", [str(tools["yosys"]), "-s", str(mapping)])
        mapped = json.loads(read_bounded(out / "mapped.json"))
        read_bounded(out / "mapped.v")
        report.update(validate_mapped(mapped, contract, lib_text, lef_text))
        verify_pins(pins | report["generated_input_sha256"])
        report["status"], exit_code = "passed_partial_mapping_only", 0
    except BaseException as exc:
        report["error"] = {"type": type(exc).__name__, "message": str(exc)}
        exit_code = 130 if isinstance(exc, KeyboardInterrupt) else 1
    finally:
        # Record identity closure even when a command failed before its normal
        # post-check. A changed source never inherits partial-mapping success.
        changed = []
        for name, expected in (pins | report["generated_input_sha256"]).items():
            try:
                unchanged = flow.digest(Path(name)) == expected
            except OSError:
                unchanged = False
            if not unchanged:
                changed.append(name)
        report["input_identity_verified_after_run"] = bool(pins) and not changed
        report["changed_or_missing_inputs"] = changed
        if changed:
            report["status"] = "error"
            report.setdefault("error", {"type": "RuntimeError", "message": "pinned inputs changed or disappeared"})
            exit_code = 1
        report["artifact_sha256"] = {str(p.relative_to(out)): flow.digest(p)
                                     for p in sorted(out.rglob("*")) if p.is_file() and not p.is_symlink()}
        write_json(out / "report.json", report)
    print(json.dumps({"status": report["status"], "report": str(out / "report.json"),
                      "physical_gate_passed": False}))
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
