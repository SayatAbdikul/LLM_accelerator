#!/usr/bin/env python3
"""Bounded, untrimmed SKY130 SRAM functional SPICE pilot, never physical signoff.

No downloads, changes to original netlists/models, analytical fallback, or
Liberty output. Explicit opt-in may derive a recorded syntax-only model adapter.
The fixed experiment writes row zero high and low and reads both ports at TT,
1.8 V, 25 C. It is neither an exhaustive memory test nor timing characterization.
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
import shlex
import shutil
import sys

_SPEC = importlib.util.spec_from_file_location("sram_pilot_block_flow", Path(__file__).with_name("block_flow.py"))
flow = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(flow)

MACRO = "sky130_sram_2kbyte_1rw1r_32x512_8"
SPICE_SHA256 = "5d1de14e203f07b4a16470819d9d5ba28e5d7f79283cef23eec5462a12285e76"
VDD = 1.8
EDGE_NS = 0.15
LOAD_FF = 10.0
HIGH_MIN_V, LOW_MAX_V = 1.44, .36
RAIL_MIN_V, RAIL_MAX_V = -.09, 1.89
CHILD_ENVIRONMENT = {"OMP_NUM_THREADS": "1", "OMP_DYNAMIC": "FALSE", "OPENBLAS_NUM_THREADS": "1"}
SPINIT = ("* Campaign-local initialization; never edit global/user startup files\n"
          "set num_threads=1\n"
          "set ngbehavior=hsa\n"
          "echo SRAM_PILOT_INIT ngbehavior=$ngbehavior num_threads=$num_threads\n")
MANUAL_URL = "https://ngspice.sourceforge.io/docs/ngspice-manual.pdf"


def logical_lines(text: str) -> list[str]:
    lines = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("*"):
            continue
        if line.startswith("+"):
            if not lines:
                raise ValueError("orphan SPICE continuation")
            lines[-1] += " " + line[1:].strip()
        else:
            lines.append(line)
    return lines


def expected_ports() -> set[str]:
    return ({f"{bus}[{i}]" for bus, width in (("din0", 32), ("addr0", 9), ("addr1", 9),
             ("wmask0", 4), ("dout0", 32), ("dout1", 32)) for i in range(width)} |
            {"csb0", "csb1", "web0", "clk0", "clk1", "vccd1", "vssd1"})


def top_ports(text: str) -> list[str]:
    matches = [line.split()[2:] for line in logical_lines(text)
               if re.match(rf"(?i)^\.subckt\s+{MACRO}\s", line)]
    if len(matches) != 1:
        raise ValueError("expected exactly one named SRAM top subcircuit")
    ports = matches[0]
    if len(ports) != 125 or len(set(ports)) != 125 or set(ports) != expected_ports():
        raise ValueError("SRAM top must contain exactly the 125 known ports including vccd1/vssd1")
    if not re.search(r"(?im)^\*\s*Trimmed:\s*False\s*$", text):
        raise ValueError("untrimmed SRAM declaration is required")
    return ports


def spice_path(path: Path) -> str:
    value = str(path)
    if any(c in value for c in ('"', "'", "\n", "\r", "$", "\\")):
        raise ValueError("unsupported SPICE path characters")
    return f'"{value}"'


def model_closure(model: Path, identities: dict[str, str] | None = None) -> tuple[dict[str, str], list[str]]:
    """Follow actual TT .lib/.include directives, retaining every input file hash.

    Resolve includes relative to their owning file, as ngspice does. Unsupported
    section nesting, cycles, executable control blocks, and missing files fail.
    Only selected sections contribute dependencies or dimensional options.
    """
    identities = {} if identities is None else identities
    selected, done, active = [], set(), set()

    def visit(path: Path, section: str | None):
        path = path.resolve(strict=True)
        key = (path, section)
        if key in active:
            raise ValueError("cyclic model include")
        if key in done:
            return
        active.add(key)
        identities[str(path)] = flow.digest(path)
        current, found = None, section is None
        for line in logical_lines(path.read_text()):
            fields = shlex.split(line, comments=False)
            directive = fields[0].lower()
            if directive == ".lib" and len(fields) == 2:
                if current is not None:
                    raise ValueError("nested model sections unsupported")
                current = fields[1].lower()
                found |= current == section
                continue
            if directive == ".endl":
                current = None
                continue
            if (section is not None and current != section) or (section is None and current is not None):
                continue
            if directive in (".control", ".end", ".shell"):
                raise ValueError("executable/terminating model directives are not supported")
            if directive in (".include", ".inc") or directive == ".lib":
                if len(fields) != (3 if directive == ".lib" else 2):
                    raise ValueError("unsupported model include syntax")
                visit(path.parent / fields[1], fields[2].lower() if directive == ".lib" else None)
            else:
                selected.append(line)
        if not found:
            raise ValueError(f"missing model section {section!r}: {path}")
        active.remove(key)
        done.add(key)

    visit(model, "tt")
    return identities, selected


def dependency_and_scale(spice: str, models: list[str]) -> dict:
    lines = logical_lines(spice)
    definitions = {line.split()[1].lower() for line in lines + models
                   if line.lower().startswith(".subckt ")}
    calls = set()
    for line in lines:
        if line[0].lower() == "x":
            words = line.split()
            positional = []
            for word in words:
                if "=" in word or word.lower() == "params:":
                    break
                positional.append(word)
            calls.add(positional[-1].lower())
    missing = sorted(calls - definitions)
    if missing:
        raise ValueError("missing model subcircuits; no substitution permitted: " + ", ".join(missing))
    # Raw OpenRAM W/L values are expressed in micrometres; the installed model
    # closure normally supplies .option scale=1.0u in all.spice already.
    scales = re.findall(r"(?i)\bscale\s*=\s*([\w.+-]+)", "\n".join(
        line for line in models if re.match(r"(?i)^\.options?\b", line)))
    if scales:
        if any(value.lower() not in ("1u", "1.0u", "1e-6", "1e-06", "0.000001") for value in scales):
            raise ValueError("unsupported/conflicting model dimensional scale")
        return {"effective_scale": 1e-6, "source": "model include closure", "add_option": False}
    lengths = [float(v) for v in re.findall(r"(?i)\bL\s*=\s*([0-9.]+)(?=\s|$)", spice)]
    bins = [float(v) for v in re.findall(r"(?i)\blmin\s*=\s*([0-9.e+-]+)", "\n".join(models))]
    if not lengths or not bins or not all(.01 <= v <= 100 for v in lengths) or not all(1e-9 < v < 1e-4 for v in bins):
        raise ValueError("cannot prove micrometre netlist/metre model dimension convention")
    return {"effective_scale": 1e-6, "source": "raw W/L and metre-valued model lmin bins", "add_option": True}


def _spice_tokens(line: str) -> list[tuple[str, int, int]]:
    """Outer-whitespace tokens with source spans; keep expression bytes intact."""
    tokens, start, stack, quote = [], None, [], None
    pairs = {"}": "{", ")": "("}
    for index, char in enumerate(line):
        if start is None:
            if char.isspace():
                continue
            start = index
        if quote is not None:
            if char == quote:
                quote = None
        elif char in ("'", '"'):
            quote = char
        elif char in "{(":
            stack.append(char)
        elif char in "})":
            if not stack or stack.pop() != pairs[char]:
                raise ValueError("unbalanced expression in model X call")
        elif char.isspace() and not stack:
            tokens.append((line[start:index], start, index))
            start = None
    if stack or quote is not None:
        raise ValueError("unbalanced expression in model X call")
    if start is not None:
        tokens.append((line[start:], start, len(line)))
    return tokens


def _parameter_start(tokens: list[tuple[str, int, int]]) -> int:
    for i, (token, _, _) in enumerate(tokens):
        if re.match(r"^[A-Za-z_][\w.$]*=", token) or (
                re.fullmatch(r"[A-Za-z_][\w.$]*", token) and i + 1 < len(tokens)
                and tokens[i + 1][0].startswith("=")):
            return i
    return len(tokens)


def _validate_parameter_stream(stream: str):
    """Accept only complete named assignments; never evaluate/reformat values."""
    tokens, index = _spice_tokens(stream), 0
    while index < len(tokens):
        rest = stream[tokens[index][1]:]
        assignment = re.match(r"[A-Za-z_][\w.$]*\s*=\s*", rest)
        if assignment is None:
            raise ValueError("unknown/ambiguous X-call parameter syntax")
        value_start = tokens[index][1] + assignment.end()
        remaining = _spice_tokens(stream[value_start:])
        if not remaining:
            raise ValueError("missing X-call parameter expression")
        value, _, value_end = remaining[0]
        if "=" in value and not value.startswith(("{", "'", '"', "(")):
            raise ValueError("ambiguous unbraced X-call parameter expression")
        consumed = value_start + value_end
        index = next((i for i, (_, begin, _) in enumerate(tokens) if begin >= consumed), len(tokens))


def _subcircuit_signatures(lines: list[str]) -> dict[str, int]:
    signatures, current = {}, None
    for line in lines:
        if re.match(r"(?i)^\.(?:if|elseif|else|endif|include|inc|lib|endl|control)\b", line):
            raise ValueError("adapter requires an unconditional, already selected model include closure")
        if re.match(r"(?i)^\.subckt\s", line):
            if current is not None:
                raise ValueError("nested model subcircuits are ambiguous for syntax adaptation")
            tokens = _spice_tokens(line)
            end = _parameter_start(tokens)
            if end < 3:
                raise ValueError("invalid subcircuit signature")
            name = tokens[1][0].lower()
            if name in signatures:
                raise ValueError("duplicate/ambiguous subcircuit definition: " + name)
            if end < len(tokens):
                _validate_parameter_stream(line[tokens[end][1]:])
            signatures[name], current = end - 2, name
        elif re.match(r"(?i)^\.ends\b", line):
            tokens = line.split()
            if current is None or (len(tokens) > 1 and tokens[1].lower() != current):
                raise ValueError("mismatched model subcircuit boundary")
            current = None
    if current is not None:
        raise ValueError("unterminated model subcircuit")
    return signatures


def _x_call(line: str, signatures: dict[str, int]) -> tuple[dict, str]:
    tokens = _spice_tokens(line)
    end = _parameter_start(tokens)
    candidates = []
    # Accept exactly two forms: canonical callee before named parameters, or
    # the legacy callee as the final token after all named parameters.
    for legacy in (False, True):
        callee_index = len(tokens) - 1 if legacy else end - 1
        node_end = end if legacy else callee_index
        if callee_index < 1 or (legacy and end == len(tokens)):
            continue
        callee = tokens[callee_index][0]
        nodes = [token for token, _, _ in tokens[1:node_end]]
        if callee.lower() not in signatures or len(nodes) != signatures[callee.lower()]:
            continue
        if any(not re.fullmatch(r"[\w.:!#\[\]/+-]+", value) for value in nodes):
            continue
        param_start = tokens[end][1] if end < len(tokens) else len(line)
        param_end = tokens[callee_index][1] if legacy else len(line)
        parameters = line[param_start:param_end].rstrip()
        if legacy and not parameters:
            continue
        try:
            _validate_parameter_stream(parameters)
        except ValueError:
            continue
        semantic = {"instance": tokens[0][0], "nodes": nodes, "callee": callee,
                    "parameter_expression_stream": parameters}
        # Preserve original node whitespace and the complete parameter stream;
        # only move the final callee token to immediately before that stream.
        rewritten = line[:param_start] + callee + " " + parameters if legacy else line
        candidates.append((semantic, rewritten))
    if len(candidates) != 1:
        raise ValueError("unknown/ambiguous X call or incorrect positional node count: " + line)
    return candidates[0]


def adapt_model_syntax(models: list[str]) -> tuple[str, dict]:
    """Return a TT SPICE library plus proof of syntax-only callee relocation.

    Non-X logical statements remain byte-identical and in order. This function
    never changes model names, device coefficients, units, or expressions. It
    does not prove analog equivalence; a separate device comparison is required.
    """
    signatures = _subcircuit_signatures(models)
    adapted, before, after, changes = [], [], [], []
    non_x = []
    for index, line in enumerate(models, 1):
        if not line or line[0].lower() != "x":
            non_x.append(line)
            adapted.append(line)
            continue
        original, rewritten = _x_call(line, signatures)
        verified, canonical = _x_call(rewritten, signatures)
        if original != verified or rewritten != canonical:
            raise ValueError("syntax adapter failed tuple preservation/idempotence")
        before.append({"logical_statement": index, **original})
        after.append({"logical_statement": index, **verified})
        adapted.append(rewritten)
        if rewritten != line:
            changes.append({"logical_statement": index, "before": line, "after": rewritten,
                            "tuple_before": original, "tuple_after": verified})
    digest = lambda value: hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    text = "* Explicit syntax-only adapter; not characterization or signoff\n.lib tt\n" + "\n".join(adapted) + "\n.endl tt\n"
    proof = {"enabled": True, "transformation": "move declared callee-last token before named parameters; preserve exact expression stream",
             "logical_statements_before": len(models), "logical_statements_after": len(adapted),
             "subcircuits": len(signatures), "x_calls_before": len(before), "x_calls_after": len(after),
             "tuple_sha256_before": digest(before), "tuple_sha256_after": digest(after),
             "non_x_statement_sha256_before": digest(non_x),
             "non_x_statement_sha256_after": digest([line for line in adapted if not line or line[0].lower() != "x"]),
             "transformed_calls": len(changes), "changes": changes,
             "analog_equivalence_checked": False, "physical_gate_passed": False}
    return text, proof


def _explicit_named_values(stream: str) -> list[dict[str, str]]:
    """Prove auto-quoting cannot repair a reachable element's named values.

    This checks syntax only, never evaluates expressions or changes their bytes.
    Unknown suffixes, repeated names and nested braces fail conservatively.
    """
    values, seen = [], set()
    while stream.strip():
        assignment = re.match(r"\s*([A-Za-z_][\w.$]*)\s*=\s*", stream)
        if assignment is None:
            raise ValueError("unknown/ambiguous named parameter syntax")
        name = assignment[1].lower()
        if name in seen:
            raise ValueError("duplicate named parameter: " + name)
        tail = stream[assignment.end():]
        tokens = _spice_tokens(tail)
        if not tokens:
            raise ValueError("missing named parameter value")
        value, _, end = tokens[0]
        number = re.fullmatch(r"([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)"
                              r"(t|g|meg|k|m|u|n|p|f|mil)?", value, re.I)
        quoted = (len(value) > 2 and value[0] in "{'\"" and
                  value[-1] == ("}" if value[0] == "{" else value[0]))
        if number:
            if not math.isfinite(float(number[1])):
                raise ValueError("nonfinite numeric parameter")
        elif quoted:
            if not value[1:-1].strip() or any(c in value[1:-1] for c in "{}'\""):
                raise ValueError("nested braces/quotes require automatic normalization")
        else:
            raise ValueError("reachable parameter is neither numeric nor explicitly quoted: " + value)
        values.append({"name": name, "value": value})
        seen.add(name)
        stream = tail[end:]
    return values


def no_auto_braces_proof(spice: str, models: list[str], top: str = MACRO) -> dict:
    """Fail-closed proof for this SRAM's reachable X/M-only hierarchy.

    The full selected TT closure stays intact. Only unreachable definitions may
    contain syntax outside this narrow admission; no models are pruned or edited.
    Expanded-deck and waveform equivalence remain separate experimental gates.
    """
    macro = logical_lines(spice)
    lines = macro + models
    signatures = _subcircuit_signatures(lines)
    macro_names = set(_subcircuit_signatures(macro))
    definitions, model_names, global_models, current = {}, {}, set(), None
    for line in lines:
        directive = line.split()[0].lower()
        if directive == ".subckt":
            current = line.split()[1].lower()
            definitions[current], model_names[current] = [], set()
        elif directive == ".ends":
            current = None
        elif directive == ".model":
            tokens = line.split()
            if len(tokens) < 3:
                raise ValueError("invalid model declaration")
            names = global_models if current is None else model_names[current]
            name = tokens[1].lower()
            if name in names:
                raise ValueError("ambiguous duplicate model: " + name)
            names.add(name)
            if current is not None:
                definitions[current].append(line)
        elif current is not None:
            definitions[current].append(line)
        elif directive not in (".param", ".func", ".option", ".options", ".global"):
            raise ValueError("unsupported statement outside subcircuit: " + line)
    if top.lower() not in definitions:
        raise ValueError("missing reachability root")
    active, visited, counts, tuples = set(), {}, Counter(), []
    reachable_statements = []

    def visit(name):
        if name in active:
            raise ValueError("recursive subcircuit hierarchy")
        if name in visited:
            return visited[name]
        active.add(name)
        expanded, primitives, instance_names = 0, Counter(), set()
        for line in definitions[name]:
            directive = line.split()[0].lower()
            if directive.startswith("."):
                if directive not in (".param", ".model", ".func"):
                    raise ValueError("unsupported reachable directive: " + directive)
                continue  # ngspice's auto-quoting pass skips dot statements.
            tokens = _spice_tokens(line)
            instance = tokens[0][0].lower()
            if instance in instance_names:
                raise ValueError("duplicate reachable instance: " + instance)
            instance_names.add(instance)
            kind = instance[0]
            if kind == "x":
                call, canonical = _x_call(line, signatures)
                if canonical != line:
                    raise ValueError("reachability proof requires the explicit syntax adapter first")
                parameters = _explicit_named_values(call["parameter_expression_stream"])
                callee = call["callee"].lower()
                child_count, child_primitives = visit(callee)
                expanded += child_count
                primitives.update(child_primitives)
                if name in macro_names and callee not in macro_names:
                    primitives[(callee, call["parameter_expression_stream"])] += 1
            elif kind == "m":
                end = _parameter_start(tokens)
                if end != 6 or any(not re.fullmatch(r"[\w.:!#\[\]/+-]+", t[0]) for t in tokens[1:6]):
                    raise ValueError("reachable MOS must have exactly four terminals and one model")
                model = tokens[5][0].lower()
                available = model_names[name] | global_models
                if not any(m == model or re.fullmatch(re.escape(model) + r"\.\d+", m) for m in available):
                    raise ValueError("unresolved/unsupported reachable MOS model: " + model)
                parameters = _explicit_named_values(line[tokens[end][1]:] if end < len(tokens) else "")
                expanded += 1
            else:
                raise ValueError("unsupported reachable element type: " + kind)
            counts[kind] += 1
            counts["named_values"] += len(parameters)
            tuples.append({"subcircuit": name, "statement": line, "named_values": parameters})
        if not expanded:
            raise ValueError("reachable subcircuit contains no MOS devices: " + name)
        reachable_statements.append({"subcircuit": name, "statements": definitions[name]})
        active.remove(name)
        visited[name] = (expanded, primitives)
        return visited[name]

    expanded, primitives = visit(top.lower())
    digest = lambda obj: hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    coefficients = [line for line in lines if line.lower().startswith((".model ", ".param ", ".func ", ".option"))]
    records = [{"cell": cell, "parameter_expression_stream": parameters, "expanded_invocations": n}
               for (cell, parameters), n in sorted(primitives.items())]
    return {"enabled": True, "admission": "reachable canonical X/four-terminal M hierarchy; explicit named values; no nested braces",
            "top": top.lower(), "reachable_subcircuits": sorted(visited),
            "reachable_subcircuit_count": len(visited), "element_template_counts": dict(counts),
            "expanded_mos_instances": expanded, "primitive_parameter_tuples": records,
            "primitive_parameter_tuple_count": len(records),
            "reachable_statements_sha256": digest(reachable_statements), "checked_named_values_sha256": digest(tuples),
            "input_logical_statements_sha256": digest(lines),
            "coefficient_statements_sha256_before": digest(coefficients),
            "coefficient_statements_sha256_after": digest(coefficients),
            "statements_modified": 0, "expanded_deck_equivalence_checked": False,
            "waveform_equivalence_checked": False, "physical_gate_passed": False,
            "scope": "static preparation only; not analog equivalence or physical acceptance"}


def simulator_init(no_auto_braces: bool = False) -> str:
    if not no_auto_braces:
        return SPINIT
    return SPINIT + ("set no_auto_braces\n"
                     "echo SRAM_PILOT_NO_AUTO_BRACES enabled=$?no_auto_braces\n")


def node(port: str) -> str:
    return "0" if port == "vssd1" else port.replace("[", "_").replace("]", "")


def stimulus(period: float) -> dict:
    if isinstance(period, bool) or not math.isfinite(period) or period != 30.0:
        raise ValueError("this bounded pilot requires an explicit 30 ns clock period")
    operations = []
    for cycle, (kind, bit) in enumerate((("write", 1), ("read", 1), ("write", 0), ("read", 0)), 1):
        operations.append({"kind": kind, "bit": bit, "row": 0,
                           "request_rise_ns": cycle * period,
                           "response_fall_ns": (cycle + .5) * period,
                           "controls_change_ns": (cycle - .25) * period,
                           "csb0": 0, "csb1": int(kind == "write"),
                           "web0": int(kind == "read")})
    return {"clock_period_ns": period, "input_edge_ns": EDGE_NS, "output_load_ff": LOAD_FF,
            "supply_v": VDD, "temperature_c": 25, "model_corner": "tt", "row": 0,
            "operations": operations, "sample_times_ns": {"high": 3 * period - 1, "low": 5 * period - 1},
            "stop_ns": 5 * period, "maximum_timestep_ns": .05,
            "logic_thresholds_v": {"high_strictly_above": HIGH_MIN_V, "low_strictly_below": LOW_MAX_V,
                                   "minimum": RAIL_MIN_V, "maximum": RAIL_MAX_V}}


def pwl(initial: float, changes: list[tuple[float, float]]) -> str:
    points, value = [(0, initial)], initial
    for at, target in changes:
        if target != value:
            points += [(at, value), (at + EDGE_NS, target)]
            value = target
    if len(points) == 1:
        return f"DC {initial:.9g}"
    return "PWL(" + " ".join(f"{at:.9g}n {value:.9g}" for at, value in points) + ")"


def make_deck(spice: Path, model: Path, ports: list[str], plan: dict, scale: dict) -> str:
    lines = ["* Untrimmed SRAM functional pilot; NOT characterization or physical signoff",
             f".lib {spice_path(model)} tt", f".include {spice_path(spice)}", ".temp 25"]
    if scale["add_option"]:
        lines.append(".option scale=1e-6")
    lines += ["V_supply vccd1 0 DC 1.8"]
    operations = plan["operations"]
    for port in ports:
        n = node(port)
        if port in ("vccd1", "vssd1"):
            continue
        if port.startswith("dout"):
            lines.append(f"C_load_{n} {n} 0 {LOAD_FF:g}f")
            continue
        initial, changes = 0.0, []
        if port.startswith("clk"):
            for op in operations:
                changes += [(op["request_rise_ns"], VDD), (op["response_fall_ns"], 0.0)]
        elif port in ("csb0", "csb1", "web0"):
            initial = VDD
            changes = [(op["controls_change_ns"], op[port] * VDD) for op in operations]
        elif port.startswith("din0"):
            changes = [(op["controls_change_ns"], op["bit"] * VDD) for op in operations]
        elif port.startswith("wmask0"):
            initial = VDD
        lines.append(f"V_{n} {n} 0 {pwl(initial, changes)}")
    lines.append("X_sram " + " ".join(node(port) for port in ports) + " " + MACRO)
    lines.append(".save " + " ".join(f"v(dout{port}_{bit})" for port in range(2) for bit in range(32)))
    lines.append(f".tran .05n {plan['stop_ns']:g}n 0 .05n")
    for level, at in plan["sample_times_ns"].items():
        for port in range(2):
            for bit in range(32):
                lines.append(f".meas tran p{port}_{level}_b{bit} FIND v(dout{port}_{bit}) AT={at:g}n")
    lines.append(".end")
    return "\n".join(lines) + "\n"


def verdict(log: str) -> dict:
    names = {f"p{port}_{level}_b{bit}" for port in range(2) for level in ("high", "low") for bit in range(32)}
    values, errors = {}, []
    for name, value in re.findall(r"(?im)^\s*(p\d+_(?:high|low)_b\d+)\s*=\s*(\S+)", log):
        if name in values or name not in names:
            errors.append("duplicate/unexpected measurement: " + name)
        try:
            values[name] = float(value.replace("D", "e").replace("d", "e"))
        except ValueError:
            errors.append("unparseable measurement: " + name)
    if set(values) != names:
        errors.append(f"measurement coverage {len(set(values) & names)}/128")
    if re.search(r"(?im)^\s*(?:error\b|fatal\b|panic\b)|measurement.*failed|timestep too small|simulation interrupted|no simulations run", log):
        errors.append("ngspice error/failure diagnostic")
    for name, value in values.items():
        valid = math.isfinite(value) and RAIL_MIN_V <= value <= RAIL_MAX_V
        valid &= value > HIGH_MIN_V if "_high_" in name else value < LOW_MAX_V
        if not valid:
            errors.append("nonfinite/out-of-margin logic: " + name)
    return {"pilot_passed": not errors, "physical_gate_passed": False,
            "measurement_count": len(values),
            "measurements_v": {name: value if math.isfinite(value) else str(value) for name, value in values.items()},
            "errors": errors}


def simulator_setup_observation(log: str, no_auto_braces: bool = False) -> dict:
    """Confirm startup configuration, not an OS-enforced runtime thread count."""
    marker = re.findall(r"(?m)^SRAM_PILOT_INIT ngbehavior=(\S+) num_threads=(\S+)\s*$", log)
    modes = re.findall(r"(?im)^\s*Note: Compatibility modes selected:\s*([^\n]+)", log)
    if marker != [("hsa", "1")] or len(modes) != 1 or modes[0].split() != ["hs", "a"]:
        raise ValueError("required campaign-local hsa/num_threads=1 initialization not confirmed in simulator log")
    extra = re.findall(r"(?m)^SRAM_PILOT_NO_AUTO_BRACES enabled=(\S+)\s*$", log)
    if extra != (["1"] if no_auto_braces else []):
        raise ValueError("required no_auto_braces startup configuration not confirmed")
    result = {"ngbehavior": "hsa", "num_threads": 1,
              "scope": "observed simulator startup configuration, not measured or OS-enforced thread concurrency"}
    if no_auto_braces:
        result["no_auto_braces"] = True
    return result


def write_json(path: Path, value: dict):
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def changed_inputs(identities: dict[str, str]) -> list[str]:
    changed = []
    for name, expected in identities.items():
        try:
            same = flow.digest(Path(name)) == expected
        except OSError:
            same = False
        if not same:
            changed.append(name)
    return changed


def pinned_inputs(report: dict) -> dict[str, str]:
    identities = {**report["inputs"], **report["generated_input_identities"], **report["sources"]}
    if "tool" in report:
        identities[report["tool"]["path"]] = report["tool"]["sha256"]
    return identities


def verify_inputs_before_execution(report: dict, phase: str):
    changed = changed_inputs(pinned_inputs(report))
    report.setdefault("input_verification", []).append({"phase": phase, "changed": changed})
    if changed:
        raise RuntimeError("pinned inputs changed before " + phase + ": " + ", ".join(changed))


def retain_execution_observations(report: dict, out: Path):
    """Collect failed-run evidence without changing any top-level verdict.

    A complete set of valid measurements cannot override a command/resource
    failure. Setup markers describe startup configuration, not a runtime cap.
    """
    errors = report.setdefault("observation_errors", [])
    for stage, field in (("version", "version_resources"), ("ngspice", "resources")):
        path = out / f"{stage}.resources.json"
        if not path.is_file():
            continue
        try:
            contents = json.loads(path.read_text())
            if not isinstance(contents, dict):
                raise ValueError("resource report is not an object")
            report.setdefault(field, contents)
            report.setdefault("resource_observations", {})[stage] = {
                "path": str(path), "sha256": flow.digest(path), "status": contents.get("status")}
        except (OSError, ValueError) as exc:
            errors.append({"artifact": str(path), "type": type(exc).__name__, "message": str(exc)})
    log_path = out / "ngspice.log"
    if not log_path.is_file():
        report["runtime"]["simulator_setup_observation_status"] = "unavailable: no simulator log"
        return
    try:
        log = log_path.read_text()
        diagnostics = verdict(log)
        diagnostics["measurement_checks_passed"] = diagnostics.pop("pilot_passed")
        report["measurement_diagnostics"] = diagnostics
        try:
            report["runtime"]["simulator_setup_observed"] = simulator_setup_observation(
                log, report["no_auto_braces"]["enabled"])
            report["runtime"]["simulator_setup_observation_status"] = "confirmed"
        except ValueError as exc:
            report["runtime"]["simulator_setup_observation_status"] = "not confirmed"
            errors.append({"artifact": str(log_path), "type": type(exc).__name__, "message": str(exc)})
    except (OSError, ValueError) as exc:
        errors.append({"artifact": str(log_path), "type": type(exc).__name__, "message": str(exc)})


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spice", type=Path, required=True)
    parser.add_argument("--model-lib", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--clock-period-ns", type=float, required=True)
    parser.add_argument("--timeout-seconds", type=int, default=120,
                        help="bounded transient command timeout, 1–600 seconds (default: 120)")
    parser.add_argument("--model-syntax-adapter", action="store_true",
                        help="opt in to recorded syntax-only callee relocation in a derived TT SPICE model library")
    parser.add_argument("--no-auto-braces", action="store_true",
                        help="experimental parser shortcut; requires syntax adapter and strict reachable-parameter proof")
    args = parser.parse_args(argv)
    try:
        plan = stimulus(args.clock_period_ns)
        if not 1 <= args.timeout_seconds <= 600:
            raise ValueError("timeout must be between 1 and 600 seconds")
        if args.no_auto_braces and not args.model_syntax_adapter:
            raise ValueError("--no-auto-braces requires explicit --model-syntax-adapter")
        out = args.out.resolve()
        out.mkdir(parents=True, exist_ok=False)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    report = {"schema_version": 1, "status": "error", "pilot_passed": False, "physical_gate_passed": False,
              "scope": "one untrimmed 2KiB macro, row0 all-ones/all-zeros, both read ports; no timing/power/extracted/signoff claim",
              "stimulus": plan, "inputs": {}, "generated_input_identities": {}, "artifacts": {},
              "model_syntax_adapter": {"enabled": args.model_syntax_adapter},
              "no_auto_braces": {"enabled": args.no_auto_braces},
              "runtime": {"python": sys.version, "platform": list(os.uname()),
                          "child_environment_overrides": {**CHILD_ENVIRONMENT, "SPICE_SCRIPTS": str(out)},
                          "simulator_setup_intent": {"ngbehavior": "hsa", "num_threads": 1,
                              "scope": "configuration intent; environmental overrides alone do not prove concurrency",
                              "documentation": {"url": MANUAL_URL,
                                  "sections": ["12.3 (-n)", "12.5 (spinit)", "12.6 (SkyWater example)",
                                               "12.7.1 (SPICE_SCRIPTS)", "12.11.10 (HSPICE compatibility)"]}}},
              "sources": {str(Path(__file__).resolve()): flow.digest(Path(__file__)),
                          str(Path(flow.__file__).resolve()): flow.digest(Path(flow.__file__))}}
    try:
        spice, model = args.spice.resolve(strict=True), args.model_lib.resolve(strict=True)
        report["inputs"][str(spice)] = flow.digest(spice)
        if report["inputs"][str(spice)] != SPICE_SHA256:
            raise ValueError("SPICE does not match the pinned complete upstream netlist SHA256")
        text = spice.read_text()
        ports = top_ports(text)
        report["top_ports_in_source_order"] = ports
        _, models = model_closure(model, report["inputs"])
        scale = dependency_and_scale(text, models)
        report["dimensional_scale"] = scale
        selected_model = model
        if args.model_syntax_adapter:
            derived, proof = adapt_model_syntax(models)
            selected_model = out / "models_tt_syntax_adapter.spice"
            with selected_model.open("x") as stream:
                stream.write(derived)
                stream.flush()
                os.fsync(stream.fileno())
            sha = flow.digest(selected_model)
            report["generated_input_identities"][str(selected_model)] = sha
            proof.update(original_model_lib=str(model), original_model_file_count=len(report["inputs"]) - 1,
                         derived_model_path=str(selected_model), derived_model_sha256=sha)
            report["model_syntax_adapter"] = proof
            proof_path = out / "model_syntax_adapter.json"
            write_json(proof_path, proof)
            report["generated_input_identities"][str(proof_path)] = flow.digest(proof_path)
        if args.no_auto_braces:
            admission = no_auto_braces_proof(text, logical_lines(derived)[1:-1])
            admission["input_file_identities"] = dict(report["inputs"])
            admission["derived_model_sha256"] = flow.digest(selected_model)
            report["no_auto_braces"] = admission
            admission_path = out / "no_auto_braces_proof.json"
            write_json(admission_path, admission)
            report["generated_input_identities"][str(admission_path)] = flow.digest(admission_path)
            report["runtime"]["simulator_setup_intent"]["no_auto_braces"] = True
        deck = out / "pilot.sp"
        with deck.open("x") as stream:
            stream.write(make_deck(spice, selected_model, ports, plan, scale))
            stream.flush()
            os.fsync(stream.fileno())
        stimulus_path = out / "stimulus.json"
        write_json(stimulus_path, plan)
        for generated in (deck, stimulus_path):
            report["generated_input_identities"][str(generated)] = flow.digest(generated)
        init = out / "spinit"
        with init.open("x") as stream:
            stream.write(simulator_init(args.no_auto_braces))
            stream.flush()
            os.fsync(stream.fileno())
        report["generated_input_identities"][str(init)] = flow.digest(init)
        executable = shutil.which("ngspice")
        if executable is None:
            raise RuntimeError("native ngspice is unavailable")
        executable = Path(executable).resolve(strict=True)
        report["tool"] = {"path": str(executable), "sha256": flow.digest(executable)}
        limits = {"max_rss_bytes": 8 * 2**30, "min_free_bytes": 20 * 2**30}
        # Use an explicit child-only environment; do not mutate the invoking
        # process or depend on laptop-wide OpenMP/BLAS defaults.
        command_prefix = ["/usr/bin/env", *(f"{key}={value}" for key, value in
                          report["runtime"]["child_environment_overrides"].items()),
                          str(executable), "-n"]
        verify_inputs_before_execution(report, "version command")
        report["version_resources"] = flow.run(command_prefix + ["--version"], out / "version.log", 10, **limits)
        report["tool"]["version"] = (out / "version.log").read_text()
        if not re.search(r"(?i)ngspice-?\s*47\b", report["tool"]["version"]):
            raise ValueError("this pilot requires native ngspice 47")
        report["command"] = command_prefix + ["-b", str(deck)]
        verify_inputs_before_execution(report, "transient command")
        report["resources"] = flow.run(report["command"], out / "ngspice.log", args.timeout_seconds, **limits)
        log = (out / "ngspice.log").read_text()
        report["runtime"]["simulator_setup_observed"] = simulator_setup_observation(log, args.no_auto_braces)
        report.update(verdict(log))
        if not report["pilot_passed"]:
            raise RuntimeError("SPICE functional measurements failed")
        report["status"] = "pilot_passed_not_physical_signoff"
    except (Exception, KeyboardInterrupt) as exc:
        report["error"] = {"type": type(exc).__name__, "message": str(exc)}
        report["pilot_passed"] = False
    finally:
        retain_execution_observations(report, out)
        changed = changed_inputs(pinned_inputs(report))
        report["inputs_changed_during_run"] = changed
        if changed:
            report.update(status="error", pilot_passed=False)
        report["artifacts"] = {p.name: {"sha256": flow.digest(p), "bytes": p.stat().st_size}
                               for p in sorted(out.iterdir()) if p.is_file()}
        write_json(out / "report.json", report)
    print(json.dumps({"status": report["status"], "pilot_passed": report["pilot_passed"],
                      "physical_gate_passed": False, "report": str(out / "report.json")}))
    return 0 if report["pilot_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
