"""Run matched tiny decoders at three requested AXI read pacing settings.

Run from the project root with PYTHONPATH=software:experiments/attention.
The runner must have mode-1 helper/SFU and the fetch buffer enabled.
"""

import argparse
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Callable

import numpy as np

from numpy_weights import make
from vector import golden as gpt_golden, outputs as gpt_outputs
from taccel.assembler.assembler import ProgramBinary, relocate_set_addr_pairs
from taccel.compiler.frontend.modern import tiny_modern_model
from taccel.compiler.modern_decoder import ModernDecoder
from taccel.compiler.options import CompilerOptions
from taccel.golden_model.simulator import Simulator
from taccel.runtime.tiny_fixture import build_stage3_tiny_decoder_bundle
from tools.benchmark_support import check_runner_freshness, sha256_file, source_identity
from tools.optimization_matrix import Step, build_program, host_peak_rss, run_preserved
from tools.verify_modern_decoder import golden


ROOT = Path(__file__).resolve().parents[2]
INTERVALS = (1, 2, 4)
OPTIONS = {"array": CompilerOptions(), "vector": CompilerOptions(qkt_vector=True)}


def simulate(program):
    sim = Simulator()
    sim.load_program(program)
    sim.run()
    if not sim.state.halted:
        raise ValueError("Software decoder did not halt")
    start = program.data_base
    return bytes(sim.state.dram[start:start + len(program.data)])


@dataclass
class Case:
    family: str
    phase: str
    live_keys: int
    capacity: int
    checkpoint: bytes | None
    kv_offset: int
    programs: dict[str, ProgramBinary]
    outputs: Callable[[bytes], tuple[bytes, bytes]]

    def references(self):
        """Check both schedules before using either as a hardware reference."""
        a, v = self.programs["array"], self.programs["vector"]
        if a.data != v.data:
            raise ValueError("The schedules have different input memory")
        if self.phase == "prefill" and a.to_bytes() != v.to_bytes():
            raise ValueError("The vector option changed prefill")
        if self.phase == "decode":
            if not self.checkpoint or not any(self.checkpoint):
                raise ValueError("Decode needs a nonzero KV checkpoint")
            if a.data[self.kv_offset:self.kv_offset + len(self.checkpoint)] != self.checkpoint:
                raise ValueError("Missing or incomplete KV checkpoint")
        # GPT-2 has a temporary memory region that can differ across schedules.
        # Compare logical outputs across modes and the full data dump within each mode.
        expected = {name: simulate(program) for name, program in self.programs.items()}
        if self.outputs(expected["array"]) != self.outputs(expected["vector"]):
            raise ValueError("Software schedules disagree on logits or KV")
        return expected


def modern_case(family, capacity, *, prefill=False):
    model = tiny_modern_model(family)
    decoder = ModernDecoder(model, capacity=capacity)
    tokens = np.random.default_rng(41).integers(0, model.config.vocab_size, (1, capacity))
    previous = None
    if not prefill:
        prefix = decoder.compile(tokens[:, :-1])
        _, previous = prefix.outputs(golden(prefix))
    ids = tokens[:, :-1] if prefill else tokens[:, -1:]
    pair = {name: decoder.compile(ids, cache=previous, options=opt)
            for name, opt in OPTIONS.items()}
    reference = pair["array"]
    if pair["vector"].cache_offset != reference.cache_offset:
        raise ValueError("Incompatible cache offsets")

    def outputs(data):
        logits, cache = reference.outputs(data)
        return logits.tobytes(), cache.data

    return Case(family, "prefill" if prefill else "decode",
                capacity - 1 if prefill else capacity, capacity,
                previous.data if previous else None, reference.cache_offset,
                {name: p.binary for name, p in pair.items()}, outputs)


def gpt_case(*, prefill=False):
    weights = make()
    builds = {
        name: build_stage3_tiny_decoder_bundle(
            weights, calibration_scales={}, batch=1, smoke_decode_steps=63,
            prefill_tokens=16, compiler_options=opt,
        ) for name, opt in OPTIONS.items()
    }
    reference = builds["array"]
    step = Step("prompt", "prefill", 0, 16, True)
    checkpoint = None
    if not prefill:
        _, checkpoint = gpt_golden(reference, step, None)
        for pos in range(16, 63):
            _, checkpoint = gpt_golden(reference, Step("history", "decode", pos, 1, True), checkpoint)
        step = Step("last", "decode", 63, 1, True)
    array, layout = build_program(reference, step, checkpoint)
    vector, other_layout = build_program(builds["vector"], step, checkpoint)
    # GPT-2 vector instructions are shorter. The absolute DRAM base moves,
    # while the complete data image and all offsets within it stay identical.
    if layout != {**other_layout, "data_base": array.data_base}:
        raise ValueError("Incompatible GPT-2 data layouts")
    # Align both schedules at the same physical addresses. The benchmark
    # binary has a single stream and no absolute pointers in header metadata.
    delta = array.data_base - vector.data_base
    vector.instructions = bytes(relocate_set_addr_pairs(vector.instructions, delta))
    vector.data_base = array.data_base
    return Case("gpt2", step.stream, step.position + step.rows, 64, checkpoint, layout["kv_offset"],
                {"array": array, "vector": vector}, lambda raw: gpt_outputs(reference, layout, raw))


def validate_instrumentation(row):
    """Validate the optional port counters and array steps for these D=16 cases."""
    steps, ports = row["array_steps"], row["sram_accesses"]
    if steps is None and ports is None:  # Runner built before instrumentation.
        return
    busy = row["busy_cycles"]
    # Each 29-cycle vector strip contributes 21 data/flush cycles to the
    # combined phase counters, while the array step enable stays low.
    strips, remainder = divmod(busy["vector"], 29)
    expected = row["systolic_phases"]["compute_steps"] - 21 * strips
    if (remainder or type(steps) is not int or not 0 <= steps <= busy["array"]
            or steps != expected):
        raise ValueError("Inconsistent array step count")
    if not isinstance(ports, dict) or set(ports) != {"abuf", "wbuf", "accum"}:
        raise ValueError("Missing SRAM counters")
    cycles = row["cycles"]
    for name, bank in ports.items():
        # Each bank has one read/write port and one read-only port.
        reads, writes = bank.get("reads"), bank.get("writes")
        if (type(reads) is not int or type(writes) is not int or reads < 0
                or not 0 <= writes <= cycles or reads + writes > 2 * cycles):
            raise ValueError(f"Invalid SRAM access count for {name}")


def counters(stats, mode, live_keys):
    """Split the nested vector counter. Other resources and waits can overlap."""
    calls = 8 if mode == "vector" else 0  # Two layers, four query heads, batch one.
    vector = stats["vector_busy_cycles"]
    if stats["vector_dispatches"] != calls or vector != calls * 29 * ((live_keys + 15) // 16):
        raise ValueError("Unexpected vector execution")
    busy = stats["busy_cycles"]
    if stats["port_a"]["sys_lost_write"] or vector > busy["systolic"]:
        raise ValueError("Lost SRAM write or invalid busy counter")
    row = {k: stats[k] for k in (
        "program_sha256", "cycles", "retired_instructions", "instruction_read_count",
        "vector_dispatches", "fetch_ar_stall_cycles", "dma", "sync_wait_cycles",
        "port_a", "systolic_phases", "configuration",
    )}
    row["busy_cycles"] = {"array": busy["systolic"] - vector, "vector": vector,
                          "helper": busy["helper"], "sfu": busy["sfu"]}
    row["sram_accesses"] = stats.get("sram_accesses")
    row["array_steps"] = stats.get("array_steps")
    validate_instrumentation(row)
    row["dma_read_bytes_per_cycle"] = stats["dma"]["read_bytes"] / stats["cycles"]
    return row


def measure(case, runner, out, array_runner=None):
    expected = case.references()
    rows = []
    modes = ("array",) if case.phase == "prefill" and array_runner is None else OPTIONS
    for mode in modes:
        executable = array_runner if mode == "array" and array_runner else runner
        program = case.programs[mode]
        layout = {"data_base": program.data_base, "data_bytes": len(program.data)}
        code = sha256(program.instructions).hexdigest()
        path = out / f"{code}.insns"
        path.write_bytes(program.instructions)
        for interval in INTERVALS:
            with TemporaryDirectory(dir=out) as tmp:
                stats, data = run_preserved(
                    executable, program, layout, Path(tmp) / "run", max_cycles=2_000_000,
                    beat_interval=interval, expected_fetch=True,
                )
            if data != expected[mode]:
                raise ValueError(f"RTL data mismatch at {case.family} {mode} {interval}")
            logits, kv = case.outputs(data)
            row = counters(stats, "array" if case.phase == "prefill" else mode, case.live_keys)
            row.update(
                family=case.family, phase=case.phase, mode=mode,
                shared_prefill=case.phase == "prefill", batch=1,
                tokens=case.live_keys if case.phase == "prefill" else 1,
                live_keys=case.live_keys, capacity=case.capacity, interval=interval,
                data_base=program.data_base, instructions_file=path.name,
                instructions_sha256=code, input_data_sha256=sha256(program.data).hexdigest(),
                input_kv_sha256=sha256(case.checkpoint).hexdigest() if case.checkpoint else None,
                logits_sha256=sha256(logits).hexdigest(), logits_bytes=len(logits),
                kv_sha256=sha256(kv).hexdigest(), kv_bytes=len(kv),
                output_data_sha256=sha256(data).hexdigest(),
            )
            rows.append(row)
            print(case.family, case.phase, case.live_keys, mode, interval, stats["cycles"],
                  "cycles, exact", flush=True)
    return rows


def cases():
    for family in ("qwen2", "llama"):
        yield modern_case(family, 5, prefill=True)
        # Include both sides of each 16-key tile boundary.
        for n in (5, 16, 17, 32, 33, 48, 49, 64):
            yield modern_case(family, n)
    yield gpt_case(prefill=True)
    yield gpt_case()


def hardware_parameters(runner, enabled):
    # Require explicit Verilator parameters when comparing separate binaries.
    meta = runner.with_name("Vtaccel_top__verFiles.dat")
    command, = [line for line in meta.read_text().splitlines() if line.startswith('C "')]
    flags = [token for token in command[3:-1].split() if token.startswith("-G")]
    if len(flags) != len(set(x.split("=")[0] for x in flags)):
        raise ValueError("Repeated Verilator parameter")
    params = dict(token[2:].split("=", 1) for token in flags)
    if params.pop("GEMV_ENABLE", None) != f"1'b{enabled}":
        raise ValueError("Incorrect GEMV_ENABLE for runner")
    return params


def sweep(runner, out, array_runner=None):
    check_runner_freshness(ROOT, runner)
    out.mkdir(parents=True, exist_ok=False)
    report = {
        "source": source_identity(ROOT), "runner_sha256": sha256_file(runner),
        "interval": "Requested --beat-interval. Actual spacing is not measured.",
        "busy_cycles": "Array excludes vector. Other counters may overlap.",
        "verification": "Each DRAM image matches its software schedule. Logits and KV agree across modes.",
        "rows": [], "passed": False,
    }
    if array_runner:
        check_runner_freshness(ROOT, array_runner)
        params = hardware_parameters(array_runner, 0)
        if params != hardware_parameters(runner, 1):
            raise ValueError("Mismatched hardware parameters")
        report.update(array_runner_sha256=sha256_file(array_runner), common_parameters=params)
        if report["array_runner_sha256"] == report["runner_sha256"]:
            raise ValueError("Expected distinct hardware binaries")
    for case in cases():
        report["rows"].extend(measure(case, runner, out, array_runner))
        (out / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    if (sha256_file(runner) != report["runner_sha256"] or
            (array_runner and sha256_file(array_runner) != report["array_runner_sha256"])):
        raise ValueError("Runner changed during sweep")
    report.update(passed=True, host_peak_rss=host_peak_rss())
    (out / "results.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runner", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--array-runner", type=Path, help="optional separate GEMV_ENABLE=0 build")
    sweep(**vars(parser.parse_args()))
