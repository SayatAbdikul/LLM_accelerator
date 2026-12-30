"""Small pacing checks. These tests do not start the RTL runner."""

from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "software"), str(ROOT / "experiments/attention"),
                str(Path(__file__).resolve().parent)]
import pacing


def summary():
    return {
        "cycles": 1024, "vector_dispatches": 8, "vector_busy_cycles": 232,
        "busy_cycles": {"systolic": 900, "sfu": 200, "helper": 0},
        "port_a": {"sys_lost_write": 0}, "dma": {"read_bytes": 4096},
        "retired_instructions": 100, "instruction_read_count": 50, "fetch_ar_stall_cycles": 10,
        "configuration": {}, "sync_wait_cycles": {}, "systolic_phases": {}, "program_sha256": "x",
    }


def instrumented():
    banks = {name: {"reads": 24, "writes": 8} for name in ("abuf", "wbuf", "accum")}
    return dict(summary(), array_steps=345, sram_accesses=banks,
                systolic_phases={"compute_steps": 345 + 8 * 21})


class Counters(unittest.TestCase):
    def test_separate_runners_require_explicit_parameters(self):
        with TemporaryDirectory() as folder:
            runner = Path(folder) / "Vtaccel_top"
            flags = runner.with_name("Vtaccel_top__verFiles.dat")
            flags.write_text('C "-GGEMV_ENABLE=1\'b0 -GDRAM_SIZE=16777216"\n')
            self.assertEqual(pacing.hardware_parameters(runner, 0), {"DRAM_SIZE": "16777216"})
            with self.assertRaisesRegex(ValueError, "GEMV_ENABLE"):
                pacing.hardware_parameters(runner, 1)
            flags.write_text('C "-GGEMV_ENABLE=1\'b0 -GGEMV_ENABLE=1\'b1 "')
            with self.assertRaisesRegex(ValueError, "Repeated"):
                pacing.hardware_parameters(runner, 0)

    def test_gpt_prefill_addresses_are_normalized(self):
        case = pacing.gpt_case(prefill=True)
        self.assertEqual(case.programs["array"].to_bytes(), case.programs["vector"].to_bytes())
        self.assertEqual(case.live_keys, 16)

    def test_nested_cycles_and_measured_dma(self):
        stats = summary()
        row = pacing.counters(stats, "vector", 5)
        self.assertEqual(row["busy_cycles"], {"array": 668, "vector": 232, "sfu": 200, "helper": 0})
        self.assertEqual(row["dma_read_bytes_per_cycle"], 4.0)
        self.assertIsNone(row["array_steps"])
        self.assertIsNone(row["sram_accesses"])
        self.assertEqual(stats["busy_cycles"]["systolic"], 900)

    def test_instrumented_runner(self):
        stats = instrumented()
        row = pacing.counters(stats, "vector", 16)
        self.assertEqual(row["array_steps"], 345)
        self.assertEqual(row["sram_accesses"], stats["sram_accesses"])

    def test_array_steps_exclude_every_strip(self):
        stats = instrumented()
        stats.update(vector_busy_cycles=8 * 4 * 29, busy_cycles=dict(stats["busy_cycles"], systolic=1500))
        stats["systolic_phases"]["compute_steps"] = 345 + 8 * 4 * 21
        self.assertEqual(pacing.counters(stats, "vector", 64)["array_steps"], 345)
        stats["array_steps"] += 1
        with self.assertRaisesRegex(ValueError, "array step"):
            pacing.counters(stats, "vector", 64)
        stats.update(vector_busy_cycles=0, vector_dispatches=0, array_steps=345)
        stats["systolic_phases"]["compute_steps"] = 345
        self.assertEqual(pacing.counters(stats, "array", 64)["array_steps"], 345)

    def test_port_limits(self):
        stats = instrumented()
        for reads, writes in [(-1, 0), (0, -1), (0, 1025), (1025, 1024), (False, 0)]:
            with self.subTest(reads=reads, writes=writes):
                stats["sram_accesses"]["accum"] = {"reads": reads, "writes": writes}
                with self.assertRaisesRegex(ValueError, "SRAM"):
                    pacing.counters(stats, "vector", 5)
        stats["sram_accesses"]["accum"] = {"reads": 1024, "writes": 1024}
        pacing.counters(stats, "vector", 5)
        del stats["sram_accesses"]["wbuf"]
        with self.assertRaisesRegex(ValueError, "SRAM"):
            pacing.counters(stats, "vector", 5)

    def test_lost_write_and_coverage(self):
        with self.assertRaisesRegex(ValueError, "vector"):
            pacing.counters(summary(), "array", 5)
        with self.assertRaisesRegex(ValueError, "vector"):
            pacing.counters(summary(), "vector", 17)
        stats = summary()
        stats["port_a"]["sys_lost_write"] = 1
        with self.assertRaisesRegex(ValueError, "SRAM"):
            pacing.counters(stats, "vector", 5)


class Matching(unittest.TestCase):
    def test_real_tiny_inputs(self):
        case = pacing.modern_case("llama", 5)
        expected = case.references()
        logits, kv = case.outputs(expected["array"])
        self.assertEqual((logits, kv), case.outputs(expected["vector"]))
        self.assertEqual(len(logits), 2 * 256)
        self.assertEqual(len(kv), len(case.checkpoint))
        self.assertNotEqual(kv, case.checkpoint)
        case.checkpoint = bytes(len(kv))
        with self.assertRaisesRegex(ValueError, "nonzero"):
            case.references()

    def test_prefill_must_be_identical(self):
        case = pacing.modern_case("qwen2", 5, prefill=True)
        case.programs["vector"].instructions += b"x"
        with self.assertRaisesRegex(ValueError, "prefill"):
            case.references()

    def test_software_disagreement(self):
        case = pacing.modern_case("qwen2", 5)
        case.outputs = lambda data: (b"logits", data)
        with patch.object(pacing, "simulate", side_effect=[b"kv-a", b"kv-b"]):
            with self.assertRaisesRegex(ValueError, "logits or KV"):
                case.references()


if __name__ == "__main__":
    unittest.main()
