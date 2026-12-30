"""Fast accounting and timing parser tests. No external tools."""
from copy import deepcopy
import math
import unittest
from hashlib import sha256

import energy
import logic
import sram


def power(watts):
    return {"internal": watts * 0.75, "total": watts}


def maps():
    params = {"SYS_DMA_OVERLAP": 1, "FETCH_BUFFER_ENABLE": 1}
    records = {}
    for name in energy.BLOCKS:
        records[name] = dict(
            block=name, area_um2=1, pdk="test", corner="tt", library_sha256="abc",
            abc_delay_ps=30000, period_ns=40, tool="tool", scope="ideal", worst_slack_ns=0,
            params=params | {"GEMV_ENABLE": int(name == "shell_1")},
            power_w={"0": power(0.001), "0.1": power(0.002)})
    return records


def rows():
    a = dict(family="llama", phase="decode", batch=1, live_keys=32, capacity=32, interval=1,
             mode="array", tokens=1, configuration={}, cycles=100, array_steps=50,
             input_data_sha256="data", input_kv_sha256="history", logits_sha256="l", kv_sha256="k",
             busy_cycles={"vector": 0, "sfu": 20, "helper": 10}, instruction_read_count=2,
             dma={"accepted_bytes": 128}, sram_accesses={
                 name: {"reads": 30, "writes": 8} for name in sram.DEPTH})
    b = deepcopy(a)
    b.update(mode="vector", cycles=80, array_steps=25)
    b["busy_cycles"]["vector"] = 29
    return a, b


MEMORY = dict(leakage_mw=1.5, clock_pin_pj_per_cycle=2, periphery_um2=4, macro_um2=1000)
SCENARIO = energy.Scenario(0.1, 10, 20, 3, 2, 1)


class Accounting(unittest.TestCase):
    def test_energy_dimensions_and_no_busy_double_count(self):
        a, v = rows()
        result = energy.energy_nj(v, maps(), MEMORY, SCENARIO)
        expected = {
            "control": 80 * 0.08, "mesh_pe": 256 * (25 * 0.08 + 55 * 0.04),
            "row": 20 * 0.08 + 60 * 0.04, "gemv": 29 * 0.08 + 51 * 0.04,
            "sram_static_clock": 80 * 0.062, "external": 160 * 0.003,
            "sram_access": 0.9 + 0.48, "other": 80 * 0.08 + 10 * 0.04}
        for k in expected:
            self.assertAlmostEqual(expected[k], result[k])
        self.assertAlmostEqual(sum(expected.values()), result["total"])
        self.assertEqual(energy.energy_nj(a, maps(), MEMORY, SCENARIO)["gemv"], 0)

    def test_per_token_and_break_even(self):
        a, v = rows()
        result = energy.compare(a, v, maps(), MEMORY, [SCENARIO])
        self.assertAlmostEqual(result["speedup"], 1.25)
        self.assertAlmostEqual(result["max_frequency_loss"], 0.2)
        self.assertAlmostEqual(result["power_ratio_for_30pct_saving"], 0.875)
        estimate = result["estimates"][0]
        self.assertAlmostEqual(result["vector_idle_internal_nj"], 51 * 0.03)
        self.assertLess(estimate["saving"], estimate["ideal_idle_gating_saving"])
        v.update(tokens=4, phase="prefill")
        v["busy_cycles"]["vector"] = 0
        self.assertAlmostEqual(energy.energy_nj(v, maps(), MEMORY, SCENARIO)["gemv"], 0.8)

    def test_area_counts_control_once(self):
        blocks = maps()
        blocks["shell_1"]["area_um2"] += 3
        area = energy.areas(blocks, MEMORY)
        self.assertEqual(area["array_logic_um2"], 256 + 1 + 1 + 4)
        self.assertEqual(area["vector_logic_um2"], 266)
        self.assertAlmostEqual(area["subtotal_growth_with_macros"], 4 / 1262)

    def test_unmatched_or_missing_runs(self):
        for kind in ("missing", "duplicate", "inputs", "outputs", "dispatch", "stale"):
            a, v = rows()
            report = dict(passed=True, array_runner_sha256="off", runner_sha256="on", rows=[a, v])
            self.assertEqual(list(energy.pair_rows(report)), [(a, v)])
            if kind == "missing":
                report["rows"].pop()
            elif kind == "duplicate":
                report["rows"].append(a)
            elif kind == "inputs":
                v["input_kv_sha256"] = "bad"
            elif kind == "outputs":
                v["logits_sha256"] = "bad"
            elif kind == "dispatch":
                v["busy_cycles"]["vector"] = 0
            else:
                report["passed"] = False
            with self.assertRaises(ValueError):
                list(energy.pair_rows(report))

    def test_reject_mixed_constraints_and_missed_target(self):
        for field, bad in (("worst_slack_ns", -0.01), ("period_ns", 39), ("corner", "ff"),
                           ("library_sha256", "other"), ("abc_delay_ps", 5000)):
            blocks = maps()
            params = {"FETCH_BUFFER_ENABLE": "1'b1"}
            energy.validate_maps(blocks, params)
            blocks["shell_1"][field] = bad
            with self.assertRaises(ValueError):
                energy.validate_maps(blocks, params)
        with self.assertRaises(ValueError):
            energy.validate_maps(maps(), {"FETCH_BUFFER_ENABLE": "1'b0"})

    def test_no_implicit_activity_counts(self):
        a, v = rows()
        for key in ("sram_accesses", "array_steps"):
            with self.assertRaises(ValueError):
                energy.energy_nj(v | {key: None}, maps(), MEMORY, SCENARIO)
        for cost in (math.nan, -1, math.inf):
            with self.assertRaises(ValueError):
                energy.Scenario(0.1, cost, 1, 1)


class PhysicalInputs(unittest.TestCase):
    def test_aggregate_bank_geometries(self):
        lib = (b'leakage_power_unit : "1mW"; capacitive_load_unit(1, pF); '
               b'cell_leakage_power: 0.01; nom_voltage: 1.8; '
               b'pin(clk0){ capacitance: 0.1; } pin(clk1){ capacitance: 0.2; }')
        digest = sha256(lib).hexdigest()
        manifest = dict(macro="mac", capacity_bytes=2048, views={"mac.lib": digest, "mac.lef": "lef"})
        records = {
            name: dict(block="sram_dp_sky130_banked", area_units_verified=True,
                       parameters={"DATA_W": 128, "DEPTH": depth}, standard_cell_area_um2=3,
                       macro_area_um2=depth, corner="tt", constraints={"abc_delay_ps": 30000},
                       liberty={"sha256": "cells"}, macro=dict(instances=depth // 128, cell="mac",
                       liberty={"sha256": digest}, lef={"sha256": "lef"}))
            for name, depth in sram.DEPTH.items()
        }
        out = sram.summarize(records, lib, manifest)["totals"]
        self.assertEqual(out["capacity_bytes"], 448 * 1024)
        self.assertEqual(out["instances"], 224)
        self.assertAlmostEqual(out["leakage_mw"], 2.24)
        self.assertEqual(out["periphery_um2"], 9)
        with self.assertRaises(ValueError):
            sram.summarize(records, lib + b" ", manifest)
        records["wbuf"]["macro"]["instances"] -= 1
        with self.assertRaises(ValueError):
            sram.summarize(records, lib, manifest)

    def test_stubs_have_no_internal_logic(self):
        boundary = {"module": "engine", "ports": {
            "x": {"direction": "output", "width": 8, "offset": 0, "upto": 0}}}
        self.assertIn("output [7:0] x;", logic.stubs([boundary]))
        with self.assertRaises(ValueError):
            logic.stubs([boundary | {"module": "bad;module"}])

    def test_distinct_setup_and_io_slacks(self):
        log = "1 slack (MET)\n-5 slack (VIOLATED)\nREGISTER_PATHS\n-2.5 slack (VIOLATED)\n"
        log += "".join(f"ACTIVITY_{k}\nTotal 1e-3 2e-3 3e-3 6e-3 100%\n" for k in logic.ACTIVITIES)
        result = logic.parse(log, 30)
        self.assertEqual(result["reg_setup_ns"], 32.5)
        self.assertEqual(result["worst_slack_ns"], -5)
        self.assertEqual(result["power_w"]["0.1"]["total"], 0.006)
        for bad in ("Warning: black box\n" + log, log.replace("6e-3", "4e-3"), log.split("ACTIVITY_0.2")[0]):
            with self.assertRaises(ValueError):
                logic.parse(bad, 30)

    def test_pin_charge_counts_both_clocks(self):
        lib = ('leakage_power_unit : "1mW"; capacitive_load_unit(1, pF); '
               'cell_leakage_power : 0.5; nom_voltage: 1.8; '
               'pin(clk0){ capacitance: 0.1; } pin(clk1){ capacitance: 0.2; }')
        leakage, clock = sram.properties(lib)
        self.assertEqual(leakage, 0.5)
        self.assertAlmostEqual(clock, 0.3 * 1.8 ** 2)
        with self.assertRaises(ValueError):
            sram.properties(lib.replace("pF", "fF"))
        with self.assertRaises(ValueError):
            sram.properties(lib.replace("clk1", "clk0"))


if __name__ == "__main__":
    unittest.main()
