"""Fast report/CLI contract tests; never invoke synthesis, STA, or Docker.

Run with ``python3 -m unittest discover -s rtl/asic/tests -p 'test_*.py'``
or collect with pytest. Every output/library/source fixture is temporary.
"""
from contextlib import ExitStack, redirect_stderr, redirect_stdout
import importlib.util
import io
import json
import os
from pathlib import Path
import signal
import subprocess
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import Mock, patch


FLOW_PATH = Path(__file__).resolve().parents[1] / "tools" / "block_flow.py"
SPEC = importlib.util.spec_from_file_location("tested_block_flow", FLOW_PATH)
flow = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(flow)
RUN_WITH_RESOURCES = flow.run
PROCESS_SNAPSHOT = flow.process_snapshot


class BlockFlowTests(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.root = Path(self.stack.enter_context(tempfile.TemporaryDirectory())).resolve()
        self.src = self.root / "rtl" / "common" / "src"
        self.src.mkdir(parents=True)
        (self.src / "pe.sv").write_text("module systolic_pe(input clk); endmodule\n")
        self.lib = self.root / "cells.lib"
        self.lef = self.root / "cells.lef"
        self.out = self.root / "results" / "run"
        self.lib.write_text(self.library())
        self.lef.write_text(self.physical_cells())
        self.mapping_log = "Chip area for module systolic_pe: 8.000000\n"
        self.netlist = (
            "module systolic_pe(input clk);\n"
            "  CELL_A _100_ (.A(clk));\n"
            "  CELL_B _101_ (.A(clk));\n"
            "endmodule\n"
        )
        self.cells = {"_100_": {"type": "CELL_A"}, "_101_": {"type": "CELL_B"}}
        self.sta_log = "REGISTER_TO_REGISTER_PATHS\nNo paths found.\n"
        self.top = "systolic_pe"
        self.fail_stage = None
        self.commands = []
        self.stack.enter_context(patch.object(flow, "ROOT", self.root))
        self.stack.enter_context(patch.object(flow, "SRC", self.src))
        self.stack.enter_context(patch.object(flow, "BLOCKS", {
            "systolic_pe": ["pe.sv"], "sram_dp_sky130_banked": []}))
        self.stack.enter_context(patch.object(flow, "version", return_value="mock tool 1.0"))
        self.stack.enter_context(patch.object(flow, "run", side_effect=self.fake_run))
        self.stack.enter_context(patch.object(flow, "process_snapshot", return_value={}))
        self.stack.enter_context(patch.object(flow.shutil, "disk_usage",
                                              return_value=SimpleNamespace(free=100 * 2**30)))
        # A new production-code subprocess path must be deliberately mocked;
        # these tests must never accidentally launch an installed heavy tool.
        for name in ("Popen", "run", "check_output"):
            self.stack.enter_context(patch.object(
                flow.subprocess, name, side_effect=AssertionError("unexpected real subprocess")))

    @staticmethod
    def library(time_unit='"1ns"', capacitance='1, "pf"'):
        return (
            "library(test) {\n"
            f"  time_unit : {time_unit};\n"
            f"  capacitive_load_unit ({capacitance});\n"
            '  cell ("CELL_A") { area : 2.0; }\n'
            "  cell (CELL_B) { area : 6.0; }\n"
            "}\n"
        )

    @staticmethod
    def physical_cells(b_size="3 BY 2"):
        return (
            "VERSION 5.8 ;\n"
            "MACRO CELL_A\n  SIZE 2 BY 1 ;\nEND CELL_A\n"
            f"MACRO CELL_B\n  SIZE {b_size} ;\nEND CELL_B\n"
            "END LIBRARY\n"
        )

    def fake_run(self, command, output, timeout, **limits):
        self.assertEqual(limits, {"max_rss_bytes": 8 * 2**30, "min_free_bytes": 20 * 2**30})
        self.commands.append(command)
        tool = command[0]
        if tool == self.fail_stage:
            output.write_text("deliberate mocked tool failure\n")
            raise RuntimeError("deliberate mocked tool failure")
        if tool == "sv2v":
            Path(command[command.index("-w") + 1]).write_text(
                f"module {self.top}(input clk); endmodule\n")
            output.write_text("mock conversion\n")
        elif tool == "yosys":
            (output.parent / "mapped.v").write_text(self.netlist)
            (output.parent / "mapped.json").write_text(json.dumps(
                {"modules": {self.top: {"cells": self.cells}}}))
            output.write_text(self.mapping_log)
        elif tool in ("sta", "docker"):
            output.write_text(self.sta_log)
        else:
            self.fail(f"unexpected mocked tool: {command}")
        return {"command": command, "exit_code": 0, "wall_seconds": 0.001,
                "peak_rss_bytes": 1024}

    def invoke(self, *extra, base=True):
        args = [str(FLOW_PATH)]
        if base:
            args += ["--block", "systolic_pe", "--liberty", str(self.lib),
                     "--pdk", "test-pdk", "--corner", "tt", "--out", str(self.out)]
        args += list(extra)
        with patch("sys.argv", args), redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            return flow.main()

    def report(self):
        return json.loads((self.out / "report.json").read_text())

    def assert_rejected(self, *args, base=True):
        with self.assertRaises(SystemExit) as caught:
            self.invoke(*args, base=base)
        self.assertEqual(caught.exception.code, 2)
        self.assertFalse(self.commands, "invalid input reached a hardware tool")
        self.assertFalse((self.out / "report.json").exists())

    def test_path_quoting_preserves_spaces_and_unicode(self):
        value = Path("/tmp/design results/芯片.lib")
        self.assertEqual(flow.quoted(value), '"/tmp/design results/芯片.lib"')

    def test_path_quoting_rejects_interpreted_characters(self):
        for character in ('"', "\n", "\r", "$", "[", "]", "\\"):
            with self.subTest(character=repr(character)), self.assertRaises(ValueError):
                flow.quoted(Path("/tmp/a" + character + "b.lib"))

    def test_missing_required_arguments_are_rejected(self):
        self.assert_rejected(base=False)

    def test_missing_timing_option_values_are_rejected(self):
        for option in ("--clock-period-ns", "--abc-delay-ps", "--io-delay-fraction",
                       "--output-load-pf"):
            with self.subTest(option=option):
                self.assert_rejected(option)

    def test_nonfinite_timing_constraints_are_rejected(self):
        for option in ("--clock-period-ns", "--output-load-pf", "--io-delay-fraction", "--max-rss-gib", "--min-free-gib"):
            for value in ("nan", "inf", "-inf"):
                with self.subTest(option=option, value=value):
                    self.assert_rejected(f"{option}={value}")

    def test_out_of_range_timing_constraints_are_rejected(self):
        for option, value in (("--clock-period-ns", "0"), ("--clock-period-ns", "-1"),
                              ("--abc-delay-ps", "0"), ("--output-load-pf", "-1"),
                              ("--io-delay-fraction", "-.01"), ("--io-delay-fraction", ".5"),
                              ("--max-rss-gib", "0"), ("--max-rss-gib", "-1"), ("--min-free-gib", "-1")):
            with self.subTest(option=option, value=value):
                self.assert_rejected(f"{option}={value}")

    def test_quoted_and_unquoted_pf_units_are_accepted(self):
        for index, capacitance in enumerate(('1, "pf"', "1, pf", '1.000, "pf"')):
            with self.subTest(capacitance=capacitance):
                self.lib.write_text(self.library(capacitance=capacitance))
                self.out = self.root / f"unit-case-{index}"
                self.assertEqual(self.invoke(), 0)
                self.assertEqual(self.report()["constraints"]["clock_period_ns"], 30.0)

    def test_missing_unsupported_or_malformed_library_units_are_rejected(self):
        libraries = [
            "library(test) {}\n", self.library(time_unit='"1ps"'),
            self.library(capacitance='1, "ff"'), self.library(capacitance='10, "pf"'),
            self.library(capacitance='1, "pf'), self.library(capacitance='1, pf"'),
        ]
        for contents in libraries:
            with self.subTest(contents=contents):
                self.lib.write_text(contents)
                self.assert_rejected()

    def test_area_remains_unverified_without_physical_lef(self):
        self.assertEqual(self.invoke(), 0)
        report = self.report()
        self.assertEqual(report["standard_cell_area_liberty_units"], 8.0)
        self.assertFalse(report["area_units_verified"])
        self.assertNotIn("standard_cell_area_um2", report)
        self.assertNotIn("register_to_register_setup_bound_ns_zero_wire", report)

    def test_matching_physical_lef_verifies_area_units(self):
        self.assertEqual(self.invoke("--cell-lef", str(self.lef)), 0)
        report = self.report()
        self.assertTrue(report["area_units_verified"])
        self.assertEqual(report["standard_cell_area_um2"], 8.0)
        self.assertEqual(report["cell_lef"]["verified_cell_types"], 2)
        self.assertEqual(report["cell_lef"]["sha256"], flow.digest(self.lef))

    def test_missing_or_mismatched_lef_cells_fail_closed(self):
        for contents in (self.physical_cells("3 BY 3"), "MACRO CELL_A\nSIZE 2 BY 1 ;\nEND CELL_A\n"):
            with self.subTest(contents=contents):
                self.lef.write_text(contents)
                with self.assertRaisesRegex(RuntimeError, "missing/mismatched"):
                    self.invoke("--cell-lef", str(self.lef))
                self.assertFalse((self.out / "report.json").exists())

    def test_named_instances_cannot_escape_physical_area_verification(self):
        self.netlist = self.netlist.replace("CELL_B _101_", "CELL_B named_instance")
        self.cells["named_instance"] = self.cells.pop("_101_")
        self.lef.write_text(self.physical_cells("3 BY 3"))
        with self.assertRaisesRegex(RuntimeError, "missing/mismatched"):
            self.invoke("--cell-lef", str(self.lef))
        self.assertFalse((self.out / "report.json").exists())

    def test_empty_mapped_inventory_cannot_verify_area(self):
        self.netlist = "module systolic_pe(input clk); endmodule\n"
        self.cells = {}
        with self.assertRaisesRegex(RuntimeError, "no mapped"):
            self.invoke("--cell-lef", str(self.lef))

    def configure_bank(self, macro_count=8, nominal=12.0):
        self.top = "sram_dp_sky130_banked"
        self.lib.write_text(self.library().replace("library(test)",
            "library(sky130_fd_sc_hd__tt_025C_1v80)").replace("CELL_", "sky130_fd_sc_hd__cell_"))
        self.lef.write_text(self.physical_cells().replace("CELL_", "sky130_fd_sc_hd__cell_"))
        for cell in self.cells.values():
            cell["type"] = cell["type"].replace("CELL_", "sky130_fd_sc_hd__cell_")
        asic = self.root / "rtl/asic"
        (asic / "src").mkdir(parents=True)
        (asic / "src/sram_dp_sky130_banked.sv").write_text(
            f"module {self.top}(input clk); endmodule\n")
        self.macro_lib = self.root / "macro.lib"
        self.macro_lef = self.root / "macro.lef"
        self.macro_lib.write_text(f"library(mem) {{ cell (SRAM) {{ area : {nominal}; }} }}\n")
        self.macro_lef.write_text("MACRO SRAM\nSIZE 3 BY 4 ;\nEND SRAM\n")
        (asic / "macro_views.json").write_text(json.dumps({
            "macro": "SRAM", "revision": "a" * 40,
            "views": {"macro.lib": flow.digest(self.macro_lib),
                      "macro.lef": flow.digest(self.macro_lef)}}))
        self.cells.update({f"bank_{i}": {"type": "SRAM"} for i in range(macro_count)})
        self.mapping_log = f"Chip area for module {self.top}: {8.0 + macro_count * nominal:.6f}\n"
        return ("--block", self.top, "--pdk", "sky130hd", "--macro-liberty", str(self.macro_lib),
                "--macro-lef", str(self.macro_lef), "--cell-lef", str(self.lef))

    def test_bank_rejects_mixed_process_or_mislabeled_periphery_before_tools(self):
        args = self.configure_bank()
        self.assert_rejected(*args, "--pdk", "icsprout55")
        self.lib.write_text(self.library())
        self.assert_rejected(*args)

    def test_mapping_script_asserts_structural_checks(self):
        self.assertEqual(self.invoke(), 0)
        script = (self.out / "map.ys").read_text()
        self.assertIn("check -assert\n", script)
        self.assertLess(script.index("read_liberty -lib"), script.index("check -assert"))

    def test_bank_requires_explicit_macro_and_physical_inputs(self):
        self.assert_rejected("--block", "sram_dp_sky130_banked")

    def test_macro_options_do_not_apply_to_other_leaves(self):
        self.assert_rejected("--macro-liberty", str(self.lib))

    def test_bank_depth_and_unvalidated_timing_are_rejected(self):
        args = self.configure_bank()
        for extra in (("--sram-depth", "0"), ("--sram-depth", "768"),
                      ("--sram-depth", "32768"), ("--sta",)):
            with self.subTest(extra=extra):
                self.assert_rejected(*args, *extra)

    def test_macro_view_hash_mismatch_fails_before_tools(self):
        args = self.configure_bank()
        self.macro_lef.write_text("changed view\n")
        self.assert_rejected(*args)

    def test_bank_reports_macro_and_peripheral_area_separately(self):
        self.assertEqual(self.invoke(*self.configure_bank()), 0)
        report = self.report()
        self.assertEqual(report["standard_cell_area_um2"], 8.0)
        self.assertEqual(report["macro_area_um2"], 96.0)
        self.assertEqual(report["total_cell_and_macro_area_um2"], 104.0)
        self.assertEqual(report["macro"]["instances"], 8)
        self.assertEqual(report["macro"]["logical_capacity_bytes"], 16384)
        self.assertEqual(report["parameters"], {"DATA_W": 128, "DEPTH": 1024})
        self.assertTrue(report["macro"]["liberty_area_matches_lef"])
        self.assertIn("read_liberty -lib", (self.out / "map.ys").read_text())
        self.assertIn("-DSYNTHESIS", self.commands[0])

    def test_macro_liberty_area_discrepancy_is_explicit_not_silently_repaired(self):
        self.assertEqual(self.invoke(*self.configure_bank(nominal=11.999)), 0)
        report = self.report()
        self.assertFalse(report["macro"]["liberty_area_matches_lef"])
        self.assertAlmostEqual(report["macro"]["liberty_minus_lef_area_per_instance"], -.001)
        self.assertEqual(report["macro_area_um2"], 96.0)
        self.assertAlmostEqual(report["mapped_cell_and_macro_area_liberty_units"], 103.992)

    def test_wrong_macro_instance_count_cannot_pass_bank_gate(self):
        with self.assertRaisesRegex(RuntimeError, "bank structure mismatch"):
            self.invoke(*self.configure_bank(macro_count=7))
        self.assertFalse((self.out / "report.json").exists())

    def test_missing_mapped_area_does_not_create_success_report(self):
        self.mapping_log = "No area statistic available\n"
        with self.assertRaisesRegex(RuntimeError, "area unavailable"):
            self.invoke()
        self.assertFalse((self.out / "report.json").exists())

    def test_stale_report_refused_without_rerun(self):
        self.out.mkdir(parents=True)
        previous = '{"stage":"old_success"}\n'
        (self.out / "report.json").write_text(previous)
        with self.assertRaises(SystemExit) as caught:
            self.invoke()
        self.assertEqual(caught.exception.code, 2)
        self.assertFalse(self.commands)
        self.assertEqual((self.out / "report.json").read_text(), previous)

    def test_failed_rerun_invalidates_but_preserves_previous_report(self):
        self.out.mkdir(parents=True)
        previous = '{"stage":"old_success"}\n'
        (self.out / "report.json").write_text(previous)
        self.fail_stage = "sv2v"
        with self.assertRaisesRegex(RuntimeError, "deliberate mocked"):
            self.invoke("--rerun")
        self.assertFalse((self.out / "report.json").exists())
        archived = list(self.out.glob("report.previous-*.json"))
        self.assertEqual(len(archived), 1)
        self.assertEqual(archived[0].read_text(), previous)

    def test_successful_rerun_replaces_report_and_archives_previous(self):
        self.out.mkdir(parents=True)
        (self.out / "report.json").write_text('{"stage":"old_success"}\n')
        self.assertEqual(self.invoke("--rerun"), 0)
        self.assertEqual(self.report()["stage"], "mapped")
        self.assertEqual(len(list(self.out.glob("report.previous-*.json"))), 1)

    def test_missing_sta_timing_is_null_not_zero(self):
        self.assertEqual(self.invoke("--sta"), 0)
        report = self.report()
        self.assertIsNone(report["tool_reported_clock_min_period_ns"])
        self.assertIsNone(report["register_to_register_setup_bound_ns_zero_wire"])
        self.assertIn("register-to-register setup path", report["unavailable"])

    def test_missing_register_marker_does_not_reclassify_io_slack(self):
        self.sta_log = "Input-to-output path\n-3.000000 slack (VIOLATED)\n"
        self.assertEqual(self.invoke("--sta"), 0)
        self.assertIsNone(self.report()["register_to_register_setup_bound_ns_zero_wire"])

    def test_register_setup_bound_excludes_earlier_io_paths(self):
        self.sta_log = (
            "Input-to-output path\n-3.000000 slack (VIOLATED)\n"
            "REGISTER_TO_REGISTER_PATHS\n22.500000 slack (MET)\nperiod_min = 7.5\n"
        )
        self.assertEqual(self.invoke("--sta"), 0)
        report = self.report()
        self.assertEqual(report["register_to_register_setup_bound_ns_zero_wire"], 7.5)
        self.assertEqual(report["tool_reported_clock_min_period_ns"], 7.5)
        self.assertIn("post-layout achieved frequency", report["unavailable"])

    def test_sta_error_does_not_create_success_report(self):
        self.sta_log = "Error: failed to link cell\n"
        with self.assertRaisesRegex(RuntimeError, "OpenSTA reported errors"):
            self.invoke("--sta")
        self.assertFalse((self.out / "report.json").exists())

    def test_docker_sta_command_bounds_memory_plus_swap_without_pulling(self):
        image = "sha256:" + "f" * 64
        with patch.object(flow.subprocess, "check_output", return_value=json.dumps([{"Id": image}]).encode()) as inspect:
            self.assertEqual(self.invoke("--sta", "--docker-image", image), 0)
        inspect.assert_called_once_with(["docker", "image", "inspect", image], timeout=30)
        command = self.commands[-1]
        self.assertEqual(command[:2], ["docker", "run"])
        self.assertEqual(command[command.index("--memory") + 1], "8g")
        self.assertEqual(command[command.index("--memory-swap") + 1], "8g")
        self.assertEqual(command[command.index("--cpus") + 1], "2")
        self.assertIn("--pull=never", command)
        self.assertIn(image, command)
        self.assertEqual(self.report()["sta"]["command"], command)

    def test_resource_rss_units_match_host_time_format(self):
        for host, resource_line, expected in (
            ("Darwin", "4096  maximum resident set size\n", 4096),
            ("Linux", "Maximum resident set size (kbytes): 4096\n", 4096 * 1024),
            ("Linux", "resource measurement unavailable\n", None),
        ):
            with self.subTest(host=host, resource_line=resource_line):
                process = SimpleNamespace(pid=12345, poll=Mock(return_value=0), wait=Mock(return_value=0))

                def launch(command, *, stdout, **kwargs):
                    self.assertTrue(kwargs["start_new_session"])
                    stdout.write(resource_line)
                    return process

                with patch.object(flow.platform, "system", return_value=host), \
                     patch.object(flow.subprocess, "Popen", side_effect=launch):
                    metrics = RUN_WITH_RESOURCES(["mock-tool"], self.root / "resource.log", 1)
                self.assertEqual(metrics["peak_rss_bytes"], expected)
                self.assertEqual(metrics["exit_code"], 0)
                self.assertEqual(metrics["status"], "passed")
                self.assertEqual(metrics["limits"]["max_aggregate_rss_bytes"], 8 * 2**30)
                self.assertEqual(json.loads((self.root / "resource.resources.json").read_text()), metrics)

    def test_nonzero_tool_exit_is_not_a_successful_measurement(self):
        process = SimpleNamespace(pid=12345, poll=Mock(return_value=7), wait=Mock(return_value=7))
        with patch.object(flow.subprocess, "Popen", return_value=process), patch.object(flow.os, "killpg"):
            with self.assertRaisesRegex(RuntimeError, "command failed.*7"):
                RUN_WITH_RESOURCES(["mock-tool"], self.root / "failed.log", 1)
        report = json.loads((self.root / "failed.resources.json").read_text())
        self.assertEqual(report["status"], "error")
        self.assertEqual(report["exit_code"], 7)

    @staticmethod
    def row(ppid, pgid, rss, start="first"):
        return {"ppid": ppid, "pgid": pgid, "rss_bytes": rss, "start": start}

    def test_ps_parser_converts_kib_and_retains_start_identity(self):
        text = f"{os.getpid()} 1 77 23 Tue Oct 13 12:00:00 2026\n"
        with patch.object(flow.subprocess, "run", return_value=SimpleNamespace(stdout=text)) as invoked:
            snapshot = PROCESS_SNAPSHOT()
        self.assertEqual(snapshot[os.getpid()]["rss_bytes"], 23 * 1024)
        self.assertEqual(snapshot[os.getpid()]["start"], "Tue Oct 13 12:00:00 2026")
        self.assertEqual(invoked.call_args.kwargs["timeout"], 10)

    def test_ps_parser_rejects_empty_malformed_negative_and_missing_self(self):
        for text in ("", "garbage\n", "999999 1 1 10 day\n", f"{os.getpid()} 1 1 -3 day\n"):
            with self.subTest(text=text), patch.object(flow.subprocess, "run", return_value=SimpleNamespace(stdout=text)):
                with self.assertRaises((RuntimeError, ValueError)):
                    PROCESS_SNAPSHOT()

    def test_monitor_denial_prevents_any_child_launch(self):
        with patch.object(flow, "process_snapshot", side_effect=PermissionError("ps denied")), \
             patch.object(flow.subprocess, "Popen") as launch:
            with self.assertRaisesRegex(PermissionError, "ps denied"):
                RUN_WITH_RESOURCES(["mock-tool"], self.root / "denied.log", 10)
        launch.assert_not_called()
        report = json.loads((self.root / "denied.resources.json").read_text())
        self.assertEqual(report["error"]["type"], "PermissionError")

    def test_low_actual_output_filesystem_space_prevents_launch(self):
        with patch.object(flow.shutil, "disk_usage", return_value=SimpleNamespace(free=100)) as disk, \
             patch.object(flow.subprocess, "Popen") as launch:
            with self.assertRaisesRegex(RuntimeError, "before launch"):
                RUN_WITH_RESOURCES(["mock-tool"], self.root / "disk.log", 10)
        launch.assert_not_called()
        disk.assert_called_with(self.root)

    def test_native_aggregate_limit_counts_group_and_detached_descendants_once(self):
        snapshot = {12345: self.row(1, 12345, 20), 12346: self.row(12345, 12345, 30),
                    12347: self.row(12346, 22222, 60), 44444: self.row(1, 44444, 10000)}
        observed = {}
        owned = flow.owned_processes(snapshot, 12345, observed)
        self.assertEqual(sum(row["rss_bytes"] for row in owned.values()), 110)
        # A detached observed descendant remains owned after its parent exits.
        self.assertIn(12347, flow.owned_processes({12347: self.row(1, 22222, 60)}, 12345, observed))
        self.assertNotIn(12347, flow.owned_processes({12347: self.row(1, 22222, 60, "reused")}, 12345, observed))

    def test_unsafe_own_group_is_rejected(self):
        with self.assertRaisesRegex(RuntimeError, "unsafe process-group"):
            flow.owned_processes({}, os.getpgrp(), {})

    def test_nonfinite_or_boolean_run_limits_fail_before_launch(self):
        for keyword in ("max_rss_bytes", "min_free_bytes", "poll_seconds"):
            for value in (float("nan"), float("inf"), True):
                with self.subTest(keyword=keyword, value=value), patch.object(flow.subprocess, "Popen") as launch:
                    with self.assertRaises(ValueError):
                        RUN_WITH_RESOURCES(["mock-tool"], self.root / "invalid.log", 10, **{keyword: value})
                    launch.assert_not_called()

    def test_cleanup_kills_detached_observed_descendant_after_leader_exit(self):
        process = SimpleNamespace(pid=12345, wait=Mock(return_value=0))
        child = {12346: self.row(1, 22222, 70)}
        with patch.object(flow, "process_snapshot", return_value=child), \
             patch.object(flow.time, "monotonic", side_effect=[0, 6]), \
             patch.object(flow.os, "killpg") as kill_group, patch.object(flow.os, "kill") as kill_pid:
            errors = flow.terminate_job(process, {12346: "first"}, io.StringIO())
        self.assertEqual(errors, [])
        kill_group.assert_any_call(12345, signal.SIGKILL)
        kill_pid.assert_any_call(12346, signal.SIGTERM)
        kill_pid.assert_any_call(12346, signal.SIGKILL)

    def test_cleanup_never_signals_reused_detached_pid(self):
        process = SimpleNamespace(pid=12345, wait=Mock(return_value=0))
        with patch.object(flow, "process_snapshot", return_value={12346: self.row(1, 22222, 70, "new")}), \
             patch.object(flow.os, "killpg"), patch.object(flow.os, "kill") as kill_pid:
            self.assertEqual(flow.terminate_job(process, {12346: "old"}, io.StringIO()), [])
        kill_pid.assert_not_called()

    def test_live_rss_breach_terminates_and_records_peak(self):
        process = SimpleNamespace(pid=12345, poll=Mock(return_value=None), wait=Mock(return_value=-9))
        snapshot = {12345: self.row(1, 12345, 60), 12346: self.row(12345, 12345, 60)}
        with patch.object(flow, "process_snapshot", side_effect=[{}, snapshot, {}, {}, {}]), \
             patch.object(flow.subprocess, "Popen", return_value=process), patch.object(flow.os, "killpg") as kill:
            with self.assertRaisesRegex(RuntimeError, "aggregate native RSS"):
                RUN_WITH_RESOURCES(["mock-tool"], self.root / "rss.log", 10, max_rss_bytes=100)
        self.assertEqual(kill.call_args_list, [unittest.mock.call(12345, signal.SIGTERM), unittest.mock.call(12345, signal.SIGKILL)])
        report = json.loads((self.root / "rss.resources.json").read_text())
        self.assertEqual(report["peak_sampled_aggregate_rss_bytes"], 120)
        self.assertEqual(report["status"], "error")

    def test_disk_drop_during_child_terminates(self):
        process = SimpleNamespace(pid=12345, poll=Mock(return_value=None), wait=Mock(return_value=-9))
        with patch.object(flow.shutil, "disk_usage", side_effect=[SimpleNamespace(free=30 * 2**30), SimpleNamespace(free=19 * 2**30)]), \
             patch.object(flow.subprocess, "Popen", return_value=process), patch.object(flow.os, "killpg") as kill:
            with self.assertRaisesRegex(RuntimeError, "disk dropped"):
                RUN_WITH_RESOURCES(["mock-tool"], self.root / "drop.log", 10)
        kill.assert_any_call(12345, signal.SIGKILL)
        self.assertEqual(json.loads((self.root / "drop.resources.json").read_text())["minimum_sampled_free_disk_bytes"], 19 * 2**30)

    def test_timeout_terminates_even_when_group_leader_already_exited(self):
        process = SimpleNamespace(pid=12345, poll=Mock(return_value=0), wait=Mock(return_value=0))
        with patch.object(flow.subprocess, "Popen", return_value=process), \
             patch.object(flow.time, "monotonic", side_effect=[0, 2, 2, 2, 2]), patch.object(flow.os, "killpg") as kill:
            with self.assertRaisesRegex(RuntimeError, "timed out"):
                RUN_WITH_RESOURCES(["mock-tool"], self.root / "timeout.log", 1)
        kill.assert_any_call(12345, signal.SIGTERM)
        kill.assert_any_call(12345, signal.SIGKILL)

    def test_interrupt_and_monitor_failure_clean_up_before_reraising(self):
        for error in (KeyboardInterrupt(), RuntimeError("ps lost")):
            process = SimpleNamespace(pid=12345, poll=Mock(return_value=-9), wait=Mock(return_value=-9))
            with self.subTest(error=error), patch.object(flow, "process_snapshot", side_effect=[{}, error, {}, {}, {}]), \
                 patch.object(flow.subprocess, "Popen", return_value=process), patch.object(flow.os, "killpg") as kill:
                with self.assertRaises(type(error)):
                    RUN_WITH_RESOURCES(["mock-tool"], self.root / "interrupt.log", 10)
                kill.assert_any_call(12345, signal.SIGTERM)
                kill.assert_any_call(12345, signal.SIGKILL)
            self.assertEqual(json.loads((self.root / "interrupt.resources.json").read_text())["error"]["type"], type(error).__name__)

    def test_successful_leader_with_live_children_is_not_success(self):
        process = SimpleNamespace(pid=12345, poll=Mock(return_value=0), wait=Mock(return_value=0))
        child = {12346: self.row(1, 12345, 99)}
        with patch.object(flow, "process_snapshot", side_effect=[{}, child, child, {}, {}, {}]), \
             patch.object(flow.subprocess, "Popen", return_value=process), patch.object(flow.os, "killpg") as kill:
            with self.assertRaisesRegex(RuntimeError, "descendants remain"):
                RUN_WITH_RESOURCES(["mock-tool"], self.root / "orphan.log", 10)
        kill.assert_any_call(12345, signal.SIGKILL)

    def test_zombie_leader_does_not_turn_success_into_failure(self):
        process = SimpleNamespace(pid=12345, poll=Mock(return_value=0), wait=Mock(return_value=0))
        with patch.object(flow, "process_snapshot", side_effect=[{}, {12345: self.row(1, 12345, 0)}, {}]), \
             patch.object(flow.subprocess, "Popen", return_value=process):
            self.assertEqual(RUN_WITH_RESOURCES(["mock-tool"], self.root / "zombie.log", 10)["status"], "passed")

    def test_second_mapping_job_is_rejected_before_spawn(self):
        (self.root / "lock.log").write_text("active job log\n")
        (self.root / "lock.resources.json").write_text("active job resources\n")
        with patch.object(flow.fcntl, "flock", side_effect=BlockingIOError("another mapping job owns lock")), \
             patch.object(flow.subprocess, "Popen") as launch:
            with self.assertRaises(BlockingIOError):
                RUN_WITH_RESOURCES(["mock-tool"], self.root / "lock.log", 10)
        launch.assert_not_called()
        self.assertEqual((self.root / "lock.log").read_text(), "active job log\n")
        self.assertEqual((self.root / "lock.resources.json").read_text(), "active job resources\n")
        rejected = list(self.root.glob("lock.rejected-*.resources.json"))
        self.assertEqual(len(rejected), 1)
        self.assertEqual(json.loads(rejected[0].read_text())["status"], "error")

    def test_timeout_container_cleanup_uses_owned_cid_not_name(self):
        process = SimpleNamespace(pid=12345, poll=Mock(return_value=-9), wait=Mock(return_value=-9))
        cid = "a" * 64
        def launch(command, **kwargs):
            Path(command[command.index("--cidfile") + 1]).write_text(cid)
            return process
        with patch.object(flow.subprocess, "Popen", side_effect=launch), \
             patch.object(flow.time, "monotonic", side_effect=[0, 2, 2, 2, 2]), \
             patch.object(flow.os, "killpg"), \
             patch.object(flow.subprocess, "run", return_value=SimpleNamespace(returncode=0)) as cleanup:
            with self.assertRaisesRegex(RuntimeError, "timed out"):
                RUN_WITH_RESOURCES(["docker", "run", "--name", "reused-name", "image"], self.root / "container.log", 1)
        self.assertEqual(cleanup.call_args.args[0], ["docker", "rm", "-f", cid])

    def test_container_cleanup_without_ownership_never_removes_by_name(self):
        process = SimpleNamespace(pid=12345, wait=Mock(return_value=0))
        cidfile = self.root / "unowned.cid"
        for content in (None, "not-a-container-id"):
            if content is not None:
                cidfile.write_text(content)
            with self.subTest(content=content), patch.object(flow.os, "killpg"), \
                 patch.object(flow.subprocess, "run") as cleanup:
                errors = flow.terminate_job(process, {}, io.StringIO(), cidfile)
            cleanup.assert_not_called()
            self.assertEqual(bool(errors), content is not None)


if __name__ == "__main__":
    unittest.main()
