"""Synthetic and mocked partial-shell contracts; no hardware tools are launched."""
from contextlib import ExitStack, redirect_stderr, redirect_stdout
import copy
import importlib.util
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

TOOL = Path(__file__).resolve().parents[1] / "tools/hierarchical_shell.py"
SPEC = importlib.util.spec_from_file_location("tested_hierarchical_shell", TOOL)
shell = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(shell)


def port(direction="input", width=1):
    return {"direction": direction, "width": width, "offset": 0, "upto": 0, "signed": 0}


GEMV_PATH = "g_gemv.u_gemv"


def fixture(gemv_enable=0):
    """Canonical RTLIL-shaped fixture with an optional query-key engine."""
    parameters = shell.BASE_PARAMETERS | {"FETCH_BUFFER_ENABLE": 0, "DRAM_SIZE": 1 << 24,
                                          "GEMV_ENABLE": gemv_enable}
    engine_ports = {"clk": port(), "rst_n": port(), "dispatch": port(), "busy": port("output")}
    definitions = {
        shell.TOP: {"hdl": shell.TOP, "parameters": parameters, "ports": shell.top_ports(), "cells": {}},
        "sram_subsystem": {"hdl": "sram_subsystem", "parameters": {}, "ports": {"clk": port()}, "cells": {}},
    }
    for instance, hdl in shell.ENGINES.items():
        name = "$paramod$test$" + hdl
        parameter = {"sfu_engine": "SFU_SYNTH_MODE", "blocking_helper_engine": "HELPER_SYNTH_MODE",
                     "systolic_controller": "SYSTOLIC_ARCH_MODE"}[hdl]
        definitions[name] = {"hdl": hdl, "parameters": {parameter: 1}, "ports": engine_ports, "cells": {}}
        definitions[shell.TOP]["cells"][instance] = name
    for instance, depth in shell.MEMORIES.items():
        name = "$paramod$test$sram_dp" + str(depth)
        definitions[name] = {"hdl": "sram_dp", "parameters": {"DATA_W": 128, "DEPTH": depth},
                             "ports": shell.memory_ports(depth), "cells": {}}
        definitions["sram_subsystem"]["cells"][instance.split(".")[1]] = name
    definitions[shell.TOP]["cells"]["u_sram"] = "sram_subsystem"
    for instance, hdl in {"u_fetch": "fetch_unit", "u_decode": "decode_unit", "u_ctrl": "control_unit",
                           "u_regfile": "register_file", "u_dma": "dma_engine"}.items():
        definitions[hdl] = {"hdl": hdl, "parameters": {}, "ports": {"clk": port()}, "cells": {}}
        definitions[shell.TOP]["cells"][instance] = hdl
    definitions["control_unit"]["parameters"]["GEMV_ENABLE"] = gemv_enable
    if gemv_enable:
        # Mirror gemv_controller.svh independently of the validator's port table.
        ports = {
            "clk": port(), "rst_n": port(), "dispatch": port(),
            "tile_n": port(width=6), "tile_k": port(width=2),
            "query_base": port(width=16), "key_base": port(width=16), "score_base": port(width=16),
            "busy": port("output"), "read_en": port("output"),
            "query_row": port("output", 16), "key_row": port("output", 16),
            "query_data": port(width=128), "key_data": port(width=128),
            "write_en": port("output"), "score_row": port("output", 16),
            "score_data": port("output", 128), "obs_phase": port("output", 3),
        }
        definitions["gemv_controller"] = {"hdl": "gemv_controller", "parameters": {},
                                           "ports": ports, "cells": {}}
        definitions[shell.TOP]["cells"][GEMV_PATH] = "gemv_controller"
    lines = ["# Synthetic RTLIL fixture\n", "autoidx 1\n"]
    for name, definition in definitions.items():
        lines.extend([f'attribute \\hdlname "{definition["hdl"]}"\n', f"module \\{name}\n"])
        for key, value in definition["parameters"].items():
            lines.append(f"  parameter \\{key} {value}\n")
        for index, (key, info) in enumerate(definition["ports"].items(), 1):
            lines.append(f'  wire width {info["width"]} {info["direction"]} {index} \\{key}\n')
        for instance, child in definition["cells"].items():
            for key, info in definitions[child]["ports"].items():
                lines.append(f'  wire width {info["width"]} \\{instance}_{key}\n')
            lines.append(f"  cell \\{child} \\{instance}\n")
            for key in definitions[child]["ports"]:
                lines.append(f"    connect \\{key} \\{instance}_{key}\n")
            lines.append("  end\n")
        # Process indentation must not be mistaken for module/cell boundaries.
        lines.extend(["  process $proc$example\n", "    switch \\clk\n",
                      "      case 1'1\n", "    end\n", "  end\n", "end\n"])
    return "".join(lines), parameters


def json_module(ports):
    offset = 2
    result = {"ports": {}, "cells": {}}
    for name, info in ports.items():
        result["ports"][name] = {"direction": info["direction"],
                                 "bits": list(range(offset, offset + info["width"]))}
        offset += info["width"]
    return result


def mapped_fixture(contract):
    modules = {shell.TOP: json_module(contract["top_ports"])}
    for boundary in contract["boundaries"]:
        definition = json_module(boundary["ports"])
        definition["attributes"] = {"blackbox": "00000000000000000000000000000001"}
        modules[boundary["module"]] = definition
        modules[shell.TOP]["cells"][boundary["instance"]] = {
            "type": boundary["module"], "connections": {
                key: value["bits"] for key, value in definition["ports"].items()},
            "port_directions": {key: value["direction"] for key, value in definition["ports"].items()}}
    modules[shell.TOP]["cells"]["real_gate"] = {"type": "sky130_fd_sc_hd__inv_1", "connections": {}}
    modules["sky130_fd_sc_hd__inv_1"] = {"attributes": {"blackbox": "1"}, "ports": {}, "cells": {}}
    return {"modules": modules}


LIB = ('library(sky130_fd_sc_hd__tt_025C_1v80) { time_unit : "1ns"; '
       'capacitive_load_unit (1, "pf"); cell (sky130_fd_sc_hd__inv_1) { area : 2.0; } }')
LEF = 'MACRO sky130_fd_sc_hd__inv_1\nSIZE 2 BY 1 ;\nEND sky130_fd_sc_hd__inv_1\n'


class HierarchyContracts(unittest.TestCase):
    def setUp(self):
        self.text, self.parameters = fixture()
        self.modules = shell.parse_rtlil(self.text)
        self.contract = shell.inventory(self.modules, self.parameters)

    def test_exact_six_boundaries_and_448_kib(self):
        self.assertEqual(self.contract["logical_memory_bytes"], 448 * 1024)
        self.assertEqual(len(self.contract["boundaries"]), 6)
        self.assertEqual(self.contract["retained_hierarchy"]["u_sram"], "sram_subsystem")

    def test_only_boundaries_are_abstracted_and_ports_parameters_survive(self):
        partial, proof = shell.abstract_rtlil(self.text, self.modules, self.contract)
        parsed = shell.parse_rtlil(partial)
        self.assertEqual(len(proof), 6)
        for name, original in self.modules.items():
            self.assertEqual(parsed[name]["ports"], original["ports"])
            self.assertEqual(parsed[name]["parameters"], original["parameters"])
            if name in {b["module"] for b in self.contract["boundaries"]}:
                self.assertEqual(parsed[name]["attributes"]["blackbox"], "1")
                self.assertEqual(parsed[name]["cells"], {})
            else:
                self.assertEqual(parsed[name]["cells"], original["cells"])
                self.assertNotIn("blackbox", parsed[name]["attributes"])
        self.assertIn("  process $proc$example", partial)
        self.assertEqual(partial.count("  process $proc$example"), len(self.modules) - 6)

    def test_wrong_memory_depth_or_width_fails(self):
        for parameter, value in (("DEPTH", 4096), ("DATA_W", 64)):
            with self.subTest(parameter=parameter):
                modules = copy.deepcopy(self.modules)
                modules["$paramod$test$sram_dp8192"]["parameters"][parameter] = value
                with self.assertRaisesRegex(ValueError, "geometry"):
                    shell.inventory(modules, self.parameters)

    def test_wrong_memory_port_direction_fails(self):
        self.modules["$paramod$test$sram_dp8192"]["ports"]["a_we"]["direction"] = "output"
        with self.assertRaisesRegex(ValueError, "port contract"):
            shell.inventory(self.modules, self.parameters)

    def test_actual_mode_and_top_parameter_mismatches_fail(self):
        for mutate in (lambda m: m[shell.TOP]["parameters"].update(FETCH_BUFFER_ENABLE=1),
                       lambda m: m["$paramod$test$sfu_engine"]["parameters"].update(SFU_SYNTH_MODE=0)):
            with self.subTest(mutate=mutate):
                modules = copy.deepcopy(self.modules)
                mutate(modules)
                with self.assertRaises(ValueError):
                    shell.inventory(modules, self.parameters)

    def test_wrong_axi_interface_fails(self):
        self.modules[shell.TOP]["ports"]["m_axi_ar_addr"]["width"] = 32
        with self.assertRaisesRegex(ValueError, "AXI/control"):
            shell.inventory(self.modules, self.parameters)

    def test_missing_or_extra_boundary_fails(self):
        for extra in (False, True):
            with self.subTest(extra=extra):
                modules = copy.deepcopy(self.modules)
                cells = modules[shell.TOP]["cells"]
                if extra:
                    cells["rogue_sfu"] = copy.deepcopy(cells["u_sfu"])
                else:
                    cells.pop("u_sfu")
                with self.assertRaises(ValueError):
                    shell.inventory(modules, self.parameters)

    def test_missing_real_routing_or_dma_fails(self):
        for path in ("u_sram", "u_dma"):
            with self.subTest(path=path):
                modules = copy.deepcopy(self.modules)
                modules[shell.TOP]["cells"].pop(path)
                with self.assertRaises(ValueError):
                    shell.inventory(modules, self.parameters)

    def test_unknown_cell_or_unlisted_blackbox_fails(self):
        for blackbox in (False, True):
            modules = copy.deepcopy(self.modules)
            if blackbox:
                modules["dma_engine"]["attributes"]["blackbox"] = "1"
            else:
                modules[shell.TOP]["cells"]["u_dma"]["type"] = "missing_dma"
            with self.subTest(blackbox=blackbox), self.assertRaises(ValueError):
                shell.inventory(modules, self.parameters)

    def test_boundary_input_width_or_port_mismatch_fails(self):
        for wrong in ("1'0", None):
            modules = copy.deepcopy(self.modules)
            cell = modules["sram_subsystem"]["cells"]["u_abuf"]
            if wrong is None:
                del cell["connections"]["a_wdata"]
            else:
                cell["connections"]["a_wdata"] = wrong
            with self.subTest(wrong=wrong), self.assertRaises(ValueError):
                shell.inventory(modules, self.parameters)

    def test_intentionally_unconnected_outputs_are_not_zero_width_inputs(self):
        cells = self.modules[shell.TOP]["cells"]
        cells["u_sfu"]["connections"]["busy"] = "{ }"
        self.assertEqual(len(shell.inventory(self.modules, self.parameters)["boundaries"]), 6)
        cells["u_sfu"]["connections"]["dispatch"] = "{ }"
        with self.assertRaisesRegex(ValueError, "missing input"):
            shell.inventory(self.modules, self.parameters)

    def test_signal_width_and_unknown_slices(self):
        wires = {"bus": {"width": 16, "offset": 0}}
        self.assertEqual(shell.signal_width("{ \\bus [7:0] 4'1010 \\bus [3] }", wires), 13)
        for signal in ("\\bus [20:0]", "{ \\bus", "\\missing", "2'1", "}"):
            with self.subTest(signal=signal), self.assertRaises(ValueError):
                shell.signal_width(signal, wires)

    def test_parser_rejects_unknown_parameter_duplicate_or_truncated_modules(self):
        for text in (self.text.replace("parameter \\DRAM_SIZE 16777216", "parameter \\DRAM_SIZE 2'xx"),
                     self.text + self.text, self.text.rsplit("end", 1)[0]):
            with self.subTest(text=text[-30:]), self.assertRaises(ValueError):
                shell.parse_rtlil(text)

    def test_valid_mapped_inventory_excludes_all_hole_areas(self):
        result = shell.validate_mapped(mapped_fixture(self.contract), self.contract, LIB, LEF)
        self.assertEqual(result["mapped_shell_standard_cell_area_um2"], 2)
        self.assertEqual(result["excluded_instance_count"], 6)
        self.assertNotIn("full_chip_area_um2", result)

    def test_generic_unknown_extra_excluded_or_missing_cell_rejected(self):
        base = mapped_fixture(self.contract)
        for typ in ("$_DFF_P_", "$mux", "unknown", self.contract["boundaries"][0]["module"]):
            mapped = copy.deepcopy(base)
            mapped["modules"][shell.TOP]["cells"]["extra"] = {"type": typ}
            with self.subTest(typ=typ), self.assertRaises(ValueError):
                shell.validate_mapped(mapped, self.contract, LIB, LEF)
        del base["modules"][shell.TOP]["cells"]["u_sram.u_abuf"]
        with self.assertRaisesRegex(ValueError, "missing"):
            shell.validate_mapped(base, self.contract, LIB, LEF)

    def test_scopeinfo_metadata_and_functional_cells_have_no_validator_waiver(self):
        for name, typ in (("u_ctrl", "$scopeinfo"), ("u_ctrl", "$scopeinfo_fake"),
                          ("$scopeinfo", "$mux"), ("$scopeinfo", "unknown")):
            mapped = mapped_fixture(self.contract)
            mapped["modules"][shell.TOP]["cells"][name] = {"type": typ}
            with self.subTest(name=name, typ=typ), self.assertRaisesRegex(ValueError, "unlisted unknown/generic"):
                shell.validate_mapped(mapped, self.contract, LIB, LEF)

    def test_mapped_interface_and_blackbox_implementation_tamper_rejected(self):
        for change in ("width", "body", "blackbox", "top"):
            mapped = mapped_fixture(self.contract)
            boundary = self.contract["boundaries"][0]
            module = mapped["modules"][boundary["module"]]
            if change == "width":
                module["ports"]["clk"]["bits"].append(1000)
            elif change == "body":
                module["cells"]["not_a_hole"] = {"type": "$mux"}
            elif change == "blackbox":
                module["attributes"]["blackbox"] = "0"
            else:
                mapped["modules"][shell.TOP]["ports"]["clk"]["direction"] = "output"
            with self.subTest(change=change), self.assertRaises(ValueError):
                shell.validate_mapped(mapped, self.contract, LIB, LEF)

    def test_mapped_memory_output_constant_or_unknown_input_fails(self):
        for name, bit in (("a_rdata", "0"), ("a_we", "x")):
            mapped = mapped_fixture(self.contract)
            mapped["modules"][shell.TOP]["cells"]["u_sram.u_abuf"]["connections"][name][0] = bit
            with self.subTest(name=name), self.assertRaises(ValueError):
                shell.validate_mapped(mapped, self.contract, LIB, LEF)

    def test_mapped_boundary_direction_mismatch_fails(self):
        mapped = mapped_fixture(self.contract)
        mapped["modules"][shell.TOP]["cells"]["u_sram.u_abuf"]["port_directions"]["a_we"] = "output"
        with self.assertRaisesRegex(ValueError, "port direction"):
            shell.validate_mapped(mapped, self.contract, LIB, LEF)

    def test_lef_mismatch_or_empty_standard_cell_inventory_fails(self):
        with self.assertRaisesRegex(ValueError, "area mismatch"):
            shell.validate_mapped(mapped_fixture(self.contract), self.contract, LIB, LEF.replace("2 BY", "3 BY"))
        mapped = mapped_fixture(self.contract)
        del mapped["modules"][shell.TOP]["cells"]["real_gate"]
        with self.assertRaisesRegex(ValueError, "empty mapped"):
            shell.validate_mapped(mapped, self.contract, LIB, LEF)


class GemvContracts(unittest.TestCase):
    def setUp(self):
        self.text, self.parameters = fixture(1)
        self.modules = shell.parse_rtlil(self.text)
        self.contract = shell.inventory(self.modules, self.parameters)

    def test_only_engine_is_excluded_and_control_remains_real(self):
        expected = set(shell.ENGINES) | set(shell.MEMORIES) | {GEMV_PATH}
        self.assertEqual({b["instance"] for b in self.contract["boundaries"]}, expected)
        partial, proof = shell.abstract_rtlil(self.text, self.modules, self.contract)
        parsed = shell.parse_rtlil(partial)
        self.assertEqual(len(proof), 7)
        self.assertEqual(parsed["gemv_controller"]["attributes"]["blackbox"], "1")
        self.assertEqual(parsed["gemv_controller"]["ports"], self.modules["gemv_controller"]["ports"])
        self.assertNotIn("blackbox", parsed["control_unit"]["attributes"])
        self.assertEqual(parsed["control_unit"]["parameters"]["GEMV_ENABLE"], 1)
        self.assertEqual(parsed[shell.TOP]["cells"], self.modules[shell.TOP]["cells"])
        result = shell.validate_mapped(mapped_fixture(self.contract), self.contract, LIB, LEF)
        self.assertEqual(result["excluded_instance_count"], 7)
        self.assertEqual(result["logical_memory_bytes"], 448 * 1024)
        self.assertEqual(result["mapped_shell_standard_cell_area_um2"], 2)

    def test_control_and_top_modes_must_match(self):
        for enabled in (0, 1):
            text, parameters = fixture(enabled)
            modules = shell.parse_rtlil(text)
            modules["control_unit"]["parameters"]["GEMV_ENABLE"] = 1 - enabled
            with self.subTest(enabled=enabled), self.assertRaisesRegex(ValueError, "control unit GEMV"):
                shell.inventory(modules, parameters)

    def test_disabled_or_misplaced_engine_is_rejected(self):
        for change in ("disabled", "missing", "misplaced", "duplicate"):
            modules = copy.deepcopy(self.modules)
            cells = modules[shell.TOP]["cells"]
            if change == "disabled":
                for name in (shell.TOP, "control_unit"):
                    modules[name]["parameters"]["GEMV_ENABLE"] = 0
            elif change == "missing":
                del cells[GEMV_PATH]
            elif change == "misplaced":
                cells["u_gemv"] = cells.pop(GEMV_PATH)
            else:
                cells["g_gemv.extra"] = copy.deepcopy(cells[GEMV_PATH])
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, "excluded"):
                shell.inventory(modules, modules[shell.TOP]["parameters"])

    def test_engine_port_and_parameter_changes_fail(self):
        for change in ("direction", "width", "parameters", "missing input"):
            modules = copy.deepcopy(self.modules)
            engine = modules["gemv_controller"]
            if change == "direction":
                engine["ports"]["score_data"]["direction"] = "input"
            elif change == "width":
                # Keep the net compatible to test the engine contract itself.
                engine["ports"]["tile_k"]["width"] = 3
                modules[shell.TOP]["wires"][GEMV_PATH + "_tile_k"]["width"] = 3
            elif change == "parameters":
                engine["parameters"]["LANES"] = 8
            else:
                del modules[shell.TOP]["cells"][GEMV_PATH]["connections"]["key_data"]
            error = "missing input" if change == "missing input" else "GEMV engine contract"
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, error):
                shell.inventory(modules, self.parameters)

    def test_mapped_engine_path_and_connections_are_checked(self):
        for change in ("path", "direction", "width", "constant"):
            mapped = mapped_fixture(self.contract)
            cells = mapped["modules"][shell.TOP]["cells"]
            engine = cells[GEMV_PATH]
            if change == "path":
                cells["u_gemv"] = cells.pop(GEMV_PATH)
            elif change == "direction":
                engine["port_directions"]["dispatch"] = "output"
            elif change == "width":
                engine["connections"]["key_data"] = [1]
            else:
                engine["connections"]["write_en"] = ["0"]
            with self.subTest(change=change), self.assertRaises(ValueError):
                shell.validate_mapped(mapped, self.contract, LIB, LEF)

    def test_every_mapped_gemv_output_must_be_connected(self):
        for output in ("busy", "read_en", "query_row", "key_row",
                       "write_en", "score_row", "score_data", "obs_phase"):
            for missing in (False, True):
                mapped = mapped_fixture(self.contract)
                connections = mapped["modules"][shell.TOP]["cells"][GEMV_PATH]["connections"]
                if missing:
                    del connections[output]
                else:
                    connections[output] = []
                with self.subTest(output=output, missing=missing), self.assertRaisesRegex(
                        ValueError, "mapped boundary connection width"):
                    shell.validate_mapped(mapped, self.contract, LIB, LEF)


class MockedCLI(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.root = Path(self.stack.enter_context(tempfile.TemporaryDirectory())).resolve()
        src = self.root / "rtl/common/src"
        src.mkdir(parents=True)
        (src / "core.sv").write_text("// immutable mock source\n")
        filelist = self.root / "rtl/common/filelists/core.f"
        filelist.parent.mkdir()
        filelist.write_text("core.sv\n")
        self.lib, self.lef = self.root / "cell.lib", self.root / "cell.lef"
        self.lib.write_text(LIB)
        self.lef.write_text(LEF)
        self.tool = self.root / "mock-tool"
        self.tool.write_text("never executed\n")
        self.out = self.root / "out"
        self.commands = []
        self.gemv_enable = 0
        self.limits = {"max_rss_bytes": 8 * 2**30, "min_free_bytes": 20 * 2**30}
        self.fail = None
        self.mutate = False
        self.stack.enter_context(patch.object(shell, "ROOT", self.root))
        self.stack.enter_context(patch.object(shell.shutil, "which", return_value=str(self.tool)))
        self.stack.enter_context(patch.object(shell.shutil, "disk_usage", return_value=SimpleNamespace(free=40 * 2**30)))
        self.stack.enter_context(patch.object(shell.flow, "run", side_effect=self.fake_run))
        for name in ("run", "Popen", "check_output"):
            self.stack.enter_context(patch.object(shell.flow.subprocess, name,
                                                  side_effect=AssertionError("real external command forbidden")))

    def fake_run(self, command, output, timeout, **limits):
        self.assertEqual(limits, self.limits)
        self.assertEqual(timeout, 300)
        self.commands.append(command)
        output.write_text("mock tool log\n")
        metrics = {"status": "passed", "exit_code": 0, "command": command}
        shell.write_json(output.with_suffix(".resources.json"), metrics)
        if output.stem == self.fail:
            raise RuntimeError("mock command timeout/failure")
        if output.stem == "sv2v":
            (output.parent / "source.v").write_text("module taccel_top; endmodule\n")
        elif output.stem == "elaborate":
            (output.parent / "elaborated.il").write_text(fixture(self.gemv_enable)[0])
        elif output.stem == "map":
            text, parameters = fixture(self.gemv_enable)
            contract = shell.inventory(shell.parse_rtlil(text), parameters)
            shell.write_json(output.parent / "mapped.json", mapped_fixture(contract))
            (output.parent / "mapped.v").write_text("// mock mapped shell\n")
        if self.mutate and output.stem == "sv2v":
            self.lib.write_text(LIB + "\n// changed during command\n")
        return metrics

    def invoke(self, *extra):
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            return shell.main(["--liberty", str(self.lib), "--cell-lef", str(self.lef),
                               "--corner", "tt_025C_1v80", "--out", str(self.out), *extra])

    def report(self):
        return json.loads((self.out / "report.json").read_text())

    def test_mocked_cli_success_is_explicitly_partial_and_all_inputs_pinned(self):
        self.assertEqual(self.invoke(), 0)
        report = self.report()
        self.assertEqual(report["stage"], "partial_shell_mapping")
        self.assertEqual(report["status"], "passed_partial_mapping_only")
        self.assertFalse(report["physical_gate_passed"])
        self.assertIsNone(report["full_chip_area_um2"])
        self.assertIsNone(report["timing"])
        self.assertEqual(report["actual_parameters"]["FETCH_BUFFER_ENABLE"], 0)
        self.assertEqual(report["actual_parameters"]["GEMV_ENABLE"], 0)
        self.assertEqual(report["excluded_instance_count"], 6)
        self.assertEqual(len(report["stages"]), 5)
        self.assertIn(str(self.lib), report["input_sha256"])
        self.assertIn("map.resources.json", report["artifact_sha256"])
        self.assertTrue(report["input_identity_verified_after_run"])
        script = (self.out / "map.ys").read_text()
        self.assertLess(script.index("hierarchy -check"), script.index("proc\n"))
        self.assertEqual([line for line in script.splitlines() if line.startswith("flatten")],
                         ["flatten -noscopeinfo"])
        self.assertLess(script.index("check -assert"), script.index("flatten -noscopeinfo"))
        self.assertLess(script.index("flatten -noscopeinfo"), script.index("synth -top"))
        self.assertEqual([line for line in script.splitlines() if line.startswith("synth")],
                         ["synth -top taccel_top -noabc"])
        self.assertIn("check -assert", script)
        self.assertIn("select -assert-none t:$_*", script)
        conversion = next(c for c in self.commands if "-w" in c)
        self.assertNotIn("-DTARGET_ASIC", conversion)

    def test_gemv_cli_passes_mode_and_resource_limits_to_each_stage(self):
        self.gemv_enable = 1
        self.limits = {"max_rss_bytes": 2 * 2**30, "min_free_bytes": 6 * 2**30}
        with patch.object(shell.shutil, "disk_usage", return_value=SimpleNamespace(free=7 * 2**30)):
            self.assertEqual(self.invoke("--gemv-enable", "1", "--min-free-gib", "6", "--max-rss-gib", "2"), 0)
        report = self.report()
        self.assertIn("-set GEMV_ENABLE 1", (self.out / "elaborate.ys").read_text())
        self.assertEqual(report["actual_parameters"]["GEMV_ENABLE"], 1)
        self.assertEqual(report["excluded_instance_count"], 7)
        self.assertEqual(report["resource_limits"], self.limits | {"timeout_seconds_per_command": 300})
        self.assertFalse(report["physical_gate_passed"])

    def test_remaining_metadata_or_functional_generic_cell_is_terminal_failure(self):
        text, parameters = fixture()
        contract = shell.inventory(shell.parse_rtlil(text), parameters)
        for index, typ in enumerate(("$scopeinfo", "$mux", "$_DFF_P_", "unknown")):
            self.out = self.root / f"rejected-cell-{index}"
            mapped = mapped_fixture(contract)
            mapped["modules"][shell.TOP]["cells"]["unexpected"] = {"type": typ}
            with self.subTest(typ=typ), patch(__name__ + ".mapped_fixture", return_value=mapped):
                self.assertEqual(self.invoke(), 1)
                report = self.report()
                self.assertEqual(report["status"], "error")
                self.assertFalse(report["physical_gate_passed"])
                self.assertIn("unlisted unknown/generic", report["error"]["message"])
                self.assertIn("mapped.json", report["artifact_sha256"])

    def test_mocked_failure_retains_terminal_report_and_partial_artifacts(self):
        self.fail = "map"
        self.assertEqual(self.invoke(), 1)
        report = self.report()
        self.assertEqual(report["status"], "error")
        self.assertIn("mock command timeout/failure", report["error"]["message"])
        self.assertIn("map.resources.json", report["artifact_sha256"])
        self.assertTrue((self.out / "partial.il").exists())

    def test_changed_input_fails_before_next_tool(self):
        self.mutate = True
        self.assertEqual(self.invoke(), 1)
        self.assertIn("pinned input changed", self.report()["error"]["message"])
        self.assertFalse(self.report()["input_identity_verified_after_run"])
        self.assertEqual(self.report()["changed_or_missing_inputs"], [str(self.lib)])
        self.assertFalse((self.out / "elaborate.ys").exists())

    def test_wrong_process_library_fails_without_tool(self):
        self.lib.write_text(LIB.replace("sky130_fd_sc_hd__tt", "different_process_tt"))
        self.assertEqual(self.invoke(), 1)
        self.assertEqual(self.commands, [])

    def test_no_overwrite_or_low_disk_launch(self):
        self.out.mkdir()
        marker = self.out / "keep"
        marker.write_text("original")
        with self.assertRaises(SystemExit):
            self.invoke()
        self.assertEqual(marker.read_text(), "original")
        self.out = self.root / "low-disk"
        with patch.object(shell.shutil, "disk_usage", return_value=SimpleNamespace(free=19 * 2**30)):
            with self.assertRaises(SystemExit):
                self.invoke()
        self.assertFalse(self.out.exists())
        self.assertEqual(self.commands, [])

    def test_invalid_arguments_do_not_launch(self):
        for option, value in (("--dram-size", "0"), ("--dram-size", str(2**31)),
                              ("--gemv-enable", "2"), ("--min-free-gib", "0"), ("--max-rss-gib", "-1"),
                              ("--abc-delay-ps", "0"), ("--timeout-seconds", "-1")):
            with self.subTest(option=option, value=value), self.assertRaises(SystemExit):
                self.invoke(option, value)
        self.assertEqual(self.commands, [])

    def test_filelist_escape_fails_without_tool(self):
        filelist = self.root / "rtl/common/filelists/core.f"
        filelist.write_text("../../../cell.lib\n")
        self.assertEqual(self.invoke(), 1)
        self.assertEqual(self.commands, [])

    def test_include_closure_is_pinned_and_missing_include_fails(self):
        src = self.root / "rtl/common/src"
        (src / "core.sv").write_text('`include "other.svh"\n')
        (src / "other.svh").write_text("// immutable include\n")
        self.assertEqual(self.invoke(), 0)
        self.assertIn(str(src / "other.svh"), self.report()["source_sha256"])
        self.out = self.root / "missing-include"
        self.commands.clear()
        (src / "core.sv").write_text('`include "missing.svh"\n')
        self.assertEqual(self.invoke(), 1)
        self.assertEqual(self.commands, [])

    def test_wrong_library_units_fail_without_tool(self):
        self.lib.write_text(LIB.replace('"1ns"', '"1ps"'))
        self.assertEqual(self.invoke(), 1)
        self.assertEqual(self.commands, [])


if __name__ == "__main__":
    unittest.main()
