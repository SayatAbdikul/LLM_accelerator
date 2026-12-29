"""Fast SPICE pilot contracts. Every ngspice invocation is mocked."""
from contextlib import ExitStack, redirect_stderr, redirect_stdout
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

SPEC = importlib.util.spec_from_file_location(
    "tested_sram_spice_pilot", Path(__file__).resolve().parents[1] / "tools/sram_spice_pilot.py")
pilot = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(pilot)


def macro_text(ports=None):
    # Deliberately reverse the pins: generation must use the actual definition,
    # not a presumed ascending-bus instance order.
    ports = sorted(pilot.expected_ports(), reverse=True) if ports is None else ports
    return ("* Trimmed: False\n.SUBCKT " + pilot.MACRO + " " + " ".join(ports) +
            "\nXbit din0[0] addr0[0] dout0[0] vssd1 required_fet W=0.21 L=0.15\n.ENDS\n")


def good_log():
    return ("SRAM_PILOT_INIT ngbehavior=hsa num_threads=1\n"
            "Note: Compatibility modes selected: hs a\nNo. of Data Rows : 3001\n") + "\n".join(
        f"p{port}_{level}_b{bit} = {1.79 if level == 'high' else .01:.8e}"
        for level in ("high", "low") for port in range(2) for bit in range(32))


class PurePilotTests(unittest.TestCase):
    def test_source_order_and_port_coverage(self):
        ports = sorted(pilot.expected_ports(), reverse=True)
        self.assertEqual(len(ports), 125)
        self.assertEqual(pilot.top_ports(macro_text(ports)), ports)
        wrapped = macro_text(ports).replace(" ".join(ports), " ".join(ports[:10]) + "\n+ " + " ".join(ports[10:]))
        self.assertEqual(pilot.top_ports(wrapped), ports)

    def test_bad_top_ports_and_trim(self):
        ports = sorted(pilot.expected_ports())
        for text in (macro_text(ports[:-1]), macro_text(ports[:-1] + [ports[0]]),
                     macro_text().replace("vccd1", "vdd"), macro_text() + macro_text(),
                     macro_text().replace("Trimmed: False", "Trimmed: True")):
            with self.subTest(text=text[:100]), self.assertRaises(ValueError):
                pilot.top_ports(text)

    def test_write_read_waveform_no_collision(self):
        plan = pilot.stimulus(30)
        self.assertEqual([o["kind"] for o in plan["operations"]], ["write", "read", "write", "read"])
        for op in plan["operations"]:
            self.assertEqual(op["csb0"], 0)
            self.assertEqual(op["csb1"], op["kind"] == "write")
            self.assertEqual(op["web0"], op["kind"] == "read")
            self.assertEqual(op["response_fall_ns"] - op["request_rise_ns"], 15)
            self.assertGreater(op["request_rise_ns"] - op["controls_change_ns"], pilot.EDGE_NS)
        self.assertEqual(plan["sample_times_ns"], {"high": 89, "low": 149})

    def test_deck_full_source_instance_order_edges_loads_samples(self):
        ports = pilot.top_ports(macro_text())
        deck = pilot.make_deck(Path("/input/full.sp"), Path("/models/sky130.lib.spice"), ports,
                               pilot.stimulus(30), {"add_option": False})
        self.assertIn("X_sram " + " ".join(map(pilot.node, ports)) + " " + pilot.MACRO, deck)
        self.assertEqual(deck.count(".meas tran "), 128)
        self.assertEqual(deck.count("C_load_"), 64)
        self.assertIn('V_clk0 clk0 0 PWL(0n 0 30n 0 30.15n 1.8 45n 1.8 45.15n 0', deck)
        self.assertIn("V_wmask0_0 wmask0_0 0 DC 1.8", deck)
        self.assertIn("V_addr0_0 addr0_0 0 DC 0", deck)
        self.assertIn(".tran .05n 150n 0 .05n", deck)
        self.assertNotIn(".ic ", deck)
        self.assertNotIn("scale=", deck)
        self.assertNotIn(".save all", deck)

    def test_native_model_scale_is_not_applied_twice(self):
        scale = pilot.dependency_and_scale(macro_text(), [".subckt required_fet d g s b", ".option scale=1.0u"])
        self.assertFalse(scale["add_option"])

    def test_proven_si_model_units_get_one_explicit_scale(self):
        models = [".subckt required_fet d g s b", "+ lmin=7.5e-08"]
        scale = pilot.dependency_and_scale(macro_text(), models)
        self.assertTrue(scale["add_option"])
        deck = pilot.make_deck(Path("/a"), Path("/b"), pilot.top_ports(macro_text()), pilot.stimulus(30), scale)
        self.assertEqual(deck.count(".option scale=1e-6"), 1)

    def test_missing_model_or_ambiguous_units_rejected(self):
        for models in ([], [".subckt required_fet d g s b"],
                       [".subckt required_fet d g s b", ".option scale=1"]):
            with self.subTest(models=models), self.assertRaises(ValueError):
                pilot.dependency_and_scale(macro_text(), models)

    def test_complete_measurements_pass_but_never_signoff(self):
        result = pilot.verdict(good_log())
        self.assertTrue(result["pilot_passed"])
        self.assertFalse(result["physical_gate_passed"])
        self.assertEqual(result["measurement_count"], 128)

    def test_missing_duplicate_bad_logic_nonfinite_errors_fail(self):
        logs = [good_log().replace("p1_low_b31", "missing"), good_log() + "\np1_low_b31 = 0\n",
                good_log().replace("1.79000000e+00", "1.44", 1),
                good_log().replace("1.00000000e-02", "0.36", 1),
                good_log().replace("1.79000000e+00", "nan", 1),
                good_log().replace("1.79000000e+00", "inf", 1),
                good_log().replace("1.79000000e+00", "2.0", 1),
                good_log() + "\nError: unknown subckt\n", good_log() + "\nmeasurement x failed\n",
                good_log().replace("1.79000000e+00", "nonsense", 1)]
        for log in logs:
            with self.subTest(log=log[-80:]):
                result = pilot.verdict(log)
                self.assertFalse(result["pilot_passed"])
                json.dumps(result, allow_nan=False)

    def test_invalid_periods_rejected(self):
        for period in (True, 0, 15, float("nan"), float("inf")):
            with self.subTest(period=period), self.assertRaises(ValueError):
                pilot.stimulus(period)

    def test_setup_requires_actual_mode_and_thread_configuration_marker(self):
        self.assertEqual(pilot.simulator_setup_observation(good_log())["num_threads"], 1)
        for log in (good_log().replace("num_threads=1", "num_threads=8"),
                    good_log().replace("ngbehavior=hsa", "ngbehavior=hs"),
                    good_log().replace("selected: hs a", "selected: hs"),
                    good_log().replace("SRAM_PILOT_INIT", "MISSING"),
                    good_log() + "\nSRAM_PILOT_INIT ngbehavior=hsa num_threads=1\n"):
            with self.subTest(log=log[:100]), self.assertRaises(ValueError):
                pilot.simulator_setup_observation(log)

    @staticmethod
    def adapter_lines(call="Xlegacy d g s b l = {l} w = {w} latch"):
        return [".option scale=1.0u", ".param coefficient = 1.2345678901", ".subckt latch d g s b",
                ".param l=1 w=1", "M1 d g s b unchanged_model l={l} w={w}", ".ends latch",
                ".model unchanged_model pmos level=1 kp=0.0123456789", ".subckt alias d g s b",
                ".param l=1 w=1", call, ".ends alias"]

    def test_adapter_moves_only_callee_and_preserves_exact_tuples(self):
        expression = "l = {l +  0.0} w='(w * 1)' ad=0 sd={max(0,  (sd))}"
        call = "Xlegacy  d\tg s b " + expression + " latch"
        lines = self.adapter_lines(call)
        text, proof = pilot.adapt_model_syntax(lines)
        expected = "Xlegacy  d\tg s b latch " + expression
        self.assertIn(expected, text)
        self.assertEqual(proof["transformed_calls"], 1)
        self.assertEqual(proof["x_calls_before"], proof["x_calls_after"])
        self.assertEqual(proof["tuple_sha256_before"], proof["tuple_sha256_after"])
        self.assertEqual(proof["non_x_statement_sha256_before"], proof["non_x_statement_sha256_after"])
        change = proof["changes"][0]
        self.assertEqual(change["tuple_before"], change["tuple_after"])
        self.assertEqual(change["tuple_before"]["parameter_expression_stream"], expression)
        self.assertEqual(change["tuple_before"]["nodes"], ["d", "g", "s", "b"])
        self.assertEqual(text.splitlines()[2:-1], [expected if line == call else line for line in lines])
        self.assertFalse(proof["analog_equivalence_checked"])
        self.assertFalse(proof["physical_gate_passed"])

    def test_adapter_is_idempotent_and_canonical_calls_unchanged(self):
        original, first = pilot.adapt_model_syntax(self.adapter_lines())
        second, proof = pilot.adapt_model_syntax(original.splitlines()[2:-1])
        self.assertEqual(second, original)
        self.assertEqual(proof["transformed_calls"], 0)
        self.assertEqual(first["tuple_sha256_after"], proof["tuple_sha256_before"])
        call = "Xlegacy d g s b latch l={l} w = {w}  "
        text, proof = pilot.adapt_model_syntax(self.adapter_lines(call))
        self.assertIn(call + "\n", text)
        self.assertEqual(proof["transformed_calls"], 0)

    def test_adapter_rejects_unknown_ambiguous_wrong_arity_calls(self):
        for call in ("Xlegacy d g s b l={l} missing", "Xlegacy d g s l={l} latch",
                     "Xlegacy d g s b extra l={l} latch", "Xlegacy d g s b latch l=",
                     "Xlegacy d g s b l={l} unknown latch", "Xlegacy d g s b l={l latch",
                     "Xlegacy d g s b latch l={l} stray", "Xlegacy d g s b l==1 latch"):
            with self.subTest(call=call), self.assertRaises(ValueError):
                pilot.adapt_model_syntax(self.adapter_lines(call))

    def test_adapter_rejects_ambiguous_duplicate_or_scoped_definitions(self):
        for extra in ([".subckt LATCH a b c d", ".ends LATCH"],
                      [".subckt outer a", ".subckt nested b", ".ends nested", ".ends outer"],
                      [".if option", ".endif"], [".include unknown.spice"], [".ends missing"]):
            with self.subTest(extra=extra), self.assertRaises(ValueError):
                pilot.adapt_model_syntax(self.adapter_lines() + extra)

    def test_adapter_preserves_parameterless_call(self):
        call = "Xlegacy d g s b latch"
        text, proof = pilot.adapt_model_syntax(self.adapter_lines(call))
        self.assertIn(call + "\n", text)
        self.assertEqual(proof["transformed_calls"], 0)

    @staticmethod
    def reachable_models(call="M1 d g s b nmodel l={l} w={w}"):
        return [".subckt required_fet d g s b", ".param l=1 w=1", call,
                ".model nmodel nmos level=1 kp=0.123456789", ".ends required_fet",
                ".option scale=1.0u"]

    def test_no_auto_braces_proof_preserves_input_and_counts_hierarchy(self):
        models = self.reachable_models()
        before = list(models)
        proof = pilot.no_auto_braces_proof(macro_text(), models)
        self.assertEqual(models, before)
        self.assertEqual(proof["reachable_subcircuit_count"], 2)
        self.assertEqual(proof["expanded_mos_instances"], 1)
        self.assertEqual(proof["element_template_counts"], {"m": 1, "named_values": 4, "x": 1})
        self.assertEqual(proof["primitive_parameter_tuple_count"], 1)
        self.assertEqual(proof["primitive_parameter_tuples"][0]["parameter_expression_stream"], "W=0.21 L=0.15")
        self.assertEqual(proof["coefficient_statements_sha256_before"], proof["coefficient_statements_sha256_after"])
        self.assertEqual(proof["statements_modified"], 0)
        for key in ("expanded_deck_equivalence_checked", "waveform_equivalence_checked", "physical_gate_passed"):
            self.assertFalse(proof[key])

    def test_no_auto_braces_rejects_unquoted_nested_nonfinite_duplicate_values(self):
        for value in ("w", "{w + {x}}", "'{w}'", "{w}extra", "nan", "1e999", "1xyz", "{}", "w l={l}"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                pilot.no_auto_braces_proof(macro_text(), self.reachable_models("M1 d g s b nmodel w=" + value))
        with self.assertRaises(ValueError):
            pilot.no_auto_braces_proof(macro_text(), self.reachable_models("M1 d g s b nmodel w=1 W=2"))

    def test_no_auto_braces_accepts_explicit_values_without_evaluating_them(self):
        result = pilot._explicit_named_values("w = {max(w, 2)} l='l + 0' ad=2.62u m=14")
        self.assertEqual([v["value"] for v in result], ["{max(w, 2)}", "'l + 0'", "2.62u", "14"])

    def test_no_auto_braces_rejects_unknown_nodes_models_elements_and_cycles(self):
        for call in ("M1 d g s nmodel w=1", "M1 d g s b extra nmodel w=1",
                     "M1 d g s b unknown w=1", "R1 d s resistance", "X1 d g s b missing w=1",
                     "X1 d g s b required_fet w=1"):
            with self.subTest(call=call), self.assertRaises(ValueError):
                pilot.no_auto_braces_proof(macro_text(), self.reachable_models(call))

    def test_no_auto_braces_rejects_ambiguous_or_conditional_graph(self):
        cases = [self.reachable_models() + self.reachable_models(),
                 self.reachable_models() + [".if flag", ".endif"],
                 self.reachable_models() + ["Rtop 1 0 1k"],
                 [".subckt required_fet d g s b", ".ends required_fet"]]
        for models in cases:
            with self.subTest(models=models), self.assertRaises(ValueError):
                pilot.no_auto_braces_proof(macro_text(), models)

    def test_no_auto_braces_ignores_unreachable_values_without_pruning(self):
        models = self.reachable_models() + [".subckt unused d g s b", "M1 d g s b x w=w", ".ends unused"]
        proof = pilot.no_auto_braces_proof(macro_text(), models)
        self.assertNotIn("unused", proof["reachable_subcircuits"])
        self.assertEqual(proof["expanded_mos_instances"], 1)
        self.assertEqual(proof["statements_modified"], 0)

    def test_no_auto_braces_requires_matching_unique_startup_marker(self):
        marker = "\nSRAM_PILOT_NO_AUTO_BRACES enabled=1\n"
        self.assertTrue(pilot.simulator_setup_observation(good_log() + marker, True)["no_auto_braces"])
        for log, enabled in ((good_log(), True), (good_log() + marker, False),
                             (good_log() + marker.replace("=1", "=0"), True),
                             (good_log() + marker * 2, True)):
            with self.subTest(enabled=enabled), self.assertRaises(ValueError):
                pilot.simulator_setup_observation(log, enabled)
        self.assertEqual(pilot.simulator_init(), pilot.SPINIT)
        self.assertIn("set no_auto_braces\n", pilot.simulator_init(True))


class PilotCLITests(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.root = Path(self.stack.enter_context(tempfile.TemporaryDirectory())).resolve()
        self.spice, self.model = self.root / "macro.sp", self.root / "sky130.lib.spice"
        self.child, self.binary = self.root / "models.inc", self.root / "ngspice"
        self.out = self.root / "out"
        self.spice.write_text(macro_text())
        self.model.write_text('.lib tt\n.include "models.inc"\n.endl tt\n.lib ff\n.include "missing.ff"\n.endl ff\n')
        self.child.write_text(".subckt required_fet d g s b\n.ends\n.option scale=1.0u\n")
        self.binary.write_text("mock executable; never launch\n")
        self.stack.enter_context(patch.object(pilot, "SPICE_SHA256", pilot.flow.digest(self.spice)))
        self.stack.enter_context(patch.object(pilot.shutil, "which", return_value=str(self.binary)))
        self.runner = self.stack.enter_context(patch.object(pilot.flow, "run", side_effect=self.fake_run))
        self.stack.enter_context(patch.object(pilot.flow.subprocess, "Popen", side_effect=AssertionError("real subprocess forbidden")))
        self.stack.enter_context(patch.object(pilot.flow.subprocess, "run", side_effect=AssertionError("real subprocess forbidden")))
        self.result_log = good_log()
        self.fail_run = False
        self.mutate = False
        self.mutate_init = False
        self.mutate_derived = False
        self.mutate_generated = None
        self.mutate_during_version = None
        self.malformed_resources = False
        self.fail_version = False
        self.expected_timeout = 120
        self.expected_no_auto_braces = False
        self.version = "ngspice-47\n"

    def fake_run(self, command, output, timeout, **limits):
        self.assertEqual(limits, {"max_rss_bytes": 8 * 2**30, "min_free_bytes": 20 * 2**30})
        self.assertEqual(command[:6], ["/usr/bin/env", "OMP_NUM_THREADS=1", "OMP_DYNAMIC=FALSE",
                                       "OPENBLAS_NUM_THREADS=1", f"SPICE_SCRIPTS={self.out}", str(self.binary)])
        self.assertEqual(command[6], "-n")
        self.assertEqual((self.out / "spinit").read_text(), pilot.simulator_init(self.expected_no_auto_braces))
        if "--version" in command:
            self.assertEqual(timeout, 10)
            output.write_text(self.version)
            if self.mutate_during_version:
                self.mutate_during_version.write_text("modified before transient\n")
        else:
            self.assertEqual(timeout, self.expected_timeout)
            output.write_text(self.result_log)
            if self.mutate:
                self.child.write_text("modified mid-run\n")
            if self.mutate_init:
                (self.out / "spinit").write_text("set num_threads=8\n")
            if self.mutate_derived:
                (self.out / "models_tt_syntax_adapter.spice").write_text("changed model\n")
            if self.mutate_generated:
                (self.out / self.mutate_generated).write_text("modified mid-run\n")
        resource = output.with_suffix(".resources.json")
        failed = self.fail_version if "--version" in command else self.fail_run
        resource.write_text("invalid JSON" if self.malformed_resources else
                            json.dumps({"status": "error" if failed else "passed",
                                        "peak_sampled_job_rss_bytes": 123456}))
        if failed:
            raise RuntimeError("mocked resource guard")
        return {"status": "passed", "resource_report": str(resource)}

    def argv(self):
        return ["--spice", str(self.spice), "--model-lib", str(self.model), "--out", str(self.out),
                "--clock-period-ns", "30"]

    def run_cli(self, extra=()):
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            return pilot.main(self.argv() + list(extra))

    def report(self):
        return json.loads((self.out / "report.json").read_text())

    def test_mock_success_complete_provenance(self):
        self.assertEqual(self.run_cli(), 0)
        report = self.report()
        self.assertTrue(report["pilot_passed"])
        self.assertFalse(report["physical_gate_passed"])
        self.assertEqual(set(report["inputs"]), set(map(str, (self.spice, self.model, self.child))))
        self.assertIn("pilot.sp", report["artifacts"])
        self.assertIn("ngspice.resources.json", report["artifacts"])
        self.assertEqual(report["tool"]["sha256"], pilot.flow.digest(self.binary))
        self.assertEqual(report["runtime"]["child_environment_overrides"],
                         {"OMP_NUM_THREADS": "1", "OMP_DYNAMIC": "FALSE", "OPENBLAS_NUM_THREADS": "1",
                          "SPICE_SCRIPTS": str(self.out)})
        self.assertEqual(report["generated_input_identities"],
                         {str(self.out / name): pilot.flow.digest(self.out / name)
                          for name in ("spinit", "pilot.sp", "stimulus.json")})
        self.assertEqual(report["input_verification"],
                         [{"phase": "version command", "changed": []},
                          {"phase": "transient command", "changed": []}])
        self.assertEqual(report["runtime"]["simulator_setup_observed"]["ngbehavior"], "hsa")
        self.assertEqual(report["runtime"]["simulator_setup_observation_status"], "confirmed")
        self.assertEqual(report["model_syntax_adapter"], {"enabled": False})
        self.assertEqual(report["no_auto_braces"], {"enabled": False})
        self.assertNotIn("no_auto_braces_proof.json", report["artifacts"])
        self.assertNotIn("models_tt_syntax_adapter.spice", report["artifacts"])
        self.assertIn(f'.lib "{self.model}" tt', (self.out / "pilot.sp").read_text())
        self.assertEqual(self.runner.call_count, 2)

    def test_existing_output_not_overwritten(self):
        self.out.mkdir()
        keep = self.out / "sentinel"
        keep.write_text("preserve")
        with self.assertRaises(SystemExit):
            self.run_cli()
        self.assertEqual(keep.read_text(), "preserve")
        self.runner.assert_not_called()

    def test_reject_changed_macro_before_any_tool(self):
        self.spice.write_text(self.spice.read_text() + "* changed\n")
        self.assertEqual(self.run_cli(), 1)
        self.assertIn("SHA256", self.report()["error"]["message"])
        self.runner.assert_not_called()

    def test_missing_model_dependency_retained_failure_no_alias(self):
        self.child.write_text(".option scale=1.0u\n")
        self.assertEqual(self.run_cli(), 1)
        self.assertIn("required_fet", self.report()["error"]["message"])
        self.assertIn(str(self.child), self.report()["inputs"])
        self.runner.assert_not_called()

    def test_missing_include_retains_partial_input_identities(self):
        self.child.write_text('.include "absent.spice"\n')
        self.assertEqual(self.run_cli(), 1)
        self.assertIn(str(self.child), self.report()["inputs"])
        self.assertIn(str(self.model), self.report()["inputs"])
        self.runner.assert_not_called()

    def test_wrong_tool_version_never_launches_transient(self):
        self.version = "ngspice-46\n"
        self.assertEqual(self.run_cli(), 1)
        self.assertEqual(self.runner.call_count, 1)
        self.assertIn("requires native ngspice 47", self.report()["error"]["message"])

    def test_missing_ngspice_fails_without_launch(self):
        with patch.object(pilot.shutil, "which", return_value=None):
            self.assertEqual(self.run_cli(), 1)
        self.runner.assert_not_called()

    def test_model_closure_only_selected_section(self):
        identities, lines = pilot.model_closure(self.model)
        self.assertEqual(set(identities), {str(self.model), str(self.child)})
        self.assertIn(".option scale=1.0u", lines)

    def test_model_closure_selected_child_library(self):
        nested = self.root / "nested.lib"
        nested.write_text(".lib chosen\n.subckt required_fet d g s b\n.ends\n.option scale=1.0u\n.endl chosen\n"
                          '.lib unused\n.include "absent.spice"\n.endl unused\n')
        self.child.write_text('.lib "nested.lib" chosen\n')
        identities, lines = pilot.model_closure(self.model)
        self.assertEqual(set(identities), {str(self.model), str(self.child), str(nested)})
        self.assertFalse(pilot.dependency_and_scale(macro_text(), lines)["add_option"])

    def test_bad_include_closure_and_control_rejected(self):
        for content in ('.include "models.inc"\n', ".control\nquit\n.endc\n", '.include "not-present"\n'):
            self.child.write_text(content)
            with self.subTest(content=content), self.assertRaises((ValueError, FileNotFoundError)):
                pilot.model_closure(self.model)

    def test_wrong_measurements_return_nonzero(self):
        self.result_log = "Error: measure failed\n"
        self.assertEqual(self.run_cli(), 1)
        self.assertFalse(self.report()["pilot_passed"])

    def test_resource_failure_retained(self):
        self.fail_run = True
        self.assertEqual(self.run_cli(), 1)
        report = self.report()
        self.assertFalse(report["pilot_passed"])
        self.assertEqual(report["status"], "error")
        self.assertIn("resource guard", report["error"]["message"])
        self.assertIn("ngspice.log", report["artifacts"])
        self.assertTrue(report["measurement_diagnostics"]["measurement_checks_passed"])
        self.assertNotIn("pilot_passed", report["measurement_diagnostics"])
        self.assertEqual(report["runtime"]["simulator_setup_observation_status"], "confirmed")
        self.assertEqual(report["runtime"]["simulator_setup_observed"]["num_threads"], 1)
        self.assertEqual(report["resources"]["status"], "error")
        self.assertEqual(report["resources"]["peak_sampled_job_rss_bytes"], 123456)
        self.assertEqual(report["resource_observations"]["ngspice"]["sha256"],
                         pilot.flow.digest(self.out / "ngspice.resources.json"))

    def test_failed_run_without_setup_marker_preserves_primary_failure(self):
        self.fail_run = True
        self.result_log = "Error: unknown subckt\n"
        self.assertEqual(self.run_cli(), 1)
        report = self.report()
        self.assertIn("resource guard", report["error"]["message"])
        self.assertEqual(report["runtime"]["simulator_setup_observation_status"], "not confirmed")
        self.assertNotIn("simulator_setup_observed", report["runtime"])
        self.assertFalse(report["measurement_diagnostics"]["measurement_checks_passed"])
        self.assertTrue(report["observation_errors"])

    def test_invalid_resource_observation_never_masks_execution_failure(self):
        self.fail_run = self.malformed_resources = True
        self.assertEqual(self.run_cli(), 1)
        report = self.report()
        self.assertFalse(report["pilot_passed"])
        self.assertIn("resource guard", report["error"]["message"])
        self.assertEqual(len(report["observation_errors"]), 2)
        self.assertTrue(report["measurement_diagnostics"]["measurement_checks_passed"])

    def test_failed_version_retains_resources_without_launching_transient(self):
        self.fail_version = True
        self.assertEqual(self.run_cli(), 1)
        report = self.report()
        self.assertEqual(self.runner.call_count, 1)
        self.assertEqual(report["version_resources"]["status"], "error")
        self.assertEqual(report["runtime"]["simulator_setup_observation_status"],
                         "unavailable: no simulator log")
        self.assertNotIn("measurement_diagnostics", report)

    def test_generated_deck_mutation_invalidates_pass(self):
        self.mutate_generated = "pilot.sp"
        self.assertEqual(self.run_cli(), 1)
        self.assertFalse(self.report()["pilot_passed"])
        self.assertEqual(self.report()["inputs_changed_during_run"], [str(self.out / "pilot.sp")])

    def test_generated_stimulus_mutation_invalidates_pass(self):
        self.mutate_generated = "stimulus.json"
        self.assertEqual(self.run_cli(), 1)
        self.assertEqual(self.report()["inputs_changed_during_run"], [str(self.out / "stimulus.json")])

    def test_deck_changed_after_version_prevents_transient(self):
        self.mutate_during_version = self.out / "pilot.sp"
        self.assertEqual(self.run_cli(), 1)
        self.assertEqual(self.runner.call_count, 1)
        report = self.report()
        self.assertIn("changed before transient command", report["error"]["message"])
        self.assertEqual(report["input_verification"][-1],
                         {"phase": "transient command", "changed": [str(self.out / "pilot.sp")]})
        self.assertNotIn("ngspice.log", report["artifacts"])

    def test_model_changed_after_version_prevents_transient(self):
        self.mutate_during_version = self.child
        self.assertEqual(self.run_cli(), 1)
        self.assertEqual(self.runner.call_count, 1)
        self.assertEqual(self.report()["input_verification"][-1],
                         {"phase": "transient command", "changed": [str(self.child)]})

    def test_input_change_before_version_prevents_all_commands(self):
        original = pilot.verify_inputs_before_execution

        def mutate_then_check(report, phase):
            (self.out / "stimulus.json").write_text("changed before any child\n")
            return original(report, phase)

        with patch.object(pilot, "verify_inputs_before_execution", side_effect=mutate_then_check):
            self.assertEqual(self.run_cli(), 1)
        self.runner.assert_not_called()
        self.assertEqual(self.report()["input_verification"],
                         [{"phase": "version command", "changed": [str(self.out / "stimulus.json")]}])

    def test_input_mutation_invalidates_pass(self):
        self.mutate = True
        self.assertEqual(self.run_cli(), 1)
        self.assertEqual(self.report()["inputs_changed_during_run"], [str(self.child)])

    def test_local_init_mutation_invalidates_pass(self):
        self.mutate_init = True
        self.assertEqual(self.run_cli(), 1)
        self.assertEqual(self.report()["inputs_changed_during_run"], [str(self.out / "spinit")])

    def test_valid_logic_without_required_mode_is_not_a_pass(self):
        self.result_log = good_log().replace("selected: hs a", "selected: hs")
        self.assertEqual(self.run_cli(), 1)
        self.assertFalse(self.report()["pilot_passed"])
        self.assertIn("initialization not confirmed", self.report()["error"]["message"])

    def test_existing_external_startup_directory_is_not_modified_or_used(self):
        external = self.root / "existing-startup"
        external.mkdir()
        old = external / "spinit"
        old.write_text("set num_threads=8\nset ngbehavior=ps\n")
        before = pilot.flow.digest(old)
        with patch.dict(pilot.os.environ, {"SPICE_SCRIPTS": str(external)}):
            self.assertEqual(self.run_cli(), 0)
            self.assertEqual(pilot.os.environ["SPICE_SCRIPTS"], str(external))
        self.assertEqual(pilot.flow.digest(old), before)
        self.assertNotIn(str(old), self.report()["generated_input_identities"])

    def adapter_fixture(self):
        self.child.write_text("\n".join(PurePilotTests.adapter_lines()) +
                              "\n.subckt required_fet d g s b\n.ends required_fet\n")

    def test_adapter_opt_in_pins_originals_and_derived_model(self):
        self.adapter_fixture()
        before = pilot.flow.digest(self.child)
        self.assertEqual(self.run_cli(["--model-syntax-adapter"]), 0)
        report = self.report()
        proof = report["model_syntax_adapter"]
        self.assertTrue(proof["enabled"])
        self.assertEqual(proof["transformed_calls"], 1)
        self.assertEqual(proof["original_model_file_count"], 2)
        derived = self.out / "models_tt_syntax_adapter.spice"
        self.assertEqual(report["generated_input_identities"][str(derived)], pilot.flow.digest(derived))
        self.assertEqual(proof["derived_model_sha256"], pilot.flow.digest(derived))
        self.assertEqual(pilot.flow.digest(self.child), before)
        self.assertIn(f'.lib "{derived}" tt', (self.out / "pilot.sp").read_text())
        self.assertEqual(json.loads((self.out / "model_syntax_adapter.json").read_text()), proof)
        proof_path = self.out / "model_syntax_adapter.json"
        self.assertEqual(report["generated_input_identities"][str(proof_path)], pilot.flow.digest(proof_path))

    def test_adapter_proof_mutation_invalidates_pass(self):
        self.adapter_fixture()
        self.mutate_generated = "model_syntax_adapter.json"
        self.assertEqual(self.run_cli(["--model-syntax-adapter"]), 1)
        self.assertEqual(self.report()["inputs_changed_during_run"],
                         [str(self.out / "model_syntax_adapter.json")])

    def test_adapter_derived_model_mutation_invalidates_pass(self):
        self.adapter_fixture()
        self.mutate_derived = True
        self.assertEqual(self.run_cli(["--model-syntax-adapter"]), 1)
        self.assertEqual(self.report()["inputs_changed_during_run"],
                         [str(self.out / "models_tt_syntax_adapter.spice")])

    def test_no_adapter_leaves_legacy_model_input_pristine(self):
        self.adapter_fixture()
        before = self.child.read_text()
        self.assertEqual(self.run_cli(), 0)  # mocked simulator, not an analog claim
        self.assertEqual(self.child.read_text(), before)
        self.assertNotIn("models_tt_syntax_adapter.spice", self.report()["artifacts"])

    def test_explicit_600_second_timeout_keeps_resource_and_setup_limits(self):
        self.expected_timeout = 600
        self.assertEqual(self.run_cli(["--timeout-seconds", "600"]), 0)
        self.assertEqual(self.runner.call_args.args[2], 600)
        self.assertEqual(self.report()["runtime"]["simulator_setup_observed"]["num_threads"], 1)
        self.assertEqual(self.report()["runtime"]["simulator_setup_observed"]["ngbehavior"], "hsa")

    def no_auto_braces_fixture(self):
        self.child.write_text("\n".join(PurePilotTests.reachable_models()) + "\n")
        self.expected_no_auto_braces = True
        self.result_log += "\nSRAM_PILOT_NO_AUTO_BRACES enabled=1\n"

    def test_no_auto_braces_requires_explicit_adapter_before_output_or_tool(self):
        with self.assertRaises(SystemExit):
            self.run_cli(["--no-auto-braces"])
        self.assertFalse(self.out.exists())
        self.runner.assert_not_called()

    def test_no_auto_braces_opt_in_proof_and_inputs_are_pinned(self):
        self.no_auto_braces_fixture()
        before = pilot.flow.digest(self.child)
        self.assertEqual(self.run_cli(["--model-syntax-adapter", "--no-auto-braces"]), 0)
        report = self.report()
        proof = report["no_auto_braces"]
        proof_path = self.out / "no_auto_braces_proof.json"
        self.assertEqual(json.loads(proof_path.read_text()), proof)
        self.assertEqual(report["generated_input_identities"][str(proof_path)], pilot.flow.digest(proof_path))
        self.assertEqual(proof["input_file_identities"], report["inputs"])
        self.assertEqual(proof["derived_model_sha256"], pilot.flow.digest(self.out / "models_tt_syntax_adapter.spice"))
        self.assertEqual(pilot.flow.digest(self.child), before)
        self.assertTrue(report["runtime"]["simulator_setup_observed"]["no_auto_braces"])
        self.assertFalse(report["physical_gate_passed"])
        self.assertFalse(proof["waveform_equivalence_checked"])

    def test_no_auto_braces_admission_failure_never_launches_tool(self):
        self.no_auto_braces_fixture()
        self.child.write_text(self.child.read_text().replace("w={w}", "w=w"))
        self.assertEqual(self.run_cli(["--model-syntax-adapter", "--no-auto-braces"]), 1)
        self.assertIn("neither numeric nor explicitly quoted", self.report()["error"]["message"])
        self.runner.assert_not_called()

    def test_no_auto_braces_proof_mutation_invalidates_pass(self):
        self.no_auto_braces_fixture()
        self.mutate_generated = "no_auto_braces_proof.json"
        self.assertEqual(self.run_cli(["--model-syntax-adapter", "--no-auto-braces"]), 1)
        self.assertEqual(self.report()["inputs_changed_during_run"], [str(self.out / "no_auto_braces_proof.json")])

    def test_no_auto_braces_missing_observation_invalidates_valid_measurements(self):
        self.no_auto_braces_fixture()
        self.result_log = good_log()
        self.assertEqual(self.run_cli(["--model-syntax-adapter", "--no-auto-braces"]), 1)
        self.assertFalse(self.report()["pilot_passed"])
        self.assertTrue(self.report()["measurement_diagnostics"]["measurement_checks_passed"])

    def test_missing_cli_clock_and_invalid_limits(self):
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            pilot.main(self.argv()[:-2])
        for timeout in ("0", "601"):
            with self.subTest(timeout=timeout), self.assertRaises(SystemExit):
                self.run_cli(["--timeout-seconds", timeout])
        self.runner.assert_not_called()


if __name__ == "__main__":
    unittest.main()
