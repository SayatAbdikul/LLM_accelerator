"""Shared pytest fixtures for the software test suite."""
from __future__ import annotations

import os
import sys

import pytest

from taccel.runtime.fake_quant_reference import clear_weight_component_cache


# This profile is intentionally independent of optional model downloads,
# perplexity campaigns, and tracked trained checkpoints (the one trained leg
# trains its own weights in a session fixture). Its tiny generated fixture
# and selected hardware runner are mandatory inputs, not successful skips.
REQUIRED_MODULES = {
    "test_assembler", "test_isa_encoding", "test_w8a16_isa", "test_golden_model",
    "test_w8a16_simulator", "test_host_runner", "test_program_bundle",
    "test_decoder_bundle", "test_embedding_patch_sites", "test_logits_store",
    "test_relocation_patching", "test_runtime_patch_sites", "test_batched_decode",
    "test_compare_rtl_golden", "test_stage5_ptq_presets", "test_tiny_decode_smoke",
    "test_tiny_decode_determinism", "test_verification_contracts",
    "test_compiler_optimizations", "test_optimization_matrix", "test_chat_gpt2",
    "test_batched_av_capacity",
    "test_vector_isa", "test_vector_compiler", "test_vector_integration",
    "test_modern_frontend", "test_modern_isa", "test_modern_decoder",
    "test_modern_rows", "test_modern_integration",
    "test_numerical_quality_gate", "test_w8a16_numerical_reference",
    "test_w8a16_quality_cli", "test_w8a16_rtl_quality_cli",
    "test_multi_token_prefill",
    # Verification-of-the-verification: the bug-injection table must keep
    # applying to the sources, the fixture generator must never rewrite a
    # tracked pin, and the speculative-decode default must stay inert.
    "test_mutation_probe", "test_tiny_fixture_tooling", "test_speculative_decode",
}

# The `rtl` marker means "this test executes the Verilator hardware runner".
# It is what test_verification_contracts counts, so it is enforced in both
# directions from the process launches the test actually makes: a marked test
# that passes without launching the runner fails, and so does an unmarked test
# that launches it. The executable has this name in every build variant.
RTL_RUNNER_NAME = "Vtaccel_top"
_runner_launches = [0]
_audit_hook_installed = False
_LAUNCHES_IN_CALL = pytest.StashKey[int]()


def _count_runner_launch(event, args):
    """sys audit hook: observe subprocess launches without altering them."""
    if event != "subprocess.Popen":
        return
    try:
        executable = args[0] or args[1][0]
        if os.path.basename(os.fsdecode(executable)) == RTL_RUNNER_NAME:
            _runner_launches[0] += 1
    except Exception:  # an audit hook that raises would abort the launch itself
        pass


def pytest_addoption(parser):
    parser.addoption("--verification-profile", choices=("developer", "required"),
                     default="developer", help="required selects the release core and fails skipped gates")


def pytest_configure(config):
    global _audit_hook_installed
    config.addinivalue_line("markers", "required: mandatory release-core verification")
    config.addinivalue_line(
        "markers", "rtl: executes the Verilator hardware runner (enforced from observed launches)")
    if not _audit_hook_installed:
        sys.addaudithook(_count_runner_launch)
        _audit_hook_installed = True


def pytest_collection_modifyitems(config, items):
    selected, optional = [], []
    for item in items:
        required = item.path.stem in REQUIRED_MODULES and "124m" not in item.name.lower()
        if required:
            item.add_marker(pytest.mark.required)
        (selected if required else optional).append(item)
    if config.getoption("--verification-profile") == "required":
        config.hook.pytest_deselected(items=optional)
        items[:] = selected


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_call(item):
    before = _runner_launches[0]
    yield
    item.stash[_LAUNCHES_IN_CALL] = _runner_launches[0] - before


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    outcome = yield
    report = outcome.get_result()
    if (item.config.getoption("--verification-profile") == "required" and
            item.get_closest_marker("required") and report.skipped):
        report.outcome = "failed"
        report.longrepr = f"Mandatory verification gate skipped: {item.nodeid}\n{report.longrepr}"
    if report.when == "call" and report.passed:
        launches = item.stash.get(_LAUNCHES_IN_CALL, 0)
        marked = item.get_closest_marker("rtl") is not None
        if marked and not launches:
            report.outcome = "failed"
            report.longrepr = (f"{item.nodeid} is marked rtl but passed without executing the "
                               f"hardware runner ({RTL_RUNNER_NAME}); it is not an RTL check")
        elif launches and not marked:
            report.outcome = "failed"
            report.longrepr = (f"{item.nodeid} executed the hardware runner ({RTL_RUNNER_NAME}) "
                               "without @pytest.mark.rtl, so the required-profile RTL count "
                               "would not include it")


@pytest.fixture(autouse=True)
def _clear_weight_component_cache():
    clear_weight_component_cache()
    yield
    clear_weight_component_cache()
