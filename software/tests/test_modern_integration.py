"""Run both real decoder families through the top-level synthesizable runner."""
import pytest

from tools.verify_modern_decoder import verify
from .test_vector_integration import runner


@pytest.mark.rtl
@pytest.mark.parametrize("family", ["llama", "qwen2"])
def test_prompt_and_two_hardware_steps(runner, tmp_path, family):
    report = verify(runner, tmp_path / family, family, prompt=3)
    prefill, first, second = report["steps"]
    assert report["passed"] and not report["software_checkpoint"]
    assert prefill["prefill"]["vector_dispatches"] == 0
    assert len({row["kv_sha256"] for row in (prefill, first, second)}) == 3
    for row in (first, second):
        assert row["array"]["vector_dispatches"] == 0
        assert row["vector"]["vector_dispatches"] == 8
        assert row["vector"]["vector_busy_cycles"] == 8 * 29
        assert row["array"]["program_sha256"] != row["vector"]["program_sha256"]
