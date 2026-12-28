"""Gen-2 ISA freeze conformance gate (software/docs/isa_generation_freeze.md).

This file is the conformance gate named in freeze §5 ("definition of done").
It has three legs, in increasing strength:

  1. ``test_frozen_golden_sha_pin`` — freeze §6 content-level pin. Recomputes
     the git-blob SHA-1 of the golden model and fails *loud* on any drift.
     A drifted golden model fails the gate **before** any RTL comparison,
     closing the "cosim vs a moving golden" hole the freeze exists to close.

  2. ``test_frozen_bundle_runs_gen2_clean_and_deterministic`` — builds the
     frozen ``weight_only_int8_quarot`` decoder bundle (freeze §4.5/§5),
     asserts it actually emits the gen-2 opcodes the freeze is about
     (non-vacuous), runs it end-to-end on the pinned golden ``HostRunner``,
     and asserts two independent compiles are **bit-identical** (prefill +
     decode logits). This is the golden-side necessary precursor to the
     full bar: if the frozen reference itself is non-deterministic or does
     not exercise gen-2, an RTL byte-match is meaningless.

  3. ``test_rtl_cosim_gen2_byte_match`` — the full freeze §4.5 RTL-vs-golden
     end-to-end byte-match (FP16-ULP per §7 per-op bands). **LIVE and passing.**
     The task-#105 bridge it once waited on was BUILT: ``tools/rtl_cosim.py``
     serializes the frozen bundle's prefill stream into a single-shot
     ``ProgramBinary`` that ``rtl/verilator/run_program.cpp`` executes, and
     ``run_cosim`` drives the comparison. This leg now skips ONLY when its
     inputs are absent (``run_program`` not built, or the tiny fixture not
     generated) — never for a missing bridge.

     Corrected 2026-07-17. This docstring previously declared the leg
     "**SKIPPED**, not faked … tracked as task #105 and is intentionally not
     attempted here", long after the bridge landed. That stale text was taken
     at face value and propagated into README.md as "its single-stream RTL leg
     is bridged out — task #105", which was false: the leg runs and passes.
     Scope caveats that ARE still real live on the test itself (tiny d128/l2
     fixture, single-token prefill — freeze §5 stays formally open on GPT-2
     124M / 257-tok, task #106).
"""
import hashlib
import importlib.util
import json
import os
from pathlib import Path

import numpy as np
import pytest

from taccel.runtime.calibration import build_calibration_scales
from taccel.runtime.tiny_fixture import (
    build_stage3_tiny_decoder_bundle,
    run_tiny_decode_trace,
)

# --------------------------------------------------------------------------
# freeze §6 content pin
# --------------------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parents[2]
GOLDEN_MODEL_PATH = REPO_ROOT / "software" / "taccel" / "golden_model" / "simulator.py"
# git-blob SHA-1 of simulator.py. Freeze §6 REVISION 2026-09-02 removes
# execution paths for six gen-1 SFU opcodes that RTL has rejected since
# 2026-05-23. Supported gen-2 semantics are unchanged: regeneration changed
# zero raw payloads (only meta.json source stamps). The blob hash remains the
# authoritative enforced pin; the commit SHA is filled by the external commit.
FROZEN_GOLDEN_BLOB_SHA = "cc1bc64f34bf7b5a53a5760bcd500dca10cb8080"

# freeze §4.5: the conformance bundle is the GPT-2 W8A16 weight_only_int8_quarot
# generation. Its FP32 sub-layer ops are the gen-2 ISA this freeze covers.
FREEZE_PTQ_PRESET = "weight_only_int8_quarot"

# gen-2 opcode space (freeze: 8 normative ops; 0x1C SOFTMAX_FP32 stays reserved).
GEN2_OPS = {
    0x17: "DEQUANT_ACCUM_FP32",
    0x18: "QUANT_FP32_INT8",
    0x19: "VADD_FP32",
    0x1A: "LAYERNORM_FP32",
    0x1B: "GELU_FP32",
    0x1D: "MASKED_SOFTMAX_FP32",
    0x1E: "DEQUANT_ACCUM_FP32_SCALED",
    0x1F: "MAX_ABS_REDUCE_FP32",
}
RESERVED_ILLEGAL_OP = 0x1C  # SOFTMAX_FP32 — must never appear in a frozen bundle

TOOL_PATH = REPO_ROOT / "software" / "tools" / "train_tiny_fixture.py"


def _git_blob_sha1(path: Path) -> str:
    """Recompute git's blob object hash (no subprocess / git dependency)."""
    data = path.read_bytes()
    header = b"blob " + str(len(data)).encode() + b"\0"
    return hashlib.sha1(header + data).hexdigest()


def _load_tool():
    spec = importlib.util.spec_from_file_location("train_tiny_fixture", TOOL_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _opcode_histogram(*instr_blobs: bytes) -> dict[int, int]:
    """Opcode[63:59] occupies the top 5 bits of every 8-byte instruction word
    (fixed across all formats in this ISA), so op = (first_byte >> 3)."""
    hist: dict[int, int] = {}
    for blob in instr_blobs:
        if len(blob) % 8:
            raise AssertionError(
                f"instruction stream not 8-byte aligned: {len(blob)} bytes"
            )
        for i in range(0, len(blob), 8):
            op = blob[i] >> 3
            hist[op] = hist.get(op, 0) + 1
    return hist


# --------------------------------------------------------------------------
# Leg 1 — freeze §6 fail-loud content pin
# --------------------------------------------------------------------------
def test_frozen_golden_sha_pin():
    """The golden model must be byte-identical to the frozen reference.

    This is the first gate: a drifted golden model is not a conformance
    target, it is the moving target the freeze exists to eliminate. Fail
    loud here before anything compares against it.
    """
    assert GOLDEN_MODEL_PATH.exists(), f"golden model missing: {GOLDEN_MODEL_PATH}"
    actual = _git_blob_sha1(GOLDEN_MODEL_PATH)
    assert actual == FROZEN_GOLDEN_BLOB_SHA, (
        "FROZEN GOLDEN DRIFT — gen-2 conformance is undefined.\n"
        f"  expected blob {FROZEN_GOLDEN_BLOB_SHA} (freeze §6 rev 2026-09-02)\n"
        f"  actual   blob {actual}\n"
        f"  file: {GOLDEN_MODEL_PATH}\n"
        "simulator.py changed since the freeze. Per freeze §6 this REQUIRES "
        "a new freeze revision + gen-2 fixture regen "
        "(software/tools/gen_gen2_fixtures.py), then update "
        "FROZEN_GOLDEN_BLOB_SHA + isa_generation_freeze.md §6. Do NOT relax "
        "this assertion to make the gate pass."
    )


def test_frozen_golden_dependencies_and_fixtures():
    from tools.check_reference_manifest import verify_reference_manifest
    manifest = verify_reference_manifest()
    assert manifest["golden_simulator_blob_sha1"] == FROZEN_GOLDEN_BLOB_SHA


# --------------------------------------------------------------------------
# Leg 2 — golden-side gen-2 conformance precursor (real gate)
# --------------------------------------------------------------------------
def test_frozen_bundle_runs_gen2_clean_and_deterministic():
    """Frozen weight_only_int8_quarot bundle: exercises gen-2, runs e2e on the
    pinned golden HostRunner, and is bit-identical across independent compiles.
    """
    tool = _load_tool()
    if not tool.DEFAULT_FIXTURE.exists():
        pytest.skip(
            "tiny nanoGPT fixture not generated; run "
            "PYTHONPATH=software python software/tools/train_tiny_fixture.py"
        )
    torch = pytest.importorskip("torch")
    tool.validate_fixture_metadata(tool.DEFAULT_FIXTURE, tool.DEFAULT_METADATA)
    payload = torch.load(tool.DEFAULT_FIXTURE, map_location="cpu")

    MAX_NEW_TOKENS = 4
    PROMPT_IDS = [0]

    # Precompute calibration once so the only thing under test is the
    # bundle-build + golden-run path (mirrors test_tiny_decode_determinism).
    scales = build_calibration_scales(payload)

    tiny_a = build_stage3_tiny_decoder_bundle(
        payload,
        smoke_decode_steps=MAX_NEW_TOKENS,
        calibration_scales=scales,
        ptq_preset=FREEZE_PTQ_PRESET,
    )
    tiny_b = build_stage3_tiny_decoder_bundle(
        payload,
        smoke_decode_steps=MAX_NEW_TOKENS,
        calibration_scales=scales,
        ptq_preset=FREEZE_PTQ_PRESET,
    )

    # (a) Non-vacuous: the frozen bundle must actually emit gen-2 ops, and
    #     must never emit the reserved-illegal 0x1C.
    bundle = tiny_a.build.bundle
    hist = _opcode_histogram(bundle.prefill_instrs, bundle.decode_instrs)
    present_gen2 = {op: hist[op] for op in GEN2_OPS if hist.get(op, 0) > 0}
    pretty = ", ".join(
        f"0x{op:02X} {GEN2_OPS[op]}={present_gen2[op]}" for op in sorted(present_gen2)
    )
    assert hist.get(RESERVED_ILLEGAL_OP, 0) == 0, (
        f"frozen bundle emits reserved-illegal opcode 0x{RESERVED_ILLEGAL_OP:02X} "
        f"(SOFTMAX_FP32) {hist[RESERVED_ILLEGAL_OP]}x — freeze violation"
    )
    assert len(present_gen2) >= 3, (
        "frozen bundle does not exercise gen-2 — conformance gate would be "
        f"vacuous. gen-2 ops present: {{{pretty}}}; full opcode hist: "
        f"{ {f'0x{k:02X}': v for k, v in sorted(hist.items())} }"
    )
    # A GPT-2 decoder forward structurally must layer-norm; that op is gen-2
    # under this freeze. Its absence means the bundle is not the frozen gen.
    assert hist.get(0x1A, 0) > 0, (
        f"frozen bundle has no LAYERNORM_FP32 (0x1A); gen-2 present: {{{pretty}}}"
    )

    # (b)+(c) Runs end-to-end on the pinned golden HostRunner, and two
    #         independent compiles are bit-identical (prefill + every
    #         decode step). Non-determinism here would make any future RTL
    #         byte-match meaningless, so this is the gate, not a smoke test.
    trace_a = run_tiny_decode_trace(tiny_a, PROMPT_IDS, max_new_tokens=MAX_NEW_TOKENS)
    trace_b = run_tiny_decode_trace(tiny_b, PROMPT_IDS, max_new_tokens=MAX_NEW_TOKENS)

    assert trace_a.generated == trace_b.generated, (
        f"frozen golden non-deterministic token stream: "
        f"{trace_a.generated} vs {trace_b.generated}"
    )
    assert len(trace_a.logits) == MAX_NEW_TOKENS + 1  # prefill + decode steps
    for step, (la, lb) in enumerate(zip(trace_a.logits, trace_b.logits)):
        assert np.array_equal(la, lb), (
            f"frozen golden non-deterministic logits at step {step}: "
            f"max|diff| = {np.abs(la.astype(np.int64) - lb.astype(np.int64)).max()}"
        )


# --------------------------------------------------------------------------
# Leg 3 — the full freeze §4.5 RTL-vs-golden e2e byte-match (P6b, task #105)
# --------------------------------------------------------------------------
def _load_rtl_cosim():
    import sys

    path = REPO_ROOT / "software" / "tools" / "rtl_cosim.py"
    spec = importlib.util.spec_from_file_location("rtl_cosim", path)
    module = importlib.util.module_from_spec(spec)
    # Register before exec: rtl_cosim defines @dataclass SerializedPrefill,
    # and dataclasses resolves sys.modules[cls.__module__] at instantiation.
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.mark.rtl
@pytest.mark.parametrize("token_id", [0, 5])
def test_rtl_cosim_gen2_byte_match(token_id):
    """Substantive freeze §4.5 property (NOT the literal §5 bar — see scope):
    the RTL executing the *real* compiled bundle byte-matches the pinned
    golden end-to-end (every captured gen-1 + gen-2 node) within the freeze
    §7 per-op-class fp16-ULP bands.

    Scope (honest — two gaps vs the literal §5 definition-of-done):
      * MODEL: the tiny 2-layer nanoGPT shakespeare-char fixture
        (train_tiny_fixture DEFAULT_FIXTURE, d128/l2) compiled with the
        `weight_only_int8_quarot` PRESET — NOT GPT-2 124M (12-layer).
      * SEQUENCE: single-token PREFILL only — NOT 257-tok prefill+decode.
        prefill's only runtime patches are token/pos embeddings (kv/attn
        are decode-only), so a fixed token yields a static single-shot
        ProgramBinary run_program executes faithfully.
    This is the *same gen-2 ISA* the GPT-2 bundle emits, exercised through
    the real compiler/codegen/SYNC path, so the gen-2 datapath is
    conformant — but freeze §5 stays formally open until GPT-2 124M /
    257-tok byte-matches (P6c, task #106). See isa_generation_freeze.md §5
    Status (2026-05-16).
    """
    cosim = _load_rtl_cosim()
    if not cosim.RTL_BINARY.exists():
        pytest.skip(
            f"hardware runner not built ({cosim.RTL_BINARY}); "
            "build: make -C rtl/verilator run_program_synth"
        )
    tool = _load_tool()
    if not tool.DEFAULT_FIXTURE.exists():
        pytest.skip(
            "tiny nanoGPT fixture not generated; run "
            "PYTHONPATH=software python software/tools/train_tiny_fixture.py"
        )

    res = cosim.run_cosim(token_id=token_id)
    s = res["summary"]

    # Clean RTL run is a precondition of a meaningful byte-match.
    assert s.get("status") == "halted", f"RTL did not cleanly halt: {s}"
    assert s.get("fault") is False, f"RTL architectural fault: {s}"
    assert s.get("forbidden_overlap_violation") is False, (
        f"RTL forbidden engine-overlap (H1 invariant) violated: {s}"
    )
    assert not s.get("timeout"), f"RTL run timed out: {s}"

    # Non-vacuous: the gate must actually compare captured fragments.
    assert res["n_events"] >= 50, f"too few trace events: {res}"
    assert res["n_rtl_captures"] == res["n_events"], (
        f"RTL capture count {res['n_rtl_captures']} != "
        f"manifest events {res['n_events']}"
    )

    # The freeze §4.5 bar: end-to-end byte-match within freeze §7 bands.
    assert res["divergence"] is None, (
        "RTL-vs-golden FIRST DIVERGENCE on the frozen gen-2 bundle "
        f"(token={token_id}):\n"
        + json.dumps(res["divergence"], indent=2, default=str)
    )


# --------------------------------------------------------------------------
# Leg 4 — multi-step (prefill + decode) RTL-vs-golden byte-match (P6m)
# --------------------------------------------------------------------------
@pytest.mark.rtl
def test_rtl_cosim_gen2_multistep_tiny():
    """Prefill + N teacher-forced decode steps on the tiny fixture; KV state
    threaded between separate RTL runs via --dram-dump-*.

    Scope:
      * MODEL: tiny 2-layer nanoGPT (d128/l2), weight_only_int8_quarot.
      * SEQUENCE: token_ids=[0,0,0] — 1 prefill + 2 decode steps (positions
        1 and 2). Plan §B3 '257-tok' is infeasible on the tiny fixture
        (block_size=128 caps total tokens at 128); N=2 is the CI-speed gate.
      * CORRECTNESS: per-node byte-match within freeze §7 fp16-ULP bands
        (0 for non-transcendental, ≤3 for gelu_new) for every captured node
        in every step.
    """
    cosim = _load_rtl_cosim()
    if not cosim.RTL_BINARY.exists():
        pytest.skip(
            f"hardware runner not built ({cosim.RTL_BINARY}); "
            "build: make -C rtl/verilator run_program_synth"
        )
    tool = _load_tool()
    if not tool.DEFAULT_FIXTURE.exists():
        pytest.skip(
            "tiny nanoGPT fixture not generated; run "
            "PYTHONPATH=software python software/tools/train_tiny_fixture.py"
        )

    TOKEN_IDS = [0, 0, 0]  # prefill tok + 2 teacher-forced decode toks
    res = cosim.run_cosim_sequence(token_ids=TOKEN_IDS)

    # Prefill must run clean.
    sp = res["summary_prefill"]
    assert sp.get("status") == "halted", f"RTL prefill did not halt: {sp}"
    assert sp.get("fault") is False, f"RTL prefill fault: {sp}"
    assert sp.get("forbidden_overlap_violation") is False, (
        f"RTL prefill forbidden overlap: {sp}"
    )
    assert not sp.get("timeout"), f"RTL prefill timed out: {sp}"

    # Non-vacuous prefill — must actually compare captured fragments.
    assert res["n_events_prefill"] >= 50, f"too few prefill events: {res}"
    assert res["n_rtl_captures_prefill"] == res["n_events_prefill"], (
        f"prefill RTL captures {res['n_rtl_captures_prefill']} "
        f"!= events {res['n_events_prefill']}"
    )

    # Freeze §4.5 bar: byte-match across all steps (prefill + all decode).
    # Check divergence before step-level assertions: a divergence causes early
    # return from run_cosim_sequence with fewer step_results than n_decode_steps.
    assert res["divergence"] is None, (
        "RTL-vs-golden FIRST DIVERGENCE on multi-step gen-2 bundle "
        f"(token_ids={TOKEN_IDS}):\n"
        + json.dumps(res["divergence"], indent=2, default=str)
    )

    # Each decode step ran clean and non-vacuous (divergence==None guarantees all ran).
    assert len(res["step_results"]) == len(TOKEN_IDS) - 1, (
        f"expected {len(TOKEN_IDS)-1} step results, got {len(res['step_results'])}"
    )
    for step_r in res["step_results"]:
        sd = step_r["summary"]
        assert sd.get("status") == "halted", (
            f"step {step_r['step']} did not halt: {sd}"
        )
        assert sd.get("fault") is False, f"step {step_r['step']} fault: {sd}"
        assert sd.get("forbidden_overlap_violation") is False, (
            f"step {step_r['step']} forbidden overlap: {sd}"
        )
        assert not sd.get("timeout"), f"step {step_r['step']} timed out: {sd}"
        assert step_r["n_events"] >= 50, (
            f"step {step_r['step']}: too few events: {step_r['n_events']}"
        )
        assert step_r["n_rtl_captures"] == step_r["n_events"], (
            f"step {step_r['step']}: captures {step_r['n_rtl_captures']} "
            f"!= events {step_r['n_events']}"
        )


# --------------------------------------------------------------------------
# Leg 5 — #109 logits-level conformance metric, validated on the tiny fixture
# --------------------------------------------------------------------------
@pytest.mark.rtl
def test_rtl_cosim_gen2_logits_metric_tiny():
    """#109 metric self-validation. The tiny fixture has NO fp16 overflow, so
    RTL↔golden logits must be perfectly in agreement: this test pins the
    *correctness of the metric implementation itself* before it is trusted on
    GPT-2 124M past the overflow boundary (the opt-in PYTEST_124M leg).

    Asserts: pre-overflow per-tensor byte-match still holds (divergence is
    None), AND argmax-agreement == 1.0, min cosine ≈ 1.0, ppl_delta == 0,
    zero non-finite logits on either rail.
    """
    cosim = _load_rtl_cosim()
    if not cosim.RTL_BINARY.exists():
        pytest.skip(
            f"hardware runner not built ({cosim.RTL_BINARY}); "
            "build: make -C rtl/verilator run_program_synth"
        )
    tool = _load_tool()
    if not tool.DEFAULT_FIXTURE.exists():
        pytest.skip(
            "tiny nanoGPT fixture not generated; run "
            "PYTHONPATH=software python software/tools/train_tiny_fixture.py"
        )
    torch = pytest.importorskip("torch")
    payload = torch.load(tool.DEFAULT_FIXTURE, map_location="cpu")

    # Real shakespeare-char tokens: 4-token sequence -> teacher-forced
    # inputs len 3 (1 prefill + 2 decode), 3 scored targets (~3 RTL runs).
    stoi = payload["stoi"]
    sample = payload["text"][100:104]
    token_ids = [int(stoi[c]) for c in sample]
    assert len(token_ids) == 4, f"need 4 tokens, got {token_ids}"

    res = cosim.run_cosim_sequence_logits(token_ids=token_ids, payload=payload)

    # Prefill must run clean.
    sp = res["summary_prefill"]
    assert sp.get("status") == "halted", f"RTL prefill did not halt: {sp}"
    assert sp.get("fault") is False, f"RTL prefill fault: {sp}"
    assert sp.get("forbidden_overlap_violation") is False, (
        f"RTL prefill forbidden overlap: {sp}"
    )
    assert not sp.get("timeout"), f"RTL prefill timed out: {sp}"
    assert res["n_rtl_captures_prefill"] == res["n_events_prefill"], res

    # Pre-overflow per-tensor byte-match must still hold on the tiny fixture.
    assert res["divergence"] is None, (
        "RTL-vs-golden per-tensor DIVERGENCE on tiny fixture "
        f"(token_ids={token_ids}):\n"
        + json.dumps(res["divergence"], indent=2, default=str)
    )

    # The logits metric must show perfect agreement (no overflow on tiny).
    m = res["logits"]
    assert m["n_steps"] == len(token_ids) - 1, m
    assert m["n_nonfinite_golden"] == 0 and m["n_nonfinite_rtl"] == 0, (
        f"unexpected non-finite logits on tiny fixture: {m}"
    )
    assert m["argmax_agree_rate"] == 1.0, f"argmax disagreement: {m}"
    assert m["min_cosine"] >= 1.0 - 1e-4, f"cosine below 1: {m}"
    assert m["ppl_delta"] == 0.0, f"ppl_delta != 0 (logits not bit-equal): {m}"
    assert m["max_abs_nll_delta"] == 0.0, f"per-token NLL delta != 0: {m}"


# --------------------------------------------------------------------------
# Leg 7 — real data: non-zero and trained weights through the same gate
# --------------------------------------------------------------------------
# Legs 3-5 run the default fixture, whose transformer weights are all zero
# (train_tiny_fixture weight_scale=0.0). Every QK^T score, MLP input and GELU
# output is zero there, so those legs establish sequencing, capture and KV
# threading, not arithmetic. The legs below put seeded non-zero weights, and
# weights trained in this session, through the identical comparison, and check
# first that the golden activations being compared are not zeros.
REAL_TOKEN_WINDOW = slice(100, 106)  # 6 text tokens: 1 prefill + 4 decode RTL runs
TRAINED_STEPS = 120                  # measured: loss 8.25 -> 0.46 in ~12-24 s on one thread


def _real_token_ids(payload):
    token_ids = [int(payload["stoi"][ch]) for ch in payload["text"][REAL_TOKEN_WINDOW]]
    assert len(token_ids) == REAL_TOKEN_WINDOW.stop - REAL_TOKEN_WINDOW.start, token_ids
    return token_ids


def _record_golden(cosim, monkeypatch):
    """Record what capture_golden_sequence hands the comparison, so the
    non-vacuity guard inspects exactly the tensors the RTL was compared with."""
    recorded = {}
    capture = cosim.capture_golden_sequence

    def recording_capture(**kwargs):
        recorded["prefill"], recorded["decode"], recorded["sequence"] = capture(**kwargs)
        return recorded["prefill"], recorded["decode"], recorded["sequence"]

    monkeypatch.setattr(cosim, "capture_golden_sequence", recording_capture)
    return recorded


def _vacuous_golden_nodes(golden_prefill, golden_decode, *, min_nonzero=0.9):
    """Describe every compared activation that carries (almost) no data.

    Per transformer block: the MLP input (fc1), the GELU output and every
    head's QK^T scores, in the prefill and in each decode step. A decode QK^T
    row is padded to the decode window; only the keys valid at that position
    (0..position) are scores, so only those columns are measured. Each head's
    attention distribution at the last position must also be non-uniform:
    all-zero scores give exactly uniform softmax rows.
    """
    problems = []
    blocks = sorted({name.split("_")[0] for name in golden_prefill if name.endswith("_fc1")})
    if not blocks:
        return ["no block*_fc1 node in the golden prefill trace"]
    steps = [("prefill", golden_prefill, 1)]
    steps += [(f"decode step {i}", tensors, i + 2) for i, tensors in enumerate(golden_decode)]
    for where, tensors, valid_keys in steps:
        for block in blocks:
            scores = sorted(name for name in tensors
                            if name.startswith(f"{block}_head") and name.endswith("_qkt"))
            if not scores:
                problems.append(f"{where}: no {block}_head*_qkt node in the golden trace")
            for node, columns in [(f"{block}_fc1", None), (f"{block}_gelu", None),
                                  *((name, valid_keys) for name in scores)]:
                if node not in tensors:
                    problems.append(f"{where}: {node} missing from the golden trace")
                    continue
                values = np.asarray(tensors[node])
                if columns is not None:
                    values = values[:, :columns]
                nonzero = np.count_nonzero(values) / max(values.size, 1)
                if nonzero < min_nonzero:
                    problems.append(f"{where}: {node} is only {nonzero:.0%} non-zero "
                                    f"over {values.size} compared values")
    if golden_decode:
        valid_keys = len(golden_decode) + 1
        for name in sorted(golden_decode[-1]):
            if name.endswith("_softmax"):
                row = np.asarray(golden_decode[-1][name])[0, :valid_keys]
                if np.ptp(row) == 0:
                    problems.append(f"last decode step: {name} is uniform over its "
                                    f"{valid_keys} keys (no score separates them)")
    return problems


def _assert_sequence_matches_golden(res, token_ids, sequence, label):
    """The assertions of legs 3-5, for one run_cosim_sequence_logits result."""
    def clean(summary, where):
        assert summary.get("status") == "halted", f"{label}: RTL {where} did not halt: {summary}"
        assert summary.get("fault") is False, f"{label}: RTL {where} fault: {summary}"
        assert summary.get("forbidden_overlap_violation") is False, (
            f"{label}: RTL {where} forbidden overlap: {summary}")
        assert not summary.get("timeout"), f"{label}: RTL {where} timed out: {summary}"

    clean(res["summary_prefill"], "prefill")
    assert res["n_events_prefill"] >= 50, f"{label}: too few prefill events: {res['n_events_prefill']}"
    assert res["n_rtl_captures_prefill"] == res["n_events_prefill"], (
        f"{label}: prefill RTL captures {res['n_rtl_captures_prefill']} "
        f"!= events {res['n_events_prefill']}")

    # Freeze §4.5 bar: every captured node, every step, within the §7 bands.
    assert res["divergence"] is None, (
        f"RTL-vs-golden FIRST DIVERGENCE with {label} (token_ids={token_ids}):\n"
        + json.dumps(res["divergence"], indent=2, default=str))

    decode_events = sum(len(events) for events in sequence.decode_manifest_local.values())
    assert decode_events >= 50, f"{label}: too few decode events: {decode_events}"
    assert len(res["step_results"]) == len(token_ids) - 2, (
        f"{label}: expected {len(token_ids) - 2} decode steps, got {len(res['step_results'])}")
    for step in res["step_results"]:
        clean(step["summary"], f"decode step {step['step']}")
        assert step["n_rtl_captures"] == decode_events, (
            f"{label}: decode step {step['step']} captures {step['n_rtl_captures']} "
            f"!= events {decode_events}")

    m = res["logits"]
    assert m["n_steps"] == len(token_ids) - 1, m
    assert m["n_nonfinite_golden"] == 0 and m["n_nonfinite_rtl"] == 0, (
        f"{label}: non-finite logits: {m}")
    assert m["argmax_agree_rate"] == 1.0, f"{label}: argmax disagreement: {m}"
    assert m["min_cosine"] >= 1.0 - 1e-4, f"{label}: cosine below 1: {m}"
    assert m["ppl_delta"] == 0.0, f"{label}: ppl_delta != 0 (logits not bit-equal): {m}"
    assert m["max_abs_nll_delta"] == 0.0, f"{label}: per-token NLL delta != 0: {m}"


def test_nonvacuity_guard_rejects_zero_weights_and_accepts_real_ones():
    """Negative control for the guard itself (golden only, no RTL): the default
    zero-weight fixture must be reported as vacuous on fc1, GELU, QK^T and the
    softmax, and the non-zero payload used by the next leg must not be."""
    cosim = _load_rtl_cosim()
    pytest.importorskip("torch")
    tool = _load_tool()

    def problems(weight_scale):
        payload = tool._make_checkpoint_payload(weight_scale=weight_scale)
        prefill, decode, _ = cosim.capture_golden_sequence(
            token_ids=_real_token_ids(payload)[:-1], payload=payload)
        return _vacuous_golden_nodes(prefill, decode)

    zero = problems(0.0)
    for expected in ("prefill: block0_fc1 is only 0% non-zero",
                     "prefill: block0_gelu is only 0% non-zero",
                     "prefill: block0_head0_qkt is only 0% non-zero",
                     "decode step 3: block1_fc1 is only 0% non-zero",
                     "decode step 3: block1_head3_qkt is only 0% non-zero",
                     "last decode step: block0_head0_softmax is uniform"):
        assert any(problem.startswith(expected) for problem in zero), (expected, zero)
    assert problems(0.2) == []
    assert _vacuous_golden_nodes({}, []) == ["no block*_fc1 node in the golden prefill trace"]


@pytest.mark.rtl
@pytest.mark.parametrize("weight_scale", [0.02, 0.2])
def test_rtl_cosim_nonzero_weights(weight_scale, monkeypatch):
    """RTL-vs-golden on seeded non-zero weights and real text tokens: every
    captured node of the prefill and of 4 teacher-forced decode steps within
    the freeze §7 bands, and bit-equal logits.

    Scope: the d128/l2 architecture with `weight_scale * randn` weights (seed
    1337), not a trained model. 0.02 is the usual initialisation scale and
    keeps attention nearly flat; 0.2 gives peaked attention and pre-activations
    reaching the GELU tails. Measured on this RTL: all nodes bit-exact except
    GELU, at most 1 ULP (0.02) and 3 ULP (0.2) against a band of 3. The 3-ULP
    cases sit at x in [-5.42, -5.29], where the golden model's float32
    `1 + tanh` leaves a -3-subnormal plateau and the RTL returns -0.
    """
    cosim = _load_rtl_cosim()
    if not cosim.RTL_BINARY.exists():
        pytest.skip(
            f"hardware runner not built ({cosim.RTL_BINARY}); "
            "build: make -C rtl/verilator run_program_synth"
        )
    pytest.importorskip("torch")
    payload = _load_tool()._make_checkpoint_payload(weight_scale=weight_scale)
    token_ids = _real_token_ids(payload)
    golden = _record_golden(cosim, monkeypatch)

    res = cosim.run_cosim_sequence_logits(token_ids=token_ids, payload=payload)

    assert len(golden["decode"]) == len(token_ids) - 2, golden.keys()
    vacuous = _vacuous_golden_nodes(golden["prefill"], golden["decode"])
    assert vacuous == [], "the compared golden activations carry no data:\n" + "\n".join(vacuous)
    _assert_sequence_matches_golden(res, token_ids, golden["sequence"],
                                    f"weight_scale={weight_scale}")


@pytest.fixture(scope="session")
def trained_d128(tmp_path_factory):
    """(payload, saved path, payload_sha256) of a d128/l2 model trained here.

    Trained once per session, on one thread so that a given machine and torch
    build reproduce the same weights. Training is not bit-reproducible across
    machines, so no hash of these weights is pinned anywhere; the checkpoint is
    written under pytest's temporary directory only, as the artifact to keep if
    the comparison fails.
    """
    torch = pytest.importorskip("torch")
    tool = _load_tool()
    threads, rng_state = torch.get_num_threads(), torch.random.get_rng_state()
    torch.set_num_threads(1)
    try:
        payload = tool._train_d128_payload(steps=TRAINED_STEPS)  # seeds the global RNG
    finally:
        torch.set_num_threads(threads)
        torch.random.set_rng_state(rng_state)
    tool.validate_trained_payload(payload)
    saved = tmp_path_factory.mktemp("trained_d128") / f"trained_d128_steps{TRAINED_STEPS}.pt"
    torch.save(payload, saved)
    return payload, saved, tool.payload_sha256(payload)


@pytest.mark.rtl
def test_rtl_cosim_trained_d128(trained_d128, monkeypatch):
    """RTL-vs-golden on trained weights: the same gate as the leg above, on a
    d128/l2 model trained in this session on the embedded Shakespeare excerpt.

    Scope: TRAINED_STEPS optimiser steps, not the 600 of the tracked author's
    record (measured here: train loss 8.25 -> 0.46, golden perplexity 3.3 on
    the scored tokens; the 600-step model was also checked once by hand and
    agrees). The weights differ in the last bits between machines, so a failure
    is reported with the payload hash and the saved checkpoint.
    """
    cosim = _load_rtl_cosim()
    if not cosim.RTL_BINARY.exists():
        pytest.skip(
            f"hardware runner not built ({cosim.RTL_BINARY}); "
            "build: make -C rtl/verilator run_program_synth"
        )
    payload, saved, digest = trained_d128
    label = f"trained d128 ({TRAINED_STEPS} steps, payload_sha256={digest}, saved at {saved})"

    # A trained model, not an initialisation: the loss fell at least fivefold.
    training = payload["training"]
    assert training["steps"] == TRAINED_STEPS, training
    assert 0.0 < training["final_train_loss"] < 0.2 * training["initial_train_loss"], training

    token_ids = _real_token_ids(payload)
    golden = _record_golden(cosim, monkeypatch)

    res = cosim.run_cosim_sequence_logits(token_ids=token_ids, payload=payload)

    assert len(golden["decode"]) == len(token_ids) - 2, golden.keys()
    vacuous = _vacuous_golden_nodes(golden["prefill"], golden["decode"])
    assert vacuous == [], f"{label}: the compared golden activations carry no data:\n" + "\n".join(vacuous)
    _assert_sequence_matches_golden(res, token_ids, golden["sequence"], label)
    # The compiled model still predicts the text: far better than the uniform
    # perplexity (= vocabulary size) of an untrained one.
    vocab_size = int(payload["model_args"]["vocab_size"])
    assert res["logits"]["ppl_golden"] < vocab_size / 2, (label, res["logits"])


# --------------------------------------------------------------------------
# Leg 6 — #109 GPT-2 124M logits-metric FIRST MEASUREMENT (opt-in, manual)
# --------------------------------------------------------------------------
GPT2_124M_FIXTURE = (
    REPO_ROOT / "software" / "tests" / "fixtures" / "generated"
    / "gpt2_converted_nanogpt.pt"
)


@pytest.mark.rtl
def test_rtl_cosim_gpt2_124m_logits_metric():
    """#109 first measurement on the REAL GPT-2 124M weight_only_int8_quarot
    bundle. OPT-IN / MANUAL (PYTEST_124M=1): ~5 min per RTL run; requires
    run_program_synth rebuilt with DRAM_SIZE>=1<<30 (a 16 MB runner FAULT_DRAM_OOBs
    on the ~392 MB 124M image).

    Discipline (freeze §5/§7): this test DOES NOT assert a guessed perplexity
    threshold. It records the first tensor divergence plus logits metrics.
    Both rails must produce finite logits; matching nonfinite outputs is not
    evidence of a valid language model, regardless of clean hardware status.
    """
    if os.environ.get("PYTEST_124M") != "1":
        pytest.skip("opt-in: set PYTEST_124M=1 (rebuild run_program_synth "
                    "DRAM_SIZE=1073741824 first; ~5 min/RTL run)")
    if not GPT2_124M_FIXTURE.exists():
        pytest.skip(f"GPT-2 124M checkpoint missing: {GPT2_124M_FIXTURE}")
    cosim = _load_rtl_cosim()
    if not cosim.RTL_BINARY.exists():
        pytest.skip(f"hardware runner not built ({cosim.RTL_BINARY})")
    torch = pytest.importorskip("torch")
    payload = torch.load(GPT2_124M_FIXTURE, map_location="cpu")

    # Minimal feasible teacher-forced sequence: 3 tokens -> 1 prefill + 1
    # decode (~10 min total). Tokens are arbitrary valid ids — the metric is
    # RTL-vs-golden agreement, not a representative language-quality corpus.
    token_ids = [464, 3290, 318]
    res = cosim.run_cosim_sequence_logits(
        token_ids=token_ids, payload=payload, exclude_nodes={"lm_head"},
    )

    sp = res["summary_prefill"]
    assert sp.get("status") == "halted", f"124M RTL prefill not clean: {sp}"
    assert sp.get("fault") is False, f"124M RTL fault: {sp}"
    assert sp.get("forbidden_overlap_violation") is False, sp
    assert not sp.get("timeout"), f"124M RTL timed out: {sp}"
    assert res["n_rtl_captures_prefill"] == res["n_events_prefill"], res

    m = res["logits"]
    assert m["n_steps"] == len(token_ids) - 1, m

    # Emit the FIRST MEASUREMENT (recorded for the freeze stub; NOT thresholded).
    boundary = res["divergence"]
    print("\n==== #109 GPT-2 124M FIRST MEASUREMENT ====")
    print("first per-tensor divergence (requires diagnosis, including numerical range):")
    print(json.dumps(boundary, indent=2, default=str))
    print("logits-level conformance metric:")
    print(json.dumps({k: v for k, v in m.items() if k != "per_step"},
                      indent=2, default=str))
    print("per-step:")
    print(json.dumps(m["per_step"], indent=2, default=str))
    print("==== paste into docs/isa_freeze_revision_109_stub.md §Measurement ====")
    assert m["quality_eligible"], f"non-finite full-model logits cannot pass a quality gate: {m}"
