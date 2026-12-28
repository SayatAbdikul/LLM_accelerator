#!/usr/bin/env python3
"""Mutation probe: seed small RTL bugs and report which verification gate catches each.

Purpose
-------
Keep the test suite honest.  Every entry of ``MUTATIONS`` is a small, realistic
RTL mistake (an off-by-one, a dropped tie-to-even, a missing busy term, ...).
The probe applies them ONE AT A TIME to a temporary copy of the sources, runs
the make targets ("gates") of ``rtl/verilator`` that are expected to notice,
and reports which gate went red.  A seeded bug that no gate catches is a hole
in the suite.  The checkout itself is never modified.

Usage (from the repository root; no PYTHONPATH needed, standard library only)
-----------------------------------------------------------------------------
    python software/tools/mutation_probe.py --list [--origin audit|new]
    python software/tools/mutation_probe.py --only fetch_inval --only mul_ovf
    python software/tools/mutation_probe.py --check-baseline --json probe.json
    python software/tools/mutation_probe.py --only sync_sfu --full      # CI matrix job

Exit status
-----------
    0   every selected mutation was caught by at least one gate
    1   at least one mutation SURVIVED (all of its gates built and stayed green)
    2   usage or infrastructure error: a pattern no longer applies, a gate named
        in the table is not a make target, a mutation broke the build instead of
        a test, a gate timed out, the baseline is red, ...  (takes precedence
        over 1: such a run is incomplete)
    130 / 143   interrupted (SIGINT / SIGTERM); the work tree is reverted first

What "caught" means
-------------------
Each gate runs in two phases.  Phase 1 builds the gate's binaries
(``make -jN build/<bench>/V...``); a failure there is reported as BUILD-BROKEN:
the mutation tripped the compiler or the linter, which says nothing about the
tests.  Phase 2 runs ``make <gate>`` with the binaries already up to date; only
a non-zero exit of THAT step counts as CAUGHT.  The gate structure (which
targets exist, what an aggregate such as ``verify-rtl`` expands to, which
binaries a gate needs) is read from make's own database (``make -pq``), never
guessed from names or exit codes.

A gate that fails for a reason unrelated to the mutation (missing Python
module, broken toolchain) also exits non-zero.  With ``--check-baseline`` every
gate that reports a catch is therefore run once more on the unmodified copy;
if it is red there too the run stops with exit status 2 and says so.  The same
is done for gates that could not be judged (build broken, timeout, error) when
nothing caught the mutation, so that a toolchain which rejects the unmodified
sources is not blamed on the mutation.  Use it whenever the environment is not
known to be green.  Gates that passed, or were never reached, are not re-run
(they cannot have produced a false result), so the cost is one extra build
per distinct catching gate.

Disk
----
One reused work tree, never one per mutation and never in parallel: copy the
sources once (no build outputs), then per mutation: apply -> build + run its
gates one at a time -> revert (byte-for-byte, verified) -> delete build/.
Binaries built from mutated sources are stale by construction, so nothing is
carried over between mutations; within a mutation a build directory is deleted
as soon as no remaining gate needs it, and Verilator's precompiled headers
(140 MB of each build directory) are deleted as soon as the binary is linked.
The peak size of the tree is printed at the end.  Expect about 175 MB while
one taccel_top binary is being built (140 MB for a multi-file standalone
bench, under 1 MB for test_decode / test_fetch_*), about 35 MB for every
binary kept for a later gate, and 20 MB for the source copy.  A gate that
needs several binaries (test_ln_quality: 2, test_sfu_vectors: 3) builds them
in parallel, so its peak is that multiple.

Adding a mutation
-----------------
Append a ``_mut(...)`` entry below.  ``old`` must occur exactly once in the file
(``software/tests/test_mutation_probe.py`` enforces this against the current
sources, so the table cannot silently rot) and the mutated design must still
build warning-free: a mutant that only breaks the build proves nothing.
``gates`` lists the cheapest make targets expected to catch it, cheapest first.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import posixpath
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]

# Directory (repo-relative) whose Makefile defines the gates.
MAKE_DIR = "rtl/verilator"
# Aggregate make target that names every native gate (used by --full).
FULL_TARGET = "verify-rtl"
# What the work tree is made of.  The native gates need only the two rtl/
# directories today (about 1.2 MB); software/ is copied as well (about 17 MB,
# mostly text fixtures) so that vector generators importing the Python golden
# model keep working from inside the copy.
COPY_ROOTS = ("rtl/common", "rtl/verilator", "software")
# Never copied, wherever they appear: build outputs and caches.
SKIP_DIR_NAMES = frozenset({"build", "__pycache__", ".git", ".pytest_cache",
                            ".mypy_cache", ".venv", "node_modules"})
MAX_COPY_FILE_BYTES = 64 << 20      # skip (with a warning) anything larger
MAX_COPY_TOTAL_BYTES = 512 << 20    # refuse to create a larger source copy
MARKER_NAME = ".mutation_probe_workdir"

PROG = "mutation_probe"

# Verdicts / gate statuses (lower case in JSON, upper case in the table).
CAUGHT, SURVIVED = "caught", "survived"
PASSED = "passed"
FAILED = "failed"               # a gate that is red on the UNMODIFIED sources (baseline only)
BUILD_BROKEN, GATE_MISSING, TIMEOUT, ERROR = "build-broken", "gate-missing", "timeout", "error"
APPLY_FAILED = "apply-failed"
NOT_RUN = "not-run"
INFRA_VERDICTS = (TIMEOUT, ERROR, BUILD_BROKEN, GATE_MISSING, APPLY_FAILED, NOT_RUN)


# ---------------------------------------------------------------------------
# Mutation table
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Edit:
    """One exact text replacement in one repo-relative file."""
    file: str
    old: str
    new: str


@dataclass(frozen=True)
class Mutation:
    name: str
    description: str            # one line: the real mistake this models
    edits: tuple[Edit, ...]     # usually one; two when a bug is copied into a sibling file
    gates: tuple[str, ...]      # cheapest make targets expected to catch it, in order
    origin: str = "audit"       # "audit": the 2026-12-28 hand audit; "new": added with this tool
    note: str = ""

    @property
    def files(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(e.file for e in self.edits))


SRC = "rtl/common/src/"


def _mut(name: str, description: str, file: str | None = None, old: str | None = None,
         new: str | None = None, *, gates: Sequence[str], edits: Sequence[tuple[str, str, str]] = (),
         origin: str = "audit", note: str = "") -> Mutation:
    all_edits = list(edits)
    if file is not None:
        assert old is not None and new is not None
        all_edits.insert(0, (file, old, new))
    return Mutation(name=name, description=description,
                    edits=tuple(Edit(f, o, n) for f, o, n in all_edits),
                    gates=tuple(gates), origin=origin, note=note)


# Gate order is by cost, cheapest first, because a mutation stops at its first
# red gate: a standalone module bench (test_fp32_*, test_fetch_*, test_decode,
# test_systolic_array_chained) builds in seconds; a gate on taccel_top needs a
# full-chip build (minutes, roughly 180 MB); test_ln_quality needs two of
# those and test_sfu_vectors three, so they come last.  To see whether a
# particular gate catches a mutation regardless of this order, use
# `--only NAME --gate TARGET`, or `--full` for every native gate.
MUTATIONS: list[Mutation] = [
    # ---- the 15 mutations of the 2026-12-28 audit -------------------------
    _mut("pe_zeroext",
         "PE accumulator zero-extends the signed 16-bit product instead of sign-extending it",
         SRC + "systolic/systolic_pe.sv",
         "acc <= $signed(acc) + $signed({{16{prod_s[15]}}, prod_s});",
         "acc <= $signed(acc) + $signed({16'h0, prod_s});",
         gates=("test_systolic_array_chained", "test_systolic_vectors", "test_systolic"),
         note="audit: caught by 8 native benches and the co-simulation"),
    _mut("mul_tie",
         "fp32 multiplier rounds ties down instead of to even (sticky term kept, LSB term dropped)",
         SRC + "fp32/fp32_mul.sv",
         "ru  = g & (st | sig[0]);",
         "ru  = g & st;",
         gates=("test_fp32_mul",),
         note="audit: survived every gate; test_fp32_mul was added to kill it"),
    _mut("mul_ovf",
         "fp32 multiplier overflows to infinity one exponent too late (255 treated as finite)",
         SRC + "fp32/fp32_mul.sv",
         "end else if (fexp >= 12'sd255) begin",
         "end else if (fexp >= 12'sd256) begin",
         gates=("test_fp32_mul", "test_fp32_gelu_p33"),
         note="audit: caught only by test_fp32_gelu_p33"),
    _mut("f16to32_sub",
         "fp16->fp32 conversion gives subnormal inputs an exponent that is one too small",
         SRC + "fp32/fp16_to_fp32.sv",
         "sub_exp32  = 8'd103 + {3'd0, msb_p[4:0]};",
         "sub_exp32  = 8'd102 + {3'd0, msb_p[4:0]};",
         gates=("test_fp16_to_fp32", "test_ln_quality"),
         note="audit: caught by test_ln_quality and the co-simulation"),
    _mut("f32to16_tie",
         "fp32->fp16 conversion rounds ties up instead of to even",
         SRC + "fp32/fp32_to_fp16.sv",
         "ru_n       = rb_n & (st_n | mant_h_n[0]);",
         "ru_n       = rb_n;",
         gates=("test_fp32_to_fp16", "test_sfu_synth"),
         note="audit: caught by test_sfu_synth, test_sfu_helper_synth, test_ln_quality"),
    _mut("quant_tie",
         "fp32->int8 quantizer rounds ties away from zero instead of to even",
         SRC + "fp32/fp32_quantize_i8.sv",
         "ru = rb & (st | abs_int[0]);",
         "ru = rb;",
         gates=("test_fp32_quantize_i8", "test_sfu_synth", "test_sfu_vectors"),
         note="audit: caught by test_sfu_synth, test_sfu_helper_synth, test_helpers_synth"),
    _mut("i32_trunc",
         "int32->fp32 conversion truncates instead of rounding to nearest even",
         SRC + "fp32/i32_to_fp32.sv",
         "ru    = g & (st | sig24[0]);",
         "ru    = 1'b0;",
         gates=("test_i32_to_fp32",),
         note="audit: survived every gate; test_i32_to_fp32 was added to kill it"),
    _mut("dma_ovf",
         "DMA never flags a DRAM effective address that overflows 56 bits",
         SRC + "dma_engine.sv",
         "dispatch_addr_overflow_q <= dispatch_dram_byte_addr_w[56];",
         "dispatch_addr_overflow_q <= 1'b0;",
         gates=("test_dma",),
         note="audit: caught by test_dma and test_dma_buffer"),
    _mut("sram_coll",
         "same-buffer DMA/systolic SRAM collision is never raised, so the access is dropped silently",
         SRC + "memory/sram_subsystem.sv",
         "assign s_collision = a_en && s_en && (a_buf == s_buf);",
         "assign s_collision = 1'b0;",
         gates=("test_dma",),
         note="audit: survived every gate; a collision test in test_dma was added to kill it"),
    _mut("fetch_inval",
         "fetch buffer serves a hit although the buffered instruction is being invalidated",
         SRC + "fetch_unit.sv",
         "assign buffer_hit_w = FETCH_BUFFER_ENABLE && buffer_valid_q && !invalidate &&",
         "assign buffer_hit_w = FETCH_BUFFER_ENABLE && buffer_valid_q &&",
         gates=("test_fetch_buffer",),
         note="audit: caught only by test_fetch_buffer"),
    _mut("softmax_row",
         "causal mask of the masked softmax ignores the row index (every row masked like row 0)",
         SRC + "sfu_g2_compute.svh",
         "$signed({2'b0, row_idx_q[14:0]});",
         "17'sd0;",
         gates=("test_sfu_synth", "test_sfu_vectors"),
         note="audit: caught by test_sfu_synth and test_sfu_helper_synth"),
    _mut("ln_eps",
         "LayerNorm epsilon is 1e-6 instead of 1e-5",
         SRC + "sfu_synth_datapath.svh",
         "localparam logic [31:0] C_LN_FP32_EPS = 32'h3727_C5AC;",
         "localparam logic [31:0] C_LN_FP32_EPS = 32'h358D_3F3F;",
         gates=("test_sfu_synth", "test_ln_quality", "test_sfu_vectors"),
         note="audit: caught by test_sfu_synth, test_sfu_helper_synth, test_ln_quality"),
    _mut("exp_shared",
         "exp polynomial has a wrong 1/6 coefficient in BOTH the combinational parent and its pipelined copy",
         gates=("test_fp32_exp_p18", "test_sfu_synth"),
         edits=[(SRC + "fp32/fp32_exp.sv",
                 "localparam logic [31:0] C_1_6    = 32'h3E2A_AAAB;",
                 "localparam logic [31:0] C_1_6    = 32'h3E25_8BF2;"),
                (SRC + "fp32/fp32_exp_p18.sv",
                 "localparam logic [31:0] C_1_6    = 32'h3E2A_AAAB;",
                 "localparam logic [31:0] C_1_6    = 32'h3E25_8BF2;")],
         note="audit: a pure parent-vs-pipeline equality check cannot see it; caught by test_sfu_synth "
              "then, and by the accuracy envelope added to test_fp32_exp_p18"),
    _mut("sync_sfu",
         "SYNC wait ignores sfu_busy, so SYNC(SFU) retires while the SFU is still running",
         SRC + "control_unit.sv",
         "assign sync_clear_q   = ((sync_mask_q & {sfu_busy, sys_busy, dma_busy}) == 3'b000);",
         "assign sync_clear_q   = ((sync_mask_q & {1'b0, sys_busy, dma_busy}) == 3'b000);",
         gates=("test_control", "test_sfu"),
         note="audit: caught by test_sfu, test_sfu_synth, test_sfu_helper_synth, test_ln_quality then. "
              "SURVIVED test_sfu on 2026-12-28: HALT now waits for every engine and every dispatch arm "
              "waits on sfu_busy itself, so 'op; SYNC; HALT' cannot see it. Observable only through an "
              "instruction that does not wait (SET_SCALE after 0x1F) or on the retire stream: "
              "test_control sync_waits_for_sfu"),
    _mut("sync_sys",
         "SYNC wait ignores sys_busy, so SYNC(systolic) retires while the MATMUL is still running",
         SRC + "control_unit.sv",
         "assign sync_clear_q   = ((sync_mask_q & {sfu_busy, sys_busy, dma_busy}) == 3'b000);",
         "assign sync_clear_q   = ((sync_mask_q & {sfu_busy, 1'b0, dma_busy}) == 3'b000);",
         gates=("test_dma",), origin="new",
         note="sibling of sync_sfu. Caught on its first run (2026-12-28) by test_dma "
              "port_no_collision_after_sync_load_vs_src2_read: the LOAD behind 'MATMUL; SYNC(010)' "
              "does not wait for the systolic by itself; with the early SYNC that case reports "
              "'control did not halt cleanly'"),
    _mut("sync_dma",
         "SYNC wait ignores dma_busy, so SYNC(DMA) retires while the LOAD or STORE is still running",
         SRC + "control_unit.sv",
         "assign sync_clear_q   = ((sync_mask_q & {sfu_busy, sys_busy, dma_busy}) == 3'b000);",
         "assign sync_clear_q   = ((sync_mask_q & {sfu_busy, sys_busy, 1'b0}) == 3'b000);",
         gates=("test_dma",), origin="new",
         note="sibling of sync_sfu. Caught on its first run (2026-12-28) by test_dma "
              "halt_idle_timing_store_sync, through its check that the DMA is idle before the HALT "
              "behind 'STORE; SYNC(001)' is issued. No other gate was tried, and no bench checks "
              "SYNC(DMA) on the retire stream as test_control sync_waits_for_sfu does for the SFU"),
    _mut("gelu_shared",
         "GELU has a wrong 0.044715 coefficient in BOTH the combinational parent and its pipelined copy",
         gates=("test_fp32_gelu_p33", "test_sfu_synth"),
         edits=[(SRC + "fp32/fp32_gelu_new.sv",
                 "localparam logic [31:0] C_044715    = 32'h3D37_2713;",
                 "localparam logic [31:0] C_044715    = 32'h3D4C_CCCD;"),
                (SRC + "fp32/fp32_gelu_p33.sv",
                 "localparam logic [31:0] C_044715    = 32'h3D37_2713;",
                 "localparam logic [31:0] C_044715    = 32'h3D4C_CCCD;")],
         note="audit: a pure parent-vs-pipeline equality check cannot see it; caught by test_sfu_synth "
              "then, and by the accuracy envelope added to test_fp32_gelu_p33"),

    # ---- added with the tool: areas the audit did not touch ---------------
    # The gates here are best guesses, not tuned; a survivor is a finding.
    _mut("ctl_matmul_busy",
         "MATMUL retry arm forgets the systolic's own busy flag, so a MATMUL issued while the mesh "
         "is running retires without being dispatched (the documented 2026-07-17 bug)",
         SRC + "control_unit.sv",
         "end else if (sys_busy || sfu_busy || helper_busy ||",
         "end else if (sfu_busy || helper_busy ||",
         gates=("test_systolic", "test_control"), origin="new",
         note="observable: two MATMULs without a SYNC between them -> the second is skipped "
              "(sys_dispatch stays low, PC advances); ACCUM keeps the first result. "
              "test_systolic matmul_back_to_back_without_sync (survived both gates before it existed)"),
    _mut("dec_store_badbuf",
         "STORE (0x08) is dropped from the M-type reserved-buffer check",
         SRC + "decode_unit.sv",
         "5'h07, 5'h08: begin",
         "5'h07: begin",
         gates=("test_decode", "test_control"), origin="new",
         note="observable: STORE with buf_id=3 no longer sets insn.illegal; the program faults "
              "later with SRAM_OOB from the DMA instead of BAD_BUF from control"),
    _mut("dec_attn_reserved",
         "CONFIG_ATTN reserved-field check is one bit short ([31:0] instead of [32:0])",
         SRC + "decode_unit.sv",
         "assign illegal_attn_reserved = (opcode_raw == 5'h14) && (|insn_data[32:0]);",
         "assign illegal_attn_reserved = (opcode_raw == 5'h14) && (|insn_data[31:0]);",
         gates=("test_decode", "test_control"), origin="new",
         note="observable: CONFIG_ATTN with only reserved bit 32 set is accepted instead of ILLEGAL_OP"),
    _mut("rf_addr_lo_clobber",
         "SET_ADDR_LO overwrites the whole 56-bit address register (clears the high half) "
         "instead of only bits [27:0]",
         SRC + "memory/register_file.sv",
         "addr_regs[addr_wsel][27:0]  <= addr_imm28;",
         "addr_regs[addr_wsel]        <= {28'h0, addr_imm28};",
         gates=("test_addr_raw_hazard", "test_control", "test_dma"), origin="new",
         note="observable only when SET_ADDR_HI precedes SET_ADDR_LO for the same register; "
              "LO-then-HI sequences still compose the right address"),
    _mut("dma_page_cross",
         "DMA burst length is no longer bounded by the distance to the next 4 KiB boundary",
         SRC + "dma_engine.sv",
         "page_beats = 16'd256 - {8'h0, address[11:4]};",
         "page_beats = 16'd256;",
         gates=("test_dma",), origin="new",
         note="observable on the AXI AR/AW channels (ARLEN/AWLEN of a transfer that starts off a "
              "page boundary); the bytes still arrive on a memory model that tolerates 4K crossings"),
    _mut("sys_rmw_lane",
         "copy-paste slip in the flags=1 ACCUM read-modify-write: lane 3 adds lane 2's old word",
         SRC + "systolic/systolic_controller.sv",
         "+ $signed(sram_a_rdata[127:96]);",
         "+ $signed(sram_a_rdata[95:64]);",
         gates=("test_systolic", "test_systolic_chained"), origin="new",
         note="observable: MATMUL with the accumulate flag whose previous ACCUM contents differ "
              "between columns 4k+2 and 4k+3"),
    _mut("helper_requant_tie",
         "helper INT32 x FP16 requantization rounds ties away from zero instead of to even",
         SRC + "blocking_helper_engine.sv",
         "if ((rem > half) || ((rem == half) && quot[0]))",
         "if (rem >= half)",
         gates=("test_helpers", "test_helpers_synth"), origin="new",
         note="observable: REQUANT / REQUANT_PC / SCALE_MUL results whose exact product is k+0.5 with k even"),
    _mut("helper_copy_len",
         "flat BUF_COPY runs one row too long (length compared after the increment was dropped)",
         SRC + "blocking_helper_engine.sv",
         "end else if (step_idx_q + 32'd1 >= {16'h0, b_length_q}) begin",
         "end else if (step_idx_q >= {16'h0, b_length_q}) begin",
         gates=("test_helpers",), origin="new",
         note="observable: the destination row just past the copied span is overwritten "
              "(or SRAM_OOB when the span ends on the last buffer row)"),
    _mut("sfu_maxabs_lane",
         "MAX_ABS_REDUCE folds only 7 of the 8 lanes of each chunk into the running maximum",
         SRC + "sfu_synth_datapath.svh",
         "for (int i = 0; i < 8; i = i + 1)\n      if (mar_cand[i] > m) m = mar_cand[i];",
         "for (int i = 0; i < 7; i = i + 1)\n      if (mar_cand[i] > m) m = mar_cand[i];",
         gates=("test_sfu_synth", "test_sfu_vectors"), origin="new",
         note="synthesizable (mode-1) path only; observable when the global max|x| sits in lane 7 "
              "(element index 8k+7) and nowhere else: test_sfu g2_max_abs_reduce_lane_7 "
              "(the std fixture's maximum is in lane 2, so test_sfu_synth missed it before)"),
    _mut("sfu_m_exact_plus1",
         "SFU treats m_exact as 0-based like tile_m and processes one row too many",
         SRC + "sfu_engine.sv",
         "? {3'h0, m_exact}",
         "? ({3'h0, m_exact} + 15'd1)",
         gates=("test_sfu_synth", "test_sfu_vectors"), origin="new",
         note="observable only with CONFIG_TILE m_exact != 0 (one extra destination row is written); "
              "test_sfu g2_m_exact_*_rows_vadd sets it since 2026-12-28; before that "
              "the hand-written SFU benches never set m_exact, the generated test_sfu_vectors cases do"),
    _mut("ctl_halt_busy",
         "HALT retires without waiting for the engines, so done rises while a STORE, MATMUL or SFU op "
         "is still running and a fault that op raises afterwards is never reported",
         SRC + "control_unit.sv",
         "OP_HALT: begin\n                if (dma_busy || sys_busy || helper_busy || sfu_busy) begin",
         "OP_HALT: begin\n                if (1'b0) begin",
         gates=("test_dma",), origin="new",
         note="the OP_HALT arm of S_ISSUE; test_dma's halt_waits_for_inflight_* cases issue HALT with "
              "no SYNC behind an engine that is still busy, and halt_waits_for_inflight_store is the "
              "first to fail (done asserted before the transfer finished)"),
    _mut("ctl_retired_code",
         "a retired generation-1 SFU opcode faults with FAULT_BAD_BUF (5) instead of "
         "FAULT_ILLEGAL_OP (1); only the reserved opcode 0x1C keeps the right code",
         SRC + "control_unit.sv",
         "if (retired_or_reserved_opcode(insn.opcode)) begin",
         "if (insn.opcode == 5'h1C) begin",
         gates=("test_control",), origin="new",
         note="this was the RTL's behaviour until 2026-12-28; test_control's "
              "retired_opcode_0x*_illegal_op cases issue each retired opcode with valid buffer ids "
              "and check the fault code, which no bench did before"),
    _mut("ctl_matmul_bufs",
         "MATMUL buffer check is gone: both operands in WBUF with more than one K tile (wrong "
         "product), an operand in ACCUM and a destination outside ACCUM are dispatched again, no fault",
         SRC + "control_unit.sv",
         "(insn.opcode == OP_MATMUL) && tile_valid &&",
         "1'b0 && (insn.opcode == OP_MATMUL) && tile_valid &&",
         gates=("test_sva_scenarios",), origin="new",
         note="the dispatch-time FAULT_UNSUPPORTED_OP check; test_sva_scenarios expects fault code 6 "
              "from wbuf_double and from every rejected row of its MATMUL operand-buffer matrix"),
    _mut("ctl_matmul_wbuf_k1",
         "MATMUL with both operands in WBUF is rejected for a single K tile as well, although that "
         "form executes correctly",
         SRC + "control_unit.sv",
         "(tile_k != 10'h0)));",
         "1'b1));",
         gates=("test_sva_scenarios", "test_systolic_vectors"), origin="new",
         note="the check must not be wider than the defect: mm:WWC:1:* must halt in test_sva_scenarios, "
              "and the wsrc12_* cases of test_systolic_vectors compare the product of that form"),
    _mut("sys_src1_abuf",
         "systolic controller reads src1 from ABUF whatever src1_buf says",
         SRC + "systolic/systolic_controller.sv",
         "src1_buf_q <= src1_buf;",
         "src1_buf_q <= 2'b00;",
         gates=("test_systolic_vectors",), origin="new",
         note="observable only by a MATMUL with src1 in WBUF: no hand-written bench compares the "
              "product of one, the wsrc1_* / wsrc12_* cases of test_systolic_vectors do"),
    _mut("dma_loadt_geom",
         "transposed LOAD geometry check is gone: a length that is not a whole number of stripes "
         "hangs or drops its last rows, and C > 64 overruns the stripe buffer, no fault",
         SRC + "dma_engine.sv",
         "end else if (is_transpose_q && t_geom_unsupported_w) begin",
         "end else if (1'b0) begin",
         gates=("test_sva_scenarios",), origin="new",
         note="the D_DISPATCH_CHECK branch that raises FAULT_UNSUPPORTED_OP; test_sva_scenarios "
              "expects fault code 6 (and no DRAM read) from loadt_short and the rejected loadt_* rows"),
    _mut("dma_loadt_cols",
         "transposed LOAD accepts C > 64 (cols_log2 > 2) when the length is whole stripes, and the "
         "16 x 64 stripe buffer aliases",
         SRC + "dma_engine.sv",
         "(cols_log2_q > T_MAX_COLS_LOG2) |",
         "1'b0 |",
         gates=("test_sva_scenarios",), origin="new",
         note="only the column-limit term of the geometry check; observable with cols_log2 = 3 or 4 "
              "and a whole-stripe length (loadt_c128_at, loadt_c128_2, loadt_c256_at)"),

    # ---- the as-synthesized SFU defects fixed on 2026-12-28 ---------------
    # The first two change nothing unless the build defines SFU_SYNTH_NO_DPI,
    # as synthesis does: only the NODPI_BUILDS binaries can see them. They
    # also fail if that define is ever dropped from those builds.
    _mut("sfu_dql_capture_guard",
         "the mode-1 INT32 capture of DEQUANT (0x17 / 0x1E) is inside `ifndef SFU_SYNTH_NO_DPI again, "
         "so the synthesized design never loads ACCUM and dequantizes zeros",
         SRC + "sfu_engine.sv",
         "                  if (SFU_SYNTH_MODE == 1)\n"
         "                    row_data_q[cap_base + lane] <= synth_lat_i2f[lane];\n"
         "`ifndef SFU_SYNTH_NO_DPI\n"
         "                  else\n",
         "`ifndef SFU_SYNTH_NO_DPI\n"
         "                  if (SFU_SYNTH_MODE == 1)\n"
         "                    row_data_q[cap_base + lane] <= synth_lat_i2f[lane];\n"
         "                  else\n",
         gates=("test_sfu_helper_synth",), origin="new",
         note="the defect as found: every simulation passed and the synthesized design was wrong, "
              "because no Verilator build defined SFU_SYNTH_NO_DPI"),
    _mut("sfu_scale_nodpi_raw",
         "with SFU_SYNTH_NO_DPI the scale registers are latched as raw FP16 bits, which QUANT and "
         "DEQUANT_SCALED then read as FP32",
         SRC + "sfu_engine.sv",
         "            scale0_q        <= synth_scale_h2f[0];\n"
         "            scale1_q        <= synth_scale_h2f[1];\n"
         "            scale2_q        <= synth_scale_h2f[2];\n"
         "            scale3_q        <= synth_scale_h2f[3];\n",
         "`ifndef SFU_SYNTH_NO_DPI\n"
         "            scale0_q        <= real_to_fp32_bits(fp16_to_real(scale0_data));\n"
         "            scale1_q        <= real_to_fp32_bits(fp16_to_real(scale1_data));\n"
         "            scale2_q        <= real_to_fp32_bits(fp16_to_real(scale2_data));\n"
         "            scale3_q        <= real_to_fp32_bits(fp16_to_real(scale3_data));\n"
         "`else\n"
         "            scale0_q        <= {16'h0, scale0_data};\n"
         "            scale1_q        <= {16'h0, scale1_data};\n"
         "            scale2_q        <= {16'h0, scale2_data};\n"
         "            scale3_q        <= {16'h0, scale3_data};\n"
         "`endif\n",
         gates=("test_sfu_helper_synth", "test_sfu_vectors"), origin="new",
         note="the exact pre-fix text. Without the define it is the old real-number decode, which "
              "also loses -0.0 and non-finite scales (test_sfu_vectors classes neg_zero_act, "
              "nonfinite_scale)"),
    _mut("sfu_dq_i32_trunc",
         "the DPI reference build converts the INT32 accumulator to FP32 by truncation instead of "
         "round-to-nearest-even",
         SRC + "sfu_engine.sv",
         "                row_data_q[base_idx + lane] <=\n"
         "                    real_to_fp32_bits(sfu_fp32_round(real'(get_i32(sram_b_rdata, lane))));\n",
         "                row_data_q[base_idx + lane] <=\n"
         "                    real_to_fp32_bits(real'(get_i32(sram_b_rdata, lane)));\n",
         gates=("test_sfu_vectors",), origin="new",
         note="mode-0 site only (F_G2_S1_LATCH); the mode-1 site converts through i32_to_fp32, whose "
              "rounding is the i32_trunc entry. Visible only for |acc| >= 2^24 (classes i32_inexact)"),
    _mut("sfu_portb_overread",
         "DEQUANT (0x17) bounds its scale-table read by the LayerNorm row count again and issues one "
         "unused Port-B read a chunk past the table",
         SRC + "sfu_engine.sv",
         "        sram_b_en  = ((opcode_q == OP_LAYERNORM_FP32) ||\n"
         "                      (opcode_q == OP_DEQUANT_ACCUM_FP32_SCALED)) ?\n"
         "                     (read_idx_q < {1'b0, ln_param_rows_q[11:0]}) :\n"
         "                     (read_idx_q < {2'h0, g2_rows_q[10:0]});\n",
         "        sram_b_en  = (opcode_q == OP_VADD_FP32) ?\n"
         "                     (read_idx_q < {2'h0, g2_rows_q[10:0]}) :\n"
         "                     (read_idx_q < {1'b0, ln_param_rows_q[11:0]});\n",
         gates=("test_sfu_vectors",), origin="new",
         note="the data is never captured, so no result changes: only the assertion "
              "a_sram_b_oob_faults sees it, and only when the table ends on the last WBUF row"),
]


# ---------------------------------------------------------------------------
# Errors, signals
# ---------------------------------------------------------------------------
class ProbeError(Exception):
    """Usage or infrastructure problem: exit status 2."""


class PatternError(ProbeError):
    """A mutation's `old` text does not occur exactly once."""


class Interrupted(BaseException):
    def __init__(self, signum: int):
        super().__init__(signum)
        self.signum = signum


class SignalGuard:
    """Turn SIGINT/SIGTERM/SIGHUP into Interrupted, but only while waiting for a child.

    Everything else the probe does (apply, revert, delete build directories) is
    short and must never be cut in half, so a signal arriving there is latched
    and raised at the next wait.  After the first Interrupted nothing is raised
    again: the cleanup path always runs to completion.
    """

    SIGNALS = (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)

    def __init__(self) -> None:
        self._saved: dict[int, object] = {}
        self._open = False
        self._fired = False
        self.pending: int | None = None

    def install(self) -> None:
        for sig in self.SIGNALS:
            try:
                self._saved[sig] = signal.signal(sig, self._handler)
            except ValueError:          # not the main thread: leave signals alone
                break

    def restore(self) -> None:
        for sig, handler in self._saved.items():
            signal.signal(sig, handler)  # type: ignore[arg-type]
        self._saved.clear()

    def _handler(self, signum: int, _frame: object) -> None:
        if self._open and not self._fired:
            self._open = False
            self._fired = True
            raise Interrupted(signum)
        if self.pending is None:
            self.pending = signum

    def open(self) -> None:
        """Start of an interruptible wait; raises at once if a signal is already latched."""
        self._open = True
        self.check()

    def close(self) -> None:
        self._open = False

    def check(self) -> None:
        if self.pending is not None and not self._fired:
            self._open = False
            self._fired = True
            raise Interrupted(self.pending)


def log(msg: str) -> None:
    print(f"[{PROG}] {msg}", file=sys.stderr, flush=True)


# ---------------------------------------------------------------------------
# Applying / reverting a mutation
# ---------------------------------------------------------------------------
def _check_rel(file: str) -> None:
    parts = file.split("/")
    if file.startswith("/") or ".." in parts or "" in parts:
        raise ProbeError(f"mutation file must be a clean repo-relative path: {file!r}")


def mutated_contents(root: Path, mutation: Mutation) -> tuple[dict[str, bytes], dict[str, bytes]]:
    """Return ({file: original bytes}, {file: mutated bytes}) without writing anything.

    Raises PatternError unless every edit's `old` occurs exactly once in its
    file.  Sources drift; a mutation that no longer applies must fail loudly
    and can therefore never be reported as caught.
    """
    originals: dict[str, bytes] = {}
    current: dict[str, bytes] = {}
    for edit in mutation.edits:
        _check_rel(edit.file)
        if edit.file not in current:
            path = root / edit.file
            try:
                data = path.read_bytes()
            except OSError as exc:
                raise PatternError(f"{mutation.name}: cannot read {edit.file}: {exc.strerror}") from exc
            originals[edit.file] = current[edit.file] = data
        old, new = edit.old.encode("utf-8"), edit.new.encode("utf-8")
        if not old or old == new:
            raise PatternError(f"{mutation.name}: {edit.file}: `old` is empty or equal to `new`")
        count = current[edit.file].count(old)
        if count != 1:
            raise PatternError(
                f"{mutation.name}: {edit.file}: expected exactly 1 occurrence of the `old` text, "
                f"found {count}: {edit.old!r}")
        current[edit.file] = current[edit.file].replace(old, new)
    return originals, current


def apply_mutation(root: Path, mutation: Mutation) -> dict[str, bytes]:
    """Apply `mutation` below `root`; return the original bytes of every touched file."""
    originals, mutated = mutated_contents(root, mutation)
    for file, data in mutated.items():
        (root / file).write_bytes(data)
    return originals


def revert_mutation(root: Path, originals: dict[str, bytes]) -> None:
    """Write the original bytes back (fresh mtime) and verify them byte-for-byte."""
    bad = []
    for file, data in originals.items():
        path = root / file
        path.write_bytes(data)
        if path.read_bytes() != data:
            bad.append(file)
    if bad:
        raise ProbeError("revert verification failed for: " + ", ".join(bad))


def validate_table(table: Sequence[Mutation]) -> None:
    seen: set[str] = set()
    for m in table:
        if not re.fullmatch(r"[A-Za-z0-9_]+", m.name):
            raise ProbeError(f"bad mutation name {m.name!r}")
        if m.name in seen:
            raise ProbeError(f"duplicate mutation name {m.name!r}")
        seen.add(m.name)
        if not m.edits or not m.gates:
            raise ProbeError(f"{m.name}: needs at least one edit and one gate")
        for e in m.edits:
            _check_rel(e.file)


# ---------------------------------------------------------------------------
# Source copy
# ---------------------------------------------------------------------------
def _git_file_list(repo: Path, roots: Sequence[str]) -> list[str] | None:
    """Tracked + untracked-but-not-ignored files, or None when git cannot tell."""
    if not (repo / ".git").exists() or shutil.which("git") is None:
        return None
    try:
        out = subprocess.run(
            ["git", "-C", str(repo), "ls-files", "-z", "--cached", "--others",
             "--exclude-standard", "--", *roots],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        return None
    return sorted({os.fsdecode(p) for p in out.split(b"\0") if p})


def _walk_file_list(repo: Path, roots: Sequence[str]) -> list[str]:
    files = []
    for root in roots:
        for dirpath, dirnames, filenames in os.walk(repo / root):
            dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIR_NAMES)
            for name in sorted(filenames):
                files.append(os.path.relpath(os.path.join(dirpath, name), repo).replace(os.sep, "/"))
    return files


def copy_sources(repo: Path, work: Path, roots: Sequence[str] = COPY_ROOTS) -> dict[str, str]:
    """Copy the source files below `roots` into `work`; return {relative path: sha256}.

    The working-tree bytes are copied (not HEAD), selected like ``git
    ls-files --cached --others --exclude-standard`` so that uncommitted benches
    are included and ignored build outputs are not; without git a filtered walk
    is used.  ``build`` and cache directories are dropped in both cases.
    """
    present = [r for r in roots if (repo / r).is_dir()]
    if MAKE_DIR not in present:
        raise ProbeError(f"{repo}: no {MAKE_DIR} directory; is this the repository root?")
    files = _git_file_list(repo, present)
    if files is None:
        files = _walk_file_list(repo, present)
    manifest: dict[str, str] = {}
    total = 0
    for rel in files:
        if SKIP_DIR_NAMES.intersection(rel.split("/")[:-1]):
            continue
        src = repo / rel
        if src.is_symlink() or not src.is_file():   # deleted in the working tree, sockets, links
            continue
        size = src.stat().st_size
        if size > MAX_COPY_FILE_BYTES:
            log(f"warning: not copying {rel} ({size >> 20} MB is over the per-file limit)")
            continue
        total += size
        if total > MAX_COPY_TOTAL_BYTES:
            raise ProbeError(f"source copy would exceed {MAX_COPY_TOTAL_BYTES >> 20} MB; "
                             f"something under {', '.join(present)} is not a source file")
        data = src.read_bytes()
        dst = work / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(data)
        shutil.copymode(src, dst)
        manifest[rel] = hashlib.sha256(data).hexdigest()
    if not manifest:
        raise ProbeError(f"nothing to copy from {repo}")
    return manifest


def verify_manifest(work: Path, manifest: dict[str, str]) -> list[str]:
    """Return the copied source files whose bytes no longer match the copy-time hash."""
    changed = []
    for rel, digest in manifest.items():
        try:
            if hashlib.sha256((work / rel).read_bytes()).hexdigest() != digest:
                changed.append(rel)
        except OSError:
            changed.append(rel)
    return changed


def tree_bytes(path: Path) -> int:
    """Disk usage of a tree, like `du -s` (allocated blocks, links not followed)."""
    total = 0
    stack = [str(path)]
    while stack:
        current = stack.pop()
        try:
            with os.scandir(current) as it:
                for entry in it:
                    try:
                        st = entry.stat(follow_symlinks=False)
                    except OSError:
                        continue
                    total += getattr(st, "st_blocks", 0) * 512 or st.st_size
                    if entry.is_dir(follow_symlinks=False):
                        stack.append(entry.path)
        except OSError:
            continue
    return total


# ---------------------------------------------------------------------------
# make database
# ---------------------------------------------------------------------------
@dataclass
class MakeTarget:
    name: str
    prereqs: tuple[str, ...] = ()
    phony: bool = False
    has_recipe: bool = False
    is_target: bool = True


class MakeDB:
    """The rules of one Makefile as GNU make itself resolved them (`make -pq`)."""

    def __init__(self, targets: dict[str, MakeTarget], build_dir: str = "build") -> None:
        self.targets = targets
        self.build_dir = build_dir.rstrip("/") or "build"

    @classmethod
    def parse(cls, text: str) -> "MakeDB":
        targets: dict[str, MakeTarget] = {}
        build_dir = "build"
        in_files = False
        not_target = False
        current: MakeTarget | None = None
        for line in text.splitlines():
            if not in_files:
                if line.startswith("# Files"):
                    in_files = True
                else:
                    m = re.match(r"BUILD_DIR\s*:?:?=\s*(\S+)\s*$", line)
                    if m:
                        build_dir = m.group(1)
                continue
            if line.startswith("# files hash-table stats") or line.startswith("# VPATH Search Paths"):
                break
            if not line.strip():
                current, not_target = None, False
                continue
            if line.startswith("\t"):
                continue                                    # recipe text
            if line.startswith("#"):
                if line.strip() == "# Not a target:":
                    not_target = True
                elif current is not None:
                    if "Phony target" in line:
                        current.phony = True
                    elif "recipe to execute" in line or "commands to execute" in line:
                        current.has_recipe = True
                continue
            m = re.match(r"([^:=#\s][^:=]*?)\s*::?(?!=)\s*(.*)$", line)
            if not m:
                continue
            name, rest = m.group(1), m.group(2)
            if re.match(r"[A-Za-z_][A-Za-z0-9_.]*\s*(?:[:+?!]|::)?=", rest):
                continue                                    # target-specific variable
            prereqs = tuple(p for p in rest.split() if p != "|")
            existing = targets.get(name)
            if existing is not None and not not_target:     # double-colon / repeated entry
                existing.prereqs = tuple(dict.fromkeys(existing.prereqs + prereqs))
                existing.is_target = True
                current = existing
            else:
                current = MakeTarget(name=name, prereqs=prereqs, is_target=not not_target)
                targets[name] = current
        if not in_files:
            raise ProbeError("could not find the '# Files' section in the output of make -p")
        return cls(targets, build_dir)

    # -- classification ----------------------------------------------------
    def _in_build_dir(self, name: str) -> bool:
        return posixpath.normpath(name).startswith(self.build_dir + "/")

    def kind(self, name: str) -> str:
        """'gate' (something to run), 'artifact' (a file make builds under build/) or 'source'."""
        t = self.targets.get(name)
        if t is None or not t.is_target or (name.startswith(".") and "/" not in name):
            return "source"
        if t.phony:
            return "gate"
        if t.has_recipe:
            return "artifact" if self._in_build_dir(name) else "gate"
        return "source"

    def is_gate(self, name: str) -> bool:
        return self.kind(name) == "gate"

    def leaves(self, name: str, _seen: frozenset[str] = frozenset()) -> list[str]:
        """Expand an aggregate (a gate with gate prerequisites) into the gates that do the work."""
        if name in _seen:
            return []
        target = self.targets[name]
        subs = [p for p in target.prereqs if self.is_gate(p)]
        if not subs:
            return [name]
        out: list[str] = []
        for sub in subs:
            for leaf in self.leaves(sub, _seen | {name}):
                if leaf not in out:
                    out.append(leaf)
        if target.has_recipe and self.artifacts(name):
            out.append(name)            # runs a binary of its own besides its sub-gates
        return out

    def closure(self, name: str) -> set[str]:
        """Every transitive prerequisite name of `name` (not including itself)."""
        seen: set[str] = set()
        stack = list(self.targets[name].prereqs) if name in self.targets else []
        while stack:
            p = stack.pop()
            if p in seen:
                continue
            seen.add(p)
            t = self.targets.get(p)
            if t is not None:
                stack.extend(t.prereqs)
        return seen

    def artifacts(self, gate: str) -> list[str]:
        """Build products the gate needs, as make goals (direct prerequisites only)."""
        return [p for p in self.targets[gate].prereqs if self.kind(p) == "artifact"]

    def build_entries(self, gate: str) -> set[str]:
        """Top-level names under build/ that the gate's build products live in."""
        entries = set()
        for p in self.closure(gate):
            if self.kind(p) == "artifact":
                entries.add(posixpath.normpath(p)[len(self.build_dir) + 1:].split("/")[0])
        return entries

    def missing_sources(self, gate: str, make_dir: Path) -> list[str]:
        """Source prerequisites of the gate that make has no rule for and that do not exist."""
        out = []
        for p in sorted(self.closure(gate)):
            t = self.targets.get(p)
            if (t is None or not t.is_target) and not self._in_build_dir(p) \
                    and not (make_dir / p).exists():
                out.append(p)
        return out

    def source_files(self, gate: str, make_dir: str = MAKE_DIR) -> set[str]:
        """Repo-relative paths of every prerequisite of the gate."""
        return {posixpath.normpath(posixpath.join(make_dir, p)) for p in self.closure(gate)}


def order_for_disk(db: MakeDB, gates: Sequence[str]) -> list[str]:
    """Stable reorder: run a gate right after the last gate that built all of its binaries.

    Without it `--full` keeps the binaries of an early gate alive across many
    unrelated builds just because a late gate (test_ln_quality) reuses them.
    """
    pending = list(gates)
    out: list[str] = []
    built: set[str] = set()
    while pending:
        gate = pending.pop(0)
        out.append(gate)
        built |= db.build_entries(gate)
        for later in list(pending):
            entries = db.build_entries(later)
            if entries and entries <= built:
                pending.remove(later)
                out.append(later)
    return out


# ---------------------------------------------------------------------------
# Running make
# ---------------------------------------------------------------------------
@dataclass
class GateResult:
    gate: str
    status: str     # passed | caught | build-broken | gate-missing | timeout | error | failed (baseline)
    detail: str = ""
    returncode: int | None = None
    build_seconds: float = 0.0
    run_seconds: float = 0.0
    sees_mutated_files: bool | None = None
    baseline: str | None = None       # status of the same gate on the unmodified copy, if checked
    log_tail: str = ""

    @property
    def seconds(self) -> float:
        return self.build_seconds + self.run_seconds

    def as_json(self) -> dict:
        return {"gate": self.gate, "status": self.status, "detail": self.detail,
                "returncode": self.returncode,
                "build_seconds": round(self.build_seconds, 2),
                "run_seconds": round(self.run_seconds, 2),
                "sees_mutated_files": self.sees_mutated_files,
                "baseline": self.baseline,
                "log_tail": self.log_tail}


@dataclass
class MutationResult:
    mutation: Mutation
    gates_planned: list[str] = field(default_factory=list)
    gates: list[GateResult] = field(default_factory=list)
    verdict: str = NOT_RUN
    detail: str = ""
    seconds: float = 0.0

    @property
    def caught_by(self) -> list[str]:
        # A gate that is red on the unmodified sources too has caught nothing: it keeps its
        # raw status in `gates`, but it is not named as the catcher (table and JSON).
        return [g.gate for g in self.gates if g.status == CAUGHT and g.baseline in (None, PASSED)]

    def as_json(self) -> dict:
        m = self.mutation
        return {"name": m.name, "origin": m.origin, "description": m.description,
                "files": list(m.files), "note": m.note,
                "gates_listed": list(m.gates), "gates_planned": self.gates_planned,
                "gates": [g.as_json() for g in self.gates],
                "caught_by": self.caught_by, "verdict": self.verdict,
                "detail": self.detail, "seconds": round(self.seconds, 2)}


def verdict_of(results: Sequence[GateResult]) -> str:
    statuses = [r.status for r in results]
    if CAUGHT in statuses:
        return CAUGHT
    for bad in (TIMEOUT, ERROR, BUILD_BROKEN, GATE_MISSING):
        if bad in statuses:
            return bad
    if statuses and all(s == PASSED for s in statuses):
        return SURVIVED
    return ERROR


def _kill_group(proc: subprocess.Popen) -> None:
    for sig, grace in ((signal.SIGTERM, 5.0), (signal.SIGKILL, 5.0)):
        try:
            os.killpg(proc.pid, sig)
        except (ProcessLookupError, PermissionError):
            pass
        try:
            proc.wait(timeout=grace)
            return
        except subprocess.TimeoutExpired:
            continue


def _tail(path: Path, lines: int = 12, max_bytes: int = 8192) -> str:
    try:
        with open(path, "rb") as fh:
            fh.seek(0, os.SEEK_END)
            size = fh.tell()
            fh.seek(max(0, size - max_bytes))
            text = fh.read().decode("utf-8", errors="replace")
    except OSError:
        return ""
    return "\n".join(text.splitlines()[-lines:])


def make_env() -> dict[str, str]:
    env = dict(os.environ)
    for var in ("MAKEFLAGS", "MFLAGS", "MAKELEVEL", "MAKE_TERMOUT", "MAKE_TERMERR", "GNUMAKEFLAGS"):
        env.pop(var, None)              # we may ourselves have been started by make
    env["LC_ALL"] = env["LANG"] = "C"   # make's own messages are parsed
    return env


def load_make_db(make_dir: Path, overrides: Sequence[str] = (), env: dict[str, str] | None = None) -> MakeDB:
    """Read the rule database of `make_dir`/Makefile without building or running anything."""
    if shutil.which("make") is None:
        raise ProbeError("GNU make is not on PATH")
    # -q with an existing, rule-less goal: nothing is built, no recipe is run.
    proc = subprocess.run(["make", "-C", str(make_dir), "-pq", "Makefile", *overrides],
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                          env=env if env is not None else make_env(), stdin=subprocess.DEVNULL)
    text = proc.stdout.decode("utf-8", errors="replace")
    if proc.returncode not in (0, 1) or "# Files" not in text:
        err = proc.stderr.decode("utf-8", errors="replace").strip()
        raise ProbeError(f"cannot read the make database of {make_dir}/Makefile "
                         f"(rc={proc.returncode}): {err[-500:]}")
    return MakeDB.parse(text)


class Runner:
    """Owns the work tree: runs gates in it and keeps its build directory small."""

    def __init__(self, work: Path, guard: SignalGuard, *, jobs: int, python: str,
                 verilator: str | None, build_timeout: float, run_timeout: float,
                 log_dir: Path, max_work_bytes: int) -> None:
        self.work = work
        self.make_dir = work / MAKE_DIR
        self.guard = guard
        self.jobs = jobs
        self.build_timeout = build_timeout
        self.run_timeout = run_timeout
        self.log_dir = log_dir
        self.max_work_bytes = max_work_bytes
        self.overrides = [f"PYTHON={python}"] + ([f"VERILATOR={verilator}"] if verilator else [])
        self.env = make_env()
        self.db = load_make_db(self.make_dir, self.overrides, self.env)
        self.source_bytes = tree_bytes(work)
        self.peak_bytes = self.source_bytes

    # -- make --------------------------------------------------------------
    def _make_argv(self, *args: str) -> list[str]:
        return ["make", "-C", str(self.make_dir), *args, *self.overrides]

    def _run(self, argv: list[str], log_path: Path, timeout: float, title: str) -> tuple[int | None, float]:
        """Run one command with its whole process group; returns (rc or None on timeout, seconds)."""
        log_path.parent.mkdir(parents=True, exist_ok=True)
        start = time.monotonic()
        with open(log_path, "ab") as fh:
            fh.write(f"\n===== {title}: {' '.join(argv)}\n".encode())
            fh.flush()
            proc = subprocess.Popen(argv, stdout=fh, stderr=subprocess.STDOUT,
                                    stdin=subprocess.DEVNULL, env=self.env, start_new_session=True)
            try:
                self.guard.open()       # signals interrupt only this wait
                rc: int | None = proc.wait(timeout=timeout)
                self.guard.close()
            except subprocess.TimeoutExpired:
                self.guard.close()
                _kill_group(proc)
                fh.write(f"\n===== {title}: TIMEOUT after {timeout:.0f} s, process group killed\n".encode())
                rc = None
            except BaseException:
                self.guard.close()
                _kill_group(proc)
                raise
        return rc, time.monotonic() - start

    # -- build directory ---------------------------------------------------
    @property
    def build_path(self) -> Path:
        return self.make_dir / self.db.build_dir

    def sample_peak(self) -> None:
        size = tree_bytes(self.work)
        self.peak_bytes = max(self.peak_bytes, size)
        if self.max_work_bytes and size > self.max_work_bytes:
            raise ProbeError(f"work tree grew to {size >> 20} MB, over --max-work-mb "
                             f"{self.max_work_bytes >> 20}; stopping")

    def prune_build(self, keep: Iterable[str] = ()) -> None:
        """Delete everything under build/ except the top-level entries in `keep`."""
        keep = set(keep)
        if not self.build_path.is_dir():
            return
        for entry in list(os.scandir(self.build_path)):
            if entry.name in keep:
                continue
            if entry.is_dir(follow_symlinks=False):
                shutil.rmtree(entry.path, ignore_errors=True)
            else:
                with contextlib.suppress(OSError):
                    os.unlink(entry.path)

    def remove_build_entries(self, entries: Iterable[str]) -> None:
        for name in entries:
            shutil.rmtree(self.build_path / name, ignore_errors=True)

    def trim_build(self, entries: Iterable[str]) -> None:
        """Drop what a finished build no longer needs to RUN: Verilator's precompiled headers.

        They are about 140 MB of a 175 MB build directory.  The binary stays
        up to date as far as the Makefile is concerned (its rule depends on
        the sources only), so a later gate that shares it does not rebuild.
        """
        for name in entries:
            for dirpath, _dirnames, filenames in os.walk(self.build_path / name):
                for filename in filenames:
                    if filename.endswith(".gch"):
                        with contextlib.suppress(OSError):
                            os.unlink(os.path.join(dirpath, filename))

    # -- one gate ----------------------------------------------------------
    def run_gate(self, gate: str, label: str, mutated_files: Sequence[str] = ()) -> GateResult:
        """Build the gate's binaries, then run it.  `gate` must be a leaf gate of the database."""
        db = self.db
        result = GateResult(gate=gate, status=ERROR)
        log_path = self.log_dir / label / f"{gate}.log"
        if mutated_files:
            sources = db.source_files(gate)
            result.sees_mutated_files = any(f in sources for f in mutated_files)
        artifacts = db.artifacts(gate)
        absent = db.missing_sources(gate, self.make_dir)
        if absent:
            # make would fail with "No rule to make target"; that is a hole in
            # the source copy, not a test noticing the mutation.
            result.detail = "prerequisite(s) missing from the work tree: " + ", ".join(absent[:4])
            return result
        try:
            if artifacts:
                rc, result.build_seconds = self._run(
                    self._make_argv(f"-j{self.jobs}", *artifacts), log_path, self.build_timeout, "build")
                self.sample_peak()
                if rc != 0:
                    # Never leave a half-built directory behind: a partially
                    # linked binary can look up to date to a later gate.
                    self.remove_build_entries(db.build_entries(gate))
                    if rc is None:
                        result.status = TIMEOUT
                        result.detail = f"build exceeded {self.build_timeout:.0f} s"
                    else:
                        result.status, result.returncode = BUILD_BROKEN, rc
                        result.detail = "building the gate's binaries failed"
                    return result
                self.trim_build(db.build_entries(gate))
                # Checked after the trim: this is the tree the gate is about to run in.
                rc, _ = self._run(self._make_argv("-q", *artifacts), log_path, 120, "up-to-date check")
                if rc != 0:
                    result.status = ERROR
                    result.detail = "binaries are not up to date right after a successful build"
                    return result
            rc, result.run_seconds = self._run(self._make_argv(gate), log_path, self.run_timeout, "run")
            self.sample_peak()
            if rc is None:
                result.status = TIMEOUT
                result.detail = f"run exceeded {self.run_timeout:.0f} s"
            elif rc == 0:
                result.status, result.returncode = PASSED, 0
            else:
                result.status, result.returncode = CAUGHT, rc
            return result
        finally:
            result.log_tail = _tail(log_path)

    def run_gates(self, gates: Sequence[str], label: str, *, mutated_files: Sequence[str] = (),
                  stop_at_first_red: bool, baseline: bool = False) -> list[GateResult]:
        """Run leaf gates in order, deleting each build directory once no later gate needs it."""
        results: list[GateResult] = []
        for index, gate in enumerate(gates):
            if not self.db.is_gate(gate):
                results.append(GateResult(gate=gate, status=GATE_MISSING,
                                          detail=f"not a make target of {MAKE_DIR}/Makefile"))
                log(f"    {gate}: not a make target -> {GATE_MISSING}")
                continue
            try:
                r = self.run_gate(gate, label, mutated_files)
            finally:
                later: set[str] = set()
                for g in gates[index + 1:]:
                    if self.db.is_gate(g):
                        later |= self.db.build_entries(g)
                self.prune_build(keep=later)
            if baseline and r.status == CAUGHT:
                r.status = FAILED           # nothing was seeded, so nothing was caught
            results.append(r)
            blind = "" if r.sees_mutated_files in (None, True) else \
                "  [warning: this gate's binaries do not list the mutated file as a prerequisite]"
            log(f"    {gate}: build {r.build_seconds:.1f}s, run {r.run_seconds:.1f}s, "
                f"rc={r.returncode} -> {r.status}{blind}" + (f" ({r.detail})" if r.detail else ""))
            if r.status != PASSED and r.log_tail:
                for line in r.log_tail.splitlines()[-(6 if r.status == CAUGHT else 12):]:
                    log(f"      | {line[:200]}")
            if r.status == CAUGHT and stop_at_first_red:
                break
        return results


# ---------------------------------------------------------------------------
# Planning, reporting
# ---------------------------------------------------------------------------
def plan_gates(db: MakeDB, names: Sequence[str], full: bool) -> list[str]:
    """Leaf gates to run for one mutation.  Unknown names stay in place (reported as missing)."""
    planned: list[str] = []
    for name in names:
        for leaf in (db.leaves(name) if db.is_gate(name) else [name]):
            if leaf not in planned:
                planned.append(leaf)
    if full:
        if not db.is_gate(FULL_TARGET):
            raise ProbeError(f"--full needs the make target {FULL_TARGET!r}, which {MAKE_DIR}/Makefile lacks")
        everything = db.leaves(FULL_TARGET)
        for name in names:
            if db.is_gate(name) and not set(db.leaves(name)) <= set(everything):
                log(f"warning: gate {name} is not part of {FULL_TARGET}")
        planned += order_for_disk(db, [g for g in everything if g not in planned])
    return planned


def _cell(items: Sequence[str], limit: int = 3) -> str:
    if not items:
        return "-"
    if len(items) <= limit:
        return ",".join(items)
    return ",".join(items[:limit]) + f",+{len(items) - limit} more"


def format_table(results: Sequence[MutationResult]) -> str:
    header = ("mutation", "gates run", "caught by", "verdict", "seconds")
    rows = [header]
    for r in results:
        ran = [g.gate if g.status == PASSED or (g.status == CAUGHT and g.baseline in (None, PASSED))
               else f"{g.gate}[{'red baseline' if g.status == CAUGHT else g.status}]" for g in r.gates]
        if len(ran) > 4:
            odd = sum(1 for g in r.gates if g.status not in (PASSED, CAUGHT))
            ran_cell = f"{len(ran)} gates" + (f" ({odd} not run cleanly)" if odd else "")
        else:
            ran_cell = _cell(ran, 4)
        rows.append((r.mutation.name, ran_cell, _cell(r.caught_by), r.verdict.upper(), f"{r.seconds:.1f}"))
    widths = [max(len(row[i]) for row in rows) for i in range(len(header))]
    lines = []
    for n, row in enumerate(rows):
        cells = [row[i].ljust(widths[i]) for i in range(4)] + [row[4].rjust(widths[4])]
        lines.append("  ".join(cells).rstrip())
        if n == 0:
            lines.append("  ".join("-" * w for w in widths))
    return "\n".join(lines)


def exit_code_for(results: Sequence[MutationResult]) -> int:
    verdicts = [r.verdict for r in results]
    if any(v in INFRA_VERDICTS for v in verdicts):
        return 2
    if any(v == SURVIVED for v in verdicts):
        return 1
    return 0 if verdicts and all(v == CAUGHT for v in verdicts) else 2


def _tool_version(argv: list[str]) -> str | None:
    try:
        out = subprocess.run(argv, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             stdin=subprocess.DEVNULL, timeout=30)
    except (OSError, subprocess.TimeoutExpired):
        return None
    if out.returncode != 0:
        return None
    lines = out.stdout.decode("utf-8", errors="replace").strip().splitlines()
    return lines[0] if lines else None


def _resolve_tool(value: str, what: str) -> str:
    """Absolute path for a path-like value (make runs in another directory); bare names stay."""
    if os.sep in value:
        path = os.path.abspath(value)
        if not (os.path.isfile(path) and os.access(path, os.X_OK)):
            raise ProbeError(f"--{what}: {value} is not an executable file")
        return path
    if shutil.which(value) is None:
        raise ProbeError(f"--{what}: {value} is not on PATH")
    return value


def prepare_workdir(requested: str | None, repo: Path) -> Path:
    """Create (or take over) the work directory; never one that could touch the checkout."""
    repo_real = repo.resolve()

    def check_outside(path: Path, what: str) -> None:
        if path == repo_real or repo_real in path.parents or path in repo_real.parents:
            raise ProbeError(f"{what} {path} must be outside the repository {repo_real} "
                             "(the probe edits the sources below its work directory)")

    if requested is None:
        check_outside(Path(tempfile.gettempdir()).resolve(), "the temporary directory ($TMPDIR)")
        work = Path(tempfile.mkdtemp(prefix="mutation_probe_")).resolve()
    else:
        work = Path(requested).resolve()
        check_outside(work, "--workdir")
        if work.exists():
            if not work.is_dir():
                raise ProbeError(f"--workdir {work} is not a directory")
            if any(work.iterdir()):
                if not (work / MARKER_NAME).is_file():
                    raise ProbeError(f"--workdir {work} is not empty and was not created by {PROG}")
                for entry in os.scandir(work):      # left over from a --keep run: start clean
                    if entry.is_dir(follow_symlinks=False):
                        shutil.rmtree(entry.path)
                    else:
                        os.unlink(entry.path)
        else:
            work.mkdir(parents=True)
    (work / MARKER_NAME).write_text(f"created by {PROG}; safe to delete\n")
    return work


def remove_workdir(work: Path) -> None:
    if (work / MARKER_NAME).is_file():      # only ever delete a directory we marked
        shutil.rmtree(work, ignore_errors=True)


def write_json(path: str, payload: dict) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(target.name + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n")
    os.replace(tmp, target)


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog=f"{PROG}.py",
        description="Seed small RTL bugs into a scratch copy of the sources and report which "
                    "verification gate catches each one.",
        epilog="Exit status: 0 every selected mutation caught; 1 at least one SURVIVED; "
               "2 usage or infrastructure error (pattern does not apply, gate missing from the "
               "Makefile, mutation broke the build, timeout, red baseline).")
    p.add_argument("--list", action="store_true",
                   help="print the mutation names, one per line, and exit")
    p.add_argument("--describe", action="store_true",
                   help="print the table (name, origin, files, gates, description) and exit")
    p.add_argument("--only", action="append", default=[], metavar="NAME",
                   help="run only this mutation (repeatable; default: all)")
    p.add_argument("--origin", choices=("audit", "new"), default=None,
                   help="select only mutations of this origin (combines with --only and --list)")
    p.add_argument("--full", action="store_true",
                   help=f"run every native gate ({FULL_TARGET}) for each mutation instead of only "
                        "the listed ones, and do not stop at the first red gate (slow)")
    p.add_argument("--gate", action="append", default=[], metavar="TARGET",
                   help="run these make targets instead of the ones listed in the table (repeatable)")
    p.add_argument("--check-baseline", action="store_true",
                   help="re-run on the unmodified copy every gate that reports a catch (and, if nothing "
                        "caught the mutation, every gate that failed to build or run); exit 2 if it "
                        "is red there too: an environment problem, not a result")
    p.add_argument("--jobs", "-j", type=int, default=min(4, os.cpu_count() or 1), metavar="N",
                   help="parallel build jobs for make (default: %(default)s)")
    p.add_argument("--python", default=sys.executable, metavar="PATH",
                   help="interpreter handed to make as PYTHON= (default: the one running this tool)")
    p.add_argument("--verilator", default=None, metavar="PATH",
                   help="Verilator handed to make as VERILATOR= (default: the Makefile's own default)")
    p.add_argument("--workdir", default=None, metavar="DIR",
                   help="work directory outside the repository (default: a fresh one under $TMPDIR)")
    p.add_argument("--keep", action="store_true", help="do not delete the work directory at exit")
    p.add_argument("--json", default=None, metavar="FILE", help="write machine-readable results")
    p.add_argument("--log-dir", default=None, metavar="DIR",
                   help="keep the full gate logs here (default: <workdir>/logs, deleted with it)")
    p.add_argument("--build-timeout", type=float, default=3600.0, metavar="SEC",
                   help="per-gate build limit (default: %(default)s)")
    p.add_argument("--run-timeout", type=float, default=1800.0, metavar="SEC",
                   help="per-gate run limit (default: %(default)s)")
    p.add_argument("--max-work-mb", type=int, default=2048, metavar="MB",
                   help="stop with exit 2 if the work tree grows beyond this (0: no limit; default: %(default)s)")
    p.add_argument("--repo", default=str(REPO_ROOT), help=argparse.SUPPRESS)
    return p


def main(argv: Sequence[str] | None = None, *, table: Sequence[Mutation] | None = None) -> int:
    args = build_parser().parse_args(argv)
    table = list(MUTATIONS if table is None else table)
    try:
        validate_table(table)
        by_name = {m.name: m for m in table}
        unknown = [n for n in args.only if n not in by_name]
        if unknown:
            raise ProbeError("unknown mutation(s): " + ", ".join(unknown) + " (see --list)")
        selected = [by_name[n] for n in dict.fromkeys(args.only)] if args.only else table
        if args.origin:
            selected = [m for m in selected if m.origin == args.origin]
            if not selected:
                raise ProbeError(f"no selected mutation has origin {args.origin!r}")
        if args.list:
            for m in selected:
                print(m.name)
            return 0
        if args.describe:
            for m in selected:
                print(f"{m.name}  [{m.origin}]\n    {m.description}\n    files: {', '.join(m.files)}\n"
                      f"    gates: {', '.join(m.gates)}" + (f"\n    note:  {m.note}" if m.note else ""))
            return 0
        if args.jobs < 1:
            raise ProbeError("--jobs must be at least 1")
        return _run(args, selected)
    except ProbeError as exc:
        print(f"{PROG}: error: {exc}", file=sys.stderr)
        return 2


def _run(args: argparse.Namespace, selected: Sequence[Mutation]) -> int:
    repo = Path(args.repo).resolve()
    python = _resolve_tool(args.python, "python")
    verilator = _resolve_tool(args.verilator, "verilator") if args.verilator else None
    started = time.monotonic()
    guard = SignalGuard()
    guard.install()
    try:
        return _run_guarded(args, selected, repo, python, verilator, started, guard)
    finally:
        guard.restore()


def _run_guarded(args: argparse.Namespace, selected: Sequence[Mutation], repo: Path, python: str,
                 verilator: str | None, started: float, guard: SignalGuard) -> int:
    work: Path | None = None
    runner: Runner | None = None
    results = [MutationResult(mutation=m) for m in selected]
    baseline: dict[str, GateResult] = {}        # gate -> its result on the unmodified copy
    missing_gates: dict[str, list[str]] = {}
    failure: str | None = None          # infrastructure problem that ends the run
    interrupted: int | None = None
    manifest: dict[str, str] = {}
    try:
        work = prepare_workdir(args.workdir, repo)
        log_dir = Path(args.log_dir).resolve() if args.log_dir else work / "logs"
        manifest = copy_sources(repo, work)
        log(f"work tree {work}: {len(manifest)} source files")

        # Fail before any build if a pattern has drifted.
        problems = []
        for r in results:
            try:
                mutated_contents(work, r.mutation)
            except PatternError as exc:
                r.verdict, r.detail = APPLY_FAILED, str(exc)
                problems.append(str(exc))
        if problems:
            raise ProbeError("mutation table does not apply to the current sources:\n  " + "\n  ".join(problems))

        runner = Runner(work, guard, jobs=args.jobs, python=python, verilator=verilator,
                        build_timeout=args.build_timeout, run_timeout=args.run_timeout,
                        log_dir=log_dir, max_work_bytes=args.max_work_mb << 20)
        db = runner.db
        log(f"sources {runner.source_bytes / 1e6:.1f} MB; make database: "
            f"{sum(1 for t in db.targets if db.is_gate(t))} runnable targets")
        for r in results:
            names = args.gate or r.mutation.gates
            r.gates_planned = plan_gates(db, names, args.full)
            absent = [g for g in names if not db.is_gate(g)]
            if absent:
                missing_gates[r.mutation.name] = absent
                log(f"warning: {r.mutation.name}: not a make target of {MAKE_DIR}/Makefile: {', '.join(absent)}")

        for index, r in enumerate(results, 1):
            m = r.mutation
            guard.check()
            log(f"({index}/{len(results)}) {m.name}: {', '.join(m.files)}")
            t0 = time.monotonic()
            runner.prune_build()            # nothing built before this mutation may be reused
            originals: dict[str, bytes] = {}
            try:
                originals = apply_mutation(work, m)
                r.gates = runner.run_gates(r.gates_planned, m.name, mutated_files=m.files,
                                           stop_at_first_red=not args.full)
            finally:
                # Signals are latched here (see SignalGuard): the revert always completes.
                r.seconds = time.monotonic() - t0
                revert_mutation(work, originals)
                runner.prune_build()        # everything built from the mutant is stale now
            r.verdict = verdict_of(r.gates)
            if r.verdict == GATE_MISSING:
                r.detail = "a listed gate is not a make target and no other gate caught it"
            if args.check_baseline:
                # A red gate proves something only if it is green without the
                # mutation.  The tree is pristine again here.  Checked, once
                # per run each: every gate that claims a catch and, when
                # nothing caught the mutation, every gate that could not be
                # judged (build broken, timeout, error) -- a toolchain that
                # rejects the unmodified sources must not be blamed on the
                # mutation.  Gates that passed need no check.
                suspect = (CAUGHT,) if r.caught_by else (BUILD_BROKEN, TIMEOUT, ERROR)
                todo = order_for_disk(db, list(dict.fromkeys(
                    g.gate for g in r.gates if g.status in suspect and g.gate not in baseline)))
                if todo:
                    log(f"    baseline: {', '.join(todo)} on the unmodified copy")
                    try:
                        for b in runner.run_gates(todo, "baseline", stop_at_first_red=False, baseline=True):
                            baseline[b.gate] = b
                    finally:
                        runner.prune_build()
                red = []
                for g in r.gates:
                    if g.status in suspect:
                        g.baseline = baseline[g.gate].status
                        if g.baseline != PASSED:
                            red.append(f"{g.gate} ({g.baseline})")
                if red:
                    r.verdict = ERROR
                    r.detail = "its gates are red on the unmodified sources too"
                    raise ProbeError("baseline is red on the unmodified sources, so the result says "
                                     "nothing about the mutation: " + ", ".join(red))
            log(f"    => {r.verdict.upper()}" + (f" by {', '.join(r.caught_by)}" if r.caught_by else ""))
    except ProbeError as exc:
        failure = str(exc)
    except Interrupted as exc:
        interrupted = exc.signum
    except Exception as exc:            # disk full, permissions, a bug: never exit 0 or 1
        traceback.print_exc()
        failure = f"unexpected {type(exc).__name__}: {exc}"
    finally:
        # Not interruptible: signals arriving from here on are latched and ignored.
        if work is not None and manifest:
            changed = verify_manifest(work, manifest)
            if changed:
                failure = (failure + "; " if failure else "") + \
                    "work tree sources differ from the copied originals after the run: " + \
                    ", ".join(changed[:5])
        if runner is not None and work is not None:
            runner.peak_bytes = max(runner.peak_bytes, tree_bytes(work))
        if work is not None and not args.keep:
            remove_workdir(work)

    code = exit_code_for(results)
    if failure is not None:
        code = 2
    if interrupted is not None:
        code = 128 + interrupted

    counts = {v: sum(1 for r in results if r.verdict == v) for v in dict.fromkeys(r.verdict for r in results)}
    peak = runner.peak_bytes if runner else 0
    sources = runner.source_bytes if runner else 0
    print(format_table(results))
    print()
    print(f"{len(results)} mutation(s): " + ", ".join(f"{n} {v}" for v, n in counts.items())
          + f"; exit {code}")
    print(f"peak work tree size: {peak / 1e6:.1f} MB (source copy {sources / 1e6:.1f} MB)"
          + (f"; kept at {work}" if args.keep and work else ""))
    if baseline:
        red = [b for b in baseline.values() if b.status != PASSED]
        print(f"baseline: {len(baseline) - len(red)} of {len(baseline)} checked gate(s) green on the "
              "unmodified sources" + ("; RED: " + ", ".join(f"{b.gate}[{b.status}]" for b in red) if red else ""))
    elif any(r.verdict == CAUGHT for r in results):
        print("note: baseline not checked (--check-baseline); 'caught' assumes these gates are "
              "green on the unmodified sources")
    sys.stdout.flush()
    if failure is not None:
        print(f"{PROG}: error: {failure}", file=sys.stderr)
    if interrupted is not None:
        print(f"{PROG}: interrupted by signal {interrupted}; work tree reverted", file=sys.stderr)

    if args.json:
        try:
            write_json(args.json, {
                "tool": PROG, "schema": 1,
                "mode": "full" if args.full else "listed",
                "gate_override": list(args.gate),
                "jobs": args.jobs, "python": python, "verilator": verilator or "(Makefile default)",
                "verilator_version": _tool_version([verilator or "verilator", "--version"]),
                "baseline": {"checked": bool(args.check_baseline),
                             "gates": [b.as_json() for b in baseline.values()]},
                "work_tree": {"source_files": len(manifest), "source_bytes": sources, "peak_bytes": peak},
                "mutations": [r.as_json() for r in results],
                "missing_gates": missing_gates,
                "summary": counts, "error": failure, "interrupted": interrupted,
                "seconds": round(time.monotonic() - started, 2), "exit_code": code,
            })
        except OSError as exc:
            print(f"{PROG}: error: cannot write {args.json}: {exc}", file=sys.stderr)
            code = code or 2
    return code


def _cli() -> int:
    # Exit status 1 is reserved for "a mutation survived"; Python's default for
    # an uncaught exception is also 1, so nothing may escape from here.
    try:
        return main()
    except KeyboardInterrupt:
        return 130
    except Interrupted as exc:
        return 128 + exc.signum
    except Exception:                   # noqa: BLE001
        traceback.print_exc()
        return 2


if __name__ == "__main__":
    sys.exit(_cli())
