# Verilator build & test Makefile for TACCEL Phase 1
#
# Prerequisites:
#   verilator >= 5.0   (brew install verilator  OR  apt install verilator)
#   g++ / clang++ with C++17
#
# Usage:
#   make           — build + run all Phase 1 tests
#   make test_decode   — decode unit tests only
#   make test_control  — control unit / full-chip tests only
#   make clean     — remove generated objects

export LC_ALL := C
export LANG := C

VERILATOR     ?= verilator
CXX           ?= g++
CXXFLAGS      := -std=c++17 -O2 -Wall -Wno-unused-variable
VFLAGS        := --cc --exe --build --timing \
                 -Wall -Wno-UNUSED -Wno-UNDRIVEN \
                                  --x-assign fast --x-initial fast
SYSTOLIC_ARCH_MODE ?= 1
DRAM_SIZE ?= 16777216
PYTHON ?= ../../.venv/bin/python
# Optional real-row evidence; the generator validates its four retained hashes.
LN_CAPTURED_PREFIX ?=

SRC_DIR       := ../common/src
INCLUDE_DIR   := $(SRC_DIR)/include
SYSTOLIC_DIR  := $(SRC_DIR)/systolic
TB_DIR        := $(SRC_DIR)/tb
BUILD_DIR     := build
# Shared C++ testbench headers. Every test binary's C++ includes these, so
# they MUST be prerequisites — before 2026-07-17 no rule listed them, so
# editing include/testbench.h left all 28 binaries silently STALE (make saw
# nothing newer than the target and skipped the rebuild).
TB_HEADERS    := $(wildcard include/*.h)

# R6 (2026-05-23): sfu_engine.sv was partitioned into sibling .svh files
# (sfu_dpi_helpers.svh, sfu_synth_datapath.svh, sfu_g1_compute.svh,
# sfu_attn.svh, sfu_g2_compute.svh) via `include directives. Verilator
# needs `-I$(SRC_DIR)` to resolve them since they are NOT in include/
# or systolic/. Added as a VFLAGS extension so every target picks it up.
VFLAGS += -I$(SRC_DIR)

# Source file lists
PKG           := $(INCLUDE_DIR)/taccel_pkg.sv
DECODE_SV     := $(PKG) $(SRC_DIR)/decode_unit.sv $(TB_DIR)/tb_decode_unit.sv

# Single source of truth for the design source list. Each entry is relative to
# rtl/common/src/; read_filelist strips comments and blanks before addprefix
# produces a CWD-correct Make list.
CORE_F        := ../common/filelists/core.f
read_filelist  = $(shell grep -E -v '^[[:space:]]*(\#|$$)' $(1))

# The `include-d .svh siblings are NOT in core.f (they are not compilation
# units), so nothing listed them as prerequisites — a change confined to one of
# them did NOT relink, and every test target happily re-ran a STALE binary
# while reporting PASS. Found 2026-07-21 while negative-controlling fmax 0e:
# deliberately breaking the beta alignment in sfu_synth_datapath.svh still gave
# 11/11, because the edit never reached the build. Any earlier ".svh-only edit,
# tests green" result is suspect. Same failure family as the dead test_control
# (7ac65c9) and the printer fast_gate (e81d4cc): the gate was not wired to the
# thing it claimed to check.
SVH_SRCS      := $(wildcard $(SRC_DIR)/*.svh)
CONTROL_SV    := $(addprefix $(SRC_DIR)/, $(call read_filelist,$(CORE_F)))
# Use this in prerequisite position; CONTROL_SV stays the Verilator source
# list (passing a .svh to Verilator as a compilation unit fails).
CONTROL_DEPS  := $(CONTROL_SV) $(SVH_SRCS) $(CORE_F) Makefile

# -----------------------------------------------------------------------
# Simulation-only assertions (rtl/common/src/assertions/taccel_sva.sv).
# The checker is attached to taccel_top with `bind`; it is NOT in core.f and
# is never passed to sv2v/Yosys. Every rule that verilates top-module
# taccel_top compiles it and enables it with --assert, in the normal build
# directory of that bench. A failed assertion stops the simulation with
# "%Error: ... Assertion failed in TOP.taccel_top.u_taccel_sva.<name>: ..." on
# stdout and a non-zero exit status.
# SVA=0 builds without the checker (and without --assert). Use it only with a
# private BUILD_DIR: make cannot see that an existing binary was built with
# the other setting.
# -----------------------------------------------------------------------
SVA             ?= 1
SVA_SV          := $(SRC_DIR)/assertions/taccel_sva.sv
ifeq ($(SVA),1)
TOP_SIM_SV      := $(CONTROL_SV) $(SVA_SV)
TOP_SIM_DEPS    := $(CONTROL_DEPS) $(SVA_SV)
TOP_SIM_VFLAGS  := --assert
else
TOP_SIM_SV      := $(CONTROL_SV)
TOP_SIM_DEPS    := $(CONTROL_DEPS)
TOP_SIM_VFLAGS  :=
endif

.PHONY: all run_program run_program_synth run_program_noovl test_decode test_control test_dma test_helpers test_sfu \
        test_systolic test_systolic_array_chained test_systolic_chained \
        test_systolic_query test_systolic_qkt \
        test_systolic_qkt_basic test_systolic_qkt_replay \
        test_systolic_qkt_padded \
        test_addr_raw_hazard \
        test_accum_snapshot_readback test_fp32_add test_fp32_div test_fp32_div_p3 test_fp32_div_p4 test_fp32_div_p5 test_fp32_div_p6 test_fp32_sqrt test_fp32_sqrt_p3 test_fp32_sqrt_p4 test_fp32_sqrt_p6 test_fp32_exp_p18 test_fp32_gelu_p33 \
        test_sfu_synth test_helpers_synth \
        test_sfu_helper_synth test_fetch_buffer test_fetch_no_buffer \
        run_program_synth_nofetch test_dma_buffer test_ln_quality synth-check clean \
        verify verify-rtl verify-cosim \
        test_fp32_mul test_fp16_to_fp32 test_fp32_to_fp16 test_i32_to_fp32 test_fp32_quantize_i8 \
        test_systolic_vectors test_sfu_vectors
# R7 (2026-05-23): test_fp32_*_pipe targets removed. The 12 fp32_*_pipe.sv
# wrappers and their 12 _pipe.cpp standalone gates were dead code from the
# abandoned "pipelined-first" direction. The combinational cores (fp32_add.sv,
# fp32_mul.sv, ...) remain in FP32_PRIMS and are exercised via test_sfu /
# test_sfu_synth integrations. If pipelining is later wanted, the wrappers
# are 60-line regenerable shells.

FP32_DIR := $(SRC_DIR)/fp32

all: test_decode test_control test_dma test_helpers test_sfu test_systolic

# -----------------------------------------------------------------------
# run_program: build the full-program Verilator runner
# -----------------------------------------------------------------------
$(BUILD_DIR)/run_program/Vtaccel_top: $(TOP_SIM_DEPS) run_program.cpp $(TB_HEADERS)
	mkdir -p $(BUILD_DIR)/run_program
	$(VERILATOR) $(VFLAGS) \
	  -GSYSTOLIC_ARCH_MODE=$(SYSTOLIC_ARCH_MODE) \
	  -GDRAM_SIZE=$(DRAM_SIZE) \
	  -I$(INCLUDE_DIR) -I$(SYSTOLIC_DIR) \
	  --top-module taccel_top $(TOP_SIM_VFLAGS) \
	  --Mdir $(BUILD_DIR)/run_program \
	  $(TOP_SIM_SV) \
	  run_program.cpp \
	  -CFLAGS "-I$(CURDIR)/include $(CXXFLAGS)"
	$(MAKE) -C $(BUILD_DIR)/run_program -f Vtaccel_top.mk

run_program: $(BUILD_DIR)/run_program/Vtaccel_top

# -----------------------------------------------------------------------
# run_program_synth: the runner every perf number in docs/ is measured on.
# Two things differ from `run_program`, and BOTH have been rediscovered the
# hard way more than once, so they live in a target now instead of a
# hand-typed verilator line:
#   -GSFU_SYNTH_MODE=1   the real synthesizable SFU datapath, not the DPI
#                        reference model (mode-1 == the chip)
#   -GHELPER_SYNTH_MODE=1 the synthesizable retained helper datapath
#   -GDRAM_SIZE=1 GiB    the 16 MB default faults GPT-2 124M with DRAM_OOB
# Always pass --fast-beats when running it: that is the honest-BW memory
# model (1 beat/cycle). The testbench default (~2.66 cyc/beat) is an artifact.
# -----------------------------------------------------------------------
DRAM_SIZE_124M ?= 1073741824

$(BUILD_DIR)/run_program_synth/Vtaccel_top: $(TOP_SIM_DEPS) run_program.cpp $(TB_HEADERS)
	mkdir -p $(BUILD_DIR)/run_program_synth
	$(VERILATOR) $(VFLAGS) \
	  -GSYSTOLIC_ARCH_MODE=$(SYSTOLIC_ARCH_MODE) \
	  -GSFU_SYNTH_MODE=1 \
	  -GHELPER_SYNTH_MODE=1 \
	  -GFETCH_BUFFER_ENABLE="1'b1" \
	  -GDRAM_SIZE=$(DRAM_SIZE_124M) \
	  -I$(INCLUDE_DIR) -I$(SYSTOLIC_DIR) \
	  --top-module taccel_top $(TOP_SIM_VFLAGS) \
	  --Mdir $(BUILD_DIR)/run_program_synth \
	  $(TOP_SIM_SV) \
	  run_program.cpp \
	  -CFLAGS "-I$(CURDIR)/include $(CXXFLAGS)"
	$(MAKE) -C $(BUILD_DIR)/run_program_synth -f Vtaccel_top.mk

run_program_synth: $(BUILD_DIR)/run_program_synth/Vtaccel_top

# Optional Clang profile-guided optimization of the host simulator. Use a
# fresh BUILD_DIR and a short, representative program with inputs embedded.
# Training and use must have the same flags and directory depth (Clang
# includes source paths in the identities of file-local functions).
PGO_PROGRAM ?=
PGO_MAX_CYCLES ?= 500000
PGO_DIR = $(abspath $(BUILD_DIR))/pgo
LLVM_PROFDATA ?= $(if $(filter Darwin,$(shell uname -s)),xcrun llvm-profdata,llvm-profdata)
PGO_RUN = --program "$(PGO_PROGRAM)" --fast-beats --beat-interval 1 --max-cycles $(PGO_MAX_CYCLES)

.PHONY: run_program_synth_pgo
run_program_synth_pgo:
	@test -f "$(PGO_PROGRAM)" || { echo "Set PGO_PROGRAM to a training program.bin"; exit 1; }
	@$(LLVM_PROFDATA) merge --help >/dev/null
	@clang++ --version >/dev/null
	@mkdir -p "$(BUILD_DIR)"
	@mkdir "$(PGO_DIR)" || { echo "Use a fresh BUILD_DIR for each profile."; exit 1; }
	$(MAKE) BUILD_DIR="$(PGO_DIR)/train" CXX=clang++ LINK=clang++ \
	  OPT_FAST="-O2 -fprofile-generate" USER_LDFLAGS=-fprofile-generate run_program_synth
	LLVM_PROFILE_FILE="$(PGO_DIR)/runner.profraw" \
	  "$(PGO_DIR)/train/run_program_synth/Vtaccel_top" $(PGO_RUN) --json-out "$(PGO_DIR)/train.json"
	@grep -q '"status": "halted"' "$(PGO_DIR)/train.json" || { echo "Training program did not halt"; exit 1; }
	$(LLVM_PROFDATA) merge -o "$(PGO_DIR)/runner.profdata" "$(PGO_DIR)/runner.profraw"
	$(MAKE) BUILD_DIR="$(PGO_DIR)/use" CXX=clang++ LINK=clang++ \
	  OPT_FAST="-O2 -fprofile-use=$(PGO_DIR)/runner.profdata" run_program_synth
	"$(PGO_DIR)/use/run_program_synth/Vtaccel_top" $(PGO_RUN) --json-out "$(PGO_DIR)/use.json"
	cmp "$(PGO_DIR)/train.json" "$(PGO_DIR)/use.json"
	@echo "Profiled simulator: $(PGO_DIR)/use/run_program_synth/Vtaccel_top"

# Corrected hardware baseline: identical compute modes, instruction buffer off.
# Keep a separate output directory so A/B runs never reuse the wrong binary.
$(BUILD_DIR)/run_program_synth_nofetch/Vtaccel_top: $(TOP_SIM_DEPS) run_program.cpp $(TB_HEADERS)
	mkdir -p $(BUILD_DIR)/run_program_synth_nofetch
	$(VERILATOR) $(VFLAGS) \
	  -GSYSTOLIC_ARCH_MODE=$(SYSTOLIC_ARCH_MODE) \
	  -GSFU_SYNTH_MODE=1 -GHELPER_SYNTH_MODE=1 -GFETCH_BUFFER_ENABLE="1'b0" \
	  -GDRAM_SIZE=$(DRAM_SIZE_124M) \
	  -I$(INCLUDE_DIR) -I$(SYSTOLIC_DIR) \
	  --top-module taccel_top $(TOP_SIM_VFLAGS) \
	  --Mdir $(BUILD_DIR)/run_program_synth_nofetch \
	  $(TOP_SIM_SV) run_program.cpp \
	  -CFLAGS "-I$(CURDIR)/include $(CXXFLAGS)"
	$(MAKE) -C $(BUILD_DIR)/run_program_synth_nofetch -f Vtaccel_top.mk

run_program_synth_nofetch: $(BUILD_DIR)/run_program_synth_nofetch/Vtaccel_top

# -----------------------------------------------------------------------
# run_program_noovl: run_program_synth with SYS_DMA_OVERLAP=0.
#
# Historically this was the only correct 124M machine: before the Port-A
# bus split (daef072, docs/porta_bus_split.md) the overlapped build let the
# DMA silently steal the systolic's ACCUM drain writes -- 255,818 per b16
# decode step (docs/phase0_measurement.md). The split fixed that (Port-A
# audit lost=0, same-buffer collision now FAULTs), so the shipped
# SYS_DMA_OVERLAP=1 build is byte-correct AND faster.
#
# Keep this target: it is the serialization reference for overlap-change
# A/B gates (identical bytes at lower concurrency), and the safe-mode
# fallback if a future overlap bug needs bisecting.
# -----------------------------------------------------------------------
$(BUILD_DIR)/run_program_noovl/Vtaccel_top: $(TOP_SIM_DEPS) run_program.cpp $(TB_HEADERS)
	mkdir -p $(BUILD_DIR)/run_program_noovl
	$(VERILATOR) $(VFLAGS) \
	  -GSYSTOLIC_ARCH_MODE=$(SYSTOLIC_ARCH_MODE) \
	  -GSFU_SYNTH_MODE=1 \
	  -GHELPER_SYNTH_MODE=1 \
	  -GFETCH_BUFFER_ENABLE="1'b1" \
	  -GDRAM_SIZE=$(DRAM_SIZE_124M) \
	  -GSYS_DMA_OVERLAP="1'b0" \
	  -I$(INCLUDE_DIR) -I$(SYSTOLIC_DIR) \
	  --top-module taccel_top $(TOP_SIM_VFLAGS) \
	  --Mdir $(BUILD_DIR)/run_program_noovl \
	  $(TOP_SIM_SV) \
	  run_program.cpp \
	  -CFLAGS "-I$(CURDIR)/include $(CXXFLAGS)"
	$(MAKE) -C $(BUILD_DIR)/run_program_noovl -f Vtaccel_top.mk

run_program_noovl: $(BUILD_DIR)/run_program_noovl/Vtaccel_top

# -----------------------------------------------------------------------
# test_decode: verilate tb_decode_unit + compile + run
# -----------------------------------------------------------------------
$(BUILD_DIR)/test_decode/Vtb_decode_unit: $(DECODE_SV) test_decode.cpp $(TB_HEADERS)
	mkdir -p $(BUILD_DIR)/test_decode
	$(VERILATOR) $(VFLAGS) \
	  -I$(INCLUDE_DIR) -I$(SYSTOLIC_DIR) \
	  --top-module tb_decode_unit \
	  --Mdir $(BUILD_DIR)/test_decode \
	  $(DECODE_SV) \
	  test_decode.cpp \
	  -CFLAGS "-I$(CURDIR)/include $(CXXFLAGS)"
	$(MAKE) -C $(BUILD_DIR)/test_decode -f Vtb_decode_unit.mk

test_decode: $(BUILD_DIR)/test_decode/Vtb_decode_unit
	@echo "--- Running decode unit tests ---"
	$(BUILD_DIR)/test_decode/Vtb_decode_unit

# -----------------------------------------------------------------------
# test_control: verilate taccel_top + compile + run
# -----------------------------------------------------------------------
$(BUILD_DIR)/test_control/Vtaccel_top: $(TOP_SIM_DEPS) test_control.cpp $(TB_HEADERS)
	mkdir -p $(BUILD_DIR)/test_control
	$(VERILATOR) $(VFLAGS) \
	  -GSYSTOLIC_ARCH_MODE=$(SYSTOLIC_ARCH_MODE) \
	  -I$(INCLUDE_DIR) -I$(SYSTOLIC_DIR) \
	  --top-module taccel_top $(TOP_SIM_VFLAGS) \
	  --Mdir $(BUILD_DIR)/test_control \
	  $(TOP_SIM_SV) \
	  test_control.cpp \
	  -CFLAGS "-I$(CURDIR)/include $(CXXFLAGS)"
	$(MAKE) -C $(BUILD_DIR)/test_control -f Vtaccel_top.mk

test_control: $(BUILD_DIR)/test_control/Vtaccel_top
	@echo "--- Running control unit tests ---"
	$(BUILD_DIR)/test_control/Vtaccel_top

# -----------------------------------------------------------------------
# test_dma: verilate taccel_top (with DMA engine) + compile + run
# -----------------------------------------------------------------------
$(BUILD_DIR)/test_dma/Vtaccel_top: $(TOP_SIM_DEPS) test_dma.cpp $(TB_HEADERS)
	mkdir -p $(BUILD_DIR)/test_dma
	$(VERILATOR) $(VFLAGS) \
	  -GSYSTOLIC_ARCH_MODE=$(SYSTOLIC_ARCH_MODE) \
	  -I$(INCLUDE_DIR) -I$(SYSTOLIC_DIR) \
	  --top-module taccel_top $(TOP_SIM_VFLAGS) \
	  --Mdir $(BUILD_DIR)/test_dma \
	  $(TOP_SIM_SV) \
	  test_dma.cpp \
	  -CFLAGS "-I$(CURDIR)/include $(CXXFLAGS)"
	$(MAKE) -C $(BUILD_DIR)/test_dma -f Vtaccel_top.mk

test_dma: $(BUILD_DIR)/test_dma/Vtaccel_top
	@echo "--- Running DMA tests ---"
	$(BUILD_DIR)/test_dma/Vtaccel_top

$(BUILD_DIR)/test_dma_buffer/Vtaccel_top: $(TOP_SIM_DEPS) test_dma.cpp $(TB_HEADERS)
	mkdir -p $(BUILD_DIR)/test_dma_buffer
	$(VERILATOR) $(VFLAGS) -GSYSTOLIC_ARCH_MODE=$(SYSTOLIC_ARCH_MODE) \
	  -GFETCH_BUFFER_ENABLE="1'b1" -I$(INCLUDE_DIR) -I$(SYSTOLIC_DIR) \
	  --top-module taccel_top $(TOP_SIM_VFLAGS) --Mdir $(BUILD_DIR)/test_dma_buffer \
	  $(TOP_SIM_SV) test_dma.cpp -CFLAGS "-I$(CURDIR)/include $(CXXFLAGS)"
	$(MAKE) -C $(BUILD_DIR)/test_dma_buffer -f Vtaccel_top.mk

test_dma_buffer: $(BUILD_DIR)/test_dma_buffer/Vtaccel_top
	$(BUILD_DIR)/test_dma_buffer/Vtaccel_top

# -----------------------------------------------------------------------
# test_helpers: verilate taccel_top (with helper engine) + compile + run
# -----------------------------------------------------------------------
$(BUILD_DIR)/test_helpers/Vtaccel_top: $(TOP_SIM_DEPS) test_helpers.cpp $(TB_HEADERS)
	mkdir -p $(BUILD_DIR)/test_helpers
	$(VERILATOR) $(VFLAGS) \
	  -GSYSTOLIC_ARCH_MODE=$(SYSTOLIC_ARCH_MODE) \
	  -I$(INCLUDE_DIR) -I$(SYSTOLIC_DIR) \
	  --top-module taccel_top $(TOP_SIM_VFLAGS) \
	  --Mdir $(BUILD_DIR)/test_helpers \
	  $(TOP_SIM_SV) \
	  test_helpers.cpp \
	  -CFLAGS "-I$(CURDIR)/include $(CXXFLAGS)"
	$(MAKE) -C $(BUILD_DIR)/test_helpers -f Vtaccel_top.mk

test_helpers: $(BUILD_DIR)/test_helpers/Vtaccel_top
	@echo "--- Running helper engine tests ---"
	$(BUILD_DIR)/test_helpers/Vtaccel_top

# -----------------------------------------------------------------------
# test_sfu: verilate taccel_top (with Stage D SFU) + compile + run
# -----------------------------------------------------------------------
$(BUILD_DIR)/test_sfu/Vtaccel_top: $(TOP_SIM_DEPS) test_sfu.cpp $(TB_HEADERS)
	mkdir -p $(BUILD_DIR)/test_sfu
	$(VERILATOR) $(VFLAGS) \
	  -GSYSTOLIC_ARCH_MODE=$(SYSTOLIC_ARCH_MODE) \
	  -I$(INCLUDE_DIR) -I$(SYSTOLIC_DIR) \
	  --top-module taccel_top $(TOP_SIM_VFLAGS) \
	  --Mdir $(BUILD_DIR)/test_sfu \
	  $(TOP_SIM_SV) \
	  test_sfu.cpp \
	  -CFLAGS "-I$(CURDIR)/include $(CXXFLAGS)"
	$(MAKE) -C $(BUILD_DIR)/test_sfu -f Vtaccel_top.mk

test_sfu: $(BUILD_DIR)/test_sfu/Vtaccel_top
	@echo "--- Running SFU tests ---"
	$(BUILD_DIR)/test_sfu/Vtaccel_top

# -----------------------------------------------------------------------
# test_sfu_synth: run the generation-2 SFU regressions with SFU_SYNTH_MODE=1.
# All active W8A16 SFU opcodes use the synthesizable pipeline in this build;
# there is no DPI fallback for those operations.
# -----------------------------------------------------------------------
$(BUILD_DIR)/test_sfu_synth/Vtaccel_top: $(TOP_SIM_DEPS) test_sfu.cpp $(TB_HEADERS)
	mkdir -p $(BUILD_DIR)/test_sfu_synth
	$(VERILATOR) $(VFLAGS) \
	  -GSYSTOLIC_ARCH_MODE=$(SYSTOLIC_ARCH_MODE) \
	  -GSFU_SYNTH_MODE=1 \
	  -I$(INCLUDE_DIR) -I$(SYSTOLIC_DIR) \
	  --top-module taccel_top $(TOP_SIM_VFLAGS) \
	  --Mdir $(BUILD_DIR)/test_sfu_synth \
	  $(TOP_SIM_SV) \
	  test_sfu.cpp \
	  -CFLAGS "-I$(CURDIR)/include $(CXXFLAGS)"
	$(MAKE) -C $(BUILD_DIR)/test_sfu_synth -f Vtaccel_top.mk

test_sfu_synth: $(BUILD_DIR)/test_sfu_synth/Vtaccel_top
	@echo "--- Running SFU tests with SFU_SYNTH_MODE=1 (current mode-1 path) ---"
	$(BUILD_DIR)/test_sfu_synth/Vtaccel_top

# New generated quality vectors are separate from the immutable gen2 fixtures.
# Run both behavioral and actual synthesizable SFU paths against NumPy outputs.
test_ln_quality: $(BUILD_DIR)/test_sfu/Vtaccel_top $(BUILD_DIR)/test_sfu_synth/Vtaccel_top gen_ln_vectors.py
	$(PYTHON) gen_ln_vectors.py --out $(BUILD_DIR)/ln_quality.bin $(if $(LN_CAPTURED_PREFIX),--captured-prefix "$(LN_CAPTURED_PREFIX)")
	$(BUILD_DIR)/test_sfu/Vtaccel_top --ln-vectors $(BUILD_DIR)/ln_quality.bin
	$(BUILD_DIR)/test_sfu_synth/Vtaccel_top --ln-vectors $(BUILD_DIR)/ln_quality.bin

# -----------------------------------------------------------------------
# test_helpers_synth: helper regressions with HELPER_SYNTH_MODE=1. This selects
# the synthesizable helper implementation, including the retained dequant-add
# primitive chain.
# -----------------------------------------------------------------------
$(BUILD_DIR)/test_helpers_synth/Vtaccel_top: $(TOP_SIM_DEPS) test_helpers.cpp $(TB_HEADERS)
	mkdir -p $(BUILD_DIR)/test_helpers_synth
	$(VERILATOR) $(VFLAGS) \
	  -GSYSTOLIC_ARCH_MODE=$(SYSTOLIC_ARCH_MODE) \
	  -GHELPER_SYNTH_MODE=1 \
	  -I$(INCLUDE_DIR) -I$(SYSTOLIC_DIR) \
	  --top-module taccel_top $(TOP_SIM_VFLAGS) \
	  --Mdir $(BUILD_DIR)/test_helpers_synth \
	  $(TOP_SIM_SV) \
	  test_helpers.cpp \
	  -CFLAGS "-I$(CURDIR)/include $(CXXFLAGS)"
	$(MAKE) -C $(BUILD_DIR)/test_helpers_synth -f Vtaccel_top.mk

test_helpers_synth: $(BUILD_DIR)/test_helpers_synth/Vtaccel_top
	@echo "--- Running helper tests with HELPER_SYNTH_MODE=1 (current mode-1 path) ---"
	$(BUILD_DIR)/test_helpers_synth/Vtaccel_top

# -----------------------------------------------------------------------
# test_sfu_helper_synth: BOTH SFU and HELPER on synth paths simultaneously.
# Catches cross-mode interactions when both mode-1 datapaths are selected.
# -----------------------------------------------------------------------
$(BUILD_DIR)/test_sfu_helper_synth/Vtaccel_top: $(TOP_SIM_DEPS) test_sfu.cpp $(TB_HEADERS)
	mkdir -p $(BUILD_DIR)/test_sfu_helper_synth
	$(VERILATOR) $(VFLAGS) \
	  -GSYSTOLIC_ARCH_MODE=$(SYSTOLIC_ARCH_MODE) \
	  -GSFU_SYNTH_MODE=1 \
	  -GHELPER_SYNTH_MODE=1 \
	  -I$(INCLUDE_DIR) -I$(SYSTOLIC_DIR) \
	  --top-module taccel_top $(TOP_SIM_VFLAGS) \
	  --Mdir $(BUILD_DIR)/test_sfu_helper_synth \
	  $(TOP_SIM_SV) \
	  test_sfu.cpp \
	  -CFLAGS "-I$(CURDIR)/include $(CXXFLAGS)"
	$(MAKE) -C $(BUILD_DIR)/test_sfu_helper_synth -f Vtaccel_top.mk

test_sfu_helper_synth: $(BUILD_DIR)/test_sfu_helper_synth/Vtaccel_top
	@echo "--- Running SFU tests with BOTH SFU_SYNTH_MODE=1 and HELPER_SYNTH_MODE=1 ---"
	$(BUILD_DIR)/test_sfu_helper_synth/Vtaccel_top

# -----------------------------------------------------------------------
# test_systolic: verilate taccel_top (with systolic) + compile + run
# -----------------------------------------------------------------------
$(BUILD_DIR)/test_systolic/Vtaccel_top: $(TOP_SIM_DEPS) test_systolic.cpp $(TB_HEADERS)
	mkdir -p $(BUILD_DIR)/test_systolic
	$(VERILATOR) $(VFLAGS) \
	  -GSYSTOLIC_ARCH_MODE=$(SYSTOLIC_ARCH_MODE) \
	  -I$(INCLUDE_DIR) -I$(SYSTOLIC_DIR) \
	  --top-module taccel_top $(TOP_SIM_VFLAGS) \
	  --Mdir $(BUILD_DIR)/test_systolic \
	  $(TOP_SIM_SV) \
	  test_systolic.cpp \
	  -CFLAGS "-I$(CURDIR)/include $(CXXFLAGS)"
	$(MAKE) -C $(BUILD_DIR)/test_systolic -f Vtaccel_top.mk

test_systolic: $(BUILD_DIR)/test_systolic/Vtaccel_top
	@echo "--- Running systolic tests ---"
	$(BUILD_DIR)/test_systolic/Vtaccel_top

# -----------------------------------------------------------------------
# test_systolic_array_chained: unit-test the chained mesh directly
# -----------------------------------------------------------------------
$(BUILD_DIR)/test_systolic_array_chained/Vsystolic_array: $(TB_HEADERS) \
		$(PKG) $(SRC_DIR)/systolic/systolic_pe.sv $(SRC_DIR)/systolic/systolic_array.sv \
		test_systolic_array_chained.cpp
	mkdir -p $(BUILD_DIR)/test_systolic_array_chained
	$(VERILATOR) $(VFLAGS) \
	  -GSYSTOLIC_ARCH_MODE=1 \
	  -I$(INCLUDE_DIR) -I$(SYSTOLIC_DIR) \
	  --top-module systolic_array \
	  --Mdir $(BUILD_DIR)/test_systolic_array_chained \
	  $(PKG) \
	  $(SRC_DIR)/systolic/systolic_pe.sv \
	  $(SRC_DIR)/systolic/systolic_array.sv \
	  test_systolic_array_chained.cpp \
	  -CFLAGS "-I$(CURDIR)/include $(CXXFLAGS)"
	$(MAKE) -C $(BUILD_DIR)/test_systolic_array_chained -f Vsystolic_array.mk

test_systolic_array_chained: $(BUILD_DIR)/test_systolic_array_chained/Vsystolic_array
	@echo "--- Running chained systolic array tests ---"
	$(BUILD_DIR)/test_systolic_array_chained/Vsystolic_array

# -----------------------------------------------------------------------
# test_systolic_chained: top-level chained MATMUL verification
# -----------------------------------------------------------------------
$(BUILD_DIR)/test_systolic_chained/Vtaccel_top: $(TOP_SIM_DEPS) test_systolic_chained.cpp $(TB_HEADERS)
	mkdir -p $(BUILD_DIR)/test_systolic_chained
	$(VERILATOR) $(VFLAGS) \
	  -GSYSTOLIC_ARCH_MODE=1 \
	  -I$(INCLUDE_DIR) -I$(SYSTOLIC_DIR) \
	  --top-module taccel_top $(TOP_SIM_VFLAGS) \
	  --Mdir $(BUILD_DIR)/test_systolic_chained \
	  $(TOP_SIM_SV) \
	  test_systolic_chained.cpp \
	  -CFLAGS "-I$(CURDIR)/include $(CXXFLAGS)"
	$(MAKE) -C $(BUILD_DIR)/test_systolic_chained -f Vtaccel_top.mk

test_systolic_chained: $(BUILD_DIR)/test_systolic_chained/Vtaccel_top
	@echo "--- Running chained top-level systolic tests ---"
	$(BUILD_DIR)/test_systolic_chained/Vtaccel_top

# -----------------------------------------------------------------------
# test_accum_snapshot_readback: #114 ACCUM-snapshot readback reproducer
# -----------------------------------------------------------------------
$(BUILD_DIR)/test_accum_snapshot_readback/Vtaccel_top: $(TOP_SIM_DEPS) test_accum_snapshot_readback.cpp $(TB_HEADERS)
	mkdir -p $(BUILD_DIR)/test_accum_snapshot_readback
	$(VERILATOR) $(VFLAGS) \
	  -GSYSTOLIC_ARCH_MODE=1 \
	  -I$(INCLUDE_DIR) -I$(SYSTOLIC_DIR) \
	  --top-module taccel_top $(TOP_SIM_VFLAGS) \
	  --Mdir $(BUILD_DIR)/test_accum_snapshot_readback \
	  $(TOP_SIM_SV) \
	  test_accum_snapshot_readback.cpp \
	  -CFLAGS "-I$(CURDIR)/include $(CXXFLAGS)"
	$(MAKE) -C $(BUILD_DIR)/test_accum_snapshot_readback -f Vtaccel_top.mk

test_accum_snapshot_readback: $(BUILD_DIR)/test_accum_snapshot_readback/Vtaccel_top
	@echo "--- Running #114 ACCUM-snapshot readback reproducer ---"
	$(BUILD_DIR)/test_accum_snapshot_readback/Vtaccel_top

# -----------------------------------------------------------------------
# test_fp32_add: synthesizable IEEE-754 binary32 adder, bit-exact gate.
# Standalone — links ONLY fp32_add (no taccel_top); zero risk to the
# proven byte-exact datapath. First brick of the synthesizable SFU library.
# -----------------------------------------------------------------------
$(BUILD_DIR)/test_fp32_add/Vfp32_add: $(FP32_DIR)/fp32_add.sv test_fp32_add.cpp $(TB_HEADERS)
	mkdir -p $(BUILD_DIR)/test_fp32_add
	$(VERILATOR) $(VFLAGS) \
	  --top-module fp32_add \
	  --Mdir $(BUILD_DIR)/test_fp32_add \
	  $(FP32_DIR)/fp32_add.sv \
	  test_fp32_add.cpp \
	  -CFLAGS "$(CXXFLAGS)"
	$(MAKE) -C $(BUILD_DIR)/test_fp32_add -f Vfp32_add.mk

test_fp32_add: $(BUILD_DIR)/test_fp32_add/Vfp32_add
	@echo "--- Running synthesizable fp32_add bit-exact gate ---"
	$(BUILD_DIR)/test_fp32_add/Vfp32_add

# -----------------------------------------------------------------------
# test_fp32_div: 2-stage pipelined fp32_div_p2, bit-exact gate.
# Standalone — links ONLY fp32_div_p2 (no taccel_top). Proves the
# path-cutting divider is byte-identical to the host-float golden before
# any sfu_engine.sv integration.
# -----------------------------------------------------------------------
$(BUILD_DIR)/test_fp32_div/Vfp32_div_p2: $(FP32_DIR)/fp32_div_p2.sv test_fp32_div.cpp $(TB_HEADERS)
	mkdir -p $(BUILD_DIR)/test_fp32_div
	$(VERILATOR) $(VFLAGS) \
	  --top-module fp32_div_p2 \
	  --Mdir $(BUILD_DIR)/test_fp32_div \
	  $(FP32_DIR)/fp32_div_p2.sv \
	  test_fp32_div.cpp \
	  -CFLAGS "$(CXXFLAGS)"
	$(MAKE) -C $(BUILD_DIR)/test_fp32_div -f Vfp32_div_p2.mk

test_fp32_div: $(BUILD_DIR)/test_fp32_div/Vfp32_div_p2
	@echo "--- Running pipelined fp32_div_p2 bit-exact gate ---"
	$(BUILD_DIR)/test_fp32_div/Vfp32_div_p2

# -----------------------------------------------------------------------
# test_fp32_div_p3: 3-stage pipelined fp32_div_p3, bit-exact gate.
# Standalone — links ONLY fp32_div_p3 (no taccel_top). Same byte-exact
# streaming harness as test_fp32_div (the in-flight FIFO auto-handles the
# LATENCY=3 depth).
# -----------------------------------------------------------------------
$(BUILD_DIR)/test_fp32_div_p3/Vfp32_div_p3: $(FP32_DIR)/fp32_div_p3.sv test_fp32_div_p3.cpp $(TB_HEADERS)
	mkdir -p $(BUILD_DIR)/test_fp32_div_p3
	$(VERILATOR) $(VFLAGS) \
	  --top-module fp32_div_p3 \
	  --Mdir $(BUILD_DIR)/test_fp32_div_p3 \
	  $(FP32_DIR)/fp32_div_p3.sv \
	  test_fp32_div_p3.cpp \
	  -CFLAGS "$(CXXFLAGS)"
	$(MAKE) -C $(BUILD_DIR)/test_fp32_div_p3 -f Vfp32_div_p3.mk

test_fp32_div_p3: $(BUILD_DIR)/test_fp32_div_p3/Vfp32_div_p3
	@echo "--- Running pipelined fp32_div_p3 bit-exact gate ---"
	$(BUILD_DIR)/test_fp32_div_p3/Vfp32_div_p3

# -----------------------------------------------------------------------
# test_fp32_div_p4: 4-stage pipelined fp32_div_p4, bit-exact gate.
# Standalone — links ONLY fp32_div_p4 (no taccel_top). Same byte-exact
# streaming harness as test_fp32_div (the in-flight FIFO auto-handles the
# LATENCY=4 depth).
# -----------------------------------------------------------------------
$(BUILD_DIR)/test_fp32_div_p4/Vfp32_div_p4: $(FP32_DIR)/fp32_div_p4.sv test_fp32_div_p4.cpp $(TB_HEADERS)
	mkdir -p $(BUILD_DIR)/test_fp32_div_p4
	$(VERILATOR) $(VFLAGS) \
	  --top-module fp32_div_p4 \
	  --Mdir $(BUILD_DIR)/test_fp32_div_p4 \
	  $(FP32_DIR)/fp32_div_p4.sv \
	  test_fp32_div_p4.cpp \
	  -CFLAGS "$(CXXFLAGS)"
	$(MAKE) -C $(BUILD_DIR)/test_fp32_div_p4 -f Vfp32_div_p4.mk

test_fp32_div_p4: $(BUILD_DIR)/test_fp32_div_p4/Vfp32_div_p4
	@echo "--- Running pipelined fp32_div_p4 bit-exact gate ---"
	$(BUILD_DIR)/test_fp32_div_p4/Vfp32_div_p4

# -----------------------------------------------------------------------
# test_fp32_div_p5: 5-stage pipelined fp32_div_p5, bit-exact gate.
# Standalone — links ONLY fp32_div_p5 (no taccel_top). Same byte-exact
# streaming harness as test_fp32_div (the in-flight FIFO auto-handles the
# LATENCY=5 depth).
# -----------------------------------------------------------------------
$(BUILD_DIR)/test_fp32_div_p5/Vfp32_div_p5: $(FP32_DIR)/fp32_div_p5.sv test_fp32_div_p5.cpp $(TB_HEADERS)
	mkdir -p $(BUILD_DIR)/test_fp32_div_p5
	$(VERILATOR) $(VFLAGS) \
	  --top-module fp32_div_p5 \
	  --Mdir $(BUILD_DIR)/test_fp32_div_p5 \
	  $(FP32_DIR)/fp32_div_p5.sv \
	  test_fp32_div_p5.cpp \
	  -CFLAGS "$(CXXFLAGS)"
	$(MAKE) -C $(BUILD_DIR)/test_fp32_div_p5 -f Vfp32_div_p5.mk

test_fp32_div_p5: $(BUILD_DIR)/test_fp32_div_p5/Vfp32_div_p5
	@echo "--- Running pipelined fp32_div_p5 bit-exact gate ---"
	$(BUILD_DIR)/test_fp32_div_p5/Vfp32_div_p5

# -----------------------------------------------------------------------
# test_fp32_div_p6: 6-stage pipelined fp32_div_p6, bit-exact gate.
# Standalone — links ONLY fp32_div_p6 (no taccel_top). Same byte-exact
# streaming harness as test_fp32_div (the in-flight FIFO auto-handles the
# LATENCY=6 depth). Lever E fmax cluster.
# -----------------------------------------------------------------------
$(BUILD_DIR)/test_fp32_div_p6/Vfp32_div_p6: $(FP32_DIR)/fp32_div_p6.sv test_fp32_div_p6.cpp $(TB_HEADERS)
	mkdir -p $(BUILD_DIR)/test_fp32_div_p6
	$(VERILATOR) $(VFLAGS) \
	  --top-module fp32_div_p6 \
	  --Mdir $(BUILD_DIR)/test_fp32_div_p6 \
	  $(FP32_DIR)/fp32_div_p6.sv \
	  test_fp32_div_p6.cpp \
	  -CFLAGS "$(CXXFLAGS)"
	$(MAKE) -C $(BUILD_DIR)/test_fp32_div_p6 -f Vfp32_div_p6.mk

test_fp32_div_p6: $(BUILD_DIR)/test_fp32_div_p6/Vfp32_div_p6
	@echo "--- Running pipelined fp32_div_p6 bit-exact gate ---"
	$(BUILD_DIR)/test_fp32_div_p6/Vfp32_div_p6

# -----------------------------------------------------------------------
# test_fp32_sqrt: 2-stage pipelined fp32_sqrt_p2, bit-exact gate.
# Standalone — links ONLY fp32_sqrt_p2 (no taccel_top). Proves the
# path-cutting sqrt is byte-identical to the host-float golden before
# any sfu_engine.sv integration.
# -----------------------------------------------------------------------
$(BUILD_DIR)/test_fp32_sqrt/Vfp32_sqrt_p2: $(FP32_DIR)/fp32_sqrt_p2.sv test_fp32_sqrt.cpp $(TB_HEADERS)
	mkdir -p $(BUILD_DIR)/test_fp32_sqrt
	$(VERILATOR) $(VFLAGS) \
	  --top-module fp32_sqrt_p2 \
	  --Mdir $(BUILD_DIR)/test_fp32_sqrt \
	  $(FP32_DIR)/fp32_sqrt_p2.sv \
	  test_fp32_sqrt.cpp \
	  -CFLAGS "$(CXXFLAGS)"
	$(MAKE) -C $(BUILD_DIR)/test_fp32_sqrt -f Vfp32_sqrt_p2.mk

test_fp32_sqrt: $(BUILD_DIR)/test_fp32_sqrt/Vfp32_sqrt_p2
	@echo "--- Running pipelined fp32_sqrt_p2 bit-exact gate ---"
	$(BUILD_DIR)/test_fp32_sqrt/Vfp32_sqrt_p2

# -----------------------------------------------------------------------
# test_fp32_sqrt_p3: 3-stage pipelined fp32_sqrt_p3, bit-exact gate.
# Standalone — links ONLY fp32_sqrt_p3 (no taccel_top). Proves the
# 3-way path-cut sqrt is byte-identical to the host-float golden before
# any sfu_engine.sv integration.
# -----------------------------------------------------------------------
$(BUILD_DIR)/test_fp32_sqrt_p3/Vfp32_sqrt_p3: $(FP32_DIR)/fp32_sqrt_p3.sv test_fp32_sqrt_p3.cpp $(TB_HEADERS)
	mkdir -p $(BUILD_DIR)/test_fp32_sqrt_p3
	$(VERILATOR) $(VFLAGS) \
	  --top-module fp32_sqrt_p3 \
	  --Mdir $(BUILD_DIR)/test_fp32_sqrt_p3 \
	  $(FP32_DIR)/fp32_sqrt_p3.sv \
	  test_fp32_sqrt_p3.cpp \
	  -CFLAGS "$(CXXFLAGS)"
	$(MAKE) -C $(BUILD_DIR)/test_fp32_sqrt_p3 -f Vfp32_sqrt_p3.mk

test_fp32_sqrt_p3: $(BUILD_DIR)/test_fp32_sqrt_p3/Vfp32_sqrt_p3
	@echo "--- Running pipelined fp32_sqrt_p3 bit-exact gate ---"
	$(BUILD_DIR)/test_fp32_sqrt_p3/Vfp32_sqrt_p3

# -----------------------------------------------------------------------
# test_fp32_sqrt_p4: 4-stage pipelined fp32_sqrt_p4, bit-exact gate.
# Standalone — links ONLY fp32_sqrt_p4 (no taccel_top). Proves the
# 4-way path-cut sqrt is byte-identical to the host-float golden before
# any sfu_engine.sv integration.
# -----------------------------------------------------------------------
$(BUILD_DIR)/test_fp32_sqrt_p4/Vfp32_sqrt_p4: $(FP32_DIR)/fp32_sqrt_p4.sv test_fp32_sqrt_p4.cpp $(TB_HEADERS)
	mkdir -p $(BUILD_DIR)/test_fp32_sqrt_p4
	$(VERILATOR) $(VFLAGS) \
	  --top-module fp32_sqrt_p4 \
	  --Mdir $(BUILD_DIR)/test_fp32_sqrt_p4 \
	  $(FP32_DIR)/fp32_sqrt_p4.sv \
	  test_fp32_sqrt_p4.cpp \
	  -CFLAGS "$(CXXFLAGS)"
	$(MAKE) -C $(BUILD_DIR)/test_fp32_sqrt_p4 -f Vfp32_sqrt_p4.mk

test_fp32_sqrt_p4: $(BUILD_DIR)/test_fp32_sqrt_p4/Vfp32_sqrt_p4
	@echo "--- Running pipelined fp32_sqrt_p4 bit-exact gate ---"
	$(BUILD_DIR)/test_fp32_sqrt_p4/Vfp32_sqrt_p4

# -----------------------------------------------------------------------
# test_fp32_sqrt_p6: 6-stage pipelined fp32_sqrt_p6, bit-exact gate.
# Standalone — links ONLY fp32_sqrt_p6 (no taccel_top). Unpack-isolated +
# tail-split sqrt; proves byte-identical to the host-float golden.
# -----------------------------------------------------------------------
$(BUILD_DIR)/test_fp32_sqrt_p6/Vfp32_sqrt_p6: $(FP32_DIR)/fp32_sqrt_p6.sv test_fp32_sqrt_p6.cpp $(TB_HEADERS)
	mkdir -p $(BUILD_DIR)/test_fp32_sqrt_p6
	$(VERILATOR) $(VFLAGS) \
	  --top-module fp32_sqrt_p6 \
	  --Mdir $(BUILD_DIR)/test_fp32_sqrt_p6 \
	  $(FP32_DIR)/fp32_sqrt_p6.sv \
	  test_fp32_sqrt_p6.cpp \
	  -CFLAGS "$(CXXFLAGS)"
	$(MAKE) -C $(BUILD_DIR)/test_fp32_sqrt_p6 -f Vfp32_sqrt_p6.mk

test_fp32_sqrt_p6: $(BUILD_DIR)/test_fp32_sqrt_p6/Vfp32_sqrt_p6
	@echo "--- Running pipelined fp32_sqrt_p6 bit-exact gate ---"
	$(BUILD_DIR)/test_fp32_sqrt_p6/Vfp32_sqrt_p6

# -----------------------------------------------------------------------
# test_fp32_exp_p18: 18-stage pipelined fp32_exp_p18, bit-exact gate (T3 step 0).
# Unlike the div/sqrt pipes, the golden is the COMBINATIONAL fp32_exp RTL (a
# banded approximation), not a host-float, since this is a PURE RETIMING of it.
# The tb top instantiates BOTH cores from the same `a`; the harness asserts the
# pipelined output (LATENCY=18) is byte-identical to the combinational one.
# Needs fp32_add + fp32_mul + fp32_exp + fp32_exp_p18 in read order.
# -----------------------------------------------------------------------
$(BUILD_DIR)/test_fp32_exp_p18/Vfp32_exp_p18_tb: $(FP32_DIR)/fp32_exp_p18.sv $(FP32_DIR)/fp32_exp.sv $(FP32_DIR)/fp32_add.sv $(FP32_DIR)/fp32_mul.sv fp32_exp_p18_tb.sv test_fp32_exp_p18.cpp $(TB_HEADERS)
	mkdir -p $(BUILD_DIR)/test_fp32_exp_p18
	$(VERILATOR) $(VFLAGS) \
	  --top-module fp32_exp_p18_tb \
	  --Mdir $(BUILD_DIR)/test_fp32_exp_p18 \
	  $(FP32_DIR)/fp32_add.sv $(FP32_DIR)/fp32_mul.sv \
	  $(FP32_DIR)/fp32_exp.sv $(FP32_DIR)/fp32_exp_p18.sv \
	  fp32_exp_p18_tb.sv \
	  test_fp32_exp_p18.cpp \
	  -CFLAGS "$(CXXFLAGS)"
	$(MAKE) -C $(BUILD_DIR)/test_fp32_exp_p18 -f Vfp32_exp_p18_tb.mk

test_fp32_exp_p18: $(BUILD_DIR)/test_fp32_exp_p18/Vfp32_exp_p18_tb
	@echo "--- Running pipelined fp32_exp_p18 bit-exact gate ---"
	$(BUILD_DIR)/test_fp32_exp_p18/Vfp32_exp_p18_tb

# -----------------------------------------------------------------------
# test_fp32_gelu_p33: 33-stage pipelined fp32_gelu_p33, bit-exact gate
# (fmax campaign rung 0, phase 0d). Same shape as test_fp32_exp_p18: the
# golden is the COMBINATIONAL fp32_gelu_new RTL (a measured-band
# approximation), since this is a PURE RETIMING of it. The tb top
# instantiates BOTH cores from the same `a`; the harness asserts the
# pipelined output (LATENCY=33) is byte-identical to the combinational one,
# including under valid_in bubbles (the 32-deep x delay line's alignment
# invariant is only observable when the input stream has gaps).
# Needs add + mul + exp + exp_p18 + div + div_p6 + gelu_new in read order.
# -----------------------------------------------------------------------
$(BUILD_DIR)/test_fp32_gelu_p33/Vfp32_gelu_p33_tb: $(FP32_DIR)/fp32_gelu_p33.sv $(FP32_DIR)/fp32_gelu_new.sv $(FP32_DIR)/fp32_exp_p18.sv $(FP32_DIR)/fp32_exp.sv $(FP32_DIR)/fp32_div_p6.sv $(FP32_DIR)/fp32_div.sv $(FP32_DIR)/fp32_add.sv $(FP32_DIR)/fp32_mul.sv fp32_gelu_p33_tb.sv test_fp32_gelu_p33.cpp $(TB_HEADERS)
	mkdir -p $(BUILD_DIR)/test_fp32_gelu_p33
	$(VERILATOR) $(VFLAGS) \
	  --top-module fp32_gelu_p33_tb \
	  --Mdir $(BUILD_DIR)/test_fp32_gelu_p33 \
	  $(FP32_DIR)/fp32_add.sv $(FP32_DIR)/fp32_mul.sv \
	  $(FP32_DIR)/fp32_div.sv $(FP32_DIR)/fp32_div_p6.sv \
	  $(FP32_DIR)/fp32_exp.sv $(FP32_DIR)/fp32_exp_p18.sv \
	  $(FP32_DIR)/fp32_gelu_new.sv $(FP32_DIR)/fp32_gelu_p33.sv \
	  fp32_gelu_p33_tb.sv \
	  test_fp32_gelu_p33.cpp \
	  -CFLAGS "$(CXXFLAGS)"
	$(MAKE) -C $(BUILD_DIR)/test_fp32_gelu_p33 -f Vfp32_gelu_p33_tb.mk

test_fp32_gelu_p33: $(BUILD_DIR)/test_fp32_gelu_p33/Vfp32_gelu_p33_tb
	@echo "--- Running pipelined fp32_gelu_p33 bit-exact gate ---"
	$(BUILD_DIR)/test_fp32_gelu_p33/Vfp32_gelu_p33_tb

# -----------------------------------------------------------------------
# test_systolic_query: focused chained query-projection regression
# -----------------------------------------------------------------------
$(BUILD_DIR)/test_systolic_query/Vtaccel_top: $(TOP_SIM_DEPS) test_systolic_query.cpp $(TB_HEADERS)
	mkdir -p $(BUILD_DIR)/test_systolic_query
	$(VERILATOR) $(VFLAGS) \
	  -GSYSTOLIC_ARCH_MODE=1 \
	  -I$(INCLUDE_DIR) -I$(SYSTOLIC_DIR) \
	  --top-module taccel_top $(TOP_SIM_VFLAGS) \
	  --Mdir $(BUILD_DIR)/test_systolic_query \
	  $(TOP_SIM_SV) \
	  test_systolic_query.cpp \
	  -CFLAGS "-I$(CURDIR)/include $(CXXFLAGS)"
	$(MAKE) -C $(BUILD_DIR)/test_systolic_query -f Vtaccel_top.mk

test_systolic_query: $(BUILD_DIR)/test_systolic_query/Vtaccel_top
	@echo "--- Running focused chained query systolic regression ---"
	$(BUILD_DIR)/test_systolic_query/Vtaccel_top

# -----------------------------------------------------------------------
# test_systolic_qkt_{basic,replay,padded}: R4-split QK^T regressions.
# The pre-split monolithic test_systolic_qkt.cpp (3,672 LOC, 31 tests) was
# divided into topic-based translation units. Shared helpers
# live in include/systolic_qkt_utils.h. Each split file builds its own
# Verilator-wrapped binary; the aggregate `test_systolic_qkt` target runs
# all current splits for backward compatibility with the old target name.
# -----------------------------------------------------------------------
define QKT_SPLIT_RULES
$$(BUILD_DIR)/test_systolic_qkt_$(1)/Vtaccel_top: $$(TOP_SIM_DEPS) test_systolic_qkt_$(1).cpp $$(TB_HEADERS)
	mkdir -p $$(BUILD_DIR)/test_systolic_qkt_$(1)
	$$(VERILATOR) $$(VFLAGS) \
	  -GSYSTOLIC_ARCH_MODE=1 \
	  -I$$(INCLUDE_DIR) -I$$(SYSTOLIC_DIR) \
	  --top-module taccel_top $$(TOP_SIM_VFLAGS) \
	  --Mdir $$(BUILD_DIR)/test_systolic_qkt_$(1) \
	  $$(TOP_SIM_SV) \
	  test_systolic_qkt_$(1).cpp \
	  -CFLAGS "-I$$(CURDIR)/include $$(CXXFLAGS)"
	$$(MAKE) -C $$(BUILD_DIR)/test_systolic_qkt_$(1) -f Vtaccel_top.mk

test_systolic_qkt_$(1): $$(BUILD_DIR)/test_systolic_qkt_$(1)/Vtaccel_top
	@echo "--- Running QK^T $(1) regressions ---"
	@$$(BUILD_DIR)/test_systolic_qkt_$(1)/Vtaccel_top; rc=$$$$?; \
	if [ $$$$rc -eq 77 ]; then \
	  if [ "$$(REQUIRE_QKT_REPLAY)" = "1" ]; then \
	    echo "FAIL: QK^T $(1) ran 0 cases and REQUIRE_QKT_REPLAY=1 (set RTL_QKT_REPLAY_DIR)"; exit 1; \
	  fi; \
	  echo "SKIPPED (not a pass): QK^T $(1) ran 0 cases; set RTL_QKT_REPLAY_DIR to run them"; exit 0; \
	fi; exit $$$$rc
endef

$(eval $(call QKT_SPLIT_RULES,basic))
$(eval $(call QKT_SPLIT_RULES,replay))
$(eval $(call QKT_SPLIT_RULES,padded))

# A split binary exits 77 when every one of its cases was skipped because
# RTL_QKT_REPLAY_DIR (an external captured dataset) is unset. That is
# reported as SKIPPED, never as a pass; REQUIRE_QKT_REPLAY=1 turns it into a
# failure for environments that are supposed to have the dataset.
REQUIRE_QKT_REPLAY ?= 0

# Aggregate target — runs all current split binaries.
test_systolic_qkt: test_systolic_qkt_basic test_systolic_qkt_replay \
                   test_systolic_qkt_padded

# -----------------------------------------------------------------------
# test_addr_raw_hazard: BUG1 reproducer — SET_ADDR_HI → LOAD RAW hazard.
# Requires 512 MB DRAM so both test regions (HI=0 and HI=1) are in-bounds.
# Pre-fix:  raw_hazard_consecutive FAILS (stale HI sampled → wrong address).
# Post-fix: all three sub-tests PASS.
# -----------------------------------------------------------------------
$(BUILD_DIR)/test_addr_raw_hazard/Vtaccel_top: $(TOP_SIM_DEPS) test_addr_raw_hazard.cpp $(TB_HEADERS)
	mkdir -p $(BUILD_DIR)/test_addr_raw_hazard
	$(VERILATOR) $(VFLAGS) \
	  -GSYSTOLIC_ARCH_MODE=$(SYSTOLIC_ARCH_MODE) \
	  -GDRAM_SIZE=536870912 \
	  -I$(INCLUDE_DIR) -I$(SYSTOLIC_DIR) \
	  --top-module taccel_top $(TOP_SIM_VFLAGS) \
	  --Mdir $(BUILD_DIR)/test_addr_raw_hazard \
	  $(TOP_SIM_SV) \
	  test_addr_raw_hazard.cpp \
	  -CFLAGS "-I$(CURDIR)/include $(CXXFLAGS)"
	$(MAKE) -C $(BUILD_DIR)/test_addr_raw_hazard -f Vtaccel_top.mk

test_addr_raw_hazard: $(BUILD_DIR)/test_addr_raw_hazard/Vtaccel_top
	@echo "--- Running addr RAW hazard tests ---"
	$(BUILD_DIR)/test_addr_raw_hazard/Vtaccel_top

# -----------------------------------------------------------------------
# synth-check: complete-core sv2v + Yosys elaboration/synthesizability gate.
# It resolves the real SFU/helper hierarchy but does not technology-map it.
# Technology-mapped SKY130 synthesis and timing live under rtl/asic/.
# -----------------------------------------------------------------------
SYNTH_DIR    := ../synth
SYNTH_SCRIPT := $(SYNTH_DIR)/synth_check.ys
SYNTH_BUILD  := $(BUILD_DIR)/synth
SV2V_OUT     := $(SYNTH_BUILD)/design_full.v

# sv2v adapts SystemVerilog (packages, enums, ANSI ports, import pkg::*) to
# Verilog-2005 that Yosys's built-in frontend parses. Yosys then runs the
# synth-check script (hierarchy -> check -> stat).
$(SV2V_OUT): $(CONTROL_DEPS)
	mkdir -p $(SYNTH_BUILD)
	sv2v -DSFU_SYNTH_NO_DPI -I$(INCLUDE_DIR) -I$(SYSTOLIC_DIR) $(CONTROL_SV) -w $(SV2V_OUT)

synth-check: $(SV2V_OUT)
	@echo "--- yosys generic synthesizability gate (taccel_top) ---"
	yosys -p "read_verilog $(SV2V_OUT); script $(SYNTH_SCRIPT)"

# Focused fetch tests compile only the fetch unit; both cache configurations
# exercise the same protocol, coherence, and architectural fault contract.
$(BUILD_DIR)/test_fetch_buffer/Vfetch_unit: $(PKG) $(SRC_DIR)/fetch_unit.sv test_fetch.cpp include/tb_coverage.h Makefile
	mkdir -p $(BUILD_DIR)/test_fetch_buffer
	$(VERILATOR) $(VFLAGS) -I$(INCLUDE_DIR) --top-module fetch_unit \
	  -GFETCH_BUFFER_ENABLE="1'b1" --Mdir $(BUILD_DIR)/test_fetch_buffer \
	  $(PKG) $(SRC_DIR)/fetch_unit.sv test_fetch.cpp \
	  -CFLAGS "$(CXXFLAGS) -DTEST_FETCH_BUFFER_ENABLE=1"

test_fetch_buffer: $(BUILD_DIR)/test_fetch_buffer/Vfetch_unit
	$(BUILD_DIR)/test_fetch_buffer/Vfetch_unit

$(BUILD_DIR)/test_fetch_no_buffer/Vfetch_unit: $(PKG) $(SRC_DIR)/fetch_unit.sv test_fetch.cpp include/tb_coverage.h Makefile
	mkdir -p $(BUILD_DIR)/test_fetch_no_buffer
	$(VERILATOR) $(VFLAGS) -I$(INCLUDE_DIR) --top-module fetch_unit \
	  -GFETCH_BUFFER_ENABLE="1'b0" --Mdir $(BUILD_DIR)/test_fetch_no_buffer \
	  $(PKG) $(SRC_DIR)/fetch_unit.sv test_fetch.cpp \
	  -CFLAGS "$(CXXFLAGS) -DTEST_FETCH_BUFFER_ENABLE=0"

test_fetch_no_buffer: $(BUILD_DIR)/test_fetch_no_buffer/Vfetch_unit
	$(BUILD_DIR)/test_fetch_no_buffer/Vfetch_unit

# -----------------------------------------------------------------------
# Standalone bit-exact gates for the five combinational FP32 / conversion
# primitives that the chip instantiates but that lost their benches with the
# `_pipe` wrappers (R7): fp32_mul, fp16_to_fp32, fp32_to_fp16, i32_to_fp32,
# fp32_quantize_i8. Each links ONLY its own module (no taccel_top) and
# compares it bit-for-bit against an independent host oracle; the benches
# include no include/*.h, so $(TB_HEADERS) is not a prerequisite.
# -----------------------------------------------------------------------

# test_fp32_mul: host IEEE-754 float multiply (RNE). Special-value cross
# matrix, CONSTRUCTED exact rounding ties (normal and subnormal results, both
# directions), overflow / underflow boundaries, 11M random pairs.
$(BUILD_DIR)/test_fp32_mul/Vfp32_mul: $(FP32_DIR)/fp32_mul.sv test_fp32_mul.cpp Makefile
	mkdir -p $(BUILD_DIR)/test_fp32_mul
	$(VERILATOR) $(VFLAGS) \
	  --top-module fp32_mul \
	  --Mdir $(BUILD_DIR)/test_fp32_mul \
	  $(FP32_DIR)/fp32_mul.sv \
	  test_fp32_mul.cpp \
	  -CFLAGS "$(CXXFLAGS)"
	$(MAKE) -C $(BUILD_DIR)/test_fp32_mul -f Vfp32_mul.mk

test_fp32_mul: $(BUILD_DIR)/test_fp32_mul/Vfp32_mul
	@echo "--- Running fp32_mul bit-exact gate ---"
	$(BUILD_DIR)/test_fp32_mul/Vfp32_mul

# test_fp16_to_fp32: EXHAUSTIVE (all 65,536 inputs) against a conversion
# written from the IEEE-754 binary16 value definition, cross-checked against
# the compiler's _Float16 where available.
$(BUILD_DIR)/test_fp16_to_fp32/Vfp16_to_fp32: $(FP32_DIR)/fp16_to_fp32.sv test_fp16_to_fp32.cpp Makefile
	mkdir -p $(BUILD_DIR)/test_fp16_to_fp32
	$(VERILATOR) $(VFLAGS) \
	  --top-module fp16_to_fp32 \
	  --Mdir $(BUILD_DIR)/test_fp16_to_fp32 \
	  $(FP32_DIR)/fp16_to_fp32.sv \
	  test_fp16_to_fp32.cpp \
	  -CFLAGS "$(CXXFLAGS)"
	$(MAKE) -C $(BUILD_DIR)/test_fp16_to_fp32 -f Vfp16_to_fp32.mk

test_fp16_to_fp32: $(BUILD_DIR)/test_fp16_to_fp32/Vfp16_to_fp32
	@echo "--- Running fp16_to_fp32 exhaustive bit-exact gate ---"
	$(BUILD_DIR)/test_fp16_to_fp32/Vfp16_to_fp32

# test_fp32_to_fp16: nearest-representable-value reference (ties to even)
# built from the binary16 value table. Every FP16 value and every FP16
# rounding midpoint with their +-1-ULP FP32 neighbours, overflow / underflow
# boundaries, 11M random.
$(BUILD_DIR)/test_fp32_to_fp16/Vfp32_to_fp16: $(FP32_DIR)/fp32_to_fp16.sv test_fp32_to_fp16.cpp Makefile
	mkdir -p $(BUILD_DIR)/test_fp32_to_fp16
	$(VERILATOR) $(VFLAGS) \
	  --top-module fp32_to_fp16 \
	  --Mdir $(BUILD_DIR)/test_fp32_to_fp16 \
	  $(FP32_DIR)/fp32_to_fp16.sv \
	  test_fp32_to_fp16.cpp \
	  -CFLAGS "$(CXXFLAGS)"
	$(MAKE) -C $(BUILD_DIR)/test_fp32_to_fp16 -f Vfp32_to_fp16.mk

test_fp32_to_fp16: $(BUILD_DIR)/test_fp32_to_fp16/Vfp32_to_fp16
	@echo "--- Running fp32_to_fp16 bit-exact gate ---"
	$(BUILD_DIR)/test_fp32_to_fp16/Vfp32_to_fp16

# test_i32_to_fp32: host (float)int32_t. All +-2^k and +-(2^k+-1), a full
# window around every 2^24..2^31 rounding boundary, constructed ties in both
# directions, 11M random incl. log-uniform magnitudes.
$(BUILD_DIR)/test_i32_to_fp32/Vi32_to_fp32: $(FP32_DIR)/i32_to_fp32.sv test_i32_to_fp32.cpp Makefile
	mkdir -p $(BUILD_DIR)/test_i32_to_fp32
	$(VERILATOR) $(VFLAGS) \
	  --top-module i32_to_fp32 \
	  --Mdir $(BUILD_DIR)/test_i32_to_fp32 \
	  $(FP32_DIR)/i32_to_fp32.sv \
	  test_i32_to_fp32.cpp \
	  -CFLAGS "$(CXXFLAGS)"
	$(MAKE) -C $(BUILD_DIR)/test_i32_to_fp32 -f Vi32_to_fp32.mk

test_i32_to_fp32: $(BUILD_DIR)/test_i32_to_fp32/Vi32_to_fp32
	@echo "--- Running i32_to_fp32 bit-exact gate ---"
	$(BUILD_DIR)/test_i32_to_fp32/Vi32_to_fp32

# test_fp32_quantize_i8: host nearbyintf (ties to even) + clamp to
# [-128, 127], NaN -> 0. Every half-integer and integer around the int8
# range with +-1-ULP neighbours, specials, 11M random.
$(BUILD_DIR)/test_fp32_quantize_i8/Vfp32_quantize_i8: $(FP32_DIR)/fp32_quantize_i8.sv test_fp32_quantize_i8.cpp Makefile
	mkdir -p $(BUILD_DIR)/test_fp32_quantize_i8
	$(VERILATOR) $(VFLAGS) \
	  --top-module fp32_quantize_i8 \
	  --Mdir $(BUILD_DIR)/test_fp32_quantize_i8 \
	  $(FP32_DIR)/fp32_quantize_i8.sv \
	  test_fp32_quantize_i8.cpp \
	  -CFLAGS "$(CXXFLAGS)"
	$(MAKE) -C $(BUILD_DIR)/test_fp32_quantize_i8 -f Vfp32_quantize_i8.mk

test_fp32_quantize_i8: $(BUILD_DIR)/test_fp32_quantize_i8/Vfp32_quantize_i8
	@echo "--- Running fp32_quantize_i8 bit-exact gate ---"
	$(BUILD_DIR)/test_fp32_quantize_i8/Vfp32_quantize_i8

# -----------------------------------------------------------------------
# test_systolic_vectors: generated MATMUL shape/data sweep. The generator
# checks its NumPy integer oracle against the golden simulator for every
# case, then the chained top-level bench replays the vectors and compares
# every INT32 result element (plus the untouched rest of all three SRAMs).
# Reuses the test_systolic_chained binary; no extra build directory.
# -----------------------------------------------------------------------
test_systolic_vectors: $(BUILD_DIR)/test_systolic_chained/Vtaccel_top gen_matmul_vectors.py
	$(PYTHON) gen_matmul_vectors.py --out $(BUILD_DIR)/matmul_vectors.bin
	$(BUILD_DIR)/test_systolic_chained/Vtaccel_top --vectors $(BUILD_DIR)/matmul_vectors.bin

# -----------------------------------------------------------------------
# test_sfu_vectors: generated multi-shape vectors for every legal gen-2 SFU
# opcode (0x17-0x1F except the illegal 0x1C). The generator drives the frozen
# golden simulator; three test_sfu builds replay each case and compare every
# output element, the destination guard rows and all 16 scale registers:
#   test_sfu               DPI reference (both engines mode 0)
#   test_sfu_synth         synthesizable SFU, no SFU_SYNTH_NO_DPI
#   test_sfu_helper_synth  both engines mode 1; with SFU_SYNTH_NO_DPI (see
#                          NODPI_BUILDS) this is the as-synthesized design
# Exact ops are bit-exact; GELU is held to its 3-ULP band and prints its
# FP16-ULP distribution. Reuses the three existing binaries; no extra build
# directory. All three builds always run (their results can differ); any
# failure fails the target. Every generated class runs; there is no opt-out.
#
# SFU_VECTORS_SOFTMAX_MODE: how the visible-key elements of the generated
# masked-softmax tiles are compared. The frozen 0-ULP softmax policy was
# established on one fixture; on these generated tiles RTL and golden differ
# by 1 ULP on 10 of 93,332 visible elements (measured 2026-12-28, identical
# on all three builds):
#   ceiling=N   fail a tile that has an element more than N ULP away
#   report      print the ULP distances per tile, never fail on them
# The default, ceiling=1, is a regression ratchet set at that measured
# maximum. It is not an accuracy band and it changes no frozen band: the ten
# 1-ULP elements are an open finding (docs/project_status.md).
# In both modes masked positions, the all-equal-keys tiles (exact by
# construction), non-finite encodings, signed zeros and the guard rows are
# compared bit-exactly, and one "SOFTMAX SUMMARY" line per build gives the
# element count at each ULP distance.
# -----------------------------------------------------------------------
SFU_VECTORS_SOFTMAX_MODE ?= ceiling=1
test_sfu_vectors: $(BUILD_DIR)/test_sfu/Vtaccel_top $(BUILD_DIR)/test_sfu_synth/Vtaccel_top $(BUILD_DIR)/test_sfu_helper_synth/Vtaccel_top gen_sfu_vectors.py
	$(PYTHON) gen_sfu_vectors.py --out $(BUILD_DIR)/sfu_vectors.bin
	@rc=0; for b in test_sfu test_sfu_synth test_sfu_helper_synth; do \
	  echo "=== test_sfu_vectors: $$b ==="; \
	  $(BUILD_DIR)/$$b/Vtaccel_top --vectors $(BUILD_DIR)/sfu_vectors.bin \
	    --softmax-mode $(SFU_VECTORS_SOFTMAX_MODE) || rc=1; \
	done; exit $$rc

# -----------------------------------------------------------------------
# test_sva_scenarios: reach the antecedents of the simulation-only assertions.
#
# Directed programs that reach the antecedents of the simulation-only
# assertions (rtl/common/src/assertions/taccel_sva.sv) which the other
# taccel_top benches do not reach: AXI backpressure without a C++ protocol
# checker in front, extra clocks after done/fault, a second instruction issued
# behind a busy STORE, out-of-range systolic drain, same-buffer Port A/Port S
# use. The assertions are the checkers; the bench itself only expects "halts
# cleanly" or "faults with code N".
#
# The last step is a canary: this bench is built with
# +define+TACCEL_SVA_SELFTEST, and with +sva_selftest the checker's self-test
# assertion (a_selftest_canary) must stop the run. It fails the target if the
# build has no active assertions (e.g. --assert was dropped).
#
# Always built with the checker and --assert (SVA=0 does not apply here).
# Needs rtl/verilator/test_sva_scenarios.cpp and the checker file; works with
# or without the TOP_SIM_* variables of the main Makefile.
# -----------------------------------------------------------------------
SVA_SCN_CPP ?= test_sva_scenarios.cpp

.PHONY: test_sva_scenarios
$(BUILD_DIR)/test_sva_scenarios/Vtaccel_top: $(CONTROL_DEPS) $(SVA_SV) $(SVA_SCN_CPP) $(TB_HEADERS)
	mkdir -p $(BUILD_DIR)/test_sva_scenarios
	$(VERILATOR) $(VFLAGS) \
	  -GSYSTOLIC_ARCH_MODE=1 \
	  -I$(INCLUDE_DIR) -I$(SYSTOLIC_DIR) \
	  --top-module taccel_top --assert +define+TACCEL_SVA_SELFTEST \
	  --Mdir $(BUILD_DIR)/test_sva_scenarios \
	  $(CONTROL_SV) $(SVA_SV) \
	  $(SVA_SCN_CPP) \
	  -CFLAGS "-I$(CURDIR)/include $(CXXFLAGS)"
	$(MAKE) -C $(BUILD_DIR)/test_sva_scenarios -f Vtaccel_top.mk

test_sva_scenarios: $(BUILD_DIR)/test_sva_scenarios/Vtaccel_top
	@echo "--- Running assertion scenario bench ---"
	$(BUILD_DIR)/test_sva_scenarios/Vtaccel_top all
	@echo "--- Canary: +sva_selftest must stop the run on a_selftest_canary ---"
	@out=$$($(BUILD_DIR)/test_sva_scenarios/Vtaccel_top done_post +sva_selftest 2>&1); rc=$$?; \
	if [ $$rc -ne 0 ] && echo "$$out" | grep -q 'Assertion failed in TOP.taccel_top.u_taccel_sva.a_selftest_canary'; then \
	  echo "PASS: canary stopped on a_selftest_canary (exit status $$rc)"; \
	else \
	  echo "FAIL: canary did not stop on a_selftest_canary (exit status $$rc); assertions are not active in this build"; \
	  exit 1; \
	fi

# -----------------------------------------------------------------------
# verify-rtl / verify: the single entry points.
#
# `all` is kept as the historical fast subset (six benches, SFU and helpers in
# DPI/reference mode only). It does NOT build the synthesizable (mode-1) SFU or
# helper datapaths, the buffered DMA/fetch configurations, the chained systolic
# benches or any fp32 primitive bench. `verify-rtl` runs every native bench in
# this Makefile; `verify` adds the mode-1 program runner and the required
# software + RTL-vs-golden co-simulation profile. Add every new bench target to
# VERIFY_RTL_TARGETS so that it cannot be silently left out of the gate.
# -----------------------------------------------------------------------
VERIFY_RTL_TARGETS := all \
    test_sfu_synth test_helpers_synth test_sfu_helper_synth test_ln_quality \
    test_dma_buffer test_fetch_buffer test_fetch_no_buffer test_addr_raw_hazard \
    test_systolic_array_chained test_systolic_chained \
    test_accum_snapshot_readback test_systolic_query test_systolic_qkt \
    test_fp32_add \
    test_fp32_div test_fp32_div_p3 test_fp32_div_p4 test_fp32_div_p5 test_fp32_div_p6 \
    test_fp32_sqrt test_fp32_sqrt_p3 test_fp32_sqrt_p4 test_fp32_sqrt_p6 \
    test_fp32_exp_p18 test_fp32_gelu_p33 \
    test_fp32_mul test_fp16_to_fp32 test_fp32_to_fp16 test_i32_to_fp32 test_fp32_quantize_i8 \
    test_systolic_vectors test_sva_scenarios test_sfu_vectors

verify-rtl: $(VERIFY_RTL_TARGETS)
	@echo "=== verify-rtl: every native bench passed ==="

# PYTHON may be a path relative to this directory (the default) or a bare
# command name; the recipes below run from the repository root.
REPO_ROOT_DIR := ../..
PYTHON_ABS    := $(if $(findstring /,$(PYTHON)),$(abspath $(PYTHON)),$(PYTHON))
TINY_FIXTURE  := software/tests/fixtures/generated/nanogpt_shakespeare_char_d128_l2.pt

# verify-cosim: the mode-1 program runner plus the required software profile,
# which contains the RTL-vs-golden co-simulation. The tiny fixture is generated
# if absent and always validated against its tracked pin; generating it does
# not modify any tracked file.
verify-cosim: run_program_synth
	cd $(REPO_ROOT_DIR) && { test -f $(TINY_FIXTURE) || \
	  PYTHONPATH=software $(PYTHON_ABS) software/tools/train_tiny_fixture.py; }
	cd $(REPO_ROOT_DIR) && PYTHONPATH=software $(PYTHON_ABS) software/tools/train_tiny_fixture.py --validate-only
	cd $(REPO_ROOT_DIR) && PYTHONPATH=software $(PYTHON_ABS) -m pytest -q software/tests --verification-profile required
	@echo "=== verify-cosim: required software/co-sim profile passed ==="

verify: verify-rtl verify-cosim
	@echo "=== verify: native benches + required software/co-sim profile passed ==="

# -----------------------------------------------------------------------
# As-synthesized simulation (SFU_SYNTH_NO_DPI).
#
# The ASIC, FPGA and synth-check flows always elaborate the design with
# -DSFU_SYNTH_NO_DPI (and SFU_SYNTH_MODE=1, HELPER_SYNTH_MODE=1). No Verilator
# build used to define it, so the "synthesizable mode-1" simulations still
# compiled every `ifndef SFU_SYNTH_NO_DPI region. Two of those regions were on
# the mode-1 path (the DEQUANT ACCUM capture and the scale-register decode),
# so the simulated design passed while the synthesized one computed zeros.
#
# Every build with BOTH engines in mode 1 therefore gets the define. These
# binaries then simulate exactly what synthesis elaborates, and a guarded
# region that mode 1 depends on fails test_sfu_helper_synth, test_sfu_vectors
# and the co-sim instead of going unnoticed.
#
# Do NOT list a mixed build here (test_sfu_synth keeps the helper in mode 0,
# test_helpers_synth keeps the SFU in mode 0) or any mode-0 build: the define
# compiles the DPI reference datapath out without any error or warning, which
# leaves that engine without a datapath.
# -----------------------------------------------------------------------
NODPI_BUILDS := run_program_synth run_program_synth_nofetch run_program_noovl \
                test_sfu_helper_synth
$(foreach b,$(NODPI_BUILDS),$(BUILD_DIR)/$(b)/Vtaccel_top): VFLAGS += -DSFU_SYNTH_NO_DPI

# -----------------------------------------------------------------------
# coverage / verify-xinit: instrumented rebuilds of the existing benches.
#
# Neither target has a verilator command line of its own. A bench is rebuilt
# by re-invoking this Makefile on the bench's ORDINARY binary rule with
#     BUILD_DIR=<private directory>  VFLAGS_EXTRA=<instrumentation flags>
# so the instrumented binary has the same sources and the same -G parameters
# as the normal one by construction, and the normal build tree is not touched.
# (BUILD_DIR is a plain `:=` assignment above, so the command line overrides
# it; VFLAGS_EXTRA is appended to VFLAGS right here.)
#
# The disk is the constraint: a taccel_top build directory is ~180 MB normally
# and larger when instrumented, so both targets work ONE BENCH AT A TIME
# (build, run, keep the small results, delete the objects) even under -jN.
# The benches are chained with order-only prerequisites for that; the C++
# compile inside each build is parallel (INSTR_JOBS).
# -----------------------------------------------------------------------
VFLAGS_EXTRA ?=
VFLAGS += $(VFLAGS_EXTRA)

# The recipes below delete directories under $(BUILD_DIR)/cov and
# $(BUILD_DIR)/xinit; refuse to run with a BUILD_DIR that would make those
# absolute paths.
ifeq ($(strip $(BUILD_DIR)),)
$(error BUILD_DIR must not be empty)
endif

# Parallelism of one instrumented build (verilator --build-jobs).
INSTR_JOBS ?= 4
# The sub-make must read the same makefiles as this one (-f is not inherited):
# all of them, also those read after this fragment, hence the deferred
# $(MAKEFILE_LIST). It is reached through a variable on purpose: a recipe line
# that contains a literal $(MAKE) is executed even under `make -n`, and these
# recipe lines also delete directories. Nothing is lost by not being a
# "recursive" line: the sub-make builds a single target and the compile
# parallelism comes from --build-jobs, not from the jobserver.
INSTR_MAKE = $(MAKE) $(addprefix -f ,$(MAKEFILE_LIST))

# Per-build flags that are attached to the ordinary rule follow it into the
# instrumented clone, because the clone IS that rule under another BUILD_DIR:
# a target-specific `$(BUILD_DIR)/<bench>/Vtaccel_top: VFLAGS += ...` matches
# the clone's path in the sub-make. For the one such flag that changes what is
# elaborated this is checked, not assumed: NODPI_BUILDS (owned by another
# fragment, possibly read after this one) lists the builds that are compiled
# with NODPI_FLAG; after each instrumented build the verilator command line
# recorded in its build directory must carry the flag if and only if the
# bench is in that list, otherwise the bench is reported as FLAG_FAIL. Nothing
# is checked while NODPI_BUILDS is undefined or empty.
NODPI_FLAG ?= -DSFU_SYNTH_NO_DPI
# $(1) = bench whose rule was built, $(2) = its build directory. Shell test.
instr_nodpi_ok = { [ -z "$(strip $(NODPI_BUILDS))" ] || \
    [ "$$(grep -l -e '^C ".*$(NODPI_FLAG)' $(2)/*__verFiles.dat 2> /dev/null | wc -l)" = \
      "$(if $(filter $(1),$(NODPI_BUILDS)),1,0)" ]; }
# A bench is named after its build directory. Model binary inside it:
INSTR_TOP_test_decode          := Vtb_decode_unit
INSTR_TOP_test_fetch_buffer    := Vfetch_unit
INSTR_TOP_test_fetch_no_buffer := Vfetch_unit
instr_top = $(or $(INSTR_TOP_$(1)),Vtaccel_top)

# -----------------------------------------------------------------------
# coverage: line + toggle coverage of the RTL from the native benches.
#
#   make coverage PYTHON=<python with numpy+torch>
#   make coverage COVERAGE_BENCHES="test_control test_dma"     (subset)
#   make coverage COVERAGE_EXTRA_BENCHES="..."     (the default list plus these)
#   make coverage COVERAGE_RESUME=1    (keep the benches that already passed)
#
# Results (all under $(BUILD_DIR)/cov, nothing tracked is modified):
#   dat/<bench>.dat        merged coverage of one bench
#   merged.dat             all benches
#   coverage_summary.txt   per-source-file table (software/tools/coverage_summary.py)
#   log/<bench>.{build,run}.log
# Report only: there is no threshold. The target fails if a bench does not
# build (BUILD_FAIL), does not pass (RUN_FAIL), produces no coverage data
# (NO_DATA) or was built without / with a flag it must / must not have
# (FLAG_FAIL, see NODPI_BUILDS above), or if the merged data is empty -- an
# empty or partial report must not look like success. A bench that exits 77
# (every case skipped, as the QKT split binaries do) is listed as SKIPPED and
# does not fail the target.
#
# COVERAGE_RESUME=1 does not start from an empty $(BUILD_DIR)/cov: a bench
# whose previous status is PASS (with its .dat still there) or SKIPPED is not
# rebuilt. That is for adding a bench, or repeating a failed one, without
# paying for all the others again. It does not look at what changed since:
# after an RTL or bench change run without it.
#
# Cost, measured at 4 jobs:
#   Verilator 5.055, the default list (19 benches): 46 minutes; at most
#       ~480 MB under $(BUILD_DIR)/cov at any moment, ~230 MB of .dat files
#       left there afterwards. test_sva_scenarios is 21 of the 46 minutes.
#   Verilator 5.037, the 18 benches that existed before test_sva_scenarios:
#       84 minutes, under 700 MB. Not measured with test_sva_scenarios: its
#       388 models add at least 15 minutes (2.4 s each) plus simulation time.
# Per taccel_top bench:
#                               5.037            5.055
#   build                       2.5-4.5 min      25-40 s
#   build directory             ~535 MB          ~290 MB   (normal: ~175 MB)
#   per model (= per test)      ~2.4 s           ~3 s
# The build directory is deleted before the next bench. The per-model time is
# the registration and the dump of the coverage points, which the benches pay
# once per test. Simulation itself is ~125 times slower per cycle on 5.037
# (toggle coverage compares every bit of every instance on every evaluation):
# the tiny co-simulation takes 13 minutes there instead of 6 seconds (11
# seconds on 5.055). The numbers of the two versions are not comparable either:
# 5.055 counts a toggle point per bit and direction, 5.037 per bit.
#
# How the data gets written: every model teardown site in the benches flushes
# through include/tb_coverage.h into $TACCEL_COV_DIR (see that header for why
# a dump at exit does not work). A bench whose models are not torn down
# through tb_coverage.h shows up here as NO_DATA.
#
# To add a bench: append its build-directory name to COVERAGE_BENCHES. If its
# model is not Vtaccel_top add INSTR_TOP_<bench>; if it needs arguments or
# more than one run add COV_RUN_<bench> (shell; $$BIN is the instrumented
# binary, absolute; the working directory is this one). A second stimulus for
# a binary that is already in the list is a bench of its own, with its own
# status line and .dat: give it a name and COV_BUILD_OF_<name> := <bench>.
# -----------------------------------------------------------------------
COVERAGE_EXTRA_BENCHES ?=
COVERAGE_BENCHES ?= test_control test_dma test_dma_buffer \
    test_helpers test_helpers_synth \
    test_sfu test_sfu_synth test_sfu_helper_synth \
    test_systolic test_systolic_chained test_systolic_query \
    test_systolic_qkt_basic test_accum_snapshot_readback test_addr_raw_hazard \
    test_sva_scenarios \
    test_decode test_fetch_buffer test_fetch_no_buffer \
    run_program_synth $(COVERAGE_EXTRA_BENCHES)
COVERAGE_VFLAGS    := --coverage-line --coverage-toggle
# Coverage measures the DESIGN: the simulation-only assertion checker
# (assertions/taccel_sva.sv, bound into every taccel_top bench) is left out of
# the coverage models. SVA=0 does that for the ordinary rules; the empty SVA_SV
# does it for test_sva_scenarios, whose rule names the checker itself (that
# rule keeps its own `--assert +define+TACCEL_SVA_SELFTEST`; without the
# checker source neither has anything to act on, the design files contain no
# assertion). The assertions are therefore NOT checked during a coverage run --
# that is what the normal builds are for. test_sva_scenarios still contributes
# its stimulus (the `all` scenarios, without the canary step, which needs the
# checker).
COVERAGE_MAKE_ARGS ?= SVA=0 SVA_SV=
COV_RUN_test_sva_scenarios = "$$BIN" all
# C++ optimization of a coverage build. Toggle coverage turns the 20 MB of
# generated C++ of taccel_top into ~235 MB, half of it Verilator "slow" code
# (the settle-phase copy of the logic and the registration of ~40,000 points)
# that runs once per model. The blanket -O2 in CXXFLAGS applies to that code
# too, which costs minutes per file; so a coverage build drops the -O word from
# CXXFLAGS and uses Verilator's own fast/slow split instead.
COVERAGE_OPT_FAST  ?= -O1
COVERAGE_OPT_SLOW  ?= -O0
ifeq ($(COVERAGE_BUILD),1)
CXXFLAGS := $(filter-out -O%,$(CXXFLAGS))
endif
VERILATOR_COVERAGE ?= $(VERILATOR)_coverage
COV_DIR            := $(BUILD_DIR)/cov
COV_SUMMARY_PY     := ../../software/tools/coverage_summary.py
# Sources that are compiled into the models but are not design code (the bench
# wrapper of test_decode, the bound assertion checker): the summary lists them
# separately and keeps them out of its totals. Names as the summary prints them.
COV_SUMMARY_EXCLUDE ?= common/src/tb/* common/src/assertions/*

# test_ln_quality's vector run, as two benches of their own on the test_sfu
# and test_sfu_synth binaries (the target itself needs both build directories
# at once). They are NOT in the default list because of their cost -- 512
# models each, and the bench accepts only the complete vector file, so it
# cannot be thinned out: measured on Verilator 5.055 at 2.9 s per vector plus
# 7 ms per element, i.e. about an hour per bench (first 93 vectors,
# extrapolated), against 19 s in a normal build. To add one to a finished run:
#   make coverage COVERAGE_RESUME=1 COVERAGE_EXTRA_BENCHES=test_ln_quality_sfu_synth
COV_BUILD_OF_test_ln_quality_sfu       := test_sfu
COV_BUILD_OF_test_ln_quality_sfu_synth := test_sfu_synth
COV_LN_VECTORS := $(COV_DIR)/ln_quality.bin
COV_LN_RUN      = $(PYTHON) gen_ln_vectors.py --out $(COV_LN_VECTORS) $(if $(LN_CAPTURED_PREFIX),--captured-prefix "$(LN_CAPTURED_PREFIX)") && \
    "$$BIN" --ln-vectors $(COV_LN_VECTORS)
COV_RUN_test_ln_quality_sfu       = $(COV_LN_RUN)
COV_RUN_test_ln_quality_sfu_synth = $(COV_LN_RUN)
# test_systolic_vectors' stimulus (the generated MATMUL shape sweep) as a
# bench of its own on the test_systolic_chained binary. It is always the
# COMPLETE vector file, replayed the way the gate replays it, so the bench's
# own completeness floor applies; a `--partial` subset is not used anywhere
# (the generator has no option to write one, and a subset would make the
# report depend on which cases were picked). One model per case; the ~23 MB
# vector file is deleted after the run. NOT in the default list because of
# its cost: 392 cases at 3.6 s each on Verilator 5.055 (first 61 cases
# measured, i.e. about 25 minutes for the file, extrapolated) against about a
# minute in a normal build, and far more on 5.037, where coverage is two
# orders of magnitude slower per cycle. To include it:
#   make coverage COVERAGE_EXTRA_BENCHES=test_systolic_vectors
# (with COVERAGE_RESUME=1 to add it to a finished run).
COV_BUILD_OF_test_systolic_vectors := test_systolic_chained
COV_MM_VECTORS := $(COV_DIR)/matmul_vectors.bin
COV_RUN_test_systolic_vectors = $(PYTHON) gen_matmul_vectors.py --out $(COV_MM_VECTORS) && \
    { "$$BIN" --vectors $(COV_MM_VECTORS); rc=$$?; rm -f $(COV_MM_VECTORS); exit $$rc; }
# End-to-end stimulus: the mode-1 program runner driven by the tiny
# RTL-vs-golden co-simulation (one prefill, byte-compared against the golden).
# The fixture is NOT trained here: training rewrites its tracked metadata
# file, and this target must not modify tracked files. `make verify` makes it.
COV_RUN_run_program_synth = cd $(REPO_ROOT_DIR) && \
    { test -f $(TINY_FIXTURE) || { echo "coverage: $(TINY_FIXTURE) is missing; create it with 'make verify' (or software/tools/train_tiny_fixture.py), or drop run_program_synth from COVERAGE_BENCHES"; exit 1; }; } && \
    PYTHONPATH=software $(PYTHON_ABS) software/tools/rtl_cosim.py --cosim --rtl "$$BIN"
cov_run = $(or $(COV_RUN_$(1)),"$$BIN")
# Build directory (= the bench whose binary rule is used) and binary of a bench.
cov_build = $(or $(COV_BUILD_OF_$(1)),$(1))
cov_bin   = $(COV_DIR)/$(call cov_build,$(1))/$(call instr_top,$(call cov_build,$(1)))

.PHONY: coverage cov-prepare
cov-prepare:
	$(if $(COVERAGE_RESUME),,rm -rf $(COV_DIR))
	mkdir -p $(COV_DIR)/dat $(COV_DIR)/log $(COV_DIR)/status $(COV_DIR)/raw

COV_CHAIN := cov-prepare
define COVERAGE_BENCH_RULE
.PHONY: cov-run-$(1)
cov-run-$(1): | $$(COV_CHAIN)
	@echo "--- coverage: $(1) (build, run, merge, delete objects) ---"
	@if [ -n "$$(COVERAGE_RESUME)" ] && \
	    { grep -q ' SKIPPED ' $$(COV_DIR)/status/$(1) 2> /dev/null || \
	      { grep -q ' PASS ' $$(COV_DIR)/status/$(1) 2> /dev/null && test -s $$(COV_DIR)/dat/$(1).dat; }; }; then \
	  echo "kept (COVERAGE_RESUME): $$$$(cat $$(COV_DIR)/status/$(1))"; exit 0; fi; \
	rm -rf $$(COV_DIR)/$$(call cov_build,$(1)) $$(COV_DIR)/raw/$(1); \
	rm -f $$(COV_DIR)/dat/$(1).dat $$(COV_DIR)/status/$(1); \
	mkdir -p $$(COV_DIR)/raw/$(1); \
	st=PASS; t0=$$$$(date +%s); mb=0; \
	$$(INSTR_MAKE) BUILD_DIR=$$(COV_DIR) COVERAGE_BUILD=1 $$(COVERAGE_MAKE_ARGS) \
	    VFLAGS_EXTRA='$$(COVERAGE_VFLAGS) --build-jobs $$(INSTR_JOBS) -MAKEFLAGS OPT_FAST=$$(COVERAGE_OPT_FAST) -MAKEFLAGS OPT_SLOW=$$(COVERAGE_OPT_SLOW)' \
	    $$(call cov_bin,$(1)) > $$(COV_DIR)/log/$(1).build.log 2>&1 || st=BUILD_FAIL; \
	if [ $$$$st = PASS ] && ! $$(call instr_nodpi_ok,$$(call cov_build,$(1)),$$(COV_DIR)/$$(call cov_build,$(1))); then st=FLAG_FAIL; fi; \
	t1=$$$$(date +%s); \
	if [ $$$$st = PASS ]; then \
	  mb=$$$$(du -sm $$(COV_DIR)/$$(call cov_build,$(1)) | cut -f1); \
	  BIN=$$(abspath $$(call cov_bin,$(1))); \
	  export TACCEL_COV_DIR=$$(abspath $$(COV_DIR)/raw/$(1)); \
	  rc=0; ( $$(call cov_run,$(1)) ) > $$(COV_DIR)/log/$(1).run.log 2>&1 || rc=$$$$?; \
	  case $$$$rc in 0) ;; 77) st=SKIPPED;; *) st=RUN_FAIL;; esac; \
	fi; \
	t2=$$$$(date +%s); \
	if [ $$$$st = PASS ]; then \
	  if ls $$(COV_DIR)/raw/$(1)/*.dat > /dev/null 2>&1; then \
	    $$(VERILATOR_COVERAGE) --write $$(COV_DIR)/dat/$(1).dat $$(COV_DIR)/raw/$(1)/*.dat \
	      > $$(COV_DIR)/log/$(1).merge.log 2>&1 || st=MERGE_FAIL; \
	  else st=NO_DATA; fi; \
	fi; \
	rm -rf $$(COV_DIR)/$$(call cov_build,$(1)) $$(COV_DIR)/raw/$(1); \
	printf '%-30s %-10s build %4ss  run %4ss  build dir %4s MB\n' \
	    $(1) $$$$st $$$$((t1 - t0)) $$$$((t2 - t1)) $$$$mb | tee $$(COV_DIR)/status/$(1)
COV_CHAIN := cov-run-$(1)
endef
$(foreach b,$(COVERAGE_BENCHES),$(eval $(call COVERAGE_BENCH_RULE,$(b))))

coverage: cov-prepare $(addprefix cov-run-,$(COVERAGE_BENCHES))
	@echo "=== coverage: per-bench status ==="
	@cat $(addprefix $(COV_DIR)/status/,$(COVERAGE_BENCHES))
	@grep -H 'tb_coverage:' $(COV_DIR)/log/*.run.log 2> /dev/null | sort | uniq -c
	@set --; for b in $(COVERAGE_BENCHES); do \
	  if [ -s $(COV_DIR)/dat/$$b.dat ]; then set -- "$$@" $(COV_DIR)/dat/$$b.dat; fi; done; \
	if [ $$# -eq 0 ]; then echo "coverage: no bench produced coverage data"; exit 1; fi; \
	echo "$(VERILATOR_COVERAGE) --write $(COV_DIR)/merged.dat <.dat of $$# benches>"; \
	$(VERILATOR_COVERAGE) --write $(COV_DIR)/merged.dat "$$@"
	$(PYTHON) $(COV_SUMMARY_PY) $(COV_DIR)/merged.dat --filelist $(CORE_F) \
	    $(foreach g,$(COV_SUMMARY_EXCLUDE),--exclude '$(g)') --out $(COV_DIR)/coverage_summary.txt
	@if grep -L -E ' (PASS|SKIPPED) ' $(addprefix $(COV_DIR)/status/,$(COVERAGE_BENCHES)) | grep -q .; then \
	  echo "coverage: FAILED: not every bench above is PASS (see $(COV_DIR)/log)"; exit 1; fi
	@echo "=== coverage: report in $(COV_DIR)/coverage_summary.txt ==="

# -----------------------------------------------------------------------
# verify-xinit: reset / power-up robustness of the taccel_top benches.
#
# Every normal build uses `--x-assign fast --x-initial fast` and runs without
# +verilator+rand+reset, so every register, every SRAM word and every X
# assignment starts as 0: logic that depends on a register that is never
# reset, and benches that read memory they never wrote, cannot be seen. Here
# each bench is rebuilt with `--x-assign unique --x-initial unique` (the later
# flags win over the `fast` ones in VFLAGS) and run with
#     +verilator+rand+reset+2 +verilator+seed+<N>
# for each N in XINIT_SEEDS: all of that state then starts with seeded random
# values. The plusargs work only because every bench hands argv to
# Verilated::commandArgs before it constructs a model; without
# +verilator+rand+reset+2 a `unique` build still initializes to 0, and this
# target cannot tell: a bench added to XINIT_BENCHES must do the same.
# What a seed means depends on the Verilator version: 5.037 draws from one
# random stream per process (each model of a bench gets different values),
# 5.055 derives the value from seed and variable (every model of a run gets
# the same values), so a failure is tied to (version, seed).
# Two more runs per bench need no seed:
#   zero  +verilator+rand+reset+0   the control: same state as a normal build,
#                                   so it must pass, otherwise the rebuild
#                                   itself is the problem;
#   ones  +verilator+rand+reset+1   everything starts as all-ones: deterministic,
#                                   and the quickest way to reproduce a failure.
# Top-level INPUT ports are randomized too, so a harness that does not drive
# every input before its first eval shows up here as well.
#
#   make verify-xinit                     (prints a bench x run table)
#   make verify-xinit XINIT_BENCHES=test_sfu XINIT_SEEDS="1 2 3 4 5"
#
# The builds are the ordinary ones in every other respect, so they carry the
# assertion checker (assertions/taccel_sva.sv, --assert): an assertion that
# fires under a randomized start stops the run like any other failure, with
# "%Error: ... Assertion failed in TOP.taccel_top.u_taccel_sva.<name>" in the
# log of that run. To see that this channel is alive, run the checker's canary
# through this target; every column must be FAIL(134):
#   make verify-xinit XINIT_BENCHES=test_sva_scenarios \
#       XINIT_ARGS_test_sva_scenarios='done_post +sva_selftest'
#
# Exit status is non-zero if any run fails; FAIL(n) shows the exit status
# (124 = XINIT_TIMEOUT seconds exceeded, 134 = abort on an uncaught harness
# exception such as "DUT did not halt" or on a failed assertion). BUILD_FAIL
# and FLAG_FAIL (see NODPI_BUILDS above) replace the row of a bench that could
# not be run. Logs: $(BUILD_DIR)/xinit/log.
# One bench at a time, objects deleted after each (see the note on disk above).
# -----------------------------------------------------------------------
XINIT_BENCHES ?= test_control test_dma test_dma_buffer \
    test_helpers test_helpers_synth \
    test_sfu test_sfu_synth test_sfu_helper_synth \
    test_systolic test_systolic_chained test_systolic_query \
    test_systolic_qkt_basic test_accum_snapshot_readback test_addr_raw_hazard \
    test_sva_scenarios
# Arguments of a bench that does nothing without them (before the plusargs).
XINIT_ARGS_test_sva_scenarios := all
XINIT_SEEDS   ?= 1 2 3
XINIT_TIMEOUT ?= 600
XINIT_VFLAGS  := --x-assign unique --x-initial unique
XINIT_DIR     := $(BUILD_DIR)/xinit

.PHONY: verify-xinit xinit-prepare
xinit-prepare:
	rm -rf $(XINIT_DIR)
	mkdir -p $(XINIT_DIR)/log $(XINIT_DIR)/status

XINIT_CHAIN := xinit-prepare
define XINIT_BENCH_RULE
.PHONY: xinit-run-$(1)
xinit-run-$(1): | $$(XINIT_CHAIN)
	@echo "--- verify-xinit: $(1) (build, run zero, ones, seeds $$(XINIT_SEEDS), delete objects) ---"
	@row=; \
	if ! $$(INSTR_MAKE) BUILD_DIR=$$(XINIT_DIR) \
	    VFLAGS_EXTRA='$$(XINIT_VFLAGS) --build-jobs $$(INSTR_JOBS)' \
	    $$(XINIT_DIR)/$(1)/$$(call instr_top,$(1)) > $$(XINIT_DIR)/log/$(1).build.log 2>&1; then \
	  row=" BUILD_FAIL"; \
	elif ! $$(call instr_nodpi_ok,$(1),$$(XINIT_DIR)/$(1)); then \
	  row=" FLAG_FAIL"; \
	else \
	  for run in zero ones $$(XINIT_SEEDS); do \
	    case $$$$run in \
	      zero) args="+verilator+rand+reset+0"; col=zero;; \
	      ones) args="+verilator+rand+reset+1"; col=ones;; \
	      *)    args="+verilator+rand+reset+2 +verilator+seed+$$$$run"; col=seed$$$$run;; \
	    esac; \
	    rc=0; timeout $$(XINIT_TIMEOUT) $$(XINIT_DIR)/$(1)/$$(call instr_top,$(1)) $$(XINIT_ARGS_$(1)) $$$$args \
	        > $$(XINIT_DIR)/log/$(1).$$$$col.log 2>&1 || rc=$$$$?; \
	    case $$$$rc in 0) res=PASS;; 77) res=SKIP;; *) res="FAIL($$$$rc)";; esac; \
	    row="$$$$row $$$$col=$$$$res"; \
	  done; \
	fi; \
	rm -rf $$(XINIT_DIR)/$(1); \
	printf '%-30s%s\n' $(1) "$$$$row" | tee $$(XINIT_DIR)/status/$(1)
XINIT_CHAIN := xinit-run-$(1)
endef
$(foreach b,$(XINIT_BENCHES),$(eval $(call XINIT_BENCH_RULE,$(b))))

verify-xinit: xinit-prepare $(addprefix xinit-run-,$(XINIT_BENCHES))
	@echo "=== verify-xinit: bench x {zero, ones, seed} (logs in $(XINIT_DIR)/log) ==="
	@cat $(addprefix $(XINIT_DIR)/status/,$(XINIT_BENCHES))
	@if cat $(addprefix $(XINIT_DIR)/status/,$(XINIT_BENCHES)) | grep -q 'FAIL'; then \
	  echo "verify-xinit: FAILED (table above)"; exit 1; fi
	@echo "=== verify-xinit: every bench passed in every run ==="

# -----------------------------------------------------------------------
clean:
	rm -rf $(BUILD_DIR)
