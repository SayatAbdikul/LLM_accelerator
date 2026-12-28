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
$(BUILD_DIR)/test_fetch_buffer/Vfetch_unit: $(PKG) $(SRC_DIR)/fetch_unit.sv test_fetch.cpp Makefile
	mkdir -p $(BUILD_DIR)/test_fetch_buffer
	$(VERILATOR) $(VFLAGS) -I$(INCLUDE_DIR) --top-module fetch_unit \
	  -GFETCH_BUFFER_ENABLE="1'b1" --Mdir $(BUILD_DIR)/test_fetch_buffer \
	  $(PKG) $(SRC_DIR)/fetch_unit.sv test_fetch.cpp \
	  -CFLAGS "$(CXXFLAGS) -DTEST_FETCH_BUFFER_ENABLE=1"

test_fetch_buffer: $(BUILD_DIR)/test_fetch_buffer/Vfetch_unit
	$(BUILD_DIR)/test_fetch_buffer/Vfetch_unit

$(BUILD_DIR)/test_fetch_no_buffer/Vfetch_unit: $(PKG) $(SRC_DIR)/fetch_unit.sv test_fetch.cpp Makefile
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
# golden simulator; the three test_sfu builds (DPI reference, synthesizable
# SFU, synthesizable SFU + helper) replay each case and compare every output
# element, the destination guard rows and all 16 scale registers. Exact ops
# are bit-exact; GELU / masked softmax print their FP16-ULP distribution.
# Reuses the three existing binaries; no extra build directory. All three
# builds always run (their results can differ); any failure fails the target.
#
# The generator's KNOWN_DIVERGENT classes reproduce places where the current
# RTL differs from the golden model; they are asserted, so this target is red
# while they exist. SFU_VECTORS_GEN_ARGS=--without-known-divergent runs the
# gate without them.
# -----------------------------------------------------------------------
SFU_VECTORS_GEN_ARGS ?=
test_sfu_vectors: $(BUILD_DIR)/test_sfu/Vtaccel_top $(BUILD_DIR)/test_sfu_synth/Vtaccel_top $(BUILD_DIR)/test_sfu_helper_synth/Vtaccel_top gen_sfu_vectors.py
	$(PYTHON) gen_sfu_vectors.py --out $(BUILD_DIR)/sfu_vectors.bin $(SFU_VECTORS_GEN_ARGS)
	@rc=0; for b in test_sfu test_sfu_synth test_sfu_helper_synth; do \
	  echo "=== test_sfu_vectors: $$b ==="; \
	  $(BUILD_DIR)/$$b/Vtaccel_top --vectors $(BUILD_DIR)/sfu_vectors.bin || rc=1; \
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
    test_systolic_vectors test_sva_scenarios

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
clean:
	rm -rf $(BUILD_DIR)
