# Query–key execution study

This directory contains a cost model, a separate cycle simulator, an isolated matrix–vector datapath and small validation programs. None of the proposed modes changes the normal instruction set, compiler or RTL build.

## Reproduce

Use Python 3.10 or later, Icarus Verilog with SystemVerilog support, and the tools needed by the [attention experiment](../README.md). Run its `prepare`, `controller`, `software`, `build` and `pairs` steps first. Keep the same absolute `work` path. The short pairs are sufficient for decoder comparisons. Start from the project root. Use a new study directory.

```sh
set -eu
design=experiments/attention/design
runner="$work/scratch/src/rtl/verilator/build/run_program_synth/Vtaccel_top"
results="$work/study"
mkdir "$results"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python "$design/test_design.py"
verilator --lint-only -Wall "$design/gemv_probe.sv"
python "$design/probe.py" "$runner" "$results/probes.json"
python "$design/probe.py" "$runner" "$results/holdout.json" --holdout
python "$design/gemv.py" "$results/gemv.json"
python "$design/equivalence.py" "$runner" "$results"
python "$design/rank.py" "$runner" "$work/results/controller.txt" "$results"
python "$design/study.py" "$results" "$work/results"
python "$design/explorer.py" "$results"
```

Open `execution-modes.html` locally. See `report.json` for error summaries and hashes. Each row in `sweep.csv` describes one workload and the best legal group size for each execution mode. The full and active rows use the existing mesh. The selection rule prefers the first mode in `model.MODES` for a tie. Group sizes break ties within one mode. Restrict `select(work, allowed=...)` to implemented modes when using it for planning.

## Timing contract

Model one layer and one stream. The query–key product has one to 16 query rows, 16 to 960 padded key positions and head width 16, 32 or 64. Each group must fit in 256 KiB of weight storage. The model reserves the existing 16-row score and attention–value regions in the 64 KiB accumulator. It checks local activation storage for the query operand. The compiler must still check the lifetime of other tensors. A fixed window still incurs full key transfer and compute costs. The live context changes the useful operation count.

For one 16-key strip, let D be head width, B = D/16, g be the current group size and r be the number of executed rows. The last group can be shorter. Multiply each component by the number of strips and sum across groups.

| Execution | Startup | Feed | Tile pauses | Flush | Writeback |
|---|---:|---:|---:|---:|---:|
| Chained array | r + 3 | gD | gB − 1 | r + 14 | 1 + 4r |
| Independent rows | g + 3 | gD | B − 1 | 15 | 1 + 4g |
| Paired rows | g + 3 | D | B − 1 | 15 | 1 + 4g |
| Matrix–vector | 3 | D | 0 | 5 | 5 |

The chained array uses r = 16 for full rows. Active decode uses r = g. A dense prompt uses g = 1. The active prompt projection limits r to the number of query rows. The other three modes repeat their single-query schedule for each prompt row. The query is already on chip. Common quantization, softmax, value handling, dispatch and host work are excluded from the sweep.

- **Independent rows** rotate one 16-byte weight read across heads. Each enabled row needs independent skew storage and operand injection. A simple clock enable on the existing vertical mesh cannot provide this behavior.
- **Paired rows** use groups of two, with a single-row tail. They borrow weight-buffer port A for a second simultaneous read. This assumes a new route and an interlock that blocks weight transfers. Both partition designs require future hardware verification.
- **Matrix–vector** uses 16 signed INT8 products, four registered reduction levels and an INT32 accumulator. The [isolated RTL](gemv_probe.sv) assumes two independent synchronous input ports and one four-word result write per clock. The design reads keys in token order. It assumes single-cycle accumulator feedback. Integration, sharing array multipliers, clock frequency and area are open.

## Movement and validation

The [analytical model](model.py) predicts exposed wait for LOAD followed by SYNC. Each 16-byte beat costs one clock at requested interval 1. At intervals above 1 the testbench inserts an additional clock. A transfer incurs one extra clock per burst after the first. Transposed loads add one local write clock per beat. Split bursts at 4 KiB pages and at each transpose stripe. A multi-head packed query also needs an initial zero fill. Count full rows for the full mode and only active rows for the active mode. Single-head groups omit the redundant clear.

The sweep assumes page-aligned key blocks for each head. Raw keys need a transpose for the array. Prepared inputs assume a native layout for each mode without charging its creation. Resident inputs exclude the current group’s key loading. The overlap scenario allows a next-group transfer during feed, pauses and flush only when both groups fit. It is an optimistic scheduling bound. The serialized scenario is the main comparison.

The [hardware probes](probe.py) include address commands, query loading and output stores. Their template-specific control overhead differs from the sweep. The holdout command records predictions before executing the unseen cases. [GEMV verification](gemv.py) checks signed edge cases, traffic and clocks. [Equivalence](equivalence.py) reuses the same operands and expected bytes on all three RTL paths. [Component ranking](rank.py) adds independently measured times. The [cycle simulation](mode_sim.py) checks internal schedules against the analytical model. Matching these schedules establishes consistency under shared assumptions. It cannot validate fabrication timing, overlap or full-system throughput.

The decoder error metric uses predicted changes between pairs of schedules. It accounts for query–key controller time and initial clear waits. It omits changes to command count and arbitration. The denominator for percentage error is the measured cycle saving. It is smaller than total decoder time.
