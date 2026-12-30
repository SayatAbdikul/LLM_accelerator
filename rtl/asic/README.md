# ASIC build path

**Audited:** 2026-10-15
**Research PDK:** SKY130A / `sky130_fd_sc_hd`
**Status:** wrapper elaboration and per-block research flows exist; full-chip
physical closure does not

The ASIC directory is the project's measured physical-design path. It is not
a tape-out-ready project.

The selected target is a SKY130 hard macro with AXI pins, the unchanged
448 KiB memory capacity, a 30 ns research clock target, and no imposed die-area
limit. Pads and packaging are outside this selected scope, not unresolved
prerequisites for the hard macro. The clock target is not an achieved frequency.
See the [physical-gate status](../../docs/physical_gate_status.md) for acceptance
criteria and the remaining blockers.

## What is implemented

- `src/taccel_top_asic.sv`: ASIC-facing wrapper around the shared
  `taccel_top` core and AXI master.
- `src/pad_ring_stub.sv`: placeholder clock/reset pad boundary.
- `src/sram_dp_sky130.sv`: behavioral `sram_dp_macro` boundary matching the
  shared two-port memory contract.
- `Makefile`: `sv2v + yosys` wrapper elaboration smoke gate.
- `build/synth_blocks/`: SKY130 Yosys/ABC and OpenSTA research scripts.
- `build/openroad/`: direct per-block OpenROAD placement/timing scripts.
- `tools/block_flow.py`: portable, resource-bounded leaf mapping and optional
  zero-wire OpenSTA, with source/library hashes and physical-area verification.
- `tools/sram_spice_pilot.py`: bounded, untrimmed 2 KiB SRAM functional SPICE
  pilot with explicit model-syntax adaptation; not timing characterization.
- [tools/hierarchical_shell.py](tools/hierarchical_shell.py) maps core control
  and interconnect. It excludes six blocks by default and a seventh when
  the vector engine is enabled.
- `src/sram_dp_sky130_banked.sv`: isolated experimental bank adapter using pinned
  OpenRAM 2 KiB macros, tested and mapped at the exact logical buffer depths;
  not the default memory binding.

The `openlane/` and `libs/` directories are placeholders. The Makefile
`openlane` target intentionally exits nonzero.

## Wrapper smoke gate

From the repository root:

```sh
make -C rtl/asic yosys-asic
```

This command:

1. reads `rtl/common/filelists/core.f`;
2. adds the ASIC wrapper, pad stub, and SKY130 SRAM boundary;
3. converts with `sv2v` using:

   - `TARGET_ASIC`;
   - `SFU_SYNTH_NO_DPI`;

4. resolves the wrapper's actual `SFU_SYNTH_MODE=1` and
   `HELPER_SYNTH_MODE=1` parameters (these are not preprocessor defines);
5. runs Yosys `hierarchy -check`, `check`, and `stat` on
   `taccel_top_asic`.

This is an elaboration check, not mapped synthesis or timing closure.

The wrapper contains compile-time guards for `TARGET_ASIC` and
`SFU_SYNTH_NO_DPI` so a misconfigured synthesis command fails early.

## Memory boundary

The core requests three logical memories:

| Buffer | Width × depth | Capacity |
|---|---:|---:|
| ABUF | 128 × 8,192 | 128 KiB |
| WBUF | 128 × 16,384 | 256 KiB |
| ACCUM | 128 × 4,096 | 64 KiB |

`sram_dp_sky130.sv` currently models these with registers. It does not
instantiate a real SKY130 SRAM macro.

The macro replacement must preserve:

- Port A read/write behavior;
- Port B read-only behavior;
- write-first Port A semantics;
- the latency assumed by `sram_subsystem.sv`;
- the independent logical channels used for systolic Port S routing.

The complete 448 KiB logical capacity is much larger than a small
Caravel-style SRAM budget. The selected standalone hard-macro scope retains
that capacity; capacity reduction and Caravel integration are not the current
plan. A physically validated bank implementation is still required.

### Representative macro-bank experiment

```sh
# Downloads only explicitly pinned views if absent; never replaces a mismatch.
python3 rtl/asic/tools/fetch_macro_views.py
make -C rtl/asic test-sram-bank
```

`macro_views.json` pins simulation, Liberty, LEF, and GDS views from
[VLSIDA's macro repository](https://github.com/VLSIDA/sky130_sram_macros).
The isolated adapter uses a one-entry delayed-write overlay to preserve
write-first A and old-data B, including simultaneous same-row writes/reads.
A reads defer committing the pending entry; a new A write or idle A cycle
commits it. Matching reads forward the pre-edge pending value, and the physical
B read is disabled during a potential macro collision. All four byte write-mask
lanes are enabled; partial logical writes are not part of this interface.

There is no reset: initial logical contents/outputs are unspecified, just as in
the inferred SRAM. Arbitrary pending state overlays arbitrary macro contents;
software/test logic must initialize known rows through logical A writes, not
by preloading only the physical macros. No initial idle cycle is required.

The historical October 11 test compared the actual inferred SRAM over
**96,804 cycles** across eight
geometry/startup cases (32×512, 64×1,024, 128×1,024 and 128×2,048), including
80,000 deterministic randomized cycles and 2,518 logical same-row collisions.
It checks consecutive writes, both-port pending reads, long deferred commits,
disabled-output holds, bank/lane routing, startup, and exhaustive final readback.
Pin-level assertions observe zero undefined physical macro collisions.
Incorrect-forwarding and missing-collision-suppression negative controls fail.

The October 13 extension adds the exact 128-bit × 4,096-, 8,192-, and
16,384-row geometries. It passes **184,835 settled-cycle comparisons** and
**184,824 next-rising-edge consumer comparisons**, including 3,520 logical
same-row collisions and zero physical macro collisions. These are distinct
observations, not additive test cycles. This supports functional equivalence
for the tested requests and consumer timing convention, not physical timing or
formal signoff. The adapter remains absent from `core.f` and the default wrapper.

All eleven functional cases report PASS in 60.50 s. The enclosing
`/usr/bin/time -l` subsequently fails on sandboxed `sysctl kern.clockrate`, so
peak RSS is unavailable and the wrapper is not a successful resource-qualified
run. The proposed resource rerun was canceled before launch; no second result
is claimed. The original temporary log is no longer available.

The selected 2 KiB macro footprint is 683.1 × 416.54 µm. Replicating it for
448 KiB requires 224 macros, totaling 63.737 mm² of macro footprints alone,
before decoders, muxes, SFU storage, logic, pads, and routing. This is a sizing
example for this macro, not a lower bound or a measured chip area. Larger
macros or a revised memory architecture can have different density.
The pinned LEF footprint is 284,538.474 µm² per macro, matching its Liberty
`area`. Physical macro footprint accounting uses LEF separately from
standard-cell area-unit verification. Upstream files and pinned hashes are
unchanged.
The macro input transition constraint also has a
[known integration issue](https://github.com/VLSIDA/OpenRAM/issues/298);
the flow does not silently relax it or claim sign-off.

The [generation log at the pinned upstream revision](https://github.com/VLSIDA/sky130_sram_macros/blob/965df150c754fe2b3f93a0bd1f9883eb114279b2/sky130_sram_2kbyte_1rw1r_32x512_8/sky130_sram_2kbyte_1rw1r_32x512_8.log)
records analytical timing at nominal TT only and zero PEX
runs. It does not establish extracted SPICE timing over the integration slew
range. [OpenRAM PR 306](https://github.com/VLSIDA/OpenRAM/pull/306) proposes a
`max_transition` metadata change without extending the timing-table axes;
it is not evidence that this macro's timing is fixed.

The retained October 13 OpenROAD diagnostic in
`build/physical-20261013/preflight/sram-slew-v3/` left **144 macro address-pin
slew violations** after inserting 379 repair buffers, with the pinned 40 ps
limits unchanged. It took 7.968 s and 184.371 MiB peak container RSS under a
1 GiB/one-CPU bound. This was an unplaced, zero-wire diagnostic: the tool's
zero exit status is **not a physical-gate pass**. The macro remains experimental,
and the maintained bank flow still refuses STA.

The bounded actual-SPICE pilot is implemented. Its explicit syntax adapter
rewrites exactly one call in a derived TT model, preserving the original
170-file model dependency closure unchanged. The recorded rewrite moves the
callee before named parameters without changing the node or parameter-expression
sequence; it does not alter the original model files.

A tiny comparison using the full TT model closure passes for the adapted alias
and direct callee at W = 0.14 µm, L = 0.15 µm, 1.8 V and 25 °C: a single
20 ns transient has zero maximum output difference, taking 1.707 s and
50.281 MiB peak RSS. Evidence is retained in
`build/physical-20261013/device-syntax-v3/results-full-tt/`. This validates only
that bounded comparison, not general analog equivalence, SRAM timing or
physical signoff.

The subsequent full, untrimmed 2 KiB V3 pilot hit its **600-second timeout
without producing measurements**, at 2.312 GiB sampled aggregate RSS, below
the 8 GiB guard. Its terminal condition was a timeout, not RAM exhaustion;
the retained report is
[`build/physical-20261013/sram-spice-pilot-v3/report.json`](../../build/physical-20261013/sram-spice-pilot-v3/report.json).
Separate October 15 CPU samples show early front-end parameter sorting/token
scanning and later instance-parameter dictionary copying and hash-table
resizing during subcircuit expansion. These samples identify work in progress,
not the complete cause of the timeout. They are retained under
`build/physical-20261015/sram-profile-v3/` and
`build/physical-20261015/sram-profile-late-v1/`.

The [parser A/B fixture](../../build/physical-20261015/parser-ab-v3/report.json)
replays all 49 distinct primitive call/parameter streams against the full TT
model closure, comparing default parsing with `no_auto_braces`. Its canonical
expanded deck/model text and complete finite waveform data are identical,
with all 98 logic-margin measurements agreeing. This is a 1,000 ns fixture
comparison, not a 30 ns timing test or a full-SRAM equivalence result.

The subsequent full, untrimmed SRAM run with `no_auto_braces` also hit the
600-second timeout with no measurements: 605.273 s including supervision and
cleanup, and 2,417,147,904 bytes sampled aggregate RSS. The
[retained failed pilot](../../build/physical-20261015/sram-no-auto-v1/report.json)
does not establish SRAM functionality, timing or a parser performance fix.

The [fresh macro-GDS DRC diagnostic](../../build/physical-20261015/macro-drc-v1/report.json)
completed with **one `m2.x` marker**, in the macro's `control_logic_r` cell;
it is not a clean DRC result. The unchanged public deck unconditionally excludes
SRAM from its `nwell.6` enclosure check even with `sram_exclude=false`, and has
no density or antenna checks. These coverage gaps prevent final signoff even
if the reported marker is resolved. LVS, extraction and qualified timing remain
separate requirements for the macro and integrated hard macro.

A hierarchy-aware geometry probe confirms no connecting M2/via, label or LEF
pin at the marked strip; it is not supported as a hierarchy-clipping false
positive. Intended circuit function is still unproven, and the original GDS
is unchanged. Native Magic 8.3.685 and Netgen-LVS 1.5.324 are now built into
isolated project-local prefixes using existing dependencies. Headless SKY130
startup, positive matching and deliberate device-width/connectivity mismatch
fixtures pass. These are tool-readiness checks, not macro LVS or PEX. See the
[physical-gate status](../../docs/physical_gate_status.md) for pinned sources,
resource measurements and retained reports.

The explicit LVS-only connectivity extraction now completes in 146.955 s
at 1.106 GiB tool peak RSS, preserving the 125-port top interface and emitting
126 subcircuit definitions. The original inputs remain unchanged. It disables
only parasitic/path calculations, not electrical connectivity, and is not PEX.
All 167,751 reported extraction warnings remain retained; unmapped mask-purpose
geometry prevents promoting extraction or a later scoped comparison into a
qualified SRAM physical-verification result.

## Technology-mapped research scripts

The scripts under `build/synth_blocks/` are separate from the Makefile smoke
gate. Examples:

```sh
LIB=/absolute/path/corner.lib rtl/asic/build/synth_blocks/synth_block.sh fp32_div_p6
LIB=/absolute/path/sky130hd-corner.lib STA=/absolute/path/sta \
  DRIVER_CELL=sky130_fd_sc_hd__inv_2 DRIVER_PIN=Y \
  rtl/asic/build/synth_blocks/run_block_sta.sh fp32_div_p6
```

The synthesis scripts require `LIB`. The legacy STA replay also requires
`DRIVER_CELL` and `DRIVER_PIN` from that library; `STA` defaults to `sta`.
The driver above is a SKY130HD example, not a cross-library default. STA replay
reapplies the mode-1 parameters for raw SFU/helper/core tops before hierarchy
elaboration; earlier synthesis-process parameter changes are not persisted in
the raw sv2v source. Specialized historical
scripts still contain original-machine paths and assumptions. Inspect them
before reuse. Do not launch `synth_full.sh` on the laptop until memory bindings
and partition resource measurements support it.

Legacy synthesis area printouts are unverified Liberty units, not physical
µm². Use the maintained portable flow with matching LEF verification for
physical cell-area reporting.

`synth_full.sh` performs:

- `sv2v` conversion with ASIC/synth defines;
- Yosys `synth -flatten`;
- `dfflibmap`;
- ABC mapping against `sky130_fd_sc_hd__tt_025C_1v80.lib`;
- cell/area statistics.

Per-block scripts are preferred on memory-limited machines.

### Maintained matched leaf flow

```sh
python3 rtl/asic/tools/block_flow.py \
  --block systolic_pe --pdk sky130hd --corner tt_025C_1v80 \
  --liberty /absolute/path/corner.lib --cell-lef /absolute/path/cells.lef \
  --out rtl/asic/results/my-run
```

Supported leaves include `systolic_pe`, `gemv_controller`, `sfu_decoder_row`,
`dma_engine`, `fetch_unit`, `fp32_div_p6` and `fp32_sqrt_p6`. The decoder row
excludes the shared exponent, square root and divide pipelines.
Supply each PDK's pinned Liberty and LEF explicitly.
`--sta` uses native OpenSTA; `--docker-image` may select an existing pinned
image and never pulls. The default native guard samples the process group and
observed descendants against an 8 GiB aggregate RSS budget; it is not an
instantaneous OS memory cap. A live check retains 20 GiB free on the output's
actual filesystem, and an advisory lock serializes participating jobs.
Container jobs separately cap both RAM and total RAM-plus-swap at 8 GiB, with
two CPUs. Native sampling does not include Docker daemon/container memory.

The report distinguishes raw Liberty area from µm². It claims µm² only after
every mapped cell's area agrees with its physical LEF size. It records source,
netlist, library and LEF hashes, tool versions, parameters, timing constraints,
runtime, peak RSS and output disk use. Existing reports are not overwritten
unless `--rerun` explicitly archives them. Failure/timeout cleanup terminates
owned process groups, observed descendants, and the named STA container;
durable resource sidecars retain the outcome. The October 13 suite passed 101
portable ASIC unit checks covering orchestration, static checks and mocks,
including the pilot's contracts; these are not physical executions. The earlier
56-check flow-contract result remains historical evidence. The October 15
expanded suite passes **144 tests with 183 subtest observations**, including
the partial-shell contracts; these counts likewise do not represent physical
executions.

The separate `sram_dp_sky130_banked` experiment is mapping-only and requires
SKY130HD periphery, the pinned macro Liberty/LEF, and an explicit physical cell
LEF. A 128-bit × 1,024-row representative bank is mapped with:

```sh
python3 rtl/asic/tools/block_flow.py \
  --block sram_dp_sky130_banked --pdk sky130hd --corner tt_025C_1v80 \
  --liberty /absolute/path/sky130hd-tt.lib --cell-lef /absolute/path/sky130hd.lef \
  --macro-liberty rtl/asic/cache/sky130_sram/sky130_sram_2kbyte_1rw1r_32x512_8_TT_1p8V_25C.lib \
  --macro-lef rtl/asic/cache/sky130_sram/sky130_sram_2kbyte_1rw1r_32x512_8.lef \
  --sram-depth 1024 --out rtl/asic/results/my-bank-run
```

The report verifies the expected macro instance count, separates periphery and
macro footprint, and reports any Liberty/LEF area discrepancy explicitly.
Mixed-process macro/periphery combinations and `--sta` are refused for this
experiment. `check -assert` makes structural check failures fatal.

The October 13 serial, exact-capacity mappings use the unchanged adapter and
pinned macro views:

| Buffer | 128-bit rows | 2 KiB macros | Retained report under `rtl/asic/results/physical-20261013/` |
|---|---:|---:|---|
| ACCUM | 4,096 | 32 | `accum-4096-v1/report.json` |
| ABUF | 8,192 | 64 | `abuf-8192-v1/report.json` |
| WBUF | 16,384 | 128 | `wbuf-16384-v1/report.json` |

Together they contain 224 macros and **63.877219 mm² of physical instance
area**, including 140,601.0976 µm² of standard-cell periphery. This is the
sum of verified macro footprints and mapped cells, not die area, a routed
floorplan, or timing closure. It does not include the rest of the accelerator.

STA uses ideal inputs, explicit IO delay/output load, and no extracted wire
parasitics. The register-to-register setup bound is clock period minus worst
register setup slack; a missing path remains unavailable. It is not an
achieved clock or a full-chip throughput measurement. Container RSS is
reported separately from the host Docker launcher's RSS. Neither PDK has an
activity-based power or energy/token result from this flow.

For ICSprout55 use the official
[v1.10.102 release](https://github.com/openecos-projects/icsprout55-pdk/releases/tag/v1.10.102)
and matching cell views. Smaller mapped logic is not sufficient to select a
new primary backend: SRAM availability and DRC/LVS/extraction coverage remain
separate gates.

### Maintained partial core shell flow

```sh
python3 rtl/asic/tools/hierarchical_shell.py \
  --liberty /absolute/path/sky130hd-tt.lib --cell-lef /absolute/path/sky130hd.lef \
  --corner tt_025C_1v80 --fetch-buffer 0 --dram-size 16777216 \
  --abc-delay-ps 30000 --out build/physical-20261015/my-control-shell-run
```

The [shell tool](tools/hierarchical_shell.py) requires a fresh output directory.
Its serial guard defaults to an 8 GiB sampled RSS limit and 20 GiB of free disk.
Use `--max-rss-gib` and `--min-free-gib` to adjust these limits.
The shell defaults to `--gemv-enable 0` for the original baseline. With
`--gemv-enable 1`, the tool retains the vector control and steering logic.
It excludes the vector engine for [separate mapping](../../experiments/cost/README.md).
In both cases it elaborates
the unchanged `core.f` with actual `SFU_SYNTH_MODE=1` and
`HELPER_SYNTH_MODE=1`, then abstracts exactly the SFU, helper, systolic controller
and three specialized `sram_dp` instances in a generated copy. The real
`sram_subsystem` routing remains. The memory boundaries retain 128-bit widths
and 8,192/16,384/4,096 rows, totaling 458,752 bytes; this does not instantiate
or qualify the banked macro implementation. Explicit `flatten -noscopeinfo`
avoids Yosys metadata cells without weakening rejection of unknown or generic
mapped cells. Lowered structural checks and boundary-interface checks are fatal.

The October 15 V2 run passed these checks with actual fetch buffering disabled
and `DRAM_SIZE=16 MiB`. It mapped **30,432 standard cells totaling
401,417.4912 µm² (0.4014174912 mm²)**, excluding all six boundary areas.
Elaboration took 69.570 s with about 1.107 GiB peak tool RSS; mapping took
78.709 s with about 1.105 GiB. Input/source hashes remained unchanged.
The [retained report](../../build/physical-20261015/control-shell-v2/report.json)
records `passed_partial_mapping_only`: the result is control/interconnect
standard-cell area, not functional equivalence, complete-chip area, timing,
placement/routing or physical signoff. The earlier V1 report remains retained
as a failed admission of Yosys `$scopeinfo` metadata, not a physical failure
waiver.

## OpenROAD block flow

`build/openroad/block_pnr.tcl` accepts:

```text
<netlist.v> <top> <period_ns> [utilization_percent]
```

Example shape:

```sh
openroad -no_init -exit -threads 4 \
  rtl/asic/build/openroad/block_pnr.tcl \
  <netlist.v> <top> <period_ns> <utilization>
```

Specialized `dma_pnr.tcl`, `helper_pnr.tcl`, and `sfu_pnr*.tcl` scripts
capture prior experiments. Inspect their hard-coded PDK paths and assumptions
before reuse.
The general `block_pnr.tcl` accepts `TECH_LEF`, `CELL_LEF`, and `LIB` through
the environment and stops after placement/CTS with estimated parasitics. Its
historical filename does not mean detailed routing or DRC/LVS was performed.

## Timing status

The historical 34.41 MHz post-PNR value was obtained from an earlier
per-block/primitive configuration. Later commits integrated previously
unmeasured long exponential, GELU, dequant, LayerNorm, and scale-generation
paths. It must not be quoted as current complete-SFU or full-chip sign-off.

The latest pipeline campaign reduced known long paths to approximately one FP
primitive per stage, generally mapping in the 27–32 ns range depending on
context. The post-`451e7df` whole-lane run exceeded 15 GB and was killed, so a
current end-to-end fmax is still open. See
[the current status](../../docs/project_status.md).

## Resource constraints

- Full-SFU/full-chip flattening and PNR can exceed 15 GB.
- Yosys mapping varies materially with synthesis context; a standalone
  primitive result is a proxy, not an exact full-SFU frequency.
- Do not run multiple heavy Yosys/OpenROAD jobs concurrently on a small host.
- Some flows avoid Yosys sharing because the FP cones make it slow or
  unstable.

## Work required for physical closure

1. Validate SRAM timing views over the required slew/load/PVT range; a metadata
   relaxation or extrapolated table does not close this gate.
2. Integrate the validated bank strategy at the unchanged 448 KiB capacity,
   preserving the tested logical cross-port contract.
3. Define maintained AXI hard-macro boundary timing, clock/reset constraints,
   power intent, and power distribution; pads/package remain out of scope.
4. Extend leaf evidence to partitions, then perform complete hard-macro mapping,
   floorplanning, placement, CTS, routing, extraction, and STA within resources.
5. Close DRC/LVS with the actual macro views and validate memory timing/behavior.
6. Measure activity-based power rather than inferring watts from area or cycles.
7. Re-measure performance using the achieved clock and a named memory model.

The shared core source list remains
`rtl/common/filelists/core.f` throughout these steps.
