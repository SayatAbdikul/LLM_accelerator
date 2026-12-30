# SKY130 physical gate status

Updated: 2026-10-15

The selected target is a SKY130 accelerator hard macro with AXI boundary pins,
unchanged 448 KiB main SRAM, and a 30 ns research clock objective. Pads,
packaging and shuttle integration are outside this target. No die-area limit
has been selected; feasibility comes first.

Full-capacity SRAM functional tests and separate bank mappings pass. The
mappings stay within the live laptop resource limits; the functional run's
peak-RSS footer is unavailable, as noted below. SRAM electrical timing does not
yet pass, so
the candidate is not promoted into the default ASIC binding and full-core
physical closure remains open. Mapping or a tool's zero exit status does not
override electrical violations.

## Gate coverage

| Gate | Current evidence and status |
|---|---|
| SRAM logical behavior | All eleven geometry/startup cases pass, including the exact ABUF, WBUF and ACCUM capacities and registered next-edge consumers |
| SRAM mapped structure | Independently mapped 64, 128 and 32 macro instances for ABUF, WBUF and ACCUM; verified physical instance area, not integrated chip area |
| SRAM physical timing | Open; the unplaced typical-corner diagnostic still reports macro input-slew violations after buffering |
| SRAM physical verification | Open; fresh scoped DRC reports one marker and a rule-coverage gap; compatible extraction/LVS and PEX remain prerequisites |
| Integrated hard macro | Open; the control/interconnect partition maps, but compute/storage implementations and the actual ASIC memory binding remain incomplete |
| Placement, clock tree and routing | Open; existing block scripts stop at placement/CTS and estimated parasitics |
| Extracted setup and hold timing | Open; include falling-edge SRAM responses, next-rising-edge consumers, IO and all clock/electrical checks |
| DRC, LVS and power | Open; require selected decks, circuit views, extraction and representative activity before accepting results |

## Partial core control mapping

The maintained [hierarchical shell flow](../rtl/asic/tools/hierarchical_shell.py)
maps the real core control, fetch/decode, DMA, register file, AXI interconnect
and SRAM arbitration/routing. The default shell excludes the SFU, retained
helper, systolic engine and three memories. With `--gemv-enable 1` it also
excludes the vector engine. The [cost experiment](../experiments/cost/README.md)
maps that engine separately and keeps its control logic in the shell. The memory
ports retain 128-bit widths and depths 8,192, 16,384 and 4,096, totaling
458,752 bytes. Production RTL and the default ASIC SRAM binding are unchanged.

The October 15 run passes fatal post-lowering structural checks, exact
boundary/interface checks, physical-cell inventory checks and Liberty/LEF
area agreement. It maps 30,432 standard cells with 401,417.4912 µm² of cell
area. All six excluded areas and timings remain unknown; this is neither an
integrated chip area nor a functional-equivalence or timing result.

The actual parameters are SFU/helper modes 1/1, systolic architecture mode 1,
DMA overlap enabled, fetch buffer disabled and a 16 MiB DRAM address window.
That external-memory window is not the 1 GiB numerical-quality campaign
configuration; no cross-configuration performance claim is made. This run
uses the core boundary, not the ASIC wrapper's reset-sampling flops or pads.

Hierarchy elaboration takes 69.570 s and mapping takes 78.709 s, with tool
peak RSS approximately 1.107 and 1.105 GiB respectively. Input hashes remain
unchanged. Reports, generated specialization contracts, mapped netlist,
cell inventory and resource records remain in
`build/physical-20261015/control-shell-v2/`.

The first attempt's final validator rejects Yosys `$scopeinfo` metadata rather
than counting it as a physical cell. The corrected flow uses documented
`flatten -noscopeinfo` before synthesis; it does not waive unknown or generic
functional cells. The original failed attempt is retained separately.

## Laptop safeguards

The planning host has 16 GiB RAM; the October 13 checkpoint had approximately
26 GiB free disk. Free space varies with other laptop activity. The maintained
[block flow](../rtl/asic/tools/block_flow.py)
now enforces a sampled 8 GiB aggregate native-process RSS limit and checks
the output filesystem's actual free space during execution, retaining at
least 20 GiB. A project advisory lock prevents simultaneous heavy stages;
timeouts, interruptions and monitoring failures trigger owned-process cleanup.
Each stage retains a resource/error JSON alongside its log.

These native guards are sampled safeguards, not instantaneous OS memory caps.
Short-lived allocation peaks can exceed the sampled value, so the independent
tool peak remains recorded. Docker STA has an explicit 8 GiB memory-plus-swap
limit and two CPUs. Container memory is separate from host launcher RSS.
The small timing diagnostic instead uses one CPU, 1 GiB memory-plus-swap,
no network and a read-only project mount. Large whole-SFU flattening is not
retried unchanged.

The October 15 ASIC Python contract suite passes 144 tests and 183 pytest
subtests in the latest 4.17 s rerun, covering flow/STA, SPICE preparation and partial hierarchical
mapping contracts. Tool invocations are mocked in these checks; this is not
144 physical-design runs. The pilot additionally pins its generated deck, stimulus, initialization
and syntax-adapter proof before execution and rejects any changed input.

## Full capacity functional checks

The [bank adapter test](../rtl/asic/tests/test_sram_dp_sky130_banked.sv)
retains the original eight cases and adds 128-bit widths at depths 4,096,
8,192 and 16,384. Each new case initializes every logical row through writes,
exercises deterministic randomized accesses and collisions, crosses every
bank boundary, and reads back every row.

All eleven cases pass 184,835 settled-output cycle comparisons and 184,824
registered next-rising-edge consumer comparisons. There are 3,520 logical
same-row write/read collisions and zero forbidden physical macro collisions.
The original cases retain their 96,804 settled comparisons; the three new
capacity cases add 88,031. A consumer comparison checks both A and B outputs;
these overlapping observations are not separate independent transactions.

The vendor model's clock and arbitrary delay are unchanged. Its successful
consumer sampling is a functional protocol check, not characterized timing.
No production RTL, frozen reference, numerical tolerance, memory capacity,
reset behavior or port contract is changed by the expanded tests.

The original temporary log is no longer available.
Simulation prints all eleven PASS results in 60.50 s, but its enclosing
`/usr/bin/time -l` exits with a sandbox `sysctl kern.clockrate` error afterward.
Therefore the logical result passes while peak RSS is unavailable; this is
not a successful resource-qualified wrapper execution. The proposed escalated
resource rerun was canceled before launch and produced no second result.

## Full capacity bank mapping

All three mappings use the unchanged adapter, pinned SKY130HD TT library,
pinned 2 KiB macro Liberty/LEF, and matched physical standard-cell LEF. They
run serially with the live safeguards and fatal structural checks.

| Buffer | Logical capacity | Macro instances | Periphery area in µm² | Macro footprint in mm² |
|---|---:|---:|---:|---:|
| ACCUM | 64 KiB | 32 | 33,747.3664 | 9.105231168 |
| ABUF | 128 KiB | 64 | 43,609.3248 | 18.210462336 |
| WBUF | 256 KiB | 128 | 63,244.4064 | 36.420924672 |

Summing these independent mapped inventories gives 224 macros, 63.736618176
mm² of macro footprints and 0.1406010976 mm² of periphery: 63.8772192736 mm²
of instance area. This excludes compute, SFU storage, clock/power networks,
spacing and routing. It is not a legal floorplan, integrated netlist, die
area or SRAM-density lower bound.

Yosys mapping takes 1.754, 2.897 and 5.163 s respectively, with sampled
aggregate peaks approximately 93.0, 127.9 and 178.9 MiB. Separate short-lived
sv2v conversion peaks are approximately 281.5 MiB according to the tool
resource footer. Those conversion peaks are not captured by every RSS sample.
Each result retains source/library/netlist hashes, macro inventory and area
verification. Reports are under `rtl/asic/results/physical-20261013/` in
`accum-4096-v1/`, `abuf-8192-v1/` and `wbuf-16384-v1/`.

## Electrical timing feasibility

The retained diagnostic uses the unchanged previously mapped 16 KiB bank,
the exact pinned libraries, an ideal 30 ns clock with 50% duty cycle, 0.1 ns
input transition, 0/9 ns input/output delay assumptions and 0.05 pF output
load. Its temporary unplaced floorplan is not a candidate accepted die.
There are no routed or estimated placement parasitics; OpenROAD explicitly
reports wire-load-model use.

After pre-placement repair inserts 379 buffers, 144 macro address-pin slew
violations remain: representative values are 0.101649–0.133333 ns against
the unchanged 0.04 ns limit. OpenROAD exits zero, but the diagnostic explicitly
records `physical_gate_passed: false`. These results establish failure of this
particular idealized experiment, not impossibility of every future implementation.
The run takes 7.968 s including launch, with 184.371 MiB container peak RSS.
Its Tcl, command, full log and report remain under
`build/physical-20261013/preflight/`, including `sram-slew-v3/`.

The macro timing tables span only 1.25, 5 and 40 ps input transitions. More
fundamentally, the generation log at the exact pinned upstream revision says
analytical delay models were used, nominal corner only, and no PEX run.
The published timing is therefore not a transistor-level, extracted timing
qualification. [Pinned generation log](https://raw.githubusercontent.com/VLSIDA/sky130_sram_macros/965df150c754fe2b3f93a0bd1f9883eb114279b2/sky130_sram_2kbyte_1rw1r_32x512_8/sky130_sram_2kbyte_1rw1r_32x512_8.log)

Raising a Liberty limit without extending and validating its tables is not an
accepted fix. The upstream transition-limit proposal does not widen that
characterization range. [OpenRAM proposal](https://github.com/VLSIDA/OpenRAM/pull/306)

## Collateral and next prerequisite

The cached full SKY130A PDK is available at open_pdks revision
`61a056e180dac7dcc6d4eb7529e2231f95105746`. Its ten SRAM Liberty files across
four macro families retain the same 40 ps constrained-input limit and table
ceiling. The seven-corner 1 KiB alternative is not a qualified escape: its
448-instance footprint is approximately 75.2634 mm² and its 24.8 MB LEF has
445,288 obstruction rectangles, compared with 26 KiB and 206 rectangles for
the pinned 2 KiB candidate.

Installed and pinned 2 KiB Liberty/behavioral views match, but the installed
LEF/GDS cohort differs. Views must remain explicitly matched; files sharing
a macro name cannot be mixed silently. The exact pinned upstream untrimmed
simulation SPICE is retained separately, not substituted for the local LVS
SPICE. Ngspice 47 is installed for a bounded transistor-level pilot.

## Transistor-model setup and bounded pilot

The complete upstream simulation netlist is pinned at SHA256
`5d1de14e203f07b4a16470819d9d5ba28e5d7f79283cef23eec5462a12285e76`.
The initial untrimmed pilot fails before transient simulation: ngspice cannot
parse the legacy `special_pfet_pass` wrapper's callee-after-parameters call.
This attempt takes 93.696 s and peaks at approximately 6.69 GiB native RSS;
it provides neither functional measurements nor timing evidence. Artifacts
remain under `build/physical-20261013/sram-spice-pilot-v1/`.

The maintained [pilot](../rtl/asic/tools/sram_spice_pilot.py) now uses a
campaign-local `spinit` selecting `hsa` compatibility and `num_threads=1`.
Both settings must be observed in the simulator log. This is confirmed
startup configuration, not an OS-enforced concurrency limit; global/user
initialization files remain unchanged.

The explicit `--model-syntax-adapter` option creates a derived TT SPICE
library without modifying any original netlist or model. Across the selected
170-file closure, it relocates exactly one declared callee token while
preserving node order, parameter-expression bytes, all non-X statements,
coefficients and dimensional scale. Default execution remains unadapted;
the derived file and transformation proof are hashed. Tuple preservation
alone is not analog validation or Liberty characterization.

A separate alias/direct comparison using the complete TT closure passes at
W = 0.14 µm, L = 0.15 µm, 1.8 V and 25 °C. Both circuits measure 1.75510 V
high and 0.000285887 V low; the maximum absolute voltage difference over
the 20 ns transient is zero at simulator precision. This takes 1.707 s and
50.281 MiB tool peak RSS under a 1 GiB sampled guard. Artifacts remain in
`build/physical-20261013/device-syntax-v3/results-full-tt/`. This is a limited
device comparison, not a general analog-equivalence proof, SRAM functional
test, extracted timing result or physical-gate pass.

The subsequent full-macro attempts time out at 120 s and 600 s without
measurements. The ten-minute attempt peaks at 2.312 GiB sampled aggregate RSS
and retains more than 25 GiB free disk; neither memory nor disk guard fires.
Its resource log records an `Operation not permitted` error for the final
group SIGKILL after termination. The follow-up process check finds no remaining
simulator, but the cleanup warning remains part of the failed-run record.
Artifacts remain in `build/physical-20261013/sram-spice-pilot-v2/` and `v3/`.

October 15 CPU-stack samples distinguish two processing phases. The early
sample is entirely inside frontend parameter processing, predominantly
terminal-token scanning. The later sample, at approximately 2 GiB RSS, is
entirely inside subcircuit instance-parameter dictionary copying and rehashing.
These samples identify work during those intervals, not every second of the
ten-minute timeout. They do not indicate a numerical-solver or RAM failure.
The samples and resource records remain under
`build/physical-20261015/sram-profile-v3/` and `sram-profile-late-v1/`.

The optional `--no-auto-braces` parser shortcut requires explicit syntax
adaptation and a strict reachable-expression check. It does not change model
coefficients, solver tolerances, timestep, clock objective or logic thresholds.
The exact macro expands to 210,166 MOS instances using 49 primitive call
parameter sets. Static preparation alone does not establish expanded-circuit
or waveform equivalence.

A separate parser A/B fixture now compares all 49 exact primitive call
parameter streams, including multiplicities and geometry expressions, with
the full derived TT model closure. Default parsing and `no_auto_braces` produce
identical expanded MOS/model records and identical numeric waveform payloads:
20,016 timepoints, time plus 49 voltage vectors. All 98 logic-margin checks
pass in each run. The two runs take 6.357 and 6.311 s, each with approximately
66.6 MiB tool peak RSS. The fixture observes low settling at 999 ns; this does
not change the macro pilot's 30 ns clock, 150 ns duration or thresholds.
Artifacts remain in `build/physical-20261015/parser-ab-v3/`. This validates the
parser shortcut over the exact primitive variants, not the full SRAM circuit,
extracted geometry or Liberty timing.

The subsequent full untrimmed macro attempt with both explicit options again
times out at 600 s without measurements. Its sampled aggregate peak is
2,417,147,904 bytes (2.251 GiB), with more than 23 GiB free disk; no memory or
disk guard fires. Wall time including cleanup is 605.273 s. The final group
SIGKILL again reports `Operation not permitted`, but a follow-up process check
finds no surviving simulator. The failure and warning are retained in
`build/physical-20261015/sram-no-auto-v1/`; the parser fixture is not promoted
into a successful full-macro simulation result.

The next required result is a usable, matched simulation-model setup and
SPICE-based characterization covering observed slews and loads, followed by
fresh bank setup/hold/electrical checks. A short pilot is not a Liberty
characterization campaign, SRAM LVS or extracted timing signoff. Only after
that prerequisite passes should the candidate be integrated and the hard
macro proceed through hierarchical mapping, legal floorplanning, PDN,
placement, CTS, routing, extraction, DRC/LVS and activity-based power.

## Macro layout verification

A fresh run on the exact pinned GDS completes with KLayout 0.30.7 and the
unchanged local `sky130A_mr.drc` deck. FEOL, BEOL, manufacturing-grid and
floating-metal checks are explicitly enabled, SRAM exclusions are disabled,
and one thread is requested. The cached image runs without network access,
under a 2 GiB memory-plus-swap cap and one CPU. Runtime is 199.556 s and
container tool peak RSS is 1.041 GiB. Input hashes remain unchanged.

The report contains 261 rule categories and one violation item: `m2.x`,
"floating met2, must interact with via1 or via2", in
`sky130_sram_2kbyte_1rw1r_32x512_8_control_logic_r`. The reported local polygon
spans x = 12.77–12.91 µm and y = 0–42.62 µm. This is a failing scoped DRC
result, not a waiver or proof of the precise circuit-level cause. The GDS is
not edited. The command, full log, XML markers, flags, image identity and
resource evidence remain under `build/physical-20261015/macro-drc-v1/`.

A separate read-only hierarchy-aware geometry probe finds only that M2 strip
touching the marker, with no connecting via1/via2, label or LEF boundary pin.
The nearest via is 0.275 µm away. Crossing M1/M3 wires have no vias to the strip.
This supports a genuinely isolated metal feature rather than a hierarchy or
boundary-pin false positive; its intended function and circuit impact remain
unknown. The probe takes 2.379 s and approximately 205.2 MiB peak RSS, verifying
the original GDS/LEF hashes. Its report remains in
`build/physical-20261015/macro-drc-marker-probe-v1.json`.

The deck also has a coverage gap: its `nwell.6` enclosure check excludes SRAM
cells unconditionally, despite `sram_exclude=false`. It has no density or
antenna checks. Even a zero-marker result from this deck alone would not
close the complete macro physical-verification gate.

The exact same-revision upstream LVS netlist is retained separately with
SHA256 `35a6d249b76556f41523551d021d63953b1ff9530038c7fc5e7967ce8de6d079`.
Its SRAM latch/pass device names are not supported by the local KLayout LVS
deck. The local Magic extraction technology and Netgen setup recognize SRAM
devices, but neither executable was originally present natively or in the
cached ORFS image. Simulation SPICE, an incompatible extractor or a different
installed macro cohort is not substituted as an LVS pass.

An isolated native build now supplies Magic 8.3.685 and Netgen-LVS 1.5.324
from exact upstream commits `bed8d4ff84333767aa923d469d339cd05c56a00a`
and `abe6117e21dd143b82461043572b673a6cea2f87`. Existing Tcl/Tk 8.6,
Cairo and XQuartz dependencies are reused without global installation or
upgrades. Serial source acquisition/build/install stages pass input-identity
bookends and the resource guards; the complete retained directory occupies
approximately 61 MiB. This is tool availability, not physical verification.
Build manifests remain in `build/physical-20261015/lvs-native-v1/`.

Headless SKY130 technology startup and a four-SRAM-device comparison fixture
pass. The positive comparison matches uniquely; deliberate doubled width
and wrong connectivity are detected as property and network mismatches.
Both sides retain all four intended primitive classes, eight nets and eight
declared ports; the intentionally wrong connection has unmatched output-pin
correspondences. Startup takes 0.654 s and approximately 69.7 MiB tool peak
RSS; the three comparisons each take approximately 0.38 s with less than
24 MiB tool peak RSS. Original shared dependencies and installed tool trees
remain unchanged. The evidence is in
`build/physical-20261015/lvs-qualification-v3/`; the two earlier strict result-
parser failures are retained. These fixtures do not establish extraction
correctness, macro LVS, PEX or full-chip signoff.

The first full-hierarchy extraction reaching the bitcell array hits its
300 s limit (305.202 s including cleanup), at 403.1 MiB sampled aggregate RSS
and more than 23 GiB free disk. All 125 existing boundary ports were checked;
only their in-memory ordering was set to the reference netlist order. No GDS
or Magic layout file was written. The terminal extraction is incomplete, not
an LVS result. Its cleanup warning is retained; a separate process check finds
no surviving extractor. Reports remain in
`build/physical-20261015/macro-extract-v4/`, with earlier headless box/port/
logging preparation failures retained separately.

An explicit connectivity-only retry disables just capacitance, coupling,
lumped resistance, parasitic adjustment and path-length calculations. Source
review confirms that node/device/label discovery and hierarchical/substrate
connections remain enabled; `extract no all` is not used. These calculations
were discarded by the LVS netlist writer anyway. The retry completes in
146.955 s, with 1,187,594,240 bytes (1.106 GiB) tool peak RSS and unchanged input
hashes. It emits 126 subcircuit definitions and preserves the exact 125-port
top interface. It is explicitly not parasitic extraction, characterized
timing or physical qualification. All warnings, including the extractor's
167,751-warning total, remain available in
`build/physical-20261015/macro-extract-v5/`; no warning is converted into a pass.

Input interpretation also needs qualification. The repeated "boundary was
redefined" message concerns Magic's fixed bounding-box metadata, not deletion
of conductor paint. Separately, the technology does not map GDS purposes
33/42, 33/43, 22/21 and 22/22 (mask add/drop purposes), or 235/0 (boundary
metadata). Those input purposes are discarded by the reader; their electrical
irrelevance is not established or waived. An eventual netlist match under
these decks alone would therefore remain a scoped diagnostic, not a qualified
macro physical-verification pass.

The unchanged Netgen setup then begins a fresh full-macro comparison. The
bitcell comparison reports 14 versus 12 devices and 12 versus 10 nets after
device merging, with extracted `special_pfet_latch` versus reference
`special_pfet_pass` classes. The tool proceeds to flatten instances into the
parent array, then reaches the 300 s timeout (305.208 s including cleanup),
at 875.2 MiB sampled aggregate RSS. Parent connections can affect a leaf
comparison, so these partial differences are not presented as a completed
whole-macro mismatch proof. There is no complete macro LVS result or model-name
equate/waiver. The cleanup warning and failed diagnostic remain in
`build/physical-20261015/macro-lvs-v1/`; a process check confirms no survivor.

The [numerical quality gate](numerical_quality_results.md) remains separately
validated; this physical work does not replace its scope or acceptance rules.
