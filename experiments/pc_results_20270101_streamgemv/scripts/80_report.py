#!/usr/bin/env python3
"""Writes REPORT.md from what was measured: the verifier's comparison and per-step table, the supervisor's run
records, the replay records and the identity files.  Every number in the report is read from those files.

usage: 80_report.py RESULTS_FOLDER VERIFY_DIR
"""
import csv
import json
import re
import sys
from pathlib import Path

pkg, verify = Path(sys.argv[1]), Path(sys.argv[2])
load = lambda p: json.loads(Path(p).read_text())
opt = lambda p: load(p) if Path(p).is_file() else None
lines = lambda p: Path(p).read_text().splitlines() if Path(p).is_file() else []
c = load(verify / "comparison.json")
with open(verify / "steps.csv", newline="") as handle:
    rows = list(csv.DictReader(handle))
runs = {p.stem: load(p) for p in sorted((pkg / "runs").glob("*.json"))}
rev = dict(line.split(": ", 1) for line in lines(pkg / "host" / "revisions.txt") if ": " in line)
replay = opt(pkg / "replay_earlier" / "record.json")
kept = opt(pkg / "kept_replay" / "replay_record.json")
history = opt(pkg / "setup" / "reference_b1_against_archive.json")
selftest = opt(pkg / "selftest" / "final" / "tiny_comparison.json")
selftest_first = opt(pkg / "selftest" / "tiny_comparison.json")
final_state = lines(pkg / "host" / "final_state.txt")
MiB = 2 ** 20
PRIOR = 3639996416
I1, I4 = c["baseline_against_stream"]["1"], c["baseline_against_stream"].get("4", [])
cmp1, cmp4 = {r["position"]: r for r in I1}, {r["position"]: r for r in I4}
decode = [p for p in sorted(cmp1) if p > 0]
t = c.get("decode_totals", {})
plans = c["plans"]
sg_plan = plans["stream_gemv"]["stream"]
clocks = c["clocks_hz"]
n = lambda x: f"{int(x):,}"
yes = lambda b: "yes" if b else "NO"
mhz = lambda hz: f"{hz / 1e6:g} MHz"
pct = lambda a, b: f"{100.0 * a / b:.2f} %"
L = []
w = L.append
failed = c["failures"]
match = c["schedules_match"]

w("# Streaming GEMV on trained GPT-2 124M at batch 1: array baseline against `MATMUL.S`")
w("")
w(f"Validation of commit `{rev.get('commit under test (origin/main, pulled; one detached worktree)', '?')}` on the Linux PC, 2027-01-01.")
w("Everything is local: no patch was needed or applied, and nothing was committed or pushed. Chip cycles below are")
w("counters of the simulated design and do not depend on the host. Simulator wall time and memory are this shared")
w("PC's and are reported separately; they say nothing about the chip.")
w("")
w("## Answers")
w("")
words = sum(r["logit_words_compared"] for r in I1 + I4)
cache = sum(r["cache_bytes_compared"] for r in I1 + I4)
if match:
    w(f"- **The two hardware schedules matched.** At all {len(I1)} positions with one core cycle per read beat (the prefill and")
    w(f"  {len(decode)} decode steps) and at the {len(I4)} positions repeated with `--beat-interval 4`, the streaming schedule's logits row and")
    w(f"  complete KV cache are byte-for-byte the baseline's: {n(words)} logits words and {n(cache)} cache bytes")
    w(f"  compared, no difference. The whole data image (scratch included) is identical at "
      f"{sum(1 for r in I1 + I4 if r['whole_data_image_identical'])} of {len(I1) + len(I4)} comparisons.")
else:
    w("- **The two hardware schedules did NOT match.** See the failed checks below; the first differing value is named there.")
if t:
    lo, hi = min(decode, key=lambda p: cmp1[p]["speedup"]), max(decode, key=lambda p: cmp1[p]["speedup"])
    w(f"- **Cycles per token, one cycle per read beat:** {n(t['baseline_cycles_per_token'])} baseline and {n(t['stream_cycles_per_token'])} streaming, averaged")
    w(f"  over the {t['steps']} decode steps: {t['cycle_reduction_percent']:.2f} % fewer, speedup {t['speedup_baseline_over_stream']:.4f}×. By context length the speedup runs")
    saved = sorted({cmp1[p]['cycles_saved'] for p in decode})
    w(f"  from {cmp1[lo]['speedup']:.4f}× ({cmp1[lo]['live_keys']} keys) to {cmp1[hi]['speedup']:.4f}× ({cmp1[hi]['live_keys']} keys); the cycles saved per token "
      + (f"are the same at every decode position: {n(saved[0])}." if len(saved) == 1 else f"lie between {n(saved[0])} and {n(saved[-1])}."))
    w("- **Projected tokens/s over those steps:** " + "; ".join(
        f"{t['tokens_per_second'][str(hz)]['baseline']:.3f} → {t['tokens_per_second'][str(hz)]['stream']:.3f} at {mhz(hz)}" for hz in clocks) + ".")
if cmp4:
    w("- **`--beat-interval 4`:** " + "; ".join(
        f"position {p}: {n(cmp4[p]['cycles'][0])} → {n(cmp4[p]['cycles'][1])} cycles ({cmp4[p]['speedup']:.4f}×)" for p in sorted(cmp4) if p in (63, 511)) + ".")
    s4, s1 = sorted({r['cycles_saved'] for r in I4}), sorted({cmp1[p]['cycles_saved'] for p in cmp4})
    w(f"  Still faster, but the gain shrinks with slow memory: {n(s4[0])}" + ("" if len(s4) == 1 else f" to {n(s4[-1])}")
      + f" cycles saved per token against {n(s1[0])}" + ("" if len(s1) == 1 else f" to {n(s1[-1])}") + " at one cycle per beat,")
    w(f"  {min(r['cycle_reduction_percent'] for r in I4):.2f} % to {max(r['cycle_reduction_percent'] for r in I4):.2f} % fewer cycles instead of "
      f"{min(cmp1[p]['cycle_reduction_percent'] for p in cmp4):.2f} % to {max(cmp1[p]['cycle_reduction_percent'] for p in cmp4):.2f} %.")
if t:
    d = t["dma"]
    wb = t["sram_accesses"]["wbuf"]
    w(f"- **DMA traffic is unchanged:** {n(d['read_bytes'][1])} bytes read and {n(d['write_bytes'][1])} written over the {t['steps']} decode steps in both")
    w(f"  schedules, in the same number of beats. **WBUF writes fall** from {n(wb['writes'][0])} to {n(wb['writes'][1])} "
      f"({pct(wb['writes'][0] - wb['writes'][1], wb['writes'][0])} fewer), exactly one per")
    w(f"  streaming beat; WBUF reads fall from {n(wb['reads'][0])} to {n(wb['reads'][1])} ({pct(wb['reads'][0] - wb['reads'][1], wb['reads'][0])} fewer).")
    s = t["streaming"]
    b = t["busy_cycles"]
    w(f"- **Streaming:** {n(s['dispatches'] // t['steps'])} `MATMUL.S` dispatches and {n(s['beats'] // t['steps'])} beats per token ({n(sg_plan['weight_bytes'])} weight bytes: every")
    w(f"  linear weight of the model), {n(s['busy_cycles'] / t['steps'])} streaming busy cycles per token on average, {s['busy_cycles'] / s['beats']:.4f} per beat.")
    w(f"- **Array:** busy {n(b['array'][0] / t['steps'])} cycles per token in the baseline and {n(b['array'][1] / t['steps'])} with streaming "
      f"({pct(b['array'][0], t['baseline_cycles'])} and {pct(b['array'][1], t['stream_cycles'])} of all cycles).")
    w("  Streaming time is counted apart: the simulator's one \"systolic\" busy figure covers the array, the vector unit and the")
    w("  streaming unit, and array busy here is that figure less vector busy less streaming busy.")
    w(f"- **Attention is unchanged:** {n(t['vector_dispatches'][1] // t['steps'])} vector dispatches per token in both schedules, the same vector busy cycles, and the")
    w(f"  {plans['head_products']} attention-times-value products stay on the array. `key_prefetch=True` does nothing at batch 1: the compiler")
    w(f"  reports {plans['key_prefetch']['stream']['groups']} packed groups in either schedule, and the vector/DMA overlap counter is "
      f"{t['vector_dma_overlap_cycles'][0]} and {t['vector_dma_overlap_cycles'][1]}.")
reg = c.get("regressions", {})
slower = {k: v for k, v in reg.items() if v}
w("- **Regressions:** " + ("no cycle regression found: the streaming schedule is faster at every decode position at both memory speeds" if not slower
                          else f"the streaming schedule is SLOWER at {json.dumps(slower)} (beat interval: positions)")
  + (f", though its gain falls to {min(r['cycle_reduction_percent'] for r in I4):.1f}–{max(r['cycle_reduction_percent'] for r in I4):.1f} % with `--beat-interval 4`." if I4 else "."))
sa = c.get("stock_against_archive", {})
if sa:
    w(f"  The stock program takes the archived number of cycles at {len(sa['cycles_identical_at'])} of {len(sa['positions_compared'])} positions on the new simulator "
      f"(identical program at {len(sa['positions_with_identical_program'])}).")
if replay:
    w(f"  The program image kept by the variable-attention validation replays in {n(replay['this_run']['cycles'])} cycles "
      f"(earlier {n(replay['earlier_run']['cycles'])}), same dump.")
se = c["software_equivalence"]
w(f"- **Software equivalence (separate from the schedule comparison):** of {se['steps']} hardware steps, {se['hardware_image_equals_plain_software']} equal the software")
w(f"  model's run of the same image byte for byte, {se['scratch_differences_only']} differ in scratch only, and {se['logits_or_cache_differ']} differ in logits or cache"
  + (";" if se["scratch_differences_only"] + se["logits_or_cache_differ"] else "."))
if se["scratch_differences_only"] + se["logits_or_cache_differ"]:
    lc = sorted({(r["schedule"], r["position"], r["interval"]) for r in c["plain_software_differences"]
                 if ((r["difference"] or {}).get("logits") or {}).get("differing_words") or ((r["difference"] or {}).get("cache") or {}).get("differing_bytes")})
    w(f"  every difference is reproduced bit for bit by the GELU-rounding companion run ({yes(all((r['difference'] or {}).get('companion_equals_hardware_data') for r in c['plain_software_differences']))}). The largest GELU difference is "
      f"{se['largest_gelu_difference_fp16_units']} FP16 units,")
    w(f"  which is the whole band of {', '.join(map(str, se['gelu_band_fp16_units']))}: there is no margin left. Logits or cache differ at position"
      f"{'' if len({q for _, q, _ in lc}) == 1 else 's'} {', '.join(str(q) for q in sorted({q for _, q, _ in lc}))} only, the same in")
    w(f"  {', '.join(f'`{t}`' for t in sorted({t for t, _, _ in lc}))}; the first package's batch-1 run differed there too.")
sim_vals = [int(r["simulator_peak_rss_bytes"]) for r in rows if r["simulator_peak_rss_bytes"]]
job_peak = max((r["peak_session_rss_bytes"] for r in runs.values()), default=0)
disk_peak = max((r["disk_peak_sampled"] for r in runs.values()), default=0)
wall_all = sum(r["wall_seconds"] for r in runs.values())
if sim_vals:
    w(f"- **Host cost (this PC, not the chip):** simulator peak memory {max(sim_vals) / MiB:,.0f} MiB; largest whole job, with the driver's")
    w(f"  Python, {job_peak / MiB:,.0f} MiB. Largest disk use sampled {n(disk_peak)} bytes of the 8,000,000,000 allowed, earlier")
    w(f"  experiments included. Wall time of all jobs {wall_all / 3600:.2f} h.")
w(f"- **Checks:** {c['checks_run']} run, {c['checks_failed']} failed.")
w("- This is an equivalence and cost result on simulated cycles at batch 1. It is **not** a quality result for the")
w("  trained model and not a timing result: the tokens/s figures assume the clock, they do not show the design meets it.")
w("")

w("## What was compared")
w("")
w(f"- Source: one detached worktree at the commit under test ({rev.get('worktree state when the runs ended', '?')}).")
w(f"  Tree `{rev.get('its tree', '?').split(';')[0]}`.")
w("- Simulator, one binary for every step of both schedules, both memory speeds and the stock program: SHA-256")
w(f"  `{c['runner']['sha256'][0]}`, parameters {json.dumps(c['runner']['parameters'], sort_keys=True)},")
w("  built fresh from that commit (`run_program_synth`, one build worker).")
for line in lines(pkg / "setup" / "runner.txt"):
    if line.startswith(("verilator arguments", "assertion")):
        w(f"  - {line}")
for line in lines(pkg / "setup" / "runner_assertions.txt"):
    if line.strip():
        w(f"  - {' '.join(line.split())}")
w("- Assertions: `--assert` with `assertions/taccel_sva.sv` bound to the top module. No run printed an assertion or")
w("  error message and every run ended with exit status 0 (checked per step). No assertion was made to fire in the")
w("  simulator that ran the model; the checker's own bench, built with the same Verilator, passed its scenarios and")
w("  its canary.")
mi = c["software_history"]["model_identity"]
w(f"- Model: trained GPT-2 124M, checkpoint SHA-256 `{(rev.get('checkpoint gpt2_converted_nanogpt.pt', '? ?').split() + ['?'])[1]}`, all 12 layers, full")
w(f"  vocabulary, preset `{mi.get('preset')}`, batch {c['batch']}, {c['window']}-token capacity, the first stream of the archived")
w(f"  `section4/streams.json`. Rotated and calibrated payload `{mi.get('payload_ptq_file_sha256')}`,")
w(f"  scales `{mi.get('scales_sha256')}`: made by the archived driver's own setup in this tree and equal to the record kept")
w("  by the key-prefetch validation.")
keys = ("qkt_vector", "variable_attention", "key_prefetch", "stream_gemv")
w("- Baseline: `CompilerOptions(" + ", ".join(f"{k}={plans['baseline_options'][k]}" for k in keys) + ")`.")
w("  Candidate: `CompilerOptions(" + ", ".join(f"{k}={plans['stream_options'][k]}" for k in keys) + ")`.")
w(f"  Options differing between the two compiles: {', '.join(plans['options_differing'])}.")
w(f"- Compiler's account of the candidate: {n(sg_plan['events'])} streaming products in the decode program, none in prefill,")
w(f"  {n(sg_plan['weight_bytes'])} weight bytes = {n(sg_plan['beats'])} beats, which is every linear weight of the model")
w(f"  ({n(sg_plan['model_linear_weight_bytes'])} bytes: 12 × 768² in each of the 12 layers and the 768 × 50,272 padded head). By layer kind:")
for kind, x in sorted(sg_plan["by_node_kind"].items()):
    w(f"  - `{kind}`: {n(x['events'])} products, {n(x['weight_bytes'])} bytes")
w("  Shapes K×N: " + ", ".join(f"{k} ({v})" for k, v in sorted(sg_plan["shapes_k_x_n"].items())) + ". No layer fell back to the array.")
mm = plans["words"]
w(f"- Decode program: baseline {n(mm['baseline']['decode']['instructions'])} words with {n(mm['baseline']['decode']['matmul']['array'])} array products and "
  f"{mm['baseline']['decode']['matmul']['vector']} vector products; candidate")
w(f"  {n(mm['stream']['decode']['instructions'])} words with {n(mm['stream']['decode']['matmul']['stream'])} `MATMUL.S`, {mm['stream']['decode']['matmul']['array']} array and "
  f"{mm['stream']['decode']['matmul']['vector']} vector products. The compiler's own DMA load total is")
w(f"  {n(plans['compiler_dma_load_bytes']['baseline']['decode'])} bytes for both.")
w(f"- Identical in both plans: weights ({yes(plans['weights_identical'])}), prefill program ({yes(plans['prefill_program_identical'])}), sizes, scales and layout")
w(f"  (differences: {len(plans['differences_between_the_plans'])}). Data address of every run: {n(plans['data_base_used'])}, the largest default of the three")
w(f"  plans compiled here (baseline {n(plans['data_base_default']['baseline'])}, streaming {n(plans['data_base_default']['stream'])}, stock {n(plans['data_base_used'])}) and the address of the")
w("  first package's batch-1 runs.")
w("- Identical inputs: the same software checkpoints (cache before positions 62, 254 and 510, and the empty cache at")
w("  position 0) start each block in both schedules; inside a block each schedule continues from its own hardware")
w("  cache, and those caches are byte-identical between the schedules.")
if history:
    w("- Software history: generated here with the stock program of this tree (batch 1, 512 positions), because the first")
    w(f"  package kept only the record of its batch-1 history. The new record equals the archived one at all {len(history['targets_identical'])} targets and "
      f"{len(history['checkpoints_identical'])}")
    w(f"  checkpoints ({yes(history['passed'])}); the stock program is the archive's ({yes(all(history['stock_program_hashes']['identical'].values()))}).")
w("")

w("## Cycles per token and speedup by context length")
w("")
w("One core cycle per 16-byte read beat (`--fast-beats --beat-interval 1`). Batch 1: one token per step.")
w("")
w("| Position | Context (keys) | Baseline cycles | Streaming cycles | Saved | Reduction | Speedup | "
  + " | ".join(f"tokens/s at {mhz(hz)}, baseline → streaming" for hz in clocks) + " |")
w("|---:|---:|---:|---:|---:|---:|---:|" + "---:|" * len(clocks))
for p in sorted(cmp1):
    r = cmp1[p]
    tps = " | ".join(f"{r['tokens_per_second'][str(hz)][0]:.3f} → {r['tokens_per_second'][str(hz)][1]:.3f}" for hz in clocks)
    if p == 0:
        w(f"| 0 (prefill) | 1 | {n(r['cycles'][0])} | {n(r['cycles'][1])} | {n(r['cycles_saved'])} | – | – | {tps} |")
    else:
        w(f"| {p} | {r['live_keys']} | {n(r['cycles'][0])} | {n(r['cycles'][1])} | {n(r['cycles_saved'])} | {r['cycle_reduction_percent']:.2f} % | {r['speedup']:.4f}× | {tps} |")
if t:
    tps = " | ".join(f"**{t['tokens_per_second'][str(hz)]['baseline']:.3f} → {t['tokens_per_second'][str(hz)]['stream']:.3f}**" for hz in clocks)
    w(f"| **{t['steps']} decode steps** | | **{n(t['baseline_cycles'])}** | **{n(t['stream_cycles'])}** | **{n(t['cycles_saved'])}** | "
      f"**{t['cycle_reduction_percent']:.2f} %** | **{t['speedup_baseline_over_stream']:.4f}×** | {tps} |")
w("")
w("The prefill step runs the same program in both schedules (streaming is emitted for single-token decode only), so")
w("its cycles are equal. Tokens/s = clock / cycles of the step; 33.333 MHz is taken literally as 33,333,000 Hz.")
w("")
if cmp4:
    w("### Slow memory: `--beat-interval 4`")
    w("")
    w("Positions 62 and 63, and 510 and 511, run again with `--fast-beats --beat-interval 4`, each block from the same")
    w("software checkpoint and continuing from its own hardware cache.")
    w("")
    w("| Position | Context (keys) | Baseline cycles | Streaming cycles | Saved | Reduction | Speedup | "
      + " | ".join(f"tokens/s at {mhz(hz)}, baseline → streaming" for hz in clocks) + " | Cycles against `--beat-interval 1`, baseline / streaming |")
    w("|---:|---:|---:|---:|---:|---:|---:|" + "---:|" * len(clocks) + "---:|")
    for p in sorted(cmp4):
        r = cmp4[p]
        tps = " | ".join(f"{r['tokens_per_second'][str(hz)][0]:.3f} → {r['tokens_per_second'][str(hz)][1]:.3f}" for hz in clocks)
        w(f"| {p} | {r['live_keys']} | {n(r['cycles'][0])} | {n(r['cycles'][1])} | {n(r['cycles_saved'])} | {r['cycle_reduction_percent']:.2f} % | "
          f"{r['speedup']:.4f}× | {tps} | {r['cycles'][0] / cmp1[p]['cycles'][0]:.3f}× / {r['cycles'][1] / cmp1[p]['cycles'][1]:.3f}× |")
    w("")
    ms = c["memory_speeds"]
    same = all(r["logits_identical"] and r["cache_identical"] and r["whole_data_image_identical"] and r["program_identical"] for r in ms)
    w(f"Against the one-cycle runs of the same schedule and position: same program, logits, cache and whole data image "
      f"in all {len(ms)} cases ({yes(same)});")
    w(f"same DMA bytes and beats ({yes(all(r['dma_bytes_identical'] for r in ms))}), same SRAM accesses ({yes(all(r['sram_accesses_identical'] for r in ms))}), "
      f"same streaming dispatches and beats. Only cycle counts change with the memory speed.")
    w("")
    w("Where the cycles go when the memory is slow (the two figures in a cell are `--beat-interval 1` → `4`):")
    w("")
    w("| Position | Schedule | Cycles | Added cycles per read beat | Cycles waiting for DMA | Cycles waiting for the array or streaming slot | Cycles with DMA and the array/vector/streaming side busy together | Streaming busy cycles per beat |")
    w("|---:|---|---:|---:|---:|---:|---:|---:|")
    for p in sorted(cmp4):
        a, b = cmp1[p], cmp4[p]
        for i, name in enumerate(("baseline", "streaming")):
            beats = b["dma"]["read_beat_count"][i]
            per = f"{a['streaming_busy_cycles_per_beat']:.4f} → {b['streaming_busy_cycles_per_beat']:.4f}" if i else "–"
            w(f"| {p} | {name} | {n(a['cycles'][i])} → {n(b['cycles'][i])} | {(b['cycles'][i] - a['cycles'][i]) / beats:.3f} | "
              f"{n(a['sync_wait_cycles']['dma'][i])} → {n(b['sync_wait_cycles']['dma'][i])} | {n(a['sync_wait_cycles']['systolic'][i])} → {n(b['sync_wait_cycles']['systolic'][i])} | "
              f"{n(a['dma_sys_cobusy'][i])} → {n(b['dma_sys_cobusy'][i])} | {per} |")
    w("")
    p4 = max(cmp4)
    w(f"Both schedules read the same {n(cmp4[p4]['dma']['read_beat_count'][0])} beats at position {p4}. The slow memory adds "
      f"{(cmp4[p4]['cycles'][0] - cmp1[p4]['cycles'][0]) / cmp4[p4]['dma']['read_beat_count'][0]:.2f} cycles per read beat to the")
    w(f"baseline and {(cmp4[p4]['cycles'][1] - cmp1[p4]['cycles'][1]) / cmp4[p4]['dma']['read_beat_count'][1]:.2f} to the streaming schedule, so the cycles saved per token fall from "
      f"{n(cmp1[p4]['cycles_saved'])} to {n(cmp4[p4]['cycles_saved'])}. These are")
    w("measurements; why the baseline loses a little less per beat was not examined further.")
    w("")
    w("What the setting means: the simulator's memory model describes `--beat-interval N` as N cycles per read beat in")
    w(f"steady state. Measured on the streaming path, a beat took {cmp4[p4]['streaming_busy_cycles_per_beat']:.4f} busy cycles with N = 4 against "
      f"{cmp1[p4]['streaming_busy_cycles_per_beat']:.4f} with N = 1:")
    w("four more, not three. As the model is written (`rtl/verilator/include/testbench.h`), an accepted beat is followed by")
    w("N − 1 idle cycles, then one cycle in which the next beat is presented, and it is accepted in the cycle after: five")
    w("cycles per beat for N = 4. Both schedules ran on the same model, so the comparison is like for like, but the")
    w("setting is nearer five core cycles per beat than four. The tables name the flag's value.")
    w("")
    w("Scope: only `--beat-interval` 1 and 4 were measured. The saving halved between them; nothing is claimed for a")
    w("slower memory. The model calls N > 1 a fixed-rate memory, so the two tokens/s columns of the table above, which")
    w("apply the same cycles per beat at 25 and at 33.333 MHz, describe two different memories.")
    w("")

w("## DMA traffic")
w("")
w("| Position | Read bytes (both) | Write bytes (both) | Read beats (both) | Read bursts, baseline | Read bursts, streaming | Write bursts (both) | Bytes per cycle, baseline | Bytes per cycle, streaming |")
w("|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
for p in sorted(cmp1):
    r, d = cmp1[p], cmp1[p]["dma"]
    both = lambda k: n(d[k][0]) if d[k][0] == d[k][1] else f"{n(d[k][0])} / {n(d[k][1])}"
    w(f"| {p} | {both('read_bytes')} | {both('write_bytes')} | {both('read_beat_count')} | {n(d['read_burst_count'][0])} | {n(d['read_burst_count'][1])} | "
      f"{both('write_burst_count')} | {d['accepted_bytes'][0] / r['cycles'][0]:.3f} | {d['accepted_bytes'][1] / r['cycles'][1]:.3f} |")
w("")
fields = sorted({k for p in decode for k in cmp1[p]["dma_fields_differing"]})
w("Streaming keeps the DRAM weight traffic: bytes and beats are equal at every position. DMA counters that differ at")
w(f"decode positions: {', '.join(fields) if fields else 'none'}. A value a / b in a \"both\" column would mean the schedules differ there.")
w("")
w("## WBUF, ABUF and ACCUM accesses")
w("")
w("| Position | WBUF writes, baseline | WBUF writes, streaming | Fewer (= streaming beats) | WBUF reads, baseline | WBUF reads, streaming | Fewer | ABUF reads / writes, baseline | ABUF reads / writes, streaming | ACCUM reads / writes, baseline | ACCUM reads / writes, streaming |")
w("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
for p in sorted(cmp1):
    a = cmp1[p]["sram_accesses"]
    w(f"| {p} | {n(a['wbuf']['writes'][0])} | {n(a['wbuf']['writes'][1])} | {n(a['wbuf']['writes'][0] - a['wbuf']['writes'][1])} | "
      f"{n(a['wbuf']['reads'][0])} | {n(a['wbuf']['reads'][1])} | {n(a['wbuf']['reads'][0] - a['wbuf']['reads'][1])} | "
      f"{n(a['abuf']['reads'][0])} / {n(a['abuf']['writes'][0])} | {n(a['abuf']['reads'][1])} / {n(a['abuf']['writes'][1])} | "
      f"{n(a['accum']['reads'][0])} / {n(a['accum']['writes'][0])} | {n(a['accum']['reads'][1])} / {n(a['accum']['writes'][1])} |")
w("")
w("The weight tiles no longer pass through WBUF in the streaming schedule; what remains there is what the program")
w("still loads or copies into WBUF (the checks require the weight-tile loads to fall by exactly the streaming beats and")
w("every other WBUF write to be unchanged). ABUF reads and ACCUM writes fall as well: see the table.")
w("")

w("## Streaming GEMV: dispatches, beats and busy cycles")
w("")
w("| `--beat-interval` | Position | Dispatches | Beats | Streaming busy cycles | Busy cycles per beat | Share of the step's cycles |")
w("|---:|---:|---:|---:|---:|---:|---:|")
for interval, table in ((1, cmp1), (4, cmp4)):
    for p in sorted(table):
        s, r = table[p]["streaming"], table[p]
        if p == 0:
            w(f"| {interval} | 0 (prefill) | {s['dispatches']} | {s['beats']} | {s['busy_cycles']} | – | – |")
        else:
            w(f"| {interval} | {p} | {n(s['dispatches'])} | {n(s['beats'])} | {n(s['busy_cycles'])} | {r['streaming_busy_cycles_per_beat']:.4f} | {pct(s['busy_cycles'], r['cycles'][1])} |")
w("")
w("One beat is one accepted 128-bit read, 16 weight bytes. Streaming busy cycles are the simulator's")
w("`stream_gemv_cycles`: they include the DMA stalls and the result writes of each product, so they overlap DMA busy")
w("time by design and are not added to it. The baseline has no streaming field in any summary (the simulator")
w("leaves the three fields out when there was no dispatch).")
w("")

w("## Busy cycles, with streaming apart from the array")
w("")
w("| Position | Schedule | Cycles | \"Systolic\" busy (simulator) | Array busy | Streaming busy | Vector busy | SFU busy | Helper busy | Array utilization | Array steps |")
w("|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
for p in sorted(cmp1):
    r = cmp1[p]
    for i, name in enumerate(("baseline", "streaming")):
        b = r["busy_cycles"]
        w(f"| {p} | {name} | {n(r['cycles'][i])} | {n(b['systolic_total'][i])} | {n(b['array'][i])} | {n(b['stream'][i])} | {n(b['vector'][i])} | "
          f"{n(b['sfu'][i])} | {n(b['helper'][i])} | {100 * r['array_utilization'][i]:.2f} % | {n(r['array_steps'][i])} |")
w("")
w("Array busy = \"systolic\" busy − vector busy − streaming busy. Array utilization = array busy / cycles of the step.")
w("The archived driver's own records put streaming time into its array figure (it predates the streaming unit); the")
w("figures here are taken from the raw simulator summaries.")
if cmp4:
    w("")
    w("With `--beat-interval 4`:")
    w("")
    w("| Position | Schedule | Cycles | Array busy | Streaming busy | Vector busy | Array utilization |")
    w("|---:|---|---:|---:|---:|---:|---:|")
    for p in sorted(cmp4):
        r = cmp4[p]
        for i, name in enumerate(("baseline", "streaming")):
            b = r["busy_cycles"]
            w(f"| {p} | {name} | {n(r['cycles'][i])} | {n(b['array'][i])} | {n(b['stream'][i])} | {n(b['vector'][i])} | {100 * r['array_utilization'][i]:.2f} % |")
w("")
w("Waiting, one cycle per read beat (cycles the program stood at a SYNC, by what it waited for):")
w("")
w("| Position | DMA wait, baseline | DMA wait, streaming | Array-slot wait, baseline | Array-slot wait, streaming | SFU wait, baseline | SFU wait, streaming | Retired instructions, baseline | Retired instructions, streaming |")
w("|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
for p in sorted(cmp1):
    r, s = cmp1[p], cmp1[p]["sync_wait_cycles"]
    g = lambda k, i: n(s.get(k, [0, 0])[i] or 0)
    w(f"| {p} | {g('dma', 0)} | {g('dma', 1)} | {g('systolic', 0)} | {g('systolic', 1)} | {g('sfu', 0)} | {g('sfu', 1)} | "
      f"{n(r['retired_instructions'][0])} | {n(r['retired_instructions'][1])} |")
w("")
w("The array-slot wait of the streaming schedule includes the waits for its `MATMUL.S` products: the program waits for")
w("them on the same SYNC slot as for array products.")
w("")

w("## Attention execution")
w("")
w("| Position | Live keys | 16-key tiles | Vector dispatches (both) | Vector busy cycles, baseline | Vector busy cycles, streaming | Vector/DMA overlap, baseline / streaming | Attention sites at the live width | Array products left in the streaming program |")
w("|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
for p in decode:
    r = cmp1[p]
    wd, left = r["widths"]["stream"], r["array_products_left_in_stream_program"]
    w(f"| {p} | {r['live_keys']} | {r['tiles']} | {n(r['vector_dispatches'][1])} | {n(r['busy_cycles']['vector'][0])} | {n(r['busy_cycles']['vector'][1])} | "
      f"{r['vector_dma_overlap_cycles'][0]} / {r['vector_dma_overlap_cycles'][1]} | {wd['sites_at_width_for_live_keys']} of {wd['sites']} | "
      f"{left['count']} (all attention × value: {yes(left['all_are_attention_times_value'])}) |")
w("")
kpb = plans["key_prefetch"]["baseline"]
w(f"Every query-key product of both schedules runs on the vector unit ({plans['head_products']} per decode step), sized to the live")
w("keys; the vector unit's dispatches and busy cycles are identical in the two schedules at every position. The")
w(f"{plans['head_products']} products left on the array in the streaming program are the attention-weights × values product of each head,")
w("whose second operand is cached data, not a weight tile.")
w(f"Key prefetch: requested in both schedules, but at batch 1 the compiler forms {kpb['groups']} packed groups, so no key load is")
w("moved and the overlap counter stays 0. This is reported as found, not counted as a failure.")
w("")

w("## Correctness")
w("")
w("### Hardware against hardware")
w("")
w("| `--beat-interval` | Position | Logits identical | Complete KV cache identical | Whole data image identical | Same input cache | Logits words compared | Cache bytes compared |")
w("|---:|---:|---|---|---|---|---:|---:|")
for interval, table in ((1, cmp1), (4, cmp4)):
    for p in sorted(table):
        r = table[p]
        w(f"| {interval} | {p} | {yes(r['logits_identical'])} | {yes(r['cache_identical'])} | {yes(r['whole_data_image_identical'])} | "
          f"{yes(r['input_cache_identical'])} | {n(r['logit_words_compared'])} | {n(r['cache_bytes_compared'])} |")
w("")
w("The comparison is on stored bytes with no tolerance. The logits row is the full vocabulary as FP16 words; the")
w("cache is the complete 512-token KV cache of all 12 layers.")
w("")
w("### Software equivalence, checked separately")
w("")
w("Every hardware step is compared by the archived driver with the software model's run of exactly the same program")
w("image. Where the hardware image differs, the driver's companion run substitutes the hardware's GELU outputs into")
w("the software model and must then reproduce the hardware image bit for bit, with every GELU output inside the")
w("repository's band. No band applies between the two hardware schedules.")
w("")
w(f"- {se['steps']} hardware steps: {se['hardware_image_equals_plain_software']} byte-identical to plain software, {se['scratch_differences_only']} with scratch differences only,")
w(f"  {se['logits_or_cache_differ']} with logits or cache differences.")
w(f"- The software run of each schedule on the software history equals that history: {yes(se['software_run_on_history_equals_history'])}.")
psd = c["plain_software_differences"]
if psd:
    w("")
    w("| `--beat-interval` | Schedule | Position | GELU words differing | Largest GELU difference (FP16 units) | Band | Logits words differing | Largest logits difference (FP16 units) | Top-1 changed | Cache bytes differing | Companion reproduces hardware |")
    w("|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|")
    for r in psd:
        d = r["difference"] or {}
        g, lg, cb = d.get("gelu") or {}, d.get("logits") or {}, d.get("cache") or {}
        w(f"| {r['interval']} | `{r['schedule']}` | {r['position']} | {n(g.get('differing_words', 0))} | {g.get('max_fp16_units', 0)} | {d.get('gelu_band_fp16_units', '')} | "
          f"{n(lg.get('differing_words', 0))} | {lg.get('max_fp16_units', 0)} | {lg.get('top1_changed_rows', 0)} | {n(cb.get('differing_bytes', 0))} | "
          f"{yes(d.get('companion_equals_hardware_data'))} |")
out_rows = [r for r in psd if ((r["difference"] or {}).get("logits") or {}).get("differing_words") or ((r["difference"] or {}).get("cache") or {}).get("differing_bytes")]
if out_rows:
    d0 = out_rows[0]["difference"]
    pos = sorted({r["position"] for r in out_rows})
    same = len({json.dumps([r["difference"].get("gelu"), r["difference"].get("logits"), r["difference"].get("cache")], sort_keys=True) for r in out_rows}) == 1
    w("")
    w(f"Position{'s' if len(pos) > 1 else ''} {', '.join(map(str, pos))}: the GELU differences reach the outputs there. {n(d0['logits']['differing_words'])} logits words differ from plain software by at most")
    w(f"{d0['logits']['max_fp16_units']} FP16 units, the top-1 token is unchanged ({d0['logits'].get('top1_changed_rows', 0)} rows changed), and {n(d0['cache']['differing_bytes'])} cache bytes differ. The difference is")
    w(f"{'the same' if same else 'NOT the same'} in the baseline, the streaming schedule and the stock program, and the companion run reproduces the hardware")
    w(f"image bit for bit. Because each schedule continues from its own hardware cache, position{'s' if len(c['positions_off_software_history']) > 1 else ''} "
      f"{', '.join(map(str, c['positions_off_software_history']))} start{'' if len(c['positions_off_software_history']) > 1 else 's'} from a cache")
    w("that is off the software history; the input cache is still identical between the schedules there (checked).")
    w(f"The largest GELU difference anywhere is {se['largest_gelu_difference_fp16_units']} FP16 units against a band of {', '.join(map(str, se['gelu_band_fp16_units']))}: the band is fully used.")
w("")
w("### Controls")
w("")
st = c["stock_program"]
if st:
    both_eq = sum(1 for r in st if r.get("logits_identical_to_stream") and r.get("cache_identical_to_stream")
                  and r.get("logits_identical_to_baseline") and r.get("cache_identical_to_baseline"))
    w(f"- **Stock program on the same simulator** ({len(st)} positions): its logits and cache equal both schedules' at {both_eq} of {len(st)} positions;")
    w(f"  no vector or streaming dispatch in any stock run. Positions whose input cache is off the software history: "
      f"{c['positions_off_software_history'] or 'none'}.")
if sa:
    w("- **Stock program against the first package's batch-1 runs** (another simulator build, without the vector unit): identical")
    w(f"  program at {len(sa['positions_with_identical_program'])} of {len(sa['positions_compared'])} positions; identical cycles at positions {sa['cycles_identical_at']}; "
      f"identical logits and cache at {sa['outputs_identical_at']}.")
    w("")
    w("  | Position | Stock cycles here | Stock cycles in the first package | Baseline cycles | Streaming cycles |")
    w("  |---:|---:|---:|---:|---:|")
    for r in st:
        a = r.get("archive", {})
        p = r["position"]
        w(f"  | {p} | {n(r['cycles'])} | {n(a['cycles']) if a else '–'} | {n(cmp1[p]['cycles'][0]) if p in cmp1 else '–'} | {n(cmp1[p]['cycles'][1]) if p in cmp1 else '–'} |")
    w("")
if replay:
    e, g = replay["earlier_run"], replay["this_run"]
    w("- **Earlier image on the new simulator:** the program image kept by the variable-attention validation (batch 16, position 63)")
    w(f"  run directly, outside driver and wrapper: {n(g['cycles'])} cycles (earlier {n(e['cycles'])}), dump identical ({yes(replay['dump_identical'])}),")
    w(f"  {len(replay['summary_fields_differing'])} of {replay['summary_fields_compared']} summary fields differing, no simulator output.")
if kept:
    w("- **Kept paired replay:** both kept images of position 511 were run again from the kept folder on the kept simulator:")
    for name, r in sorted(kept["runs"].items()):
        w(f"  - `{name}`: {n(r['replay']['cycles'])} cycles (kept run {n(r['kept_run']['cycles'])}), {len(r['summary_fields_differing'])} of {r['summary_fields_compared']} summary fields differing, "
          f"dump identical: {yes(r['dump_identical'])}")
    kp_ = kept["pair"]
    w(f"  Between the two kept dumps: logits identical ({yes(kp_['logits_identical'])}, {n(kp_['logits_bytes_compared'])} bytes), cache identical ({yes(kp_['cache_identical'])}, "
      f"{n(kp_['cache_bytes_compared'])} bytes), whole dump identical: {yes(kp_['whole_dump_identical'])}.")
tests = [l for l in lines(pkg / "logs" / "04_repo_tests.log") if re.search(r"\d+ passed|scenario runs|tests passed|Verified \d+|PASS: canary|exit \d", l)]
if tests:
    w("- **The commit's own tests, on the simulators built here** (the 1 GiB one, and a second 16 MiB build with the streaming")
    w("  unit left at its default, off, for the repository's disabled-unit test):")
    for l in tests:
        w(f"  - `{l.strip()[:150]}`")
if selftest:
    stt = selftest["decode_totals"]
    w("- **Tooling self-test** on the driver's small synthetic model (window 64, batch 1), end to end through the same wrapper,")
    w(f"  simulator and verifier as the model runs: {selftest['checks_run']} checks, {selftest['checks_failed']} failed; decode cycles {n(stt['baseline_cycles'])} → {n(stt['stream_cycles'])}.")
    w("  Five altered copies of its records were each rejected for the stated reason: one changed logits bit and one")
    w("  changed cache bit; the baseline's records presented as the streaming schedule; one changed streaming counter;")
    w("  one-cycle records presented as the four-cycle repetition; the baseline's runs presented under the streaming plan.")
    if selftest_first:
        w(f"  The self-test was made twice: before the model runs with the verifier as it then was ({selftest_first['checks_run']} checks, {selftest_first['checks_failed']} failed), and")
        w("  again after them (jobs `60_selftest_tiny_final`, `61_selftest_verify_final`) because one check had been added to the")
        w("  verifier in between (that the only array products left in the streaming program are the attention-times-value")
        w("  products). The figures above are the second run's; the cycle counts of the two runs are the same.")
w("")
w(f"### Checks: {c['checks_run']} run, {c['checks_failed']} failed")
w("")
if failed:
    for f in failed[:40]:
        w(f"- FAILED: {f['check']}: `{json.dumps(f['detail'])[:300]}`")
else:
    w("No check failed.")
w("")

w("## Host cost: memory, disk and wall time")
w("")
w("| Job | Exit | Wall time (s) | Peak memory of the whole job (MiB) | Simulator peak in the job (MiB) | Disk in use after (bytes, earlier experiments included) |")
w("|---|---:|---:|---:|---:|---:|")
for k, r in runs.items():
    simp = r.get("peak_rss_by_name", {}).get("Vtaccel_top")
    w(f"| `{k}` | {r['exit_code']} | {r['wall_seconds']:,.0f} | {r['peak_session_rss_bytes'] / MiB:,.0f} | {f'{simp / MiB:,.0f}' if simp else '–'} | {n(r['disk_after'])} |")
w("")
bad = [k for k, r in runs.items() if r["exit_code"] != 0]
early = [k for k in bad if "early_verify" in k]
bad = [k for k in bad if k not in early]
if bad:
    w(f"- Jobs that ended with a non-zero exit: {', '.join(f'`{k}`' for k in bad)}. They are the verification step of the tooling")
    w("  self-test, stopped by mistakes in the verifier and in its control script (not in the design or in a run); each was")
    w("  corrected and the step repeated under a new job name, and the last one passed.")
if early:
    w(f"- {', '.join(f'`{k}`' for k in early)} ended with exit 1 by design: it verified the first two blocks while the others had not run yet, and its")
    w("  only failed checks are the two that require all nine positions.")
w(f"- All jobs together: {wall_all:,.0f} s ({wall_all / 3600:.2f} h) of wall time, one heavy job at a time, each pinned to one")
w("  performance core of a shared machine.")
if t:
    w(f"- Simulator wall time for the {t['steps']} decode steps at one cycle per beat: {t['simulator_wall_seconds']['baseline']:,.0f} s baseline, "
      f"{t['simulator_wall_seconds']['stream']:,.0f} s streaming")
    w(f"  (CPU time {t['simulator_user_seconds']['baseline']:,.0f} s and {t['simulator_user_seconds']['stream']:,.0f} s).")
if sim_vals:
    per_run = [r for r in rows if r["simulator_peak_rss_source"].startswith("per run")]
    w(f"- Simulator peak resident memory: {n(min(sim_vals))} to {n(max(sim_vals))} bytes ({max(sim_vals) / MiB:,.0f} MiB) over {len(sim_vals)} runs, {len(per_run)} of them measured per")
    w("  run as the kernel's VmHWM of the simulator process, sampled from outside. The simulated DRAM is 1 GiB, but only")
    w("  touched pages are resident.")
w(f"- Largest whole job (driver's Python with the model, its software run and the simulator): {job_peak / MiB:,.0f} MiB.")
w(f"- Disk: largest use sampled during any job {n(disk_peak)} bytes, counted as this run's scratch and results folders plus")
w(f"  the {n(PRIOR)} bytes earlier experiments of this project had left; limit 8,000,000,000.")
need = max((json.loads(q.read_text())["required_bytes"] for q in (pkg / "kept_replay").glob("*/storage.json")), default=0)
heavy = [r for k, r in runs.items() if "block" in k or "replay" in k]
if need and heavy:
    w(f"  The sampler can miss a short peak, so the bound is stated too: the largest use before any simulator job, {n(max(r['disk_before'] for r in heavy))}")
    w(f"  bytes, plus the {n(need)} bytes one step needs for its program image and data dump (the driver's own figure) gives")
    w(f"  {n(max(r['disk_before'] for r in heavy) + need)} bytes as the upper estimate (one step's files at a time, as the driver runs). The weights were downloaded into the scratch folder, not into a cache elsewhere.")
for line in final_state:
    w(f"  - {line}")
before = min((r["disk_before"] for r in runs.values()), default=0)
w(f"- Headroom: this run's sampled peak was {n(disk_peak - PRIOR)} bytes above the {n(PRIOR)} it started from. Another run of this")
w("  size fits under the 8,000,000,000-byte limit only while what is kept from this one and from the earlier runs leaves")
w("  that much free; see the final state above.")
w("")

w("## What this does not show")
w("")
w("- Not a quality result: the comparison is between two hardware schedules and against the software model on one")
w("  input stream at batch 1. Token-level quality of the trained model is not measured here.")
w("- Not a timing result: cycles are counted in simulation with an ideal memory of one 16-byte beat per core cycle")
w("  (or the slower `--beat-interval 4` model). The clock frequencies are assumptions for the projection.")
w("- Batch 1 only. The compiler emits streaming for single-stream decode; the prefill program is identical in both")
w("  schedules (checked) and batch 16 was neither compiled nor run here.")
w("")
w("## Files")
w("")
w("- `results/steps.csv`: one row per step, schedule and memory speed. `results/comparison.json`: every check and comparison.")
w("- `records/`: plans, step records, raw simulator summaries and observations of both memory speeds; the software")
w("  history record; the model record; the replay records. No weights, program images, dumps, logits or token ids.")
w("- `wrapper/sg.py`, `wrapper/sg_verify.py`, `scripts/`: how it was run. `COMMANDS.md`: the commands in order.")
w("- On the PC only: the kept paired replay (both program images of position 511 with commands, layouts, summaries,")
w("  complete data dumps and the simulator binary) and the stored logits and caches of every step.")
Path(sys.argv[3] if len(sys.argv) > 3 else pkg / "REPORT.md").write_text("\n".join(L) + "\n")
print(f"REPORT.md: {len(L)} lines")
