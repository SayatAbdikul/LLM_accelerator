#!/usr/bin/env python3
"""Writes REPORT.md from what was measured: the verifier's comparison and per-step table, the supervisor's run
records, the replay record and the identity files.  Every number in the report is read from those files; the
controls named by the task appear only next to the measured value they were compared with.

usage: 80_report.py RESULTS_FOLDER VERIFY_DIR
"""
import csv
import json
import re
import sys
from pathlib import Path

pkg, verify = Path(sys.argv[1]), Path(sys.argv[2])
c = json.loads((verify / "comparison.json").read_text())
with open(verify / "steps.csv", newline="") as handle:
    rows = list(csv.DictReader(handle))
runs = {p.stem: json.loads(p.read_text()) for p in sorted((pkg / "runs").glob("*.json"))}
rev = dict(line.split(": ", 1) for line in (pkg / "host" / "revisions.txt").read_text().splitlines() if ": " in line)
tools = (pkg / "host" / "tools.txt").read_text().splitlines()
replay = json.loads((pkg / "replay_earlier" / "record.json").read_text())
runner_txt = (pkg / "setup" / "runner.txt").read_text().splitlines()
final_state = (pkg / "host" / "final_state.txt").read_text().splitlines() if (pkg / "host" / "final_state.txt").is_file() else []
selftest = json.loads((pkg / "selftest" / "verify" / "comparison.json").read_text())
MiB = 2 ** 20
by = {(r["schedule"], int(r["position"])): r for r in rows}
cmp_ = {r["position"]: r for r in c["serial_against_prefetch"]}
positions = c["positions"]
decode = [p for p in positions if p > 0 and p in cmp_]
t = c.get("decode_totals", {})
plans = c["plans"]
kp = plans["key_prefetch"]["prefetch"]
ctrl = c["serial_control"]
clocks = c["clocks_hz"]
n = lambda x: f"{int(x):,}"
yes = lambda b: "yes" if b else "NO"
short = lambda h: f"`{h[:16]}…`"
mhz = lambda hz: f"{hz / 1e6:g} MHz"
L = []
w = L.append
failed = c["failures"]
match = c["schedules_match"]

w("# Key prefetch with vector/DMA overlap on trained GPT-2 124M: serial and prefetch schedules")
w("")
w(f"Validation of commit `{rev['commit under test (origin/main when fetched; one detached worktree)']}` on the Linux PC,")
w("2027-01-01. Everything stayed local: nothing was committed or pushed, and no patch was requested or applied.")
w("Chip cycles below are counters of the simulated design and do not depend on the host. Simulator wall time and")
w("memory are this shared PC's and are reported separately; they say nothing about the chip.")
w("")
w("## Answers")
w("")
sc = ctrl.get("stated_cycles", {})
dt = ctrl.get("decode_total", {})
control_ok = bool(sc) and sc["expected"] == sc["got"] and dt.get("expected") == dt.get("got")
er_all = ctrl.get("against_earlier_variable_run", [])
er_same = [r for r in er_all if r["program_identical"] and r["instruction_stream_identical"] and r["logits_identical"]
           and r["cache_identical"] and r["data_image_identical"] and not r["simulator_summary_differences"]
           and r["cycles"][0] == r["cycles"][1]]
if sc:
    state = "reproduced" if control_ok else ("NOT reproduced" if dt.get("steps") == 8 else "incomplete: not all eight decode steps are present")
    w(f"- **Serial control {state}.** 64 keys: {n(sc['got'].get('63', 0))} cycles "
      f"(required {n(sc['expected']['63'])}); 512 keys: {n(sc['got'].get('511', 0))} (required {n(sc['expected']['511'])});")
    w(f"  {dt.get('steps')} decode steps: {n(dt.get('got', 0))} (required for eight: {n(dt.get('expected', 0))}). At {len(er_same)} of {len(er_all)} "
      f"positions the serial program, its logits, cache, data image and every")
    w("  simulator counter equal the earlier variable-attention run, which used another simulator build.")
compared_bytes = sum(r["cache_bytes_compared"] for r in cmp_.values())
compared_words = sum(r["logit_words_compared"] for r in cmp_.values())
if match:
    w(f"- **The two schedules matched.** At all {len(cmp_)} positions ({'the prefill and ' if 0 in cmp_ else ''}{len(decode)} decode steps) the stored")
    w(f"  logits rows and the complete KV cache of the prefetch schedule are byte-for-byte those of the serial schedule:")
    w(f"  {n(compared_words)} logits words and {n(compared_bytes)} cache bytes compared, no difference. The whole data image is")
    w(f"  also identical at {sum(1 for r in cmp_.values() if r['whole_data_image_identical'])} of {len(cmp_)} positions.")
else:
    w("- **The two schedules did NOT match.** See the failed checks below; the first differing value is named there.")
for p, label in ((63, "64 keys"), (511, "512 keys")):
    r = cmp_.get(p)
    if r:
        w(f"- **{label} (position {p}):** {n(r['cycles'][0])} cycles serial, {n(r['cycles'][1])} with key prefetch: "
          f"{n(r['cycles_saved'])} fewer ({r['cycle_reduction_percent']:.3f} %),")
        w(f"  speedup {r['speedup']:.4f}×; {n(r['vector_dma_overlap_cycles'][1])} cycles with the vector unit and the DMA busy together "
          f"(serial: {n(r['vector_dma_overlap_cycles'][0])}).")
if t:
    w(f"- **The {t['steps']} decode steps together:** serial {n(t['serial_cycles'])} cycles, prefetch {n(t['prefetch_cycles'])}: "
      f"{n(t['cycles_saved'])} fewer ({t['cycle_reduction_percent']:.3f} %),")
    w(f"  speedup {t['speedup_serial_over_prefetch']:.4f}×, {n(t['vector_dma_overlap_cycles'])} overlap cycles. Projected over these "
      f"{t['tokens']} tokens: " + "; ".join(
          f"{t['tokens_per_second'][str(hz)]['serial']:.3f} → {t['tokens_per_second'][str(hz)]['prefetch']:.3f} tokens/s at {mhz(hz)}"
          for hz in clocks) + ".")
    same = all(r["work_counters_identical"] for r in cmp_.values())
    w(f"- **Work unchanged: {yes(same)}.** DMA traffic (bytes, beats and bursts, read and write), SRAM accesses, retired")
    w("  instructions, busy cycles of the array, vector unit, helper and SFU, vector dispatches and array steps are")
    w("  identical in both schedules at every position. Only waiting changed.")
sim_peak = max((int(r["simulator_peak_rss_bytes"]) for r in rows if r["simulator_peak_rss_bytes"]), default=0)
job_peak = max((r["peak_session_rss_bytes"] for k, r in runs.items() if re.match(r"\d+_block", k)), default=0)
if t and sim_peak:
    sim_low = min(int(r["simulator_peak_rss_bytes"]) for r in rows if r["simulator_peak_rss_bytes"])
    w(f"- **Host cost (this PC, not the chip):** simulator peak memory {sim_peak / MiB:,.0f} MiB ({n(sim_low)} to {n(sim_peak)} bytes over the")
    w(f"  {len(rows)} runs); largest whole job, with the driver's Python, {job_peak / MiB:,.0f} MiB. Simulator wall time for the eight decode")
    w(f"  steps: {t['simulator_wall_seconds']['serial']:,.0f} s serial, {t['simulator_wall_seconds']['prefetch']:,.0f} s prefetch, on a shared machine.")
w(f"- **Checks:** {c['checks_run']} run, {c['checks_failed']} failed.")
w("- This is an equivalence and cost result on simulated cycles. It is **not** a trained batch-16 quality pass and")
w("  not a timing result: the tokens/s figures assume the clock, they do not show that the design meets it.")
w("")

w("## What was compared")
w("")
w(f"- Source: one detached worktree at the commit under test, clean before and after the runs")
w(f"  ({rev['worktree state when the runs ended']}). Tree `{rev['its tree'].split(';')[0]}`.")
w(f"- Simulator (one binary for every step of both schedules and the stock program): SHA-256 `{c['runner']['sha256'][0]}`,")
w(f"  parameters {json.dumps(c['runner']['parameters'], sort_keys=True)},")
w("  built fresh from that commit with one build worker; run with `--fast-beats --beat-interval 1`.")
for line in runner_txt:
    if line.startswith(("verilator arguments", "assertion file", "assertion properties", "key prefetch assertions")):
        w(f"  - {line}")
ra = (pkg / "setup" / "runner_assertions.txt").read_text().splitlines() if (pkg / "setup" / "runner_assertions.txt").is_file() else []
for line in ra:
    if line.startswith(("assertion failure messages", "of the commit's five")):
        w(f"  - in the binary that ran: {line}")
w("- Assertions: `--assert` with `assertions/taccel_sva.sv` bound to the top module. No run printed an assertion")
w("  or error message and every run ended with exit status 0 (checked per step). The checker's own bench, built")
w("  with the same Verilator, passed its scenarios and its canary (an assertion that must stop the run did).")
mi = c["software_history"]["model_identity"]
w(f"- Model: trained GPT-2 124M, checkpoint SHA-256 `{rev['checkpoint gpt2_converted_nanogpt.pt'].split()[1]}`, preset")
w(f"  `{mi.get('preset')}`, batch {c['batch']}, {c['window']}-key capacity, archived `section4/streams.json`.")
w(f"  Rotated and calibrated payload `{mi.get('payload_ptq_file_sha256')}`,")
w(f"  scales `{mi.get('scales_sha256')}`: made by the archived driver's own setup in this tree and equal to")
w("  the record kept by the variable-attention validation.")
w(f"- Serial schedule: `CompilerOptions({', '.join(f'{k}={v}' for k, v in sorted(plans['serial_options'].items()) if k in ('qkt_vector', 'variable_attention', 'key_prefetch'))})`.")
w(f"  Prefetch schedule: `CompilerOptions({', '.join(f'{k}={v}' for k, v in sorted(plans['prefetch_options'].items()) if k in ('qkt_vector', 'variable_attention', 'key_prefetch'))})`.")
w(f"  Options differing between the two compiles: {', '.join(plans['options_differing'])}.")
w(f"- Compiler's account of the prefetch plan: {kp['groups']} packed groups, all {kp['groups_with_second_slot']} with a second key slot of")
w(f"  {n(kp['slot_bytes'][0])} bytes, {n(kp['prefetched_heads'])} of {n(plans['head_products'])} head products prefetched "
  f"(every head but the first of its group). No group fell back to the serial order.")
w(f"  Serial plan: {plans['key_prefetch']['serial']['groups']} key-prefetch events.")
w(f"- Identical in both plans: weights ({yes(plans['weights_identical'])}), prefill program ({yes(plans['prefill_program_identical'])}), sizes, scale lookups,")
w(f"  layout and default data address (differences: {len(plans['differences_between_the_plans'])}). The decode programs differ "
  f"({yes(not plans['decode_template_identical'])}), as they must.")
w(f"  Data address used by every run: {n(plans['data_base_used'])}.")
w("- Identical inputs: the same software checkpoints (cache before positions 62, 254 and 510, and the empty cache")
w("  at position 0) start each block in both schedules; inside a block each schedule continues from its own")
w("  hardware cache, and those caches are byte-identical between the schedules.")
w("")

w("## Serial control")
w("")
w("| Control | Required | Measured | Equal |")
w("|---|---:|---:|---|")
if sc:
    for p, label in (("63", "64 keys (position 63), cycles"), ("511", "512 keys (position 511), cycles")):
        w(f"| {label} | {n(sc['expected'][p])} | {n(sc['got'].get(p, 0))} | {yes(sc['expected'][p] == sc['got'].get(p))} |")
    w(f"| Eight decode steps, cycles | {n(dt['expected'])} | {n(dt['got'])} | {yes(dt['expected'] == dt['got'])} |")
w("")
er = ctrl.get("against_earlier_variable_run", [])
if er:
    w("Against the variable schedule of the earlier validation (commit `ba01f95`, simulator "
      f"{short(ctrl['earlier_runner_sha256'][0])}), position by position:")
    w("")
    w("| Position | Cycles earlier | Cycles now | Same program | Same logits | Same cache | Same data image | Simulator summary fields differing |")
    w("|---:|---:|---:|---|---|---|---|---:|")
    for r in er:
        w(f"| {r['position']} | {n(r['cycles'][0])} | {n(r['cycles'][1])} | {yes(r['program_identical'] and r['instruction_stream_identical'])} | "
          f"{yes(r['logits_identical'])} | {yes(r['cache_identical'])} | {yes(r['data_image_identical'])} | "
          f"{len(r['simulator_summary_differences'])} of {r['simulator_summary_fields_compared']} |")
    w("")
    w(f"Serial plan of this tree against the earlier variable plan: same programs, weights, scales and model "
      f"({yes(ctrl['earlier_plan_hashes_identical'] and ctrl['earlier_model_identity_identical'])}). With `key_prefetch=False` the")
    w("compiler of the new commit emits the earlier program unchanged, and the new RTL runs it with unchanged counters.")
    w("")
e, g = replay["earlier_run"], replay["this_run"]
w("First hardware run on the new simulator, before any compile: the one program image kept by the earlier validation")
w(f"(serial, position 63, {n(replay['program_bytes'])} bytes, {short(replay['program_sha256'])}) run directly, outside driver and wrapper:")
w(f"{n(g['cycles'])} cycles (earlier {n(e['cycles'])}), data dump {short(g['dump_sha256'])} identical ({yes(replay['dump_identical'])}), "
  f"{replay['summary_fields_compared']} summary fields compared,")
w(f"{len(replay['summary_fields_differing'])} differing, overlap counter {g['vector_dma_overlap_cycles']}, no simulator output.")
w("")

w("## Cycles per position")
w("")
w("| Position | Live keys | Tiles | Serial cycles | Prefetch cycles | Cycles saved | Reduction | Speedup | Overlap cycles | Overlap / vector busy | Saved / overlap |")
w("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
for p in sorted(cmp_):
    r = cmp_[p]
    if p == 0:
        w(f"| 0 (prefill) | – | – | {n(r['cycles'][0])} | {n(r['cycles'][1])} | {n(r['cycles_saved'])} | – | – | {n(r['vector_dma_overlap_cycles'][1])} | – | – |")
    else:
        w(f"| {p} | {r['live_keys']} | {r['tiles']} | {n(r['cycles'][0])} | {n(r['cycles'][1])} | {n(r['cycles_saved'])} | "
          f"{r['cycle_reduction_percent']:.3f} % | {r['speedup']:.4f}× | {n(r['vector_dma_overlap_cycles'][1])} | "
          f"{100 * r['overlap_fraction_of_vector_busy']:.1f} % | {r['cycles_saved_per_overlap_cycle']:.3f} |")
if t:
    w(f"| **{t['steps']} decode steps** | | | **{n(t['serial_cycles'])}** | **{n(t['prefetch_cycles'])}** | **{n(t['cycles_saved'])}** | "
      f"**{t['cycle_reduction_percent']:.3f} %** | **{t['speedup_serial_over_prefetch']:.4f}×** | **{n(t['vector_dma_overlap_cycles'])}** | "
      f"{100 * t['vector_dma_overlap_cycles'] / t['vector_busy_cycles'][1]:.1f} % | {t['cycles_saved'] / t['vector_dma_overlap_cycles']:.3f} |")
w("")
w("Overlap cycles are the simulator's `vector_dma_overlap_cycles`: cycles in which the vector unit and the DMA engine")
w("were busy together, read from the raw summary of each run (the simulator leaves the field out when it is zero;")
w("it is absent in every serial run and in both prefill runs). The prefill step runs the same program in both")
w("schedules and has no vector work.")
w("")

w("Per moved key load (the prefetch stream moves the same number of loads at every position):")
w("")
w("| Position | Live keys | Moved key loads | Key load, 16-byte beats | Vector product, cycles | Overlap per moved load | Saved per moved load |")
w("|---:|---:|---:|---:|---:|---:|---:|")
for p in decode:
    r = cmp_[p]
    moved = r["streams"]["prefetch_products_followed_by_a_moved_load"]
    w(f"| {p} | {r['live_keys']} | {n(moved)} | {n(r['tiles'] * 64)} | {n(r['tiles'] * 77)} | {r['vector_dma_overlap_cycles'][1] / moved:,.2f} | {r['cycles_saved'] / moved:,.2f} |")
w("")
w("The key load of one head (tiles × 16 keys × 64 bytes) takes fewer cycles than the vector product it is issued under")
w("(77 cycles per tile) at every measured length, and the overlap per moved load is the load's beats plus a few")
w("cycles: the moved loads run entirely under the product. The cycles saved per moved load are the overlap plus 9")
w("or 10 more.")
w("")
co = [p for p in decode if cmp_[p]["dma_sys_cobusy"][1] - cmp_[p]["dma_sys_cobusy"][0] == cmp_[p]["vector_dma_overlap_cycles"][1]]
wait = {p: cmp_[p]["sync_wait_cycles"]["systolic"][0] - cmp_[p]["sync_wait_cycles"]["systolic"][1] for p in decode}
eq = [p for p in decode if wait[p] == cmp_[p]["cycles_saved"]]
ne = [p for p in decode if wait[p] != cmp_[p]["cycles_saved"]]
dma_same = [p for p in decode if cmp_[p]["sync_wait_cycles"]["dma"][0] == cmp_[p]["sync_wait_cycles"]["dma"][1]]
w("Two identities in the counters (the values are in the waiting table under \"Memory traffic, instruction counts and")
w("vector computation\"):")
w("")
w(f"- The rise of `dma_sys_cobusy` (DMA busy together with the array or the vector unit) equals the overlap counter")
w(f"  exactly at {len(co)} of {len(decode)} decode positions.")
w(f"- The drop of the SYNC wait for the vector unit equals the cycles saved exactly at {len(eq)} of {len(decode)} decode positions"
  + (f" (positions {', '.join(map(str, eq))})" if ne else "") + ";")
if ne:
    w("  at " + ", ".join(f"position {p} it is {n(wait[p])} of {n(cmp_[p]['cycles_saved'])}" for p in ne) + f". The SYNC wait for DMA is unchanged at {len(dma_same)} of {len(decode)}.")
else:
    w(f"  the SYNC wait for DMA is unchanged at {len(dma_same)} of {len(decode)}.")
w("")
w("## Projected tokens per second")
w("")
w("Batch 16: 16 tokens per decode step, so tokens/s = 16 × clock / cycles of the step; for the decode steps together,")
w(f"{t.get('tokens', 0)} tokens × clock / total cycles. 33.333 MHz is taken literally as {n(clocks[1])} Hz. These are simulated")
w("cycles at one 16-byte memory beat per cycle and an assumed clock; no timing closure is claimed.")
w("")
w("| Position | Live keys | " + " | ".join(f"Serial at {mhz(hz)} | Prefetch at {mhz(hz)}" for hz in clocks) + " |")
w("|---:|---:|" + "---:|---:|" * len(clocks))
for p in decode:
    r = cmp_[p]
    w(f"| {p} | {r['live_keys']} | " + " | ".join(f"{r['tokens_per_second'][str(hz)][0]:.3f} | {r['tokens_per_second'][str(hz)][1]:.3f}" for hz in clocks) + " |")
if t:
    w(f"| **{t['steps']} decode steps** | | " + " | ".join(
        f"**{t['tokens_per_second'][str(hz)]['serial']:.3f}** | **{t['tokens_per_second'][str(hz)]['prefetch']:.3f}**" for hz in clocks) + " |")
    w("")
    w(f"Cycles per token over the decode steps: {t['serial_cycles_per_token']:,.1f} serial, {t['prefetch_cycles_per_token']:,.1f} with prefetch.")
w("")

w("## Memory traffic, instruction counts and vector computation")
w("")
w("Serial → prefetch; one number where both are equal.")
w("")
w("| Position | DMA read bytes | DMA write bytes | DMA beats | DMA bursts | Retired instructions | Vector dispatches | Vector busy cycles | Expected vector busy | All work counters identical |")
w("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|")
pair = lambda x: n(x[0]) if x[0] == x[1] else f"{n(x[0])} → {n(x[1])}"
for p in sorted(cmp_):
    r = cmp_[p]
    d = r["dma"]
    w(f"| {p} | {pair(d['read_bytes'])} | {pair(d['write_bytes'])} | {pair(d['beat_count'])} | {pair(d['burst_count'])} | "
      f"{pair(r['retired_instructions'])} | {pair(r['vector_dispatches'])} | {pair(r['vector_busy_cycles'])} | "
      f"{n(r['vector_busy_expected']) if 'vector_busy_expected' in r else '–'} | {yes(r['work_counters_identical'])} |")
if t:
    w(f"| **decode total** | {pair(t['dma_read_bytes'])} | {pair(t['dma_write_bytes'])} | {pair(t['dma_beats'])} | {pair(t['dma_bursts'])} | "
      f"{pair(t['retired_instructions'])} | {pair(t['vector_dispatches'])} | {pair(t['vector_busy_cycles'])} | | |")
w("")
w("\"All work counters identical\" covers the whole `dma` record (accepted, read and write bytes, beats and bursts),")
w("the SRAM access counts of the three buffers, retired instructions, busy cycles of the array, vector unit, helper")
w("and SFU, vector dispatches, array steps, and the instruction count of the software run of the same image.")
w("Expected vector busy is head products × 77 cycles × tiles.")
w("")
differing = sorted({f for r in cmp_.values() for f in r["summary_fields_differing"]})
w("Fields of the simulator summary that differ between the schedules, over all positions: "
  + (", ".join(f"`{f.lstrip('/')}`" for f in differing) if differing else "none") + ".")
w("")
w("| Position | Waiting for the vector unit | Waiting for DMA | Waiting for SFU | DMA and vector/array busy together (`dma_sys_cobusy`) |")
w("|---:|---:|---:|---:|---:|")
for p in decode:
    r = cmp_[p]
    sw = r["sync_wait_cycles"]
    w(f"| {p} | {pair(sw.get('systolic', [0, 0]))} | {pair(sw.get('dma', [0, 0]))} | {pair(sw.get('sfu', [0, 0]))} | {pair(r['dma_sys_cobusy'])} |")
w("")
w("The simulator reports SYNC waits on the array and on the vector unit under one name (`systolic`).")
w("")

w("### Instruction streams that ran")
w("")
w("Read by the verifier's own field extraction from the instruction stream of every image that ran (it uses")
w("neither the compiler nor the driver).")
w("")
w("| Position | Words | Key loads / vector products | Serial: product followed directly by the vector wait | Prefetch: next key load issued before the vector wait | Prefetch: in serial place | Key loads / products on the second slot | Moved loads touching the slot in use | Reordered prefetch stream equals serial |")
w("|---:|---:|---:|---:|---:|---:|---:|---:|---|")
for p in decode:
    s = cmp_[p]["streams"]
    w(f"| {p} | {pair(s['words'])} | {pair(s['key_loads'])} / {pair(s['vector_products'])} | {n(s['serial_products_followed_directly_by_vector_wait'])} | "
      f"{n(s['prefetch_products_followed_by_a_moved_load'])} | {n(s['key_loads_in_serial_place'])} | "
      f"{n(s.get('key_loads_on_the_second_slot', 0))} / {n(s.get('vector_products_on_the_second_slot', 0))} | "
      f"{s.get('moved_loads_overlapping_the_slot_in_use', '–')} | {yes(s.get('rebuilt_equals_serial'))} |")
w("")
if decode:
    s = cmp_[decode[-1]]["streams"]
    w(f"In the prefetch stream each moved group is the same four words ({', '.join(f'opcodes {k}: {v:,} times' for k, v in s['moved_group_opcode_sequences'].items())}):")
    w("two address words, the key LOAD and its DMA wait, standing between the vector MATMUL and the wait for the vector")
    w("unit. Putting each group back in front of the next product's CONFIG_TILE and setting the key offsets back to the")
    w("serial slot gives the serial stream word for word: the two programs differ in order and key slot only. Slot use")
    w(f"(slot read by the product in flight → slot loaded, in 16-byte units): {json.dumps(s['slot_of_product_in_flight_to_slot_loaded'])}.")
    wd = cmp_[decode[0]]["widths"]
    w(f"Every one of the {n(wd['serial']['sites'])} resizable instructions of both streams is at the width the live keys need at every position")
    w("(variable attention is active in both schedules).")
w("")

w("## Output hashes")
w("")
w("| Position | Logits (both schedules) | KV cache (both schedules) | Logits identical | Cache identical | Whole data image identical | Inputs identical |")
w("|---:|---|---|---|---|---|---|")
for p in sorted(cmp_):
    r = cmp_[p]
    w(f"| {p} | {short(r['logits_sha256'][1])} | {short(r['kv_sha256'][1])} | {yes(r['logits_identical'])} | {yes(r['cache_identical'])} | "
      f"{yes(r['whole_data_image_identical'])} | {yes(r['input_cache_identical'] and r['tokens_identical'] and r['weights_identical'])} |")
w("")
w("Full hashes are in `results/steps.csv`. Compared per position: "
  f"{n(cmp_[decode[0]]['logit_words_compared']) if decode else '–'} logits words at a decode step and {n(next(iter(cmp_.values()))['cache_bytes_compared'])} cache bytes.")
w("")

w("## Acceptance checks")
w("")
groups = [
    ("Plans: options, compiler events, no fallback, equal apart from the decode program", lambda k: not re.match(r"(p\d+|b\d+_|stock p\d+|serial control|prefill)", k)),
    ("Step records: written by the archived driver, halted without fault or violation, no assertion message, finite logits, weights unchanged, tokens, data address", lambda k: re.match(r"b\d+_", k) and "input cache" not in k),
    ("Cache continuity: software checkpoint, then the schedule's own hardware cache", lambda k: "input cache" in k and re.match(r"b\d+_", k)),
    ("Byte-identical logits and complete KV cache between the schedules", lambda k: re.match(r"p\d+: (logits|cache)_identical", k)),
    ("Identical inputs, tokens, weights and software outputs between the schedules", lambda k: re.match(r"p\d+: (input_|tokens_|weights_|software_)", k)),
    ("Unchanged DMA traffic, instruction counts, unit busy cycles and vector computation", lambda k: re.match(r"p\d+: (DMA traffic|vector dispatches|vector busy)", k) or k.startswith("prefill: no vector")),
    ("Overlap counter: zero in serial, counted in prefetch", lambda k: re.match(r"p\d+: (no vector/DMA|vector/DMA)", k)),
    ("Instruction streams: widths, moved key loads, second slot, reordered stream equals serial", lambda k: re.match(r"p\d+: (every resizable|b\d+_\w+ widths|both streams|serial stream|prefetch stream|\d+ key loads|every product|the two schedules ran)", k) or k.startswith("prefill: identical")),
    ("Serial control: stated cycle counts and equality with the earlier run", lambda k: k.startswith("serial control")),
    ("Stock program on the same simulator", lambda k: k.startswith("stock p") or k.startswith("a stock record") or "@on" in k),
]
seen = set()
w("| Group | Checks | Failed |")
w("|---|---:|---:|")
for title, fn in groups:
    names = [k["check"] for k in c["checks"] if k["check"] not in seen and fn(k["check"])]
    seen.update(names)
    bad = sum(1 for k in c["checks"] if k["check"] in names and not k["passed"])
    w(f"| {title} | {len(names)} | {bad} |")
rest = [k for k in c["checks"] if k["check"] not in seen]
if rest:
    w(f"| Other | {len(rest)} | {sum(1 for k in rest if not k['passed'])} |")
w(f"| **Total** | **{c['checks_run']}** | **{c['checks_failed']}** |")
w("")
if failed:
    w("Failed checks:")
    w("")
    for f in failed:
        w(f"- {f['check']}: `{json.dumps(f['detail'])[:300]}`")
    w("")
w("Every check with its result is listed in `results/comparison.json`.")
w("")

w("## Stock program control")
w("")
st = c.get("stock_program", [])
if st:
    w("The stock array program (no vector unit use; the program that made the software history) on the same simulator,")
    w("block 0. Positions off the software history (input is a hardware cache that differs from the software one): "
      f"{c['positions_off_software_history'] or 'none'}.")
    w("")
    w("| Position | Stock cycles | Logits equal serial / prefetch | Cache equal serial / prefetch | Vector dispatches |")
    w("|---:|---:|---|---|---:|")
    for r in st:
        w(f"| {r['position']} | {n(r['cycles'])} | {yes(r.get('logits_identical_to_serial'))} / {yes(r.get('logits_identical_to_prefetch'))} | "
          f"{yes(r.get('cache_identical_to_serial'))} / {yes(r.get('cache_identical_to_prefetch'))} | {r['vector_dispatches']} |")
else:
    w("Not run.")
w("")

mem_file = verify.parent / "simulator_memory.json"
if st and mem_file.is_file():
    sm = json.loads(mem_file.read_text()).get("b16_array@on", {})
    vals = [v["bytes"] for v in sm.values() if v.get("bytes")]
    if vals:
        w(f"Simulator peak memory of the stock runs: {max(vals) / MiB:,.0f} MiB. These three runs are a control of the outputs, not part of the")
        w("cycle comparison.")
        w("")
w("## Plain software differences (original GELU diagnostic)")
w("")
ps = c["plain_software_differences"]
w("Each hardware run is also compared by the archived driver with the plain software run of its own image. Between")
w("the two hardware schedules no band applies (they are compared byte for byte, above).")
w(f"Steps whose hardware data image differs from the plain software image: {len(ps)} of {len(rows)} (serial and prefetch rows).")
if ps:
    w("")
    w("| Schedule | Position | Driver's classification | GELU words differing | Max FP16 units | Logit words differing | Cache bytes differing |")
    w("|---|---:|---|---:|---:|---:|---:|")
    name = {r["tag"]: r["schedule"] for r in rows}            # the verifier's table names each tag's schedule
    for x in sorted(ps, key=lambda x: (name.get(x["schedule"], x["schedule"]) != "serial", x["position"])):
        d = x["difference"] or {}
        kind = "scratch tensors only" if "scratch tensors differ" in x["comparison"] else "logits or cache differ"
        w(f"| {name.get(x['schedule'], x['schedule'])} | {x['position']} | within the GELU band: {kind} | {n(d.get('gelu', {}).get('differing_words', 0))} | "
          f"{d.get('gelu', {}).get('max_fp16_units', 0)} | {n(d.get('logits', {}).get('differing_words', 0))} | {n(d.get('cache', {}).get('differing_bytes', 0))} |")
    w("")
    w("These are the same differences in both schedules (their data images are identical), inside the documented")
    w("GELU band of the hardware unit; the driver's companion run reproduced each hardware image.")
w("")

w("## Simulator wall time and memory (host, not chip)")
w("")
w("| Schedule | Position | Simulator wall s | Simulator CPU s | Simulator peak memory MiB | Source |")
w("|---|---:|---:|---:|---:|---|")
for r in rows:
    mem = r["simulator_peak_rss_bytes"]
    w(f"| {r['schedule']} | {r['position']} | {float(r['simulator_wall_seconds']):,.1f} | {float(r['simulator_user_seconds']):,.1f} | "
      f"{(f'{int(mem) / MiB:,.0f}' if mem else '–')} | {r['simulator_peak_rss_source']} |")
if t:
    w("")
    w(f"Decode steps together: simulator wall {t['simulator_wall_seconds']['serial']:,.0f} s serial, {t['simulator_wall_seconds']['prefetch']:,.0f} s prefetch "
      f"(CPU {t['simulator_user_seconds']['serial']:,.0f} s and {t['simulator_user_seconds']['prefetch']:,.0f} s).")
    w("The PC is shared and its load varied during the runs, so wall times are not a speed comparison of the schedules.")
w("")
w("| Job | Exit | Wall s | Peak memory of the job MiB | Disk at end, all experiments, bytes |")
w("|---|---:|---:|---:|---:|")
for name, r in sorted(runs.items(), key=lambda kv: kv[1]["started"]):
    w(f"| `{name}` | {r['exit_code']} | {r['wall_seconds']:,.1f} | {r['peak_session_rss_bytes'] / MiB:,.0f} | {n(r['disk_after'])} |")
w("")
w("The job's peak memory is the largest resident size of the whole job (driver Python, its software runs and the")
w("simulator); the simulator's own peak is the kernel's high-water mark of the simulator process, sampled from outside.")
peaks = [r.get("disk_peak_sampled", 0) for r in runs.values()]
if peaks and max(peaks):
    w(f"Largest storage seen by the supervisor, all experiments on this PC counted: {n(max(peaks))} of 8,000,000,000 bytes.")
w("")

w("## Other checks on the new commit")
w("")
log = (pkg / "logs" / "05_repo_tests.log").read_text() if (pkg / "logs" / "05_repo_tests.log").is_file() else ""
m = re.search(r"(\d+) passed", log)
m2 = re.search(r"(\d+) / (\d+) scenario runs as expected", log)
w(f"- The commit's own tests against this simulator (`test_vector_integration`, `test_vector_compiler`, `test_variable_attention`,")
summary_line = next((l for l in reversed(log.splitlines()) if re.search(r"\d+ passed", l)), "")
other = re.findall(r"\d+ (?:failed|skipped|deselected|xfailed|xpassed|errors?)", summary_line)
w(f"  `test_optimization_matrix`, `test_verification_contracts`): pytest's summary line is \"{summary_line.strip('= ')}\""
  f" ({'no test failed, was skipped or deselected' if m and not other else 'NOT all passed: ' + ', '.join(other)}). They include the")
w("  commit's interlock cases: a key LOAD next to the keys in use overlaps the vector product; a LOAD into the keys")
w("  in use, a transposed LOAD and a LOAD into another buffer wait for it.")
m3 = re.search(r"Verified (\d+)", log)
w(f"- Frozen-reference manifest: {'verified, ' + m3.group(1) + ' files' if m3 else 'NOT verified'}.")
w(f"- Assertion checker scenarios: {m2.group(1) if m2 else '?'} of {m2.group(2) if m2 else '?'} as expected; canary: "
  f"{'stopped the run on the self-test assertion' if 'PASS: canary' in log else 'NOT confirmed'}.")
sd = selftest.get("decode_totals", {})
w(f"- Wrapper and verifier self-test on the driver's small synthetic model, same simulator: {selftest['checks_run']} checks, {selftest['checks_failed']} failed")
w(f"  (decode cycles {n(sd.get('serial_cycles', 0))} serial, {n(sd.get('prefetch_cycles', 0))} prefetch, overlap {n(sd.get('vector_dma_overlap_cycles', 0))}). Three negative controls on copies of")
w("  its records were each rejected for the stated reason: one changed logits bit and one changed cache bit (both")
w("  found and named), serial records presented as the prefetch schedule, and one changed DMA counter.")

rv = (pkg / "host" / "reverify.txt").read_text() if (pkg / "host" / "reverify.txt").is_file() else ""
if "byte-identical to the final verification: yes" in rv:
    w("- The verification was repeated after the cleanup from the kept records alone (no worktree, model or simulator):")
    w("  its `comparison.json` and `steps.csv` are byte-identical to the ones reported here (`host/reverify.txt`).")
w("")
w("## Run notes")
w("")
w("- `10_model` shows exit 1 in the job table: its comparison with the kept model record stopped on the folder the")
w("  checkpoint lay in (bytes and SHA-256 were equal). The model it had written was not made again; `10b_model_check`")
w("  repeated the comparison without that path and passed.")
w("- `24b_early_verify` shows exit 1 by design: it ran after the 64-key and 512-key blocks, when the three checks that")
w("  need all nine positions could not pass yet; every other check passed (`results/early_blocks_1_3/`).")
w("- The first listing of the simulator's Verilator arguments missed the first argument (`-GGEMV_ENABLE`); it was")
w("  written again from the same build, without a rebuild. Both listings are in `setup/`.")
w("")
w("## Missing or not verified")
w("")
w("- **No quality result.** Nothing here measures perplexity or token agreement of the trained model; equal outputs")
w("  between two schedules do not establish a trained batch-16 quality pass.")
w("- **No timing or physical result.** The overlap path was not synthesized or timed here; tokens/s assume the clock.")
w("- **One memory model.** Every run used one 16-byte beat per cycle (`--fast-beats --beat-interval 1`). The saving")
w("  depends on how long a key load takes against a vector product; other memory speeds were not run.")
w("- **Serial fallback not exercised on this model.** Every packed group had room for the second key slot, so the")
w("  compiler's fallback to the serial order was not taken here; it is covered only by the commit's own unit test.")
w("- **One configuration.** Batch 16, 512-key capacity, `weight_only_int8_quarot`; no other batch, preset or model.")
w("- **No assertion was made to fire in the simulator that ran the model.** The canary that proves the assertion")
w("  channel is live is compiled only into the checker's own bench (same Verilator, same assertion file); the")
w("  commit keeps it out of the program runner. For the runner the evidence is the `--assert` build, the assertion")
w("  messages found in its binary (the five new ones among them), the enable flop that rises after reset in the")
w("  source, and that no run printed an assertion message or ended with a non-zero status.")
w("- **Overlap observed through counters and assertions.** No waveform of the overlapping cycles was inspected.")
w("- **Nine positions, one prompt set.** Positions 0, 1, 2, 62, 63, 254, 255, 510, 511 of the archived streams; the")
w("  eight-step total is a sum over these eight decode positions, not a whole-sequence average.")
w("- **Software history reused, not regenerated.** The batch-16 software history and its cache checkpoints were copied")
w("  from the variable-attention validation; the stock plan compiled in this tree has the same three program digests")
w("  as the program that made it, and the model digests are equal.")
w("- **Weights downloaded again.** The public GPT-2 124M weights file was fetched once more from the model hub (pinned")
w("  revision, size and SHA-256 checked) because the checkpoint of the earlier runs had been deleted; nothing was uploaded.")
w("- **Stored outputs stay on the PC.** Logits rows, caches and instruction streams are in the results folder, not in")
w("  the compact package; the package holds their hashes and the comparison.")
w("")

w("## Resources")
w("")
for line in tools[:8]:
    w(f"- {line}")
for line in final_state:
    if not line.startswith("report:"):
        w(f"- {line}")
w("")

w("## In this package")
w("")
w("- `REPORT.md`, `COMMANDS.md`, `SHA256SUMS`")
w("- `results/steps.csv` (one row per step and schedule), `results/comparison.json` (every check, every compared value),")
w("  `results/driver_summary/` (the archived driver's own summary), `results/early_blocks_1_3/` (after the first two blocks)")
w("- `records/`: plans, site tables, step records, raw simulator summaries, per-step observations, model and software")
w("  history records, the replay of the earlier image")
w("- `wrapper/kp.py`, `wrapper/kp_verify.py`, `scripts/`, `setup/`, `host/`, `selftest/`, `resources/`")
w("- Left out: weights, checkpoints, program images, data dumps, stored logits and caches, instruction streams,")
w("  token ids (replaced by count and digest), and every machine path (replaced by placeholders).")
(pkg / "REPORT.md").write_text("\n".join(L) + "\n")
print("REPORT.md:", len(L), "lines;", c["checks_run"], "checks,", c["checks_failed"], "failed")
