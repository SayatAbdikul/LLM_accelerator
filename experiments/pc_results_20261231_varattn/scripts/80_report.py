#!/usr/bin/env python3
"""Writes REPORT.md from what was measured: the verifier's comparison and per-step table, the supervisor's run
records, the summary of the earlier simulator tests and the identity files.  Every number in the report is read
from those files; the historical controls appear only next to the measured value they were compared with.

usage: 80_report.py RESULTS_FOLDER VERIFY_DIR [REPLAY_JSON]
"""
import csv
import json
import re
import sys
from pathlib import Path

pkg, verify = Path(sys.argv[1]), Path(sys.argv[2])
replay = json.loads(Path(sys.argv[3]).read_text()) if len(sys.argv) > 3 and Path(sys.argv[3]).is_file() else None
c = json.loads((verify / "comparison.json").read_text())
with open(verify / "steps.csv", newline="") as handle:
    rows = list(csv.DictReader(handle))
runs = {p.stem: json.loads(p.read_text()) for p in sorted((pkg / "runs").glob("*.json"))}
prev = json.loads((pkg / "previous" / "summary.json").read_text())
rev = dict(line.split(": ", 1) for line in (pkg / "host" / "revisions.txt").read_text().splitlines() if ": " in line)
MiB = 2 ** 20
by = {(r["schedule"], int(r["position"])): r for r in rows}
cmp_ = {r["position"]: r for r in c["fixed_against_variable"]}
positions = c["positions"]
decode = [p for p in positions if p > 0]
t = c["decode_totals"]
n = lambda x: f"{int(x):,}"
yes = lambda b: "yes" if b else "NO"
short = lambda h: f"`{h[:16]}…`"
L = []
w = L.append

failed = c["failures"]
match = c["schedules_match"]
full = [p for p in decode if cmp_[p]["tiles"] == (c["window"] + 15) // 16]
r63 = cmp_.get(63)
w("# Variable-length attention on trained GPT-2 124M: fixed and variable vector schedules")
w("")
w("Run on the Linux PC on 2026-12-31 and 2027-01-01. Everything stayed local: nothing was committed, pushed or uploaded.")
w("Chip cycles below are counters of the simulated design and do not depend on the host. Wall time and memory are")
w("the simulator's on this shared PC and say nothing about the chip.")
w("")
w("## Answers")
w("")
compared_bytes = sum(r["cache_bytes_compared"] for r in cmp_.values())
compared_words = sum(r["logit_words_compared"] for r in cmp_.values())
if match:
    w(f"- **The two schedules matched.** At all {len(positions)} positions (the prefill and {len(decode)} decode steps) the")
    w(f"  stored logits rows and the complete KV cache of the variable schedule are byte-for-byte those of the fixed")
    w(f"  schedule: {n(compared_words)} logits words and {n(compared_bytes)} cache bytes compared, no difference.")
else:
    w("- **The two schedules did NOT match.** See the failed checks below; the first differing value is named there.")
if r63:
    w(f"- **64 live keys (position 63):** {n(r63['cycles'][0])} cycles fixed, {n(r63['cycles'][1])} variable: "
      f"{r63['cycle_reduction_percent']:.2f} % fewer cycles,")
    w(f"  fixed-to-variable ratio {r63['fixed_to_variable_cycle_ratio']:.4f}. Vector busy cycles {n(r63['vector_busy_cycles'][0])} → "
      f"{n(r63['vector_busy_cycles'][1])}; DMA read bytes")
    w(f"  {n(r63['dma_read_bytes'][0])} → {n(r63['dma_read_bytes'][1])} ({n(r63['dma_read_bytes_saved'])} fewer).")
if full:
    same = all(cmp_[p]["program_identical"] and cmp_[p]["deterministic_counters_identical"] for p in full)
    ctl = c.get("position_511_fixed")
    w(f"- **Full-window controls (positions {', '.join(map(str, full))}): {'no regression' if same else 'REGRESSION'}.** "
      + ("The variable schedule ran the same program" if same else "The programs or counters differ"))
    w("  (same SHA-256) with every deterministic counter equal, cycles included."
      + (f" Position 511: {n(ctl['got']['cycles'])} cycles, program `{ctl['got']['program_sha256']}`." if ctl else ""))
w(f"- **The {len(decode)} decode steps together:** fixed {n(t['fixed_cycles'])} cycles, variable {n(t['variable_cycles'])}: "
  f"speedup {t['aggregate_speedup_fixed_over_variable']:.4f}×,")
w(f"  {t['aggregate_cycle_reduction_percent']:.2f} % fewer cycles ({t['fixed_cycles_per_token']:,.1f} → {t['variable_cycles_per_token']:,.1f} cycles per token "
  f"over {t['tokens']} tokens).")
w(f"- **Checks:** {c['checks_run']} run, {c['checks_failed']} failed."
  + ("" if not failed else " Failed: " + "; ".join(f["check"] for f in failed[:12]) + "."))
w("- **Not verified: the patch digest.** The supplied `variable-attention.patch` was not on the PC. With your")
w("  agreement the experiment used the difference between `c4eb083` and upstream commit `ba01f95` instead; its")
w("  SHA-256 is not the pinned one. See *Missing or not verified*.")
w("- This is an equivalence and cost result. It is **not** a trained batch-16 quality pass.")
w("")

w("## What was compared")
w("")
p = c["plans"]
ev = p["variable_event"][0] if p["variable_event"] else {}
w(f"- Source: two detached worktrees at `{rev.get('worktrees (both detached at)', '?')}`; one clean (pinned")
w("  software checks with the committed harness), one with the patch applied (this experiment).")
w(f"- Patch as applied: {rev.get('patch applied', '?')}.")
w(f"- Runner (one for every step, both schedules and the stock program): SHA-256 `{c['runner']['sha256'][0]}`,")
w(f"  parameters {json.dumps(c['runner']['parameters'], sort_keys=True)}, assertions on, `--fast-beats --beat-interval 1`.")
w("  It is byte-identical to the optimized GCC runner of the earlier simulator tests.")
w(f"- Model: trained GPT-2 124M, checkpoint SHA-256 `{rev.get('checkpoint gpt2_converted_nanogpt.pt', '?').split(',')[0].replace('sha256 ', '')}`,")
w(f"  preset `weight_only_int8_quarot`, batch {c['batch']}, {c['window']}-key window, archived `section4/streams.json`.")
w(f"- Fixed schedule `CompilerOptions(qkt_vector=True, variable_attention=False)`; variable schedule")
w(f"  `CompilerOptions(qkt_vector=True, variable_attention=True)`. Compiler event of the variable plan:")
w(f"  `{json.dumps(ev, sort_keys=True)}`. Vector products in the decode program: fixed {p['vector_products']['fixed']},")
w(f"  variable {p['vector_products']['variable']} of {p['head_products']}.")
w(f"- Both plans: same weights ({yes(p['weights_identical'])}), same prefill program ({yes(p['prefill_program_identical'])}), same full-width")
w(f"  decode template ({yes(p['decode_template_identical'])}), same sizes, scale lookups and layout (differences: {len(p['differences_between_fixed_and_variable_plan'])}).")
w(f"  Data address used by every run: {n(p['data_base_used'])}, the largest of the {len(p['bases_record'].get('defaults', {}).get('b' + str(c['batch']), {}))} original batch-{c['batch']} plans.")
w(f"- The resizing is done per step by the patcher, so it shows in the instructions that ran, not in the template:")
w(f"  {n(p['attention_sites'])} resizable instructions ({', '.join(f'{k} {v}' for k, v in p['sites_by_role'].items())}). Their")
w("  fields were decoded from the instruction stream of every image that ran (table below).")
w("")

w("## Cycles per position")
w("")
w("| Position | Live keys | 16-key tiles | Fixed cycles | Variable cycles | Fixed / variable | Reduction | Cycles per token, fixed | Cycles per token, variable | Logits and cache identical |")
w("|---|---|---|---|---|---|---|---|---|---|")
for q in positions:
    r = cmp_[q]
    lab = f"{q} (prefill)" if q == 0 else str(q)
    w(f"| {lab} | {r['live_keys'] or '–'} | {r['tiles'] or '–'} | {n(r['cycles'][0])} | {n(r['cycles'][1])} | "
      f"{r['fixed_to_variable_cycle_ratio']:.4f} | {r['cycle_reduction_percent']:.2f} % | {r['cycles'][0] / c['batch']:,.1f} | "
      f"{r['cycles'][1] / c['batch']:,.1f} | {yes(r['logits_identical'] and r['cache_identical'])} |")
w(f"| **Decode total ({len(decode)} steps)** | | | **{n(t['fixed_cycles'])}** | **{n(t['variable_cycles'])}** | "
  f"**{t['aggregate_speedup_fixed_over_variable']:.4f}** | **{t['aggregate_cycle_reduction_percent']:.2f} %** | "
  f"{t['fixed_cycles_per_token']:,.1f} | {t['variable_cycles_per_token']:,.1f} | |")
w("")
w("The prefill and the stock-program controls are not in the decode total. Total cycles are the design's own cycle")
w("counter read at halt; they are not derived from the vector counters, which the testbench observes separately.")
w("")

w("## Vector unit and DMA")
w("")
w("| Position | Tiles | Vector dispatches, fixed / variable | Vector busy, fixed | Vector busy, variable | 2,304 × 77 × tiles | DMA read bytes, fixed | DMA read bytes, variable | Read bytes saved | Saved by shortened loads | DMA write bytes, fixed / variable |")
w("|---|---|---|---|---|---|---|---|---|---|---|")
for q in decode:
    r = cmp_[q]
    w(f"| {q} | {r['tiles']} | {n(r['vector_dispatches'][0])} / {n(r['vector_dispatches'][1])} | {n(r['vector_busy_cycles'][0])} | "
      f"{n(r['vector_busy_cycles'][1])} | {n(r['variable_vector_busy_expected']) if 'variable_vector_busy_expected' in r else '–'} | "
      f"{n(r['dma_read_bytes'][0])} | {n(r['dma_read_bytes'][1])} | {n(r['dma_read_bytes_saved'])} | "
      f"{n(r['load_bytes_saved_by_width']) if 'load_bytes_saved_by_width' in r else '–'} | {n(r['dma_write_bytes'][0])} / {n(r['dma_write_bytes'][1])} |")
w("")
w("“Saved by shortened loads” is computed from the LOAD lengths decoded out of the two instruction streams that")
w("ran; the DMA counter is the simulator's. The fifth and sixth columns compare the measured variable vector")
w("busy cycles with the formula.")
w("")
w("### Instruction widths that ran")
w("")
w("| Position | Live keys | Schedule | Tile count field (score, quant, dequant, av) | Key and value load length | Scale load length | Resizable instructions differing from the template | Instruction words differing between the schedules | Programs identical |")
w("|---|---|---|---|---|---|---|---|---|")
for q in decode:
    r = cmp_[q]
    for name, key in (("fixed", "fixed_runtime_values"), ("variable", "variable_runtime_values")):
        v = r.get(key)
        if not v:
            continue
        tiles_field = sorted({k for role in ("score", "quant", "dequant", "av") for k in v[role]})
        kvlen = sorted({k for role in ("key", "value") for k in v[role]})
        w(f"| {q} | {r['live_keys']} | {name} | {', '.join(tiles_field)} (= tiles − 1) | {', '.join(kvlen)} | {', '.join(sorted(v['scale']))} | "
          f"{n(r['variable_sites_differing_from_template']) if name == 'variable' else 0} | {n(r['instruction_words_differing'])} of {n(r['instruction_words'])} | {yes(r['program_identical'])} |")
w("")

w("## Other counters, host time and memory per step")
w("")
w("| Schedule | Position | Array busy | Vector busy | SFU busy | Sync wait DMA | Sync wait array | Sync wait SFU | Fetch stalls | Simulator wall (s) | Simulator CPU (s) | Simulator peak memory (MiB) | Driver Python peak in the block (MiB) |")
w("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
per_job = False
for r in rows:
    w(f"| {r['schedule']} | {r['position']} | {n(r['array_busy'])} | {n(r['vector_busy'])} | {n(r['sfu_busy'])} | {n(r['sync_wait_dma'])} | "
      f"{n(r['sync_wait_systolic'])} | {n(r['sync_wait_sfu'])} | {n(r['fetch_ar_stall_cycles'])} | {float(r['simulator_wall_seconds']):,.1f} | "
      f"{float(r['simulator_user_seconds']):,.1f} | "
      + (f"{int(r['simulator_peak_rss_bytes']) / MiB:,.0f}" if r["simulator_peak_rss_bytes"] else "not measured")
      + ("*" if r["simulator_peak_rss_source"].startswith("per job") else "")
      + f" | {int(r['driver_python_peak_rss_bytes_block']) / MiB:,.0f} |")
    per_job = per_job or r["simulator_peak_rss_source"].startswith("per job")
w("")
w("“stock” is the stock array program on the same runner (see below). Every column, with DMA bytes, retired")
w("instructions and the GELU diagnostic, is in `results/steps.csv`.")
w("")
w("Simulator peak memory is the kernel's high-water mark of the simulator process (`VmHWM`), read from outside the")
w("wrapper twice a second." + (" Values marked * are for block 1, which ran before that sampler was started: they are the" if per_job else ""))
if per_job:
    w("largest resident size the supervisor sampled for the simulator during the block's job, one value for both of its")
    w("steps.")
w("The wrapper's own figure (`ru_maxrss` of the child, in `records/observed`) is not used: on Linux it also carries")
w("the memory of the forking driver process and overstated the simulator eight to ten times (5,053 to 6,577 MiB). The driver's Python process,")
w("which holds the model, the program image and the caches, is the larger of the two at every step.")
w("")
w(f"Simulator wall time over the eight decode steps: fixed {t['simulator_wall_seconds']['fixed']:,.0f} s, variable "
  f"{t['simulator_wall_seconds']['variable']:,.0f} s (CPU {t['simulator_user_seconds']['fixed']:,.0f} s and "
  f"{t['simulator_user_seconds']['variable']:,.0f} s). This is host time on a shared PC, where single runs differ by 10 to 40 %.")
w("")

w("## Output hashes")
w("")
w("| Position | Logits SHA-256 (fixed = variable) | KV cache SHA-256 (fixed = variable) | Program, fixed | Program, variable |")
w("|---|---|---|---|---|")
for q in positions:
    r = cmp_[q]
    lg = short(r["logits_sha256"][0]) if r["logits_identical"] else f"{short(r['logits_sha256'][0])} ≠ {short(r['logits_sha256'][1])}"
    kv = short(r["kv_sha256"][0]) if r["cache_identical"] else f"{short(r['kv_sha256'][0])} ≠ {short(r['kv_sha256'][1])}"
    w(f"| {q} | {lg} | {kv} | {short(by[('fixed', q)]['program_sha256'])} | {short(by[('variable', q)]['program_sha256'])} |")
w("")
w("Full digests are in `results/steps.csv`. The comparison itself was made on the stored bytes, not on digests.")
w("")

w("## Acceptance checks")
w("")
groups = [
    ("Every step halted, without fault, timeout or violation", r"halted without fault"),
    ("Finite logits in every step", r": finite logits$"),
    ("Driver's passed flag for every step and block record; records written by the archived driver", r"passed flag"),
    ("Stored outputs are the ones the driver recorded (digests of logits, cache, data image, program)", r"stored outputs"),
    ("Output sizes, data address and tokens of every step", r": (output sizes|data address|tokens)$"),
    ("Weights region unchanged by every run", r"weights unchanged"),
    ("Logits identical between the schedules, every position", r"^p\d+: logits_identical$"),
    ("Complete KV cache identical between the schedules, every position", r"^p\d+: cache_identical$"),
    ("Same input cache, input source, tokens and weights in both schedules", r"^p\d+: (input_cache|input_source|tokens|weights)_identical$"),
    ("Same plain-software outputs for both schedules' programs", r"^p\d+: software_outputs_identical$"),
    ("Cache continuity: each step's input is the software checkpoint or the schedule's own previous hardware cache", r": input cache$"),
    ("Prefill: identical programs, no vector work, same counters", r"^prefill"),
    ("Variable schedule ran at the width the live keys need; fixed schedule at full width", r"variable schedule width|ran at full width"),
    ("Instruction words differ only at resizable instructions; programs identical exactly at the full window", r"instruction words differing|programs identical exactly"),
    ("2,304 vector dispatches in every decode step, both schedules", r"^p\d+: vector dispatches"),
    ("Fixed vector busy cycles 5,677,056 in every decode step", r"fixed vector busy cycles"),
    ("Variable vector busy cycles = 2,304 × 77 × tiles (stated value, and proportionality to the tiles)", r"variable vector busy cycles"),
    ("DMA read bytes saved equal the shortened loads", r"DMA read bytes saved equal"),
    ("Programs and counters identical at the full window (510, 511)", r"counters identical at the full window|identical programs and counters"),
    ("64 live keys: 709,632 vector busy cycles and 134,184,960 fewer DMA read bytes", r"^64 live keys"),
    ("Position 511 of the fixed control: program SHA-256 and 43,172,550 cycles", r"^position 511 of the fixed control"),
    ("Fixed decode total 334,183,023 cycles, equal to the archived table's", r"^fixed decode cycle total"),
    ("Fixed control equals the archived table and block records", r"^fixed control equals the archived table|^block records of the fixed control"),
    ("Fixed and stock plans, stock program and outputs, software history: equal to the archive", r"equals the archived plan|^software history equals the archived record|^stock program and outputs equal"),
    ("Original data address 3,577,312: largest default of the ten original plans, covers every schedule", r"^data address record|^original data address"),
    ("Stock program on the same runner: same input, logits and cache as the fixed schedule, no vector work; a record for every position off the software history", r"^stock p\d+|^a stock record"),
    ("Coverage: same positions in both schedules, nine each, positions 63 and 511 run, eight decode steps", r"cover the same positions|^nine positions|^eight decode steps|^position \d+ was run"),
    ("One runner for every step: vector unit explicit, synthesizable helper and SFU, fetch buffer", r"^one runner|^runner configuration"),
    ("Plans: options, compiler event, every decode product on the vector unit, same weights and prefill, equal apart from the templates", r"schedule options$|^compiler event|^every decode product|^weights and prefill|^fixed and variable plans equal"),
    ("Software history complete, with negative control, same model and weights, made with the stock program of this tree", r"^software history"),
]
used = set()
w("| Check | Checks run | Failed |")
w("|---|---|---|")
for label, pattern in groups:
    mine = [i for i, x in enumerate(c["checks"]) if i not in used and re.search(pattern, x["check"])]
    used.update(mine)
    if mine:
        w(f"| {label} | {len(mine)} | {sum(1 for i in mine if not c['checks'][i]['passed'])} |")
rest = [x for i, x in enumerate(c["checks"]) if i not in used]
if rest:
    w(f"| Other ({', '.join(sorted({x['check'] for x in rest}))[:300]}) | {len(rest)} | {sum(1 for x in rest if not x['passed'])} |")
w(f"| **All** | **{c['checks_run']}** | **{c['checks_failed']}** |")
w("")
if failed:
    w("Failed checks, with the first differing value where an output differs:")
    w("")
    for f in failed:
        w(f"- `{f['check']}`: `{json.dumps(f['detail'])[:400]}`")
    w("")
w("The verifier was tried beforehand on the driver's small synthetic model, and on a copy of that run with one")
w("logits bit and one cache bit changed: it rejected the copy and named both values (`selftest/`).")
w("")
ds = verify.parent / "summary"
if (ds / "cross_schedule_checks.json").is_file():
    x = json.loads((ds / "cross_schedule_checks.json").read_text())
    bad = [e["position"] for e in x if not (e["logits_identical"] and e["kv_identical"])]
    tot = {e["tag"]: e for e in json.loads((ds / "totals_by_schedule.json").read_text())}
    w(f"The archived driver's own summary of the same step records (`results/driver_summary/`) compares {len(x)} positions")
    w(f"across the schedules and finds {len(bad)} with differing logits or cache"
      + (f" ({', '.join(map(str, bad))})" if bad else "") + ". Its totals per schedule include the prefill step")
    w(f"(fixed {n(tot['b16_vector']['cycles'])} cycles over {tot['b16_vector']['steps']} steps, variable "
      f"{n(tot['b16_variable']['cycles'])} over {tot['b16_variable']['steps']}), so they are not the eight-step decode totals above.")
    w("")

w("## Stock program controls")
w("")
off = c["positions_off_software_history"]
w(f"Positions whose hardware input is not on the software history: {', '.join(map(str, off)) or 'none'}. For these the software")
w("history cannot be the reference, so the stock array program was run on the same vector-capable runner")
w("(`--runner-role on`) from the same start.")
w("")
if c["stock_program"]:
    w("| Position | Stock cycles | Vector dispatches | Same input cache as fixed | Logits identical to fixed | Cache identical to fixed |")
    w("|---|---|---|---|---|---|")
    for r in c["stock_program"]:
        w(f"| {r['position']} | {n(r['cycles'])} | {r['vector_dispatches']} | {yes(r['input_cache_identical'])} | "
          f"{yes(r['logits_identical_to_fixed'])} | {yes(r['cache_identical_to_fixed'])} |")
    w("")
a = c["archived_control"]
if "stock_table_differences" in a:
    d = a["stock_table_differences"]
    cols = sorted({x[0].rsplit('/', 1)[-1] for x in d})
    w(f"Against the archived stock rows (made on the runner without the vector unit): program and outputs equal: "
      f"{yes(a['stock_outputs_equal_archived'])}; " + (f"columns that differ: {', '.join(cols)}." if d else "no column differs."))
    w("")

w("## Plain software differences (original GELU diagnostic)")
w("")
ps = c["plain_software_differences"]
if not ps:
    w("None: every hardware data image equals the plain software run of its own program.")
else:
    w("Hardware against the plain software run of the same program. These are recorded apart from the schedule")
    w("comparison; no such band applies between the two hardware schedules, which had to be equal and were compared")
    w("byte for byte.")
    w("")
    w("| Schedule | Position | Driver's verdict | GELU words differing | Largest GELU difference (FP16 units) | Logits words differing | Largest logits difference (FP16 units) | Rows with another top-1 | Cache bytes differing |")
    w("|---|---|---|---|---|---|---|---|---|")
    for x in ps:
        d = x["difference"] or {}
        g, lg, kv = d.get("gelu", {}), d.get("logits", {}), d.get("cache", {})
        w(f"| {x['schedule']} | {x['position']} | {x['comparison']} | {n(g.get('differing_words', 0))} | {g.get('max_fp16_units', 0)} | "
          f"{n(lg.get('differing_words', 0))} | {lg.get('max_fp16_units', 0)} | {lg.get('top1_changed_rows', 0)} | {n(kv.get('differing_bytes', 0))} |")
w("")

w("## Controls against the archived run")
w("")
if "fixed_table_differences" in a:
    w(f"- Fixed schedule against archived `section4/summary/steps.csv` (SHA-256 `{a['table_sha256']}`): {a['fixed_rows_compared']} rows,")
    w(f"  {a['fixed_columns_compared']} columns each, {len(a['fixed_table_differences'])} differences. Not compared: {', '.join(a['columns_not_compared'])}.")
if "block_records_compared" in a:
    w(f"- Block records against the full first package: {len(a['block_records_compared'])} compared, differing: "
      f"{', '.join(a['block_record_differences']) or 'none'} (host times, host memory and runner identity left out).")
for k in ("plan_b16_vector_equals_archived", "plan_b16_array_equals_archived", "software_history_equals_archived"):
    if k in a:
        w(f"- {k.replace('_', ' ')}: {yes(a[k])}.")
w(f"- Fixed decode total: measured {n(t['fixed_cycles'])}; archived table {n(a['archived_fixed_decode_cycles_total'])}.")
if c.get("position_511_fixed"):
    g = c["position_511_fixed"]
    w(f"- Position 511, fixed: measured program `{g['got']['program_sha256']}`, {n(g['got']['cycles'])} cycles; "
      f"control `{g['expected']['program_sha256'][:16]}…`, {n(g['expected']['cycles'])}.")
if c.get("live_64"):
    g = c["live_64"]
    w(f"- 64 live keys: measured variable vector busy {n(g['vector_busy_cycles'][1])} (control {n(g['expected']['vector_busy_cycles'])}); "
      f"DMA read bytes saved {n(g['dma_read_bytes_saved'])} (control {n(g['expected']['dma_read_bytes_saved'])}).")
w("")

if replay:
    w("## Kept replay")
    w("")
    for line in replay.get("report_lines", []):
        w(line)
    w("")

w("## Earlier simulator tests")
w("")
w("Their work directory was scratch and was removed after its reports were preserved; the reports are in")
w("`previous/reports/`, with the checks made on them in `previous/SUMMARY.md` and `previous/summary.json`.")
w("")
w("| Build | Kind | Position 511, wall seconds (5 samples) | Median | Fastest | Simulator peak memory (MiB) |")
w("|---|---|---|---|---|---|")
for name, b in prev["timing_position_511"]["by_build"].items():
    w(f"| `{name}` | {b['kind']} | {', '.join(f'{x:.1f}' for x in b['wall_seconds'])} | {b['median_wall_seconds']:.1f} | "
      f"{b['fastest_wall_seconds']:.1f} | {b['peak_memory_bytes'] / MiB:,.0f} |")
w("")
rb = prev["replay"]["by_build"]
o, m = rb["original (525cc46), GCC"], rb["optimized (400229d), GCC"]
w(f"- `replay.json` (hardware, passed): 3 steps, cycles {', '.join(n(x) for x in prev['replay']['cycles'])}, equal to the historical")
w(f"  controls; exit status {prev['replay']['replay_exit_status']}; {prev['replay']['hardware_to_hardware_cache_links']} hardware-to-hardware cache links. "
  f"Whole job on the optimized GCC build: {m['job_seconds']:,.0f} s,")
part = lambda b, k: b["peak_memory_bytes_by_program"][k] / MiB
w(f"  peak memory {m['peak_memory_bytes_together'] / MiB:,.0f} MiB for its processes together (simulator {part(m, 'Vtaccel_top'):,.0f}, Python {part(m, 'python'):,.0f}).")
w(f"  On the original GCC build: {o['job_seconds']:,.0f} s, {o['peak_memory_bytes_together'] / MiB:,.0f} MiB together (simulator {part(o, 'Vtaccel_top'):,.0f}, Python {part(o, 'python'):,.0f};")
w("  the two peaks were not at the same moment). Not run on Clang or profile-guided builds (missing).")
v = prev["vector"]
w(f"- `vector.json` (hardware, passed): position 511 program `{v['position_511']['program_sha256'][:16]}…`, {n(v['position_511']['cycles'])} cycles,")
w(f"  {n(v['position_511']['vector_dispatches'])} dispatches, {n(v['position_511']['vector_busy_cycles'])} vector busy cycles; job {v['job_seconds']:,.0f} s.")
tp = prev["timing_position_511"]
w(f"- `time.json` ({tp['samples_time_json']} samples) and `time_more.json` (custom output name, {tp['samples_time_more_json']} samples): all {tp['samples_total']} runs gave")
w("  the reference data dump and counters.")
w("- The two `*_software.json` reports passed but are software only; they do not establish a hardware pass.")
w("- Missing: no Clang or profile-guided build of the original simulator, no profile-guided GCC build.")
w("")

w("## Resources")
w("")
peak_disk = max(r["disk_peak_sampled"] for r in runs.values())
peak_mem = max(runs.values(), key=lambda r: r["peak_session_rss_bytes"])
stopped = [r["name"] for r in runs.values() if r.get("killed")]
w("- Disk limit 8,000,000,000 bytes for this PC, counted as scratch + results folder + 76,511,298 bytes already on")
w("  disk from the earlier runs of this project (the three earlier results packages, 49,917,952 + 11,104,256 +")
w(f"  9,871,360, and 5,617,730 of older ignored files in the checkout). Largest sampled value: **{n(peak_disk)} bytes**. "
  + ("No job was stopped by the supervisor." if not stopped else f"Stopped by the supervisor: {', '.join(stopped)}."))
w(f"- Largest memory of one job (all its processes): **{peak_mem['peak_session_rss_bytes'] / MiB:,.0f} MiB** (`{peak_mem['name']}`).")
w("- One heavy job at a time, each pinned to one performance core, one build worker.")
final = pkg / "host" / "final_state.txt"
if final.is_file():
    for line in final.read_text().splitlines():
        if line.startswith("report: "):
            w("- " + line[len("report: "):])
w("")
w("| Job | Exit | Wall (s) | Peak memory (MiB) | Largest process | Disk after (bytes) | Disk peak sampled (bytes) |")
w("|---|---|---|---|---|---|---|")
for name, r in sorted(runs.items(), key=lambda kv: kv[1]["started"]):
    big = max(r["peak_rss_by_name"].items(), key=lambda kv: kv[1]) if r.get("peak_rss_by_name") else ("", 0)
    w(f"| `{name}` | {r['exit_code']} | {r['wall_seconds']:,.1f} | {r['peak_session_rss_bytes'] / MiB:,.0f} | {big[0]} {big[1] / MiB:,.0f} | "
      f"{n(r['disk_after'])} | {n(r['disk_peak_sampled'])} |")
w("")

w("`22b_early_verify` exited 1 by design: it verified block 1 alone, before the other blocks existed, so the checks")
w("that need all nine positions failed there (`results/early_block1/`). The complete verification is `29b_verify`;")
w("`29_verify` is the same verification before the check labels were reworded (same results).")
w("")

w("## Missing or not verified")
w("")
w("1. **Patch digest.** The task pins the supplied `variable-attention.patch` at SHA-256")
w(f"   `{rev.get('patch pinned by the task', '?').split()[1] if 'patch pinned by the task' in rev else '?'}`. That file was not on the PC, so the `sha256sum -c` line of the")
w("   command block failed (`setup/command_block_1.log`). The experiment applied the difference between `c4eb083`")
w("   and upstream commit `ba01f95` (`patch/variable-attention.as-applied.patch`, SHA-256 in `setup/patch_identity.txt`),")
w("   as agreed. `git apply --check`, `git apply`, `git diff --check` and the file test passed, the reference manifest")
w("   verified 74 files and the two pytest modules passed (40 tests). The patched tree is exactly the upstream")
w("   commit's tree: git tree `e7b2df36c72778c73d1e75d78ae780673122bf61` (`setup/patched_tree_hash.txt`). The part")
w("   of the patch that was pasted into the conversation (the README change) equals the commit's. Whether the")
w("   supplied patch equals the commit in every file is not known. To settle it on the Mac: apply the supplied")
w("   patch to a clean `c4eb083`, then `git add -A && git write-tree`, or `sha256sum -c setup/patched_files.sha256`.")
w("   If either agrees, these results are the supplied patch's results.")
w("2. **No quality claim.** Equal outputs of two schedules do not show trained batch-16 quality. The plain")
w("   software differences are listed above as a diagnostic only.")
w("3. **Earlier simulator tests.** No Clang or profile-guided build of the original simulator and no")
w("   profile-guided GCC build exist; the three-step replay ran on the two GCC builds only. The old work directory")
w("   was removed after its reports were preserved, so `custom timing output name` is known from the kept report")
w("   `time_more.json`, not from the directory itself.")
w("4. **Stock program rows.** The archived stock rows were measured on the runner built without the vector unit.")
w("   Here the stock program ran on the vector-capable runner, as the task allows, so only its program and outputs")
w("   were required to equal the archive.")
missing = [f["check"] for f in failed]
w("5. **Incomplete work:** " + ("none. Every planned block and check ran." if not missing and len(positions) == 9
                               else "see the failed checks above (" + "; ".join(missing[:10]) + ")."))
w("")
w("## In this package")
w("")
w("| Path | Content |")
w("|---|---|")
w("| `REPORT.md`, `COMMANDS.md` | this report; the exact commands |")
w("| `results/steps.csv` | one row per step and schedule (fixed, variable, stock): all counters, host time and memory, hashes |")
w("| `results/comparison.json` | every check with its result, the per-position comparison, totals |")
w("| `results/driver_summary/` | the archived driver's own summary of this run (table, totals, cross-schedule checks) |")
w("| `results/early_block1/` | the early result after block 1 alone (incomplete by design) |")
w("| `records/` | plans, the table of resizable instructions, step and attempt records, runner summaries, per-step observations, software history record, model setup records, kept-replay record; token ids replaced by digests |")
w("| `wrapper/va.py`, `wrapper/va_verify.py` | the external wrapper around the archived driver, and the independent verifier |")
w("| `scripts/` | the stage scripts as run, machine paths replaced by placeholders |")
w("| `setup/` | command block log, patch identity, patched tree comparison and file hashes |")
w("| `patch/` | the patch as applied |")
w("| `selftest/` | wrapper and verifier on the small synthetic model, with the negative control |")
w("| `previous/` | the earlier simulator-test reports, the checks made on them, per-build times and memory |")
w("| `host/` | tool versions, revisions, hashes of driver, streams, table, wrapper, checkpoint and runner |")
w("| `resources/` | supervisor ledger, run records and job logs: time, memory and disk of every job |")
w("| `SHA256SUMS` | digest of every file |")
w("")
w("Left out: weights, program images, data dumps, stored logits and caches, token ids, machine paths. One replay")
w("(the variable schedule at position 63) is kept on the PC, in `kept_replay/` of the results folder that also holds")
w("the ZIP.")
w("")
size = lambda folder: sum(f.stat().st_size for f in folder.rglob("*") if f.is_file())
if (pkg / "kept_replay").is_dir() and (pkg / "work").is_dir():
    w("Kept on the PC next to the ZIP, not inside it:")
    w("")
    w(f"- `kept_replay/` ({n(size(pkg / 'kept_replay'))} bytes): the kept program image, its data dump, runner summary, layout and")
    w("  command, the summary of the second run, and the runner binary.")
    w(f"- `work/` ({n(size(pkg / 'work'))} bytes): the stored logits, compressed caches and instruction streams of all 21 steps,")
    w("  the plans, step and attempt records, the software history and the verifications. The verifier was run")
    w("  again on this folder after the move and wrote the same `comparison.json` and `steps.csv`, byte for byte")
    w("  (`29c_reverify_moved`), so the comparison can be repeated without the simulator.")
    w("")
    w("Reproducible scratch (the two worktrees, the build tree, the checkpoint copy, the exported model and the")
    w("self-test) was removed before this report was written (`host/final_state.txt`). The staging folder of this")
    w("package, about 15 MB, is deleted once the ZIP is written.")
(pkg / "REPORT.md").write_text("\n".join(L) + "\n")
print(f"REPORT.md: {len(L)} lines; schedules match: {match}; checks {c['checks_run']} run, {c['checks_failed']} failed")
