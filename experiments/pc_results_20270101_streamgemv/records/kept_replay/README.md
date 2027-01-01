# Kept paired replay: position 511, baseline and streaming schedule

One complete pair of runs of the streaming-GEMV validation (commit `203624555681af3b836f47e746e970bc85166847`,
trained GPT-2 124M, batch 1, 512 keys, one core cycle per read beat), kept so the comparison can be run again
without the model, the compiler or the driver. This folder stays on the PC; only its small records go into the
package.

| Folder | Schedule | Program image | Cycles | Streaming dispatches / beats / busy cycles |
|---|---|---|---:|---|
| `b1_baseline_p511_interval1` | `stream_gemv=False` | 373,219,312 bytes, SHA-256 `4fcaaf230fd8df1a7ea7085f149077022990a25643db4e1802e0af24d5f3baee` | 16,461,287 | none |
| `b1_stream_p511_interval1` | `stream_gemv=True` | 373,204,784 bytes, SHA-256 `72663ca64fdc1e8b1151d132187bcb1488b85f42298b5a048a1f21de9680d380` | 12,621,140 | 1,335 / 7,721,472 / 7,818,881 |

Both data dumps are 372,480,576 bytes with the same SHA-256
`71ec27eb2ab6619cc7e7970dd8e97a0ab83d32f6aa4717d48570f5140a082ac2`: the two schedules leave the whole data image
identical, the logits row (100,514 bytes) and the complete KV cache (18,874,368 bytes) included.

## Files

- `Vtaccel_top`: the simulator that made every run of the validation (SHA-256
  `c0b47c2b944c71ea9f2727e97a4122b12bd7b49803ac4b4637315d9ac74786b1`; `run_program_synth`, 1 GiB simulated DRAM,
  `GEMV_ENABLE=1`, `STREAM_GEMV_ENABLE=1`, assertions on).
- In each folder: `program.bin` (the complete image: program, weights, the input cache of this step), `command.json`
  (the simulator command of the run), `layout.json` (where the logits row and the cache lie in the dump),
  `storage.json`, `runner.json` (the simulator's summary), `stdout.log` and `stderr.log` (both empty), `dram.raw`
  (the data dump after the run), `observed.json` (the wrapper's record of the step).
- `replay_record.json`: the replay described below.

The program images hold the trained weights and the input tokens of the stream; they are not for publication.

## Replay

```
python3 -I -B scripts/60_replay_kept.py kept_replay <an empty scratch folder>
```

It runs each image again with the recorded options (`--fast-beats --beat-interval 1 --max-cycles 400000000` and the
dump range), compares every field of the new summary except the host's wall time with the kept summary and the new
dump with the kept dump, then compares the two kept dumps with each other at the logits row and the cache.

Result of the replay made before the cleanup (job `50_replay_kept`): both images reproduced their kept run (same
cycles, none of the 24 and 27 summary fields differing, identical dump, exit status 0, no output); logits, cache
and the whole dump identical between the two schedules. About 140 s and 98 s of wall time and 364 MiB of memory
per run on this PC.

By hand, for one image (about 0.4 GB of free disk for the dump):

```
./Vtaccel_top --program b1_stream_p511_interval1/program.bin --json-out <scratch>/runner.json \
    --fast-beats --beat-interval 1 --max-cycles 400000000 \
    --dram-dump-offset 1488672 --dram-dump-size 372480576 --dram-dump-out <scratch>/dram.raw
sha256sum <scratch>/dram.raw b1_stream_p511_interval1/dram.raw
```
