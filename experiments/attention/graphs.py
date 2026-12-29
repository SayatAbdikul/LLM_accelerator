"""Inspect 16-stream attention graphs at GPT-2 width without allocating any model weights."""

import gc
import json
import os
import resource
import sys
from pathlib import Path

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here / "scratch/src/software"))
from taccel.compiler.frontend.nanogpt_adapter import load_nanogpt_batched_decode

cfg = {
    "n_embd": 768,
    "n_head": 12,
    "n_layer": 1,
    "vocab_size": 50257,
    "block_size": 1024,
    "bias": True,
}
records = []
for size in (64, 256, 512, 528, 768):
    baseline = None
    for mode in ("stock", "packed", "separate"):
        os.environ["PILOT_MAP"] = mode
        graph = load_nanogpt_batched_decode(
            config=cfg, key_len=size, n_streams=16
        ).graph

        def get(op, graph=graph):
            return [n.attrs for n in graph.nodes if n.op == op]

        qks = get("packed_qkt_matmul")
        g = 1 if mode == "separate" else min(12, 262144 // (64 * size))
        expected = [list(range(i, min(12, i + g))) for i in range(0, 12, g)]
        assert all(
            k["stream_k"] and k["key_len"] == size and k["d_head"] == 64 for k in qks
        )
        for stream in range(16):
            assert [k["k_heads"] for k in qks if k["stream"] == stream] == expected
        assert len(qks) == len(expected) * 16
        vs = get("kv_load")
        av = get("matmul_attn_v")
        assert len(av) == len(vs) == 192 and all(
            k["kind"] == "value" and k["dst"] == "wbuf" for k in vs
        )
        npref = sum(k["kv_prefetched"] for k in vs)
        assert npref == sum(k["v_prefetch_next_head"] is not None for k in av)
        assert npref == (192 - len(qks) if mode == "stock" else 0)
        deq = get("qkt_dequant")
        assert [k["accum_row"] for k in deq] == [
            j for a in expected for j in range(len(a))
        ] * 16
        key = [(k["q_scale_key"], k["k_scale_key"], k["scale"]) for k in deq]
        if baseline is None:
            baseline = key
        assert key == baseline and len(set(key)) == 192
        records.append(
            {
                "keys": size,
                "mode": mode,
                "groups_per_stream": list(map(len, expected)),
                "calls_per_layer": len(qks),
                "prefetches": npref,
                "values": len(vs),
                "dequant": len(deq),
                "softmax": len(get("softmax")),
                "av": len(av),
                "cohort_pack_bytes": sorted({k["av_cohort_pack_bytes"] for k in av}),
            }
        )
        assert records[-1]["softmax"] == 192
        del graph
        gc.collect()
print(
    "Checked",
    len(records),
    "one-layer graphs. Peak Python RSS",
    resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
)
(here / "results" / "graphs.json").write_text(json.dumps(records, indent=2) + "\n")
