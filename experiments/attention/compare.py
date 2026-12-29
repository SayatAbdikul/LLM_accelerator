"""Audit independently saved cases, including a pilot stopped between blocks."""

import json
from pathlib import Path

root = Path(__file__).resolve().parent / "results"


def load(name):
    return json.loads((root / (name + ".json")).read_text())


s = load("software")
h = load("tiny")
assert __debug__ and s["passed"] and s["negative_control_changed_logits"]
assert s["vocab_size"] == h["vocab_size"] == 33
sv = s["variants"]
hv = h["variants"]
assert len(sv) == 9 and sum(map(len, sv.values())) == 41
fields = ["logits", "kv", "input_kv"]


def idx(seq):
    return {r["position"]: r for r in seq}


for name, seq in sv.items():
    if not name.startswith("b1"):
        for a, b in zip(seq, sv["stock_full"]):
            for k in fields + ["position"]:
                assert a[k] == b[k]
            assert a["layout"]["tokens"] == b["layout"]["tokens"]
    for i, a in enumerate(seq):
        if i == 0:
            assert a["input_kv"] == "empty"
        elif a["position"] == 62:
            assert a["input_kv"] not in ["empty", seq[i - 1]["kv"]]
        else:
            assert a["input_kv"] == seq[i - 1]["kv"]
for name, seq in hv.items():
    ref = idx(sv[name])
    assert len(idx(seq)) == len(seq)
    assert not ({62, 63} & set(idx(seq))) or {62, 63}.issubset(idx(seq))
    for i, a in enumerate(seq):
        b = ref[a["position"]]
        assert all(a[k] == b[k] for k in fields + ["program_sha256"])
        assert (
            a["tokens"] == b["layout"]["tokens"]
            and a["stored_rows"] == b["layout"]["rows"]
        )
        assert a["marked_qk"] == (b["calls"] if b["live"] else 0)
        if a["position"] not in (0, 62):
            assert i and seq[i - 1]["kv"] == a["input_kv"]
        assert a["configuration"] == {
            "sfu_synth_mode": 1,
            "helper_synth_mode": 1,
            "fetch_buffer_enabled": True,
        }
        p = a["systolic_phases"]
        assert p["compute_steps"] == p["data_cycles"] + p["flush_cycles"]
        assert (
            sum(n for k, n in p.items() if k.endswith("_cycles"))
            == a["busy_cycles"]["systolic"]
        )
        m = a["dma"]
        for sub in ("beat_count", "burst_count"):
            assert m[sub] == m["read_" + sub] + m["write_" + sub]
        for key, n in [
            ("beat_count", "accepted_bytes"),
            ("read_beat_count", "read_bytes"),
            ("write_beat_count", "write_bytes"),
        ]:
            assert m[key] * 16 == m[n]
    r = seq[-1]
    print(
        name,
        [(i["position"], i["cycles"]) for i in seq],
        "last systolic, data, SFU, DMA bytes, fetch stalls:",
        r["busy_cycles"]["systolic"],
        r["systolic_phases"]["data_cycles"],
        r["busy_cycles"]["sfu"],
        r["dma"]["accepted_bytes"],
        r["fetch_ar_stall_cycles"],
    )
for mode, calls, live in [
    ("separate", 128, 1),
    ("separate_skip_zero", 128, 1),
    ("packed", 32, 4),
]:
    x = idx(hv.get(mode + "_full", []))
    y = idx(hv.get(mode + "_live", []))
    for i in sorted(x.keys() & y.keys()):
        a, b = x[i], y[i]
        assert (
            a["dma"] == b["dma"] and a["busy_cycles"]["sfu"] == b["busy_cycles"]["sfu"]
        )
        diff = calls * (16 - live) * 4
        for phase, f in [
            ("load", 1),
            ("flush", 1),
            ("drain", 4),
            ("data", 0),
            ("k_boundary", 0),
        ]:
            assert (
                a["systolic_phases"][phase + "_cycles"]
                - b["systolic_phases"][phase + "_cycles"]
                == diff * f
            )
for source, dest in [
    ("separate_full", "packed_full"),
    ("separate_live", "packed_live"),
    ("separate_skip_zero_full", "packed_full"),
    ("separate_skip_zero_live", "packed_live"),
    ("packed_full", "stock_full"),
    ("separate_full", "separate_live"),
    ("packed_full", "packed_live"),
]:
    x = idx(hv.get(source, []))
    y = idx(hv.get(dest, []))
    changes = {
        i: round((1 - y[i]["cycles"] / x[i]["cycles"]) * 100, 4)
        for i in sorted(x.keys() & y.keys())
    }
    if changes:
        print(source, "to", dest, "cycle savings in percent", changes)
print(
    "Verified software steps",
    sum(map(len, sv.values())),
    "and simulated hardware steps",
    sum(map(len, hv.values())),
)
trim_path = root / "trim-hardware.json"
if trim_path.exists():
    trimmed = json.loads(trim_path.read_text())
    assert [r["position"] for r in trimmed] == [62, 63]
    assert trimmed[0]["kv"] == trimmed[1]["input_kv"]
    for a in trimmed:
        final = a["position"]
        ref = idx(hv["packed_live"])[final]
        sep = idx(hv["separate_skip_zero_live"])[final]
        assert a["marked_qk"] == 32 and a["busy_cycles"] == ref["busy_cycles"]
        assert all(
            a[k] == ref[k] for k in fields + ["tokens", "configuration", "stored_rows"]
        )
        assert ref["dma"]["accepted_bytes"] - a["dma"]["accepted_bytes"] == 24576
        print(
            "shorter packed clear, position",
            final,
            "cycles",
            a["cycles"],
            "bytes",
            a["dma"]["accepted_bytes"],
            "saving from trim",
            ref["cycles"] - a["cycles"],
            "vs optimized separate",
            round(100 * (1 - a["cycles"] / sep["cycles"]), 4),
            "%",
        )
