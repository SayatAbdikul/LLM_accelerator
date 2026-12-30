"""Small independent fixtures for the archived ablation report."""

import hashlib
from pathlib import Path
import tempfile
import unittest

import ablation


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def fixture():
    """Two positions with consistent hashes across the software and RTL reports."""
    software = {"variants": {"stock_full": []}, "shape": "tiny", "vocab_size": 33,
                "negative_control_changed_logits": True, "passed": True}
    hardware = {"variants": {}, "shape": "tiny", "vocab_size": 33,
                "runner_sha256": digest("pilot"), "passed": False}
    pilot = {"software.json": software, "tiny.json": hardware,
             "trim-software.json": [], "trim-hardware.json": []}
    stock = {"batch": 16, "window": 64, "interval": 1, "runner_sha256": digest("integrated"),
             "checkpoint_sha256": digest("61"), "weights_sha256": digest("weights"),
             "steps": [], "passed": True}
    active = {"pilot_sha256": digest("pilot"), "steps": []}
    dma = {"beat_count": 4, "accepted_bytes": 64, "read_bytes": 48, "write_bytes": 16}
    for pos in (62, 63):
        reference = dict(position=pos, input_kv=digest(str(pos - 1)), kv=digest(str(pos)),
                         logits=digest(f"logits-{pos}"), weights_sha256=digest("weights"),
                         layout=dict(tokens=list(range(16)), rows=16), program_sha256=digest("stock"))
        software["variants"]["stock_full"].append(reference)
        for name, (calls, live) in ablation.SCHEDULES.items():
            row = reference | dict(calls=calls, live=live, program_sha256=digest(name))
            observed = row | dict(marked_qk=calls if live else 0, tokens=list(range(16)),
                                  stored_rows=16, cycles=100000, dma=dma,
                                  configuration=dict(sfu_synth_mode=1, helper_synth_mode=1,
                                                     fetch_buffer_enabled=True))
            if name == "packed_trim":
                pilot["trim-software.json"].append(row)
                pilot["trim-hardware.json"].append(observed)
            else:
                software["variants"].setdefault(name, []).append(row)
                hardware["variants"].setdefault(name, []).append(observed)
        stock["steps"].append(dict(
            position=pos, input_kv=reference["input_kv"], output_kv=reference["kv"], logits=reference["logits"],
            array=dict(cycles=99000, program_sha256=digest("stock"), dma=dma,
                       vector_dispatches=0, vector_busy_cycles=0),
            vector=dict(cycles=89000, program_sha256=digest("vector"), dma=dma,
                        vector_dispatches=128, vector_busy_cycles=14848)))
        for enabled in (False, True):
            active["steps"].append(dict(
                active=enabled, position=pos, cycles=90000 if enabled else 99000, vector_cycles=89000,
                logits=reference["logits"], kv=reference["kv"], dma=dma,
                program=digest("active" if enabled else "stock")))
    return pilot, {"b16/comparison.json": stock, "active-check.json": active}


class AblationTests(unittest.TestCase):
    def test_completed_pair_opt_in(self):
        pilot, vector = fixture()
        with self.assertRaisesRegex(ValueError, "incomplete pilot"):
            ablation.decoder(pilot, vector)
        result = ablation.decoder(pilot, vector, allow_partial=True)
        self.assertFalse(result["pilot_campaign_complete"])
        self.assertEqual([r["keys"] for r in result["steps"]], [63, 64])
        for row in result["steps"]:
            self.assertEqual(row["effects"]["vector_vs_active_trim"]["cycles_saved"], 1000)
            self.assertEqual(row["effects"]["vector_vs_stock"]["cycles_saved"], 10000)

    def test_missing_pair_and_repeated_position(self):
        for positions in ([62], [62, 62, 63], [63, 62]):
            with self.subTest(positions=positions), self.assertRaises(ValueError):
                ablation.pair([{"position": p} for p in positions], "control")

    def test_reject_mismatches(self):
        for field in ("input_kv", "program_sha256", "logits", "kv", "marked_qk", "tokens"):
            pilot, vector = fixture()
            pilot["tiny.json"]["variants"]["packed_live"][0][field] = None
            with self.subTest(field=field), self.assertRaises(ValueError):
                ablation.decoder(pilot, vector, allow_partial=True)
        pilot, vector = fixture()
        vector["active-check.json"]["steps"][0]["cycles"] += 1
        with self.assertRaisesRegex(ValueError, "stock replay"):
            ablation.decoder(pilot, vector, allow_partial=True)

    def test_interaction_uses_cycles_and_keeps_penalties(self):
        variants = {k: {"cycles": 100, "dma_bytes": 16}
                    for pair in ablation.COMPARISONS.values() for k in pair}
        variants["packed_full"]["cycles"] = 70
        variants["separate_live"]["cycles"] = 60
        variants["packed_live"]["cycles"] = 50
        results = ablation.effects(variants)
        self.assertEqual(results["overlap_cycles"], 20)
        self.assertAlmostEqual(results["effects"]["packing_live"]["reduction"], 1/6)
        self.assertEqual(results["effects"]["shorten_packed_clear"]["reduction"], -1)

    def test_separate_kernel_scope(self):
        data = dict(passed=True, runner="main", pilot="pilot", scores=6144, scores_sha256=digest("scores"))
        runners = {"pilot": "pilot", "integrated": "main"}
        base = dict(scores_equal=True, interval=1, mode="array", runner="pilot",
                    cycles=200, dma_wait=80, systolic=110, groups=[8, 4])
        data["rows"] = [base, base | {"runner": "integrated"}, base | {"mode": "active"},
                        base | {"mode": "active", "groups": [6, 6], "cycles": 190},
                        base | {"runner": "integrated", "mode": "vector", "cycles": 170, "systolic": 111}]
        result = ablation.score_kernel(data, runners)
        self.assertEqual(result["matrix_busy_cycles_saved"], -1)
        self.assertEqual(result["vector_vs_balanced"]["cycles_saved"], 20)
        data["rows"][1]["cycles"] += 1
        with self.assertRaisesRegex(ValueError, "kernel replay"):
            ablation.score_kernel(data, runners)

    def test_report_checksum(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "a.json").write_text("{}")
            (root / "SHA256SUMS").write_text(digest("{}") + "  results/a.json\n")
            self.assertEqual(ablation.read_reports(root, ["a.json"])[0], {"a.json": {}})
            (root / "a.json").write_text("[]")
            with self.assertRaisesRegex(ValueError, "checksum"):
                ablation.read_reports(root, ["a.json"])


if __name__ == "__main__":
    unittest.main()
