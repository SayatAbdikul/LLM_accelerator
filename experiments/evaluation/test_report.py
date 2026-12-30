"""The comparison must fail closed on invalid measurements."""
import copy
import unittest

from report import check_matrix, group, metrics, predict
from remaining import missing


def fixture():
    base = dict(family="llama", phase="decode", live_keys=128, batch=1, capacity=1024,
                interval=1, tokens=1, model_id="demo", configuration={"sfu": 1},
                input_data_sha256="same", input_kv_sha256="prefix", logits_sha256="logits",
                kv_sha256="kv", output_data_sha256="out", dma={"accepted_bytes": 800})
    runners = {"array": "a", "vector": "v", "active": "p", "combined": "p"}
    rows = [dict(base, mode=mode, cycles=cycles, program_sha256=mode,
                 active_products=marks, vector_dispatches=calls)
            for mode, cycles, marks, calls in (("array", 120, 0, 0), ("vector", 100, 0, 8),
                                               ("active", 80, 31, 0), ("combined", 75, 23, 8))]
    return dict(passed=True, rows=rows, common_parameters={"DRAM_SIZE": "16777216"},
                runners=runners, source={"commit": "base"})


class Report(unittest.TestCase):
    def test_partial_or_duplicate(self):
        r = fixture()
        for reports in ([r, r], [r | {"passed": False}], [r | {"rows": r["rows"][:1]}]):
            with self.assertRaises(ValueError):
                group(reports)

    def test_split_runs(self):
        r = fixture()
        s = copy.deepcopy(r)
        r["rows"] = r["rows"][:2]
        s["rows"] = s["rows"][2:]
        by_key, *_ = group([r, s])
        x = metrics(next(iter(by_key.values())))
        self.assertEqual(x["active_over_vector"], .8)
        self.assertEqual(x["overlap_cycles"], 15)
        self.assertEqual(x["vector_step_us_at_25mhz"], 4)
        self.assertEqual(x["vector_tokens_per_s_at_25mhz"], 250000)
        s["source"]["commit"] = "other"
        with self.assertRaises(ValueError):
            group([r, s])

    def test_mismatched_inputs_or_outputs(self):
        for field in ("input_kv_sha256", "model_id", "logits_sha256", "kv_sha256",
                      "output_data_sha256", "vector_dispatches", "active_products"):
            r = fixture()
            r["rows"][-1][field] = 0
            with self.subTest(field=field), self.assertRaises(ValueError):
                group([r])

    def test_prediction_excludes_test_lengths(self):
        data = [dict(family="llama", phase="decode", batch=1, interval=1,
                     vector_dispatches=8, live_keys=n, array_cycles=2*n,
                     active_cycles=n, combined_cycles=50, vector_cycles=100)
                for n in (128, 256, 561)]
        check = predict(data)[-1]["checks"][0]
        self.assertEqual(check["predicted"], 476)
        self.assertEqual(check["error_cycles"], 15)

    def test_coverage_and_separate_inputs(self):
        by_key, *_ = group([fixture()])
        modes = next(iter(by_key.values()))
        row = dict(modes["array"], programs=["array", "vector"], stock_data_sha256="out")
        matrix = dict(passed=True, rows=[row])
        self.assertEqual(check_matrix(by_key, matrix)["checked_runs"], 4)
        row["programs"] = ["vector", "array"]
        with self.assertRaisesRegex(ValueError, "programs"):
            check_matrix(by_key, matrix)
        tasks = dict(missing({"rows": [metrics(modes)]}))
        self.assertEqual(len(tasks), 56)
        self.assertNotIn("llama-b1-n128", tasks)
        self.assertIn("llama-b32-n1024", tasks)
        self.assertNotIn("gpt2-b32-n1024", tasks)
