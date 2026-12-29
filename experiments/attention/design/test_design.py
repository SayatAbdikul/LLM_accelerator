"""Fast tests of the cost model, resource constraints and simulated schedules."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mode_sim as sim
import model as m


class Timing(unittest.TestCase):
    def test_reference_controller(self):
        for mode, g, expected in [
            ("full", 1, 69504),
            ("full", 8, 33344),
            ("active", 1, 34944),
            ("active", 8, 29504),
            ("partition", 8, 27904),
            ("paired", 2, 18432),
            ("gemv", 1, 29568),
        ]:
            c = m.resident(mode, 12, 512, 64, g)
            self.assertEqual(c["cycles"], expected)
            self.assertEqual(
                c, sim.simulate(mode, heads=12, keys=512, width=64, group=g)
            )

    def test_padding_and_clear(self):
        w = m.Work(12, 64, 512, live=64)
        a = m.estimate(w, "active", 8)
        self.assertEqual(a["clear_bytes"], 5120)
        self.assertEqual(a["writes"] * 16, 12 * 512 * 4)
        self.assertEqual(a["live_macs"], 12 * 64 * 64)
        self.assertEqual(a["issued_macs"], (8**2 + 4**2) * 512 * 64)
        self.assertEqual(a["wbuf_peak"], m.WBUF)
        self.assertEqual(
            a["score_cycles"],
            m.estimate(m.Work(12, 64, 512), "active", 8)["score_cycles"],
        )
        self.assertEqual(m.estimate(w, "active", 1)["clear_bytes"], 0)

    def test_no_cross_boundary_group(self):
        for n, g in [(512, 8), (528, 7), (768, 5), (960, 4)]:
            w = m.Work(12, 64, n)
            self.assertEqual(m.max_group(w, "active"), g)
            with self.assertRaises(ValueError):
                m.estimate(w, "active", g + 1)

    def test_illegal_inputs(self):
        for d, n in [(128, 16), (64, 1024), (64, 511), (32, 0)]:
            with self.assertRaises(ValueError):
                m.Work(1, d, n)
        with self.assertRaises(ValueError):
            m.Work(1, 64, 512, 16, live=4)
        with self.assertRaises(ValueError):
            m.select(m.Work(1, 16, 16), ())
        with self.assertRaises(ValueError):
            m.load(17, 16, 1)
        with self.assertRaises(ValueError):
            m.load(17, 128, 1)
        with self.assertRaises(ValueError):
            m.estimate(m.Work(16, 16, 128), "paired", 3)
        with self.assertRaises(ValueError):
            m.estimate(m.Work(16, 16, 128, 4), "active", 2)
        with self.assertRaises(ValueError):
            m.spacing(0)

    def test_beat_pacing_and_pages(self):
        self.assertEqual([m.spacing(x) for x in range(1, 5)], [1, 3, 4, 5])
        self.assertEqual(m.load(64, 64, 1), (128, 1))
        self.assertEqual(m.load(64, 64, 1, 248), (129, 2))
        self.assertEqual(m.load(512, 64, 1), (1031, 8))
        self.assertEqual(m.load(512, 0, 1), (513, 2))
        self.assertEqual(m.load(512, 0, 2), (1537, 2))

    def test_selection_depends_on_storage(self):
        raw = m.Work(12, 64, 512)
        self.assertEqual(m.select(raw)["mode"], "gemv")
        self.assertEqual(
            m.select(m.Work(12, 64, 512, layout="resident"))["mode"], "paired"
        )
        self.assertEqual(m.select(m.Work(12, 64, 512, 4))["mode"], "active")
        self.assertEqual(m.select(m.Work(12, 64, 512, 16))["mode"], "full")
        self.assertEqual(m.select(raw, ("active", "full"))["group"], 6)
        self.assertEqual(m.select(raw)["score_cycles"], 54228)

    def test_overlap_ports_and_capacity(self):
        w = m.Work(12, 64, 512, overlap=True)
        self.assertEqual(m.estimate(w, "paired", 2)["overlapped"], 0)
        self.assertEqual(m.estimate(w, "active", 8)["overlapped"], 0)
        self.assertGreater(m.estimate(w, "gemv", 1)["overlapped"], 0)
        for c in m.choices(w):
            independent = sim.schedule(w, c["mode"], c["group"])
            self.assertLessEqual(c["overlapped"], min(c["operand_wait"], c["cycles"]))
            self.assertLessEqual(independent["max_live_wbuf_bytes"], m.WBUF)
            self.assertEqual(independent["score_cycles"], c["score_cycles"])

    def test_scores_survive_tail(self):
        checks = []
        for mode, g in [
            ("full", 4),
            ("active", 4),
            ("partition", 4),
            ("paired", 2),
            ("gemv", 1),
        ]:
            c = sim.simulate(mode, heads=5, keys=32, width=32, group=g, seed=617)
            self.assertEqual(c["checked_scores"], 160)
            checks.append(c["score_sha256"])
        self.assertEqual(len(set(checks)), 1)

    def test_dense_prompt_and_causal_mask(self):
        w = m.Work(4, 32, 128, 16)
        c = m.estimate(w, "full", 1)
        self.assertEqual(c["padded_macs"], 4 * 32 * 120)
        self.assertEqual(c["cycles"], m.estimate(w, "active", 1)["cycles"])
        self.assertEqual(c["key_bytes"], 4 * 32 * 128)


if __name__ == "__main__":
    unittest.main()
