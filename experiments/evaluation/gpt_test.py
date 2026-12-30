"""Tiny reference and pilot marker checks. No RTL executable is required."""
from dataclasses import replace
import unittest

import numpy as np

import gpt
from gpt_active import mark
from taccel.compiler.kv_cache import build_kv_cache_layout
from taccel.isa.encoding import decode, encode
from taccel.isa.instructions import LoadInsn, MatmulInsn


def operations(program):
    data = program.instructions
    return [decode(data[i:i+8]) for i in range(0, len(data), 8)]


class GPTTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.models = [gpt.build(128, 1, v) for v in (False, True)]

    def test_preserves_original_position_prefix(self):
        original = gpt.make()
        short = gpt.weights(128)
        long = gpt.weights(512)
        for name, tensor in original["state_dict"].items():
            smaller = short["state_dict"][name]
            bigger = long["state_dict"][name]
            self.assertTrue(np.array_equal(tensor, smaller[:len(tensor)]))
            self.assertTrue(np.array_equal(smaller, bigger[:len(smaller)]))
        with self.assertRaisesRegex(ValueError, "Unsupported"):
            gpt.weights(1024)

    def test_entrywise_broadcast_across_cache_banks(self):
        cfg = replace(self.models[0].config, max_seq_len=512)
        layout = build_kv_cache_layout(cfg)
        history = bytearray(layout.kv_cache_size)
        for index, entry in enumerate(layout.entries):
            history[entry.byte_offset] = 1 + index
        copy = gpt.expand(history, cfg, 32)
        target = build_kv_cache_layout(cfg, n_streams=32)
        self.assertGreater(len(target.banks), 1)
        self.assertEqual(len(copy), target.kv_cache_size)
        for index, src in enumerate(layout.entries):
            for stream in range(32):
                dst = target.entry(src.layer, src.kind, src.head, stream)
                self.assertEqual(copy[dst.byte_offset], index+1)
        history[-1] = 1
        with self.assertRaisesRegex(ValueError, "slots"):
            gpt.expand(history, cfg, 16)
        with self.assertRaisesRegex(ValueError, "size"):
            gpt.expand(history[:-1], cfg, 16)

    def test_prompt_control(self):
        step = gpt.Step("p", "prefill", 0, 16, True)
        programs, layout, refs, _ = gpt.programs_for(self.models, step, None)
        self.assertEqual(programs[0].to_bytes(), programs[1].to_bytes())
        self.assertEqual(refs[0], refs[1])
        self.assertEqual(layout["rows"], 16)
        with self.assertRaises(ValueError):
            mark(programs[0], 128, 1)

    def test_shared_history_and_single_row_markers(self):
        n = 128
        prefix = gpt.prefix(self.models[0], n)
        history = gpt.branch(self.models[0], prefix, n)
        step = gpt.Step("last", "decode", n-1, 1, True)
        programs, layout, _, logical = gpt.programs_for(self.models, step, history)
        self.assertNotEqual(prefix, history)
        self.assertNotEqual(logical[1], history)
        self.assertEqual(len(logical[0]), 2 * 33)
        self.assertEqual(programs[0].data, programs[1].data)
        for i, pb in enumerate(programs):
            self.assertEqual(pb.data[layout["kv_offset"]:], history)
            active, marks, rows = mark(pb, n, 1)
            self.assertEqual((marks, rows), (47 - i * 8, 1))
            self.assertEqual(len(active.instructions), len(pb.instructions))
            with self.assertRaisesRegex(ValueError, "Unsupported"):
                mark(active, n, 1)

    def test_packed_clear_preserves_mlp_with_same_shape(self):
        # The score window and MLP both have 256 columns. Only the former
        # can use the four active query rows.
        model = gpt.build(256, 16, False)
        step = gpt.Step("last", "decode", 255, 16, True)
        pb, _ = gpt.build_program(model, step)
        active, marks, rows = mark(pb, 256, 16)
        self.assertEqual((marks, rows), (32, 4))
        changed = [(i, a, b) for i, (a,b) in enumerate(zip(operations(pb), operations(active))) if a != b]
        self.assertEqual(len(changed), 2*marks)
        for _, a, b in changed:
            if isinstance(a, LoadInsn):
                self.assertEqual(a.xfer_len, 64)
                self.assertEqual(replace(a, xfer_len=16), b)
            else:
                self.assertIsInstance(a, MatmulInsn)
                self.assertEqual(replace(a, sreg=4), b)
        pc, _, load = changed[0]
        broken = bytearray(pb.instructions)
        broken[pc*8:pc*8+8] = encode(load)
        with self.assertRaisesRegex(ValueError, "clear"):
            mark(replace(pb, instructions=bytes(broken)), 256, 16)

    def test_packed_spills_change_only_scratch(self):
        # A 256-key prompt causes a later spill of the shortened query clear.
        model = gpt.build(256, 16, False)
        history = gpt.branch(model, gpt.prefix(gpt.build(256, 1, False), 256), 256)
        step = gpt.Step("last", "decode", 255, 16, True)
        pb, layout = gpt.build_program(model, step, history)
        active, _, _ = mark(pb, 256, 16)
        baseline = gpt.simulate(pb)
        expected, delta = gpt.pilot_reference(active, layout, baseline)
        self.assertGreater(delta, 0)
        self.assertEqual(gpt.outputs(model, layout, expected), gpt.outputs(model, layout, baseline))
        corrupt = bytearray(baseline)
        corrupt[layout["logits_offset"]] ^= 1
        with self.assertRaisesRegex(ValueError, "outside scratch"):
            gpt.pilot_reference(active, layout, corrupt)


if __name__ == "__main__":
    unittest.main()
