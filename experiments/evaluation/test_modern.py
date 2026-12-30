"""Fast checks for history, arithmetic and vector eligibility."""
from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from history import CAPACITY, advance, branch, decoder_for, generate, hash_bytes, prefix_tokens
from modern import workloads
from row_reference import normalize, physical_exp
from taccel.compiler.frontend.modern import tiny_modern_model
from taccel.compiler.modern_decoder import ModernDecoder
from taccel.compiler.options import CompilerOptions


class Checkpoints(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.decoder = decoder_for("llama")
        generate(self.decoder, self.root, [7], chunk=3)

    def test_independent_suffixes(self):
        cache, ids = branch(self.decoder, self.root, 7, 2)
        tokens = prefix_tokens()[:, :7]
        split = np.frombuffer(cache.data, "u1").reshape(-1, 2, CAPACITY*16)
        for i in range(2):
            stream = tokens.copy()
            stream[:, -2:] = (stream[:, -2:] + 17*i) % 256
            direct = advance(self.decoder, stream[:, :-1])
            self.assertEqual(split[:, i].tobytes(), direct.data)
            self.assertEqual(ids[i, 0], stream[0, -1])
        p, _, audit = workloads(self.decoder, self.root, 7, 2, False, compare_row=True)
        self.assertEqual([v.vector_ops for v in p], [0, 16])
        self.assertEqual(audit[0], audit[1])

    def test_context_boundaries(self):
        cache, ids = branch(self.decoder, self.root, 7, 1)
        for n, expected in ((960, 8), (961, 0), (1024, 0)):
            p = self.decoder.compile(ids, cache=replace(cache, length=n-1),
                                     options=CompilerOptions(qkt_vector=True))
            self.assertEqual(p.vector_ops, expected)
        model = tiny_modern_model("llama")
        for n in (2048, 4096):
            with self.assertRaisesRegex(ValueError, "1024"):
                ModernDecoder(replace(model, config=replace(model.config, max_seq_len=n)))

    def test_wrong_family_and_bad_padding(self):
        with self.assertRaisesRegex(ValueError, "does not match"):
            branch(decoder_for("qwen2"), self.root, 7, 1)
        path = self.root / "7.kv"
        corrupt = path.read_bytes()[:-1] + b"X"
        path.write_bytes(corrupt)
        with self.assertRaisesRegex(ValueError, "does not match"):
            branch(self.decoder, self.root, 7, 1)
        meta = self.root / "7.json"
        meta.write_text(json.dumps(json.loads(meta.read_text()) | {"kv_sha256": hash_bytes(corrupt)}))
        with self.assertRaisesRegex(ValueError, "Nonzero padding"):
            branch(self.decoder, self.root, 7, 1)

    def test_prompt_control(self):
        programs, _ = workloads(self.decoder, self.root, 3, 1, True)
        self.assertEqual(programs[0].binary.to_bytes(), programs[1].binary.to_bytes())
        with self.assertRaises(ValueError):
            workloads(self.decoder, self.root, 3, 2, True)


class Softmax(unittest.TestCase):
    def test_exp_stages(self):
        got = physical_exp([0, -.1, -.5, -1, -10, -90, -104])
        np.testing.assert_array_equal(got.view("u4"),
                                      [0x3f800000, 0x3f67a36d, 0x3f1b4598, 0x3ebc5ab2,
                                       0x383e6bce, 0x8ec28, 0])
        with self.assertRaises(ValueError):
            physical_exp([0, 1])

    def test_serial_rounding_and_mask(self):
        scores = np.array([0.] + [-17.]*127 + [10.], dtype=np.float32)
        got = normalize(scores, 128)
        # Each term is less than half an ulp at 1. A tree sum retains them.
        self.assertEqual(got[0], 1.)
        self.assertGreater(np.sum(physical_exp(scores[:128])), 1.)
        self.assertEqual(got[128], 0.)
        with self.assertRaises(ValueError):
            normalize(scores, 0)
