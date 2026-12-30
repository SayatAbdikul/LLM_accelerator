"""Guard the experimental active-row marking against unsafe binary changes."""
from dataclasses import replace
import unittest

from active import mark_rows
from taccel.assembler.assembler import ProgramBinary
from taccel.isa.encoding import decode, encode
from taccel.isa.instructions import (
    ConfigAttnInsn, ConfigTileInsn, DequantAccumFp32ScaledInsn, HaltInsn,
    LoadInsn, MatmulInsn, SetAddrHiInsn, SetAddrLoInsn, StoreInsn, SyncInsn,
)
from taccel.isa.opcodes import BUF_ACCUM, BUF_WBUF


def product(*, vector=False, scores=False, relocate=False):
    return [
        ConfigTileInsn(m_exact=1),
        MatmulInsn(src2_buf=BUF_WBUF, dst_buf=BUF_ACCUM, vector=vector),
        SyncInsn(resource_mask=2),
        *([SetAddrLoInsn(), SetAddrHiInsn()] if relocate else []),
        LoadInsn(buf_id=BUF_WBUF, xfer_len=4), SyncInsn(resource_mask=1),
        DequantAccumFp32ScaledInsn(src1_buf=BUF_ACCUM, src2_buf=BUF_WBUF, sreg=1, flags=1),
        SyncInsn(resource_mask=4),
        *([ConfigAttnInsn(valid_kv_len=1, mode=1)] if scores else []),
    ]


def binary(ops):
    words = b"".join(encode(x) for x in ops + [HaltInsn()])
    return ProgramBinary(instructions=words, insn_count=len(words) // 8, data=b"payload")


class MarkRows(unittest.TestCase):
    def test_only_array_registers_change(self):
        ops = product() + product(scores=True, relocate=True) + product(scores=True, vector=True)
        source = binary(ops)
        before = source.to_bytes()
        for only_scores, expected in ((False, 2), (True, 1)):
            marked, count = mark_rows(source, only_scores=only_scores)
            self.assertEqual(count, expected)
            self.assertEqual(source.to_bytes(), before)
            self.assertEqual(marked.data, source.data)
            changes = 0
            for i in range(0, len(marked.instructions), 8):
                old = source.instructions[i:i + 8]
                new = marked.instructions[i:i + 8]
                if old != new:
                    op = decode(old)
                    self.assertIsInstance(op, MatmulInsn)
                    self.assertFalse(op.vector)
                    self.assertEqual(decode(new), replace(op, sreg=1))
                    changes += 1
            self.assertEqual(changes, expected)

    def test_unsupported_products_are_rejected(self):
        for index, changes in ((0, {"m_exact": 0}), (0, {"M": 1}), (1, {"flags": 1}),
                               (1, {"sreg": 2}), (1, {"dst_off": 1}), (5, {"src1_off": 4})):
            ops = product()
            ops[index] = replace(ops[index], **changes)
            with self.subTest(index=index, changes=changes), self.assertRaises(ValueError):
                mark_rows(binary(ops))

    def test_reject_hidden_consumers_and_missing_barriers(self):
        with self.assertRaisesRegex(ValueError, "ACCUM"):
            mark_rows(binary(product() + [StoreInsn(buf_id=BUF_ACCUM, xfer_len=1)]))
        with self.assertRaisesRegex(ValueError, "dequantization"):
            mark_rows(binary(product()[:-1]))
