"""Mark single-row products in ModernDecoder programs for the isolated pilot.

The pilot interprets the scalar-register field on an ordinary MATMUL as a
row count. Only run the returned program on a build with pilot.patch applied.
Use the unmodified program for software references and production hardware.
"""
from dataclasses import replace

from taccel.assembler.assembler import ProgramBinary
from taccel.isa.encoding import decode, encode
from taccel.isa.instructions import (
    ConfigAttnInsn, ConfigTileInsn, DequantAccumFp32ScaledInsn, LoadInsn,
    MatmulInsn, SetAddrHiInsn, SetAddrLoInsn, SyncInsn,
)
from taccel.isa.opcodes import BUF_ABUF, BUF_ACCUM, BUF_WBUF


def mark_rows(program: ProgramBinary, *, only_scores=False) -> tuple[ProgramBinary, int]:
    """Return a new binary and the expected number of PILOT_ROWS 1 records.

    This transform is specific to the serial ModernDecoder emitter. Each
    product overwrites ACCUM and its dequantization consumes only row zero.
    The vector engine bypasses the pilot's array controller.
    """
    raw = program.instructions
    if len(raw) != 8 * program.insn_count:
        raise ValueError("invalid program length")
    ops = [decode(raw[i:i + 8]) for i in range(0, len(raw), 8)]
    marked = bytearray(raw)
    count = 0
    dequant_pcs = set()
    for i, op in enumerate(ops):
        if not isinstance(op, MatmulInsn):
            continue
        tile = ops[i - 1] if i else None
        if (not isinstance(tile, ConfigTileInsn) or tile.M != 0 or tile.m_exact != 1
                or tile.weight_int4 or op.flags or op.sreg or op.dst_off
                or (op.src1_buf, op.src2_buf, op.dst_buf) != (BUF_ABUF, BUF_WBUF, BUF_ACCUM)):
            raise ValueError(f"unsupported ModernDecoder MATMUL at PC {i}")
        # A metadata load may first need a new address-register page.
        j = i + 2
        if j + 1 < len(ops) and isinstance(ops[j], SetAddrLoInsn) and isinstance(ops[j+1], SetAddrHiInsn):
            j += 2
        if (j + 3 >= len(ops) or ops[i + 1] != SyncInsn(resource_mask=2)
                or not isinstance(ops[j], LoadInsn) or ops[j].buf_id != BUF_WBUF
                or ops[j + 1] != SyncInsn(resource_mask=1)
                or not isinstance(ops[j + 2], DequantAccumFp32ScaledInsn)
                or ops[j + 2].src1_buf != BUF_ACCUM or ops[j + 2].src1_off != 0
                or ops[j + 3] != SyncInsn(resource_mask=4)):
            raise ValueError(f"missing single-row dequantization at PC {i}")
        dequant_pcs.add(j + 2)
        if op.vector or (only_scores and not (
                j + 4 < len(ops) and isinstance(ops[j + 4], ConfigAttnInsn))):
            continue
        marked[8 * i:8 * i + 8] = encode(replace(op, sreg=1))
        count += 1
    for i, op in enumerate(ops):
        if (i not in dequant_pcs and BUF_ACCUM in
                (getattr(op, "buf_id", None), getattr(op, "src1_buf", None), getattr(op, "src2_buf", None))):
            raise ValueError(f"unexpected ACCUM access at PC {i}")
    return replace(program, instructions=bytes(marked)), count
