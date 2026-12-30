"""Experimental active rows for the generated two-layer GPT-2 decoder only.

This transforms decode programs after compilation. The baseline software
image stays unchanged for comparison. Only the isolated pilot understands
the row-count markers. The production runner must never receive them.
"""
from dataclasses import replace

from taccel.isa.encoding import decode, encode
from taccel.isa.instructions import ConfigTileInsn, LoadInsn, MatmulInsn, SyncInsn
from taccel.isa.opcodes import BUF_ABUF, BUF_ACCUM, BUF_WBUF


def mark(program, n, batch):
    raw = program.instructions
    if len(raw) != program.insn_count * 8 or batch not in (1, 16, 32) or n not in (128, 256, 512):
        raise ValueError("Unsupported GPT-2 decoder shape")
    ops = [decode(raw[i:i+8]) for i in range(0, len(raw), 8)]
    result = bytearray(raw)
    marks = vectors = 0
    rows = 1 if batch == 1 else 4
    for i, op in enumerate(ops):
        if not isinstance(op, MatmulInsn):
            continue
        if op.vector:
            vectors += 1
            continue
        if i < 1 or not isinstance(ops[i-1], ConfigTileInsn):
            raise ValueError("Missing tile before MATMUL")
        tile = ops[i-1]
        if batch > 1:
            # Distinguish the packed score from a 256-column MLP using
            # the four transposed key loads at the same score depth.
            if (i < 35 or tile.N != n//16-1 or tile.K != 3 or tile.m_exact or
                    not isinstance(ops[i-3], LoadInsn) or not ops[i-3].transpose):
                continue
            for head in range(4):
                load = ops[i-15 + 4*head]
                if (not isinstance(load, LoadInsn) or not load.transpose
                        or load.xfer_len != n or load.buf_id != BUF_WBUF
                        or load.sram_off != op.src2_off + n*head):
                    raise ValueError("Missing packed key transfer")
            clear = ops[i-35]
            if (not isinstance(clear, LoadInsn) or clear.buf_id != BUF_ABUF or
                    clear.xfer_len != 64 or clear.transpose or clear.addr_reg != 3
                    or clear.sram_off != op.src1_off or ops[i-34] != SyncInsn(resource_mask=1)):
                raise ValueError("Missing 16-row query clear")
            # Only four diagonally packed rows can contribute to live scores.
            result[(i-35)*8:(i-34)*8] = encode(replace(clear, xfer_len=16))
        elif tile.m_exact != 1:
            raise ValueError("Only one-row GPT-2 products are eligible")
        if (tile.M or tile.weight_int4 or op.flags or op.sreg or op.dst_off or
                (op.src1_buf, op.src2_buf, op.dst_buf) != (BUF_ABUF, BUF_WBUF, BUF_ACCUM)):
            raise ValueError("Unsupported active-row operation")
        result[i*8:i*8+8] = encode(replace(op, sreg=rows))
        marks += 1
    # 47 single-row products including 8 query-key scores. A packed
    # program instead sends 4 heads per score product in each layer.
    if (batch == 1 and (vectors not in (0, 8) or marks + vectors != 47)
            or batch > 1 and (vectors or marks != 2*batch)):
        raise ValueError("Unexpected number of eligible operations")
    return replace(program, instructions=bytes(result)), marks, rows
