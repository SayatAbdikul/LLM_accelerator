"""Read and write the decoder row instructions through the full RTL simulator."""
from dataclasses import replace

import numpy as np
import pytest

from taccel.isa import (
    ConfigTileInsn, LoadInsn, RmsNormInsn, RopeInsn, StoreInsn, SwiGluInsn, SyncInsn, encode,
)
from taccel.isa.instructions import VaddFp32Insn
from taccel.isa.opcodes import ABUF_SIZE, WBUF_SIZE, BUF_ABUF, BUF_WBUF, Opcode
from .test_vector_integration import BASE, run, runner


BASE_UNITS = BASE // 16
ROW = ConfigTileInsn(m_exact=1)
ROTATE = RopeInsn(src1_off=0, src2_off=0, dst_off=128)


@pytest.mark.rtl
@pytest.mark.parametrize("cls", [RmsNormInsn, RopeInsn, SwiGluInsn])
@pytest.mark.parametrize("width,interval", [(16, 4), (48, 2), (1024, 1)])
def test_decoder_row_dma_and_numerics(runner, tmp_path, cls, width, interval):
    units = width // 8
    rng = np.random.default_rng(55 + width)
    x = rng.normal(size=width).astype("<f2")
    y = rng.normal(size=width).astype("<f2")
    extra = b""
    if cls is SwiGluInsn:
        # Distinguish the hardware polynomial from host exp, then exercise
        # signed zero, sigmoid saturation and canonical NaN handling.
        x[:4] = [-1.0205078125, -100, 100, -np.inf]
        y[:4] = [-.7763671875, 1, 1, 1]
    elif cls is RmsNormInsn:
        if width == 1024:
            x[0], x[1:], y[:] = 8192, 1.015625, .546875
        extra = np.float32(1e-5).tobytes() + bytes([0xd6]) * 12

    # Use the final legal activation and parameter addresses. Surround the
    # destination with nonzero guards and read them back along with the result.
    first = ABUF_SIZE // 16 - units
    second = (first - units if cls is SwiGluInsn else
              WBUF_SIZE // 16 - units - int(cls is RmsNormInsn))
    insn = cls(src1_off=first, src2_off=second, dst_off=1)
    payload = x.tobytes() + y.tobytes() + extra
    guard = bytes([0xa5]) * 16
    output_slot = BASE_UNITS + len(payload) // 16
    data = payload + guard * (units + 2)
    ops = [
        LoadInsn(buf_id=BUF_ABUF, dram_off=output_slot, xfer_len=units+2),
        LoadInsn(buf_id=BUF_ABUF, sram_off=first, dram_off=BASE_UNITS, xfer_len=units),
        LoadInsn(buf_id=insn.src2_buf, sram_off=second,
                 dram_off=BASE_UNITS+units, xfer_len=units+len(extra)//16),
        replace(ROW, N=width//16 - 1),
        insn,
        ConfigTileInsn(M=1, N=2, K=3),  # must not change the active operation
        # Deliberately omit both fences. DMA must wait for the final write.
        StoreInsn(buf_id=BUF_ABUF, dram_off=output_slot, xfer_len=units+2),
        SyncInsn(resource_mask=5),
    ]
    stats, result = run(runner, tmp_path, ops, data, interval=interval)
    assert stats["busy_cycles"]["sfu"] > 0
    assert result[:len(payload)+16] == payload + guard
    assert result[-16:] == guard and result != data
    bits = np.frombuffer(result, "<u2", width, len(payload)+16)
    if cls is RmsNormInsn and width == 1024:
        assert bits[1] == 0x1872  # left-to-right sum, not a pairwise reduction
    elif cls is SwiGluInsn:
        assert bits[:4].tolist() == [0x32B8, 0x8000, 0x5640, 0x7E00]


@pytest.mark.rtl
def test_decoder_row_shares_slot_with_ordinary_sfu(runner, tmp_path):
    # cos=0, sin=1 produces [-x_hi, x_lo]. Follow with a regular VADD
    # then rotate again. None of these operations use a SYNC between them.
    x = np.arange(16, dtype="<f2")
    table = np.repeat(np.array([0, 1], dtype="<f2"), 8)
    data = x.tobytes() + table.tobytes() + bytes(32)
    ops = [
        LoadInsn(buf_id=BUF_ABUF, dram_off=BASE_UNITS, xfer_len=2),
        LoadInsn(buf_id=BUF_WBUF, dram_off=BASE_UNITS+2, xfer_len=2),
        ROW, RopeInsn(dst_off=2),
        VaddFp32Insn(src1_off=2, src2_off=0, dst_off=4, flags=1),
        RopeInsn(src1_off=4, dst_off=6),
        SyncInsn(resource_mask=4),
        StoreInsn(buf_id=BUF_ABUF, sram_off=6, dram_off=BASE_UNITS+4, xfer_len=2),
    ]
    stats, output = run(runner, tmp_path, ops, data)
    assert stats["sync_wait_cycles"]["sfu"] > 0
    expected = np.concatenate((-x[8:], x[:8])) - x
    np.testing.assert_array_equal(np.frombuffer(output[-32:], "<f2"), expected)


@pytest.mark.rtl
@pytest.mark.parametrize("config,mask,fault", [
    (None, 0, 4),
    (replace(ROW, M=1), 0, 6),
    (replace(ROW, N=64), 0, 6),
    (replace(ROW, K=1), 0, 6),
    (replace(ROW, m_exact=0), 0, 6),
    (replace(ROW, m_exact=2), 0, 6),
    (replace(ROW, weight_int4=True), 0, 6),
    (ROW, 1, 6),                  # flags=0
    (ROW, 1 << 39, 6),            # ABUF table
    (ROW, 1 << 21, 6),            # WBUF output
    (ROW, 2 << 39, 5),            # reserved second source
    (ROW, 3 << 21, 5),            # reserved destination
    (ROW, 2 << 1, 5),             # sreg=12 is outside this escape
    (ROW, 127 << 41, 6),          # source overlaps output by one word
    (ROW, 8191 << 41, 3),
    (ROW, 16383 << 23, 3),
    (ROW, (8191 ^ 128) << 5, 3),
    (ROW, 65535 << 41, 3),        # malformed offset must not wrap
])
def test_decoder_row_faults(runner, tmp_path, config, mask, fault):
    word = (int.from_bytes(encode(ROTATE), "big") ^ mask).to_bytes(8, "big")
    ops = [word] if config is None else [config, word]
    run(runner, tmp_path, ops, expected_fault=fault, fault_opcode=Opcode.GELU_FP32)


@pytest.mark.rtl
@pytest.mark.parametrize("eps", [0.0, -1.e-5, np.inf, np.nan])
def test_rmsnorm_rejects_invalid_epsilon(runner, tmp_path, eps):
    data = np.float32(eps).tobytes() + bytes(12)
    ops = [
        LoadInsn(buf_id=BUF_WBUF, sram_off=2, dram_off=BASE_UNITS, xfer_len=1),
        ROW, RmsNormInsn(dst_off=2),
    ]
    run(runner, tmp_path, ops, data, expected_fault=6, fault_opcode=Opcode.GELU_FP32)


@pytest.mark.rtl
@pytest.mark.parametrize("insn,code", [
    (RmsNormInsn(src2_off=16382, dst_off=2), 3),  # no room for epsilon
    (SwiGluInsn(src2_off=8191, dst_off=2), 3),
    (SwiGluInsn(src2_off=4, dst_off=3), 6),
])
def test_decoder_row_second_operand(runner, tmp_path, insn, code):
    run(runner, tmp_path, [ROW, insn], expected_fault=code, fault_opcode=Opcode.GELU_FP32)
