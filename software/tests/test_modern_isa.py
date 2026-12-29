"""Decoder row instructions, layout, numerical order and fault atomicity."""
from dataclasses import replace

import numpy as np
import pytest

from taccel.assembler import Assembler, Disassembler, ProgramBinary
from taccel.golden_model.memory import SRAMAccessError
from taccel.golden_model.simulator import ConfigError, Simulator
from taccel.isa import ConfigTileInsn, HaltInsn, RmsNormInsn, RopeInsn, SwiGluInsn, decode, encode
from taccel.isa.instructions import GeluFp32Insn
from taccel.isa.opcodes import ABUF_SIZE, WBUF_SIZE, BUF_ABUF, BUF_WBUF


ROW = ConfigTileInsn(m_exact=1)
OPS = (RmsNormInsn, RopeInsn, SwiGluInsn)


def _sim(*instructions):
    code = b"".join(encode(i) for i in (*instructions, HaltInsn()))
    sim = Simulator()
    sim.load_program(ProgramBinary(instructions=code, insn_count=len(code) // 8))
    sim.state.abuf[:] = b"\xa5" * ABUF_SIZE
    sim.state.wbuf[:] = b"\x5a" * WBUF_SIZE
    return sim


@pytest.mark.parametrize("cls,selector,second", [
    (RmsNormInsn, 13, BUF_WBUF), (RopeInsn, 14, BUF_WBUF), (SwiGluInsn, 15, BUF_ABUF),
])
def test_row_escape_is_distinct_from_ordinary_gelu(cls, selector, second):
    special = cls(src1_off=4, src2_off=8, dst_off=12)
    bits = ((0x1B << 59) | (4 << 41) | (second << 39) | (8 << 23)
            | (12 << 5) | (selector << 1) | 1)
    raw = (bits | (3 << 57)).to_bytes(8, "big")
    assert encode(special) == raw and decode(raw) == special
    ordinary = GeluFp32Insn(src1_off=4, src2_buf=second, src2_off=8,
                            dst_off=12, flags=1, sreg=selector)
    assert encode(ordinary) == bits.to_bytes(8, "big")
    assert decode(encode(ordinary)) == ordinary
    for mask in (1, 1 << 39, 1 << 21, 3 << 21, 1 << 59):
        with pytest.raises(ValueError):
            decode((int.from_bytes(raw, "big") ^ mask).to_bytes(8, "big"))
    with pytest.raises(ValueError):
        replace(special, sreg=12)
    with pytest.raises(ValueError):
        replace(special, src1_buf=BUF_WBUF)


def test_unknown_reserved_selector():
    raw = int.from_bytes(encode(RmsNormInsn()), "big") ^ (1 << 1)
    with pytest.raises(ValueError):
        decode(raw.to_bytes(8, "big"))


def test_assembler_round_trip():
    src = """CONFIG_TILE M=1, N=4, K=1, m_exact=1
RMSNORM ABUF[0], WBUF[0x10], ABUF[8]
ROPE ABUF[8], WBUF[0], ABUF[16]
SWIGLU ABUF[16], ABUF[24], ABUF[32]
SYNC 0b100
HALT"""
    program = Assembler().assemble(src)
    assert [type(decode(program.get_instruction_bytes(i))) for i in (1, 2, 3)] == list(OPS)
    text = Disassembler().disassemble(program)
    assembly = "\n".join(line.split("] ", 1)[1] for line in text.splitlines())
    assert Assembler().assemble(assembly).instructions == program.instructions
    for bad in ("ROPE ABUF[0], WBUF[0]", "RMSNORM ABUF[1], WBUF[0], ABUF[3], S0"):
        with pytest.raises(SyntaxError):
            Assembler().assemble(bad)


@pytest.mark.parametrize("cls", OPS)
@pytest.mark.parametrize("width", [16, 48, 1024])
def test_exact_writes_at_sram_limit(cls, width):
    units = width // 8
    end = ABUF_SIZE // 16
    second = (end - 2 * units if cls is SwiGluInsn else
              WBUF_SIZE // 16 - units - int(cls is RmsNormInsn))
    insn = cls(src1_off=0, src2_off=second, dst_off=end - units)
    sim = _sim(replace(ROW, N=width // 16 - 1), insn)
    st = sim.state
    x = np.resize(np.array([-4, -1, 0, 1, .25, 2, 3, .625], dtype="<f2"), width)
    b = np.resize(np.array([.5, -.25, .625, 1.125], dtype="<f2"), width)
    st.abuf[:x.nbytes] = x.tobytes()
    params = st.get_buffer(insn.src2_buf)
    params[second * 16:(second + units) * 16] = b.tobytes()
    x, b = x.astype(np.float64), b.astype(np.float64)
    if cls is RmsNormInsn:
        st.wbuf[-16:-12] = np.float32(.03125).tobytes()
        expected = x * b / np.sqrt(np.mean(x ** 2) + .03125)
    elif cls is RopeInsn:
        c, s = np.split(b, 2)
        rotated = np.concatenate((-x[width // 2:], x[:width // 2]))
        expected = x * np.tile(c, 2) + rotated * np.tile(s, 2)
    else:
        expected = (x / (1 + np.exp(-x))) * b
    before = bytes(st.abuf)
    weights = bytes(st.wbuf)
    sim.run()
    assert st.abuf == before[:-2 * width] + expected.astype("<f2").tobytes()
    assert st.wbuf == weights


def test_rmsnorm_serial_order_and_gating_polynomial():
    # Pairwise summation would retain small squares lost after 8192**2.
    sim = _sim(replace(ROW, N=63), RmsNormInsn(dst_off=128))
    x = np.full(1024, 1.015625, dtype="<f2")
    x[0] = 8192
    sim.state.abuf[:2048] = x.tobytes()
    sim.state.wbuf[:2048] = np.full(1024, .546875, dtype="<f2").tobytes()
    sim.state.wbuf[2048:2052] = np.float32(1e-5).tobytes()
    sim.run()
    assert int.from_bytes(sim.state.abuf[2050:2052], "little") == 0x1872

    # The hardware exponential rounds across an FP16 midpoint in lane 0.
    # The next lanes check signed zero, saturated sigmoid and canonical NaN.
    sim = _sim(ROW, SwiGluInsn(src2_off=2, dst_off=4))
    sim.state.abuf[:8] = np.array([-1.0205078125, -100, 100, -np.inf], dtype="<f2").tobytes()
    sim.state.abuf[32:40] = np.array([-.7763671875, 1, 1, 1], dtype="<f2").tobytes()
    sim.run()
    assert np.frombuffer(sim.state.abuf[64:72], "<u2").tolist() == [0x32B8, 0x8000, 0x5640, 0x7E00]


def _check_fault(sim, exc=ConfigError):
    before = bytes(sim.state.abuf)
    with pytest.raises(exc):
        sim.run()
    assert sim.state.abuf == before
    assert sim.state.cycle_count == 0


@pytest.mark.parametrize("config", [
    None, replace(ROW, M=1), replace(ROW, N=64), replace(ROW, K=1),
    replace(ROW, m_exact=0), replace(ROW, m_exact=2), replace(ROW, weight_int4=True),
])
def test_reject_invalid_shapes(config):
    insn = RopeInsn(dst_off=512)
    _check_fault(_sim(insn) if config is None else _sim(config, insn))


@pytest.mark.parametrize("insn", [
    RmsNormInsn(src1_off=8191, dst_off=16),
    RmsNormInsn(src2_off=16382, dst_off=16),  # gamma fits but epsilon does not
    RopeInsn(src2_off=16383, dst_off=16),
    SwiGluInsn(src2_off=8191, dst_off=16),
    SwiGluInsn(dst_off=8191),
])
def test_reject_full_span_overflow(insn):
    _check_fault(_sim(ROW, insn), SRAMAccessError)


@pytest.mark.parametrize("insn", [
    RopeInsn(dst_off=1), RmsNormInsn(src1_off=1), SwiGluInsn(src2_off=5, dst_off=4),
])
def test_reject_overlapping_output(insn):
    _check_fault(_sim(ROW, insn))


@pytest.mark.parametrize("eps", [0., -0., -1.e-5, np.inf, np.nan])
def test_reject_bad_epsilon(eps):
    sim = _sim(ROW, RmsNormInsn(dst_off=2))
    sim.state.wbuf[32:36] = np.float32(eps).tobytes()
    _check_fault(sim)
