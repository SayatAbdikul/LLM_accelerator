"""Independent arithmetic check for the synthesizable single-row softmax.

The project-wide Simulator is unchanged. This companion keeps its decoding,
validation and all other operations. It supports only the finite single-row
causal inputs emitted by the small grouped-query decoder.
"""
import numpy as np

from taccel.golden_model import memory
from taccel.golden_model.simulator import Simulator
from taccel.isa.opcodes import BUF_ABUF


def physical_exp(x):
    """Evaluate fp32_exp_p18.sv stages on finite max-subtracted scores."""
    x = np.asarray(x, dtype=np.float32)
    if not np.all(np.isfinite(x)) or np.any(x > 0):
        raise ValueError("Expected finite nonpositive differences")
    # Below -104 the scaled result rounds to zero. Keep k in range.
    x = np.maximum(x, np.float32(-104))
    k = np.rint(x * np.float32(1.4426950408889634))
    r = (x - k * np.float32(0.693145751953125)) - k * np.float32(1.4286068203094172e-6)
    p = np.float32(1 / 720)
    for divisor in (120, 24, 6, 2, 1, 1):
        # Distinct multiply and add roundings match the separate FP32 stages.
        p = p * r + np.float32(1 / divisor)
    # The RTL shifts the significand without rounding a subnormal result.
    bits = p.view(np.uint32)
    exponent = ((bits >> 23) & 255).astype(np.int32) + k.astype(np.int32)
    mantissa = bits & 0x7fffff
    shifted = (mantissa | 0x800000) >> np.clip(1 - exponent, 0, 23).astype(np.uint32)
    scaled = (exponent.astype(np.uint32) << 23) | mantissa
    out = np.where(exponent <= -22, 0, np.where(exponent <= 0, shifted, scaled))
    return out.astype(np.uint32).view(np.float32)


def normalize(row, visible):
    if not 0 < visible <= len(row):
        raise ValueError("Causal mask outside this row")
    values = np.asarray(row[:visible], dtype=np.float32)
    numerator = physical_exp(values - values.max())
    # The RTL accumulates positive terms one at a time in column order.
    denominator = np.add.accumulate(numerator, dtype=np.float32)[-1]
    result = np.zeros(len(row), dtype=np.float32)
    result[:visible] = numerator / denominator
    return result


class RowReference(Simulator):
    def _exec_masked_softmax_fp32(self, insn):
        s = self.state
        m, n, _, _, rows = s.tile_config
        if (m != 0 or rows != 1 or s.attn_context["mode"] != 1
                or insn.src1_buf != BUF_ABUF or insn.dst_buf != BUF_ABUF):
            raise ValueError("Expected one ABUF row and causal mode 1")
        width = 16 * (n + 1)
        self._validate_attn_context_for_key_cols(width)
        visible = min(s.attn_context["query_row_base"] + 1, s.attn_context["valid_kv_len"])
        scores = memory.read_fp16_tile(s, BUF_ABUF, insn.src1_off, 1, width)
        memory.write_fp16_tile(s, BUF_ABUF, insn.dst_off, normalize(scores[0], visible)[None, :])
        s.cycle_count += width


def evaluate(program):
    sim = RowReference()
    sim.load_program(program.binary)
    sim.run()
    if not sim.state.halted:
        raise ValueError("Row reference did not halt")
    start = program.binary.data_base
    return bytes(sim.state.dram[start:start + len(program.binary.data)])


def differences(program, stock, companion):
    """Report independent reference differences even when hardware agrees."""
    a, cache_a = program.outputs(stock)
    b, cache_b = program.outputs(companion)
    return {
        "reference_bytes_different": sum(x != y for x, y in zip(stock, companion)) if stock != companion else 0,
        "reference_kv_bytes_different": sum(x != y for x, y in zip(cache_a.data, cache_b.data))
        if cache_a.data != cache_b.data else 0,
        "reference_logit_words_different": int(np.count_nonzero(a.view("<u2") != b.view("<u2"))),
        "reference_top1_different": int(np.count_nonzero(a.argmax(axis=-1) != b.argmax(axis=-1))),
        "reference_max_logit_delta": float(np.max(np.abs(a.astype(np.float32) - b.astype(np.float32)))),
    }
