"""Single-row decoder SFU instructions with FP16 storage and FP32 arithmetic."""
import numpy as np

from ..isa.instructions import DecoderRowInsn, RmsNormInsn, RopeInsn
from ..isa.opcodes import BUF_ABUF
from . import memory
from .state import MachineState


def _sigmoid(gate: np.ndarray) -> np.ndarray:
    """Reproduce 1/(1+exp(-gate)) using the RTL fp32_exp_p18 polynomial."""
    # For x <= -18, adding exp(x) to one rounds to one. Above 89,
    # exp(x) overflows FP32. Clipping here keeps the exponent cast in range.
    x = np.clip(-gate, np.float32(-18), np.float32(89))
    k = np.rint(x * np.float32(1.4426950408889634))
    # Cody-Waite decomposition of ln(2), matching the two hardware constants.
    r = (x - k * np.float32(0.693145751953125)) - k * np.float32(1.4286068203094172e-6)
    p = np.float32(1 / 720)
    for denominator in (120, 24, 6, 2, 1, 1):
        p = p * r + np.float32(1 / denominator)
    exp = np.ldexp(p, k.astype(np.int32))
    return np.float32(1) / (np.float32(1) + exp)


def execute_decoder_row(state: MachineState, insn: DecoderRowInsn) -> None:
    from .simulator import ConfigError

    config = state.tile_config
    if config is None:
        raise ConfigError("CONFIG_TILE not set")
    if (len(config) != 5 or config[0] != 0 or not 0 <= config[1] < 64
            or config[2:] != (0, False, 1)):
        raise ConfigError(f"{insn.mnemonic} requires one FP16 row of 16..1024 elements")
    width = 16 * (config[1] + 1)
    units = width // 8
    rms = isinstance(insn, RmsNormInsn)
    if (abs(insn.dst_off - insn.src1_off) < units
            or (insn.src2_buf == BUF_ABUF and abs(insn.dst_off - insn.src2_off) < units)):
        raise ConfigError(f"{insn.mnemonic} destination overlaps a source")
    memory._check_sram_bounds(BUF_ABUF, insn.src1_off, units)
    memory._check_sram_bounds(insn.src2_buf, insn.src2_off, units + int(rms))
    memory._check_sram_bounds(BUF_ABUF, insn.dst_off, units)

    x = memory.read_fp16_vector(state, BUF_ABUF, insn.src1_off, width)
    b = memory.read_fp16_vector(state, insn.src2_buf, insn.src2_off, width)
    # Infinity and canonical NaN are explicit SFU outputs. In particular
    # the exponential can overflow for large negative, finite gate values.
    with np.errstate(invalid="ignore", over="ignore", under="ignore"):
        if rms:
            eps_offset = (insn.src2_off + units) * memory.UNIT
            eps = np.frombuffer(state.wbuf, dtype="<f4", count=1, offset=eps_offset)[0]
            if not np.isfinite(eps) or eps <= 0:
                raise ConfigError("RMSNORM requires a finite positive epsilon")
            # Each square is added to the previous sum in lane order.
            squares = np.add.accumulate(x * x, dtype=np.float32)[-1]
            inv = np.float32(1) / np.sqrt(squares / np.float32(width) + eps)
            result = (x * inv) * b
        elif isinstance(insn, RopeInsn):
            lo, hi = np.split(x, 2)
            cos, sin = np.split(b, 2)
            result = np.concatenate((lo * cos - hi * sin, hi * cos + lo * sin))
        else:
            result = (x * _sigmoid(x)) * b
        result[np.isnan(result)] = np.float32(np.nan)
        memory.write_fp16_vector(state, BUF_ABUF, insn.dst_off, result)
    # Same functional work unit as the other SFU operations in this model.
    state.cycle_count += width
