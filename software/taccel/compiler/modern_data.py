"""Pack small decoder weights and describe a resumable, byte-exact KV image."""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import struct

import numpy as np

from ..assembler.assembler import ProgramBinary
from ..isa.opcodes import WBUF_SIZE
from .frontend.modern import ModernModel
from .kv_cache import KVCacheLayout
from .tiler import TILE, pad_dim


@dataclass(frozen=True)
class ModernCache:
    """All streams advance together. The digest binds the cache to the packed model."""
    model_id: str
    batch: int
    length: int
    data: bytes


@dataclass(frozen=True)
class ModernProgram:
    binary: ProgramBinary
    model_id: str
    layout: KVCacheLayout
    logits_offset: int
    vocab_size: int
    start: int
    steps: int
    vector_ops: int

    @property
    def cache_offset(self) -> int:
        return len(self.binary.data) - self.layout.kv_cache_size

    def outputs(self, data: bytes) -> tuple[np.ndarray, ModernCache]:
        """Read a runner's complete data-section dump. Reject writes outside live ranges."""
        if len(data) != len(self.binary.data):
            raise ValueError("Incomplete decoder memory dump")
        if data[:self.logits_offset] != self.binary.data[:self.logits_offset]:
            raise ValueError("Read-only decoder data changed")
        batch = self.layout.n_streams
        logits = np.frombuffer(data, "<f2", offset=self.logits_offset,
                               count=batch * self.steps * pad_dim(self.vocab_size))
        logits = logits.reshape(batch, self.steps, -1)[:, :, :self.vocab_size].copy()
        if not np.isfinite(logits).all():
            raise ValueError("Nonfinite logits")
        end = self.start + self.steps
        cache = bytes(data[self.cache_offset:])
        before = memoryview(self.binary.data)[self.cache_offset:]
        for entry in self.layout.entries:
            base = entry.byte_offset
            if (before[base:base + self.start*self.layout.d_head] !=
                    cache[base:base + self.start*self.layout.d_head] or
                    before[base + end*self.layout.d_head:base + entry.span_bytes] !=
                    cache[base + end*self.layout.d_head:base + entry.span_bytes]):
                raise ValueError("A cache write crossed the current token range")
        return logits, ModernCache(self.model_id, batch, end, cache)


@dataclass(frozen=True)
class LinearBlock:
    matrix: int
    metadata: int
    inputs: int
    outputs: int


class PackedDecoder:
    """Materialize one copy of each constant. All addresses here are byte offsets."""

    def __init__(self, model: ModernModel, capacity: int, kv_scale: float):
        c = model.config
        self.config = c
        self.capacity = capacity
        self.data = bytearray()
        self.norms: dict[str, int] = {}
        self.matrices: dict[str, list[LinearBlock]] = {}
        if not np.isfinite(kv_scale) or not 1/65504 <= kv_scale <= 65504:
            raise ValueError("KV scale and its inverse must fit in FP16")
        self.inverse = int(np.float16(1 / kv_scale).view(np.uint16))
        self.embedding = self.half(model.weights["model.embed_tokens.weight"])
        # The two halves share each frequency. Coefficients are constant per position.
        index = np.arange(0, c.d_head, 2, dtype=np.float32)
        omega = 1.0 / (np.float32(c.rope_theta) ** (index / c.d_head))
        angles = np.arange(capacity, dtype=np.float32)[:, None] * omega
        self.rope = self.half(np.concatenate([np.cos(angles), np.sin(angles)], axis=1))
        self.qk = {n: self.scalars(n, kv_scale / np.sqrt(c.d_head))
                   for n in range(TILE, pad_dim(capacity) + 1, TILE)}
        self.av = self.scalars(c.d_head, kv_scale)

        for name in sorted(model.weights):
            if name == "model.embed_tokens.weight" or not name.endswith(".weight"):
                continue
            prefix = name.removesuffix(".weight")
            if prefix.endswith("norm"):
                self.norms[prefix] = self.half(model.weights[name])
                self.append(struct.pack("<f12x", c.norm_epsilon))
            else:
                self.matrices[prefix] = self.linear(model.weights[name],
                                                    model.weights.get(prefix + ".bias"))
        identity = sha256(repr((c, capacity, self.inverse)).encode())
        identity.update(self.data)
        self.model_id = identity.hexdigest()

    def append(self, blob: bytes) -> int:
        if len(blob) % TILE:
            raise ValueError("Constant data must be 16-byte aligned")
        addr = len(self.data)
        self.data.extend(blob)
        return addr

    def half(self, values: np.ndarray) -> int:
        with np.errstate(over="raise", invalid="raise"):
            value = values.astype("<f2")
        if not np.isfinite(value).all():
            raise ValueError("A decoder constant is outside the FP16 range")
        return self.append(value.tobytes())

    def scalars(self, n: int, scale: float) -> int:
        # Scaled dequantization reads a per-channel scale and an additive bias.
        return self.half(np.concatenate([np.full(n, scale), np.zeros(n)]))

    def linear(self, weight: np.ndarray, bias: np.ndarray | None) -> list[LinearBlock]:
        """Use per-output-channel INT8 weights, ordered [input, output] in SRAM."""
        outputs, inputs = weight.shape
        size = min(1024, WBUF_SIZE // inputs // TILE * TILE)
        blocks = []
        for first in range(0, outputs, size):
            original = weight[first:first + size]
            n = pad_dim(len(original))
            w = np.zeros((n, inputs), dtype=np.float32)
            w[:len(original)] = original
            scale = np.max(np.abs(w), axis=1) / 127
            scale[scale == 0] = 1
            q = np.clip(np.rint(w / scale[:, None]), -127, 127).astype(np.int8)
            b = np.zeros(n, dtype=np.float32)
            if bias is not None:
                b[:len(original)] = bias[first:first + size]
            blocks.append(LinearBlock(self.append(q.T.tobytes()),
                                      self.half(np.concatenate([scale, b])), inputs, n))
        return blocks
