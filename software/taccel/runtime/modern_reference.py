"""Independent dense FP32 reference for grouped-query Llama and Qwen2.

Recompute every position at once. This path uses no compiler instructions,
quantization, cache addresses, or simulator arithmetic.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from ..compiler.frontend.modern import ModernModel


def reference_logits(model: ModernModel, tokens) -> np.ndarray:
    """Return all logits for a dense unpadded [batch, sequence] token array."""
    c, w = model.config, model.weights
    ids = np.asarray(tokens)
    if (ids.ndim != 2 or not ids.size or ids.shape[1] > c.max_seq_len
            or ids.dtype.kind not in "iu" or ids.min() < 0 or ids.max() >= c.vocab_size):
        raise ValueError("Expected nonempty [batch, sequence] token IDs within model bounds")
    batch, length = ids.shape
    width = c.d_head
    frequencies = np.float32(c.rope_theta) ** (-np.arange(0, width, 2, dtype=np.float32) / width)
    phases = np.arange(length, dtype=np.float32)[:, None] * frequencies
    cos, sin = np.cos(phases), np.sin(phases)
    causal = np.triu(np.ones((length, length), dtype=bool), 1)

    def rotate(x):
        left, right = np.split(x, 2, axis=-1)
        return np.concatenate((left * cos - right * sin, left * sin + right * cos), axis=-1)

    def norm(x, name):
        rms = np.sqrt((x * x).mean(axis=-1, keepdims=True) + np.float32(c.norm_epsilon))
        return (x / rms) * w[f"{name}.weight"]

    def linear(x, name):
        output = x @ w[f"{name}.weight"].T
        if f"{name}.bias" in w:
            output += w[f"{name}.bias"]
        return output

    x = w["model.embed_tokens.weight"][ids]
    for layer in range(c.n_layer):
        p = f"model.layers.{layer}"
        z = norm(x, f"{p}.input_layernorm")
        q, k, v = (
            linear(z, f"{p}.self_attn.{key}_proj").reshape(batch, length, -1, width).swapaxes(1, 2)
            for key in ("q", "k", "v")
        )
        # Each query group shares its key and value tensors through broadcasting.
        groups = c.n_head // c.n_kv_head
        q = rotate(q).reshape(batch, c.n_kv_head, groups, length, width)
        k = rotate(k)[:, :, None]
        scores = (q @ k.swapaxes(-1, -2)) * np.float32(width ** -0.5)
        scores[..., causal] = -np.inf
        exp = np.exp(scores - scores.max(axis=-1, keepdims=True))
        attention = (exp / exp.sum(axis=-1, keepdims=True)) @ v[:, :, None]
        flat = attention.transpose(0, 3, 1, 2, 4).reshape(batch, length, c.d_model)
        x = x + linear(flat, f"{p}.self_attn.o_proj")
        z = norm(x, f"{p}.post_attention_layernorm")
        gate = linear(z, f"{p}.mlp.gate_proj")
        silu = gate * np.exp(-np.logaddexp(0.0, -gate))
        x = x + linear(silu * linear(z, f"{p}.mlp.up_proj"), f"{p}.mlp.down_proj")
    return linear(norm(x, "model.norm"), "lm_head")
