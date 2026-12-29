"""Load dense Llama and Qwen2 decoders from a local configuration and state dict.

Keep the Hugging Face parameter names and [output, input] matrix order. The
frontend only needs NumPy. A caller can also pass a Transformers configuration
and a PyTorch state dict directly. No model or tokenizer is downloaded.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from numbers import Integral, Real

import numpy as np


def _positive_int(name: str, value) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


@dataclass(frozen=True)
class ModernConfig:
    family: str
    n_layer: int
    n_head: int
    n_kv_head: int
    d_head: int
    d_model: int
    mlp_dim: int
    vocab_size: int
    max_seq_len: int
    norm_epsilon: float
    rope_theta: float
    tie_word_embeddings: bool

    def __post_init__(self):
        if self.family not in ("llama", "qwen2"):
            raise ValueError("Only llama and qwen2 model types are supported")
        for name in ("n_layer", "n_head", "n_kv_head", "d_head", "d_model",
                     "mlp_dim", "vocab_size", "max_seq_len"):
            _positive_int(name, getattr(self, name))
        if self.n_head % self.n_kv_head:
            raise ValueError("n_head must be divisible by n_kv_head")
        if self.d_model != self.n_head * self.d_head:
            raise ValueError("hidden_size must equal num_attention_heads * head_dim")
        if self.d_head % 16 or self.mlp_dim % 16:
            raise ValueError("head_dim and intermediate_size must be multiples of 16")
        if not isinstance(self.tie_word_embeddings, bool):
            raise ValueError("tie_word_embeddings must be a boolean")
        for name in ("norm_epsilon", "rope_theta"):
            v = getattr(self, name)
            if (isinstance(v, bool) or not isinstance(v, Real)
                    or not np.finfo(np.float32).tiny <= v <= np.finfo(np.float32).max):
                raise ValueError(f"{name} must be positive and representable in FP32")

    def kv_head(self, query_head: int) -> int:
        """Return the shared cache head for a zero-based query head."""
        if (isinstance(query_head, bool) or not isinstance(query_head, Integral)
                or not 0 <= query_head < self.n_head):
            raise ValueError("query_head outside the configured attention heads")
        return int(query_head) // (self.n_head // self.n_kv_head)

    @classmethod
    def from_hf(cls, config) -> ModernConfig:
        raw = config if isinstance(config, Mapping) else config.to_dict()
        layers = _positive_int("num_hidden_layers", raw.get("num_hidden_layers"))
        heads = _positive_int("num_attention_heads", raw.get("num_attention_heads"))
        width = _positive_int("hidden_size", raw.get("hidden_size"))
        kv = raw.get("num_key_value_heads")
        dim = raw.get("head_dim")
        if raw.get("hidden_act", "silu") != "silu":
            raise ValueError("Gated MLP requires hidden_act='silu'")
        if raw.get("mlp_bias") or raw.get("attention_bias", False) and raw.get("model_type") == "llama":
            raise ValueError("Unsupported projection bias configuration")
        if raw.get("model_type") == "qwen2" and raw.get("attention_bias", True) is not True:
            raise ValueError("Qwen2 requires biased query, key and value projections")
        kinds = raw.get("layer_types")
        if raw.get("use_sliding_window") or (
                kinds is not None and (len(kinds) != layers or any(k != "full_attention" for k in kinds))):
            raise ValueError("Only full causal attention is supported")

        # Transformers 5 stores the base in rope_parameters. Older configurations
        # place it at the top level and provide an optional rope_scaling dict.
        theta = raw.get("rope_theta")
        for field in ("rope_parameters", "rope_scaling"):
            params = raw.get(field)
            if params is None:
                continue
            if (not isinstance(params, Mapping)
                    or set(params) - {"type", "rope_type", "rope_theta"}
                    or params.get("type", "default") != "default"
                    or params.get("rope_type", "default") != "default"):
                raise ValueError("Only default full-width RoPE is supported")
            if "rope_theta" in params:
                if theta is not None and theta != params["rope_theta"]:
                    raise ValueError("Conflicting values for rope_theta")
                theta = params["rope_theta"]
        if raw.get("partial_rotary_factor", 1.0) != 1.0 or raw.get("rope_interleaved"):
            raise ValueError("Only full-width split-half RoPE is supported")
        return cls(
            family=raw.get("model_type"), n_layer=layers, n_head=heads,
            n_kv_head=heads if kv is None else kv,
            d_head=width // heads if dim is None else dim, d_model=width,
            mlp_dim=raw.get("intermediate_size"), vocab_size=raw.get("vocab_size"),
            max_seq_len=raw.get("max_position_embeddings"),
            norm_epsilon=raw.get("rms_norm_eps", 1e-6),
            rope_theta=10000.0 if theta is None else theta,
            tie_word_embeddings=raw.get("tie_word_embeddings", False),
        )


def _shapes(c: ModernConfig) -> dict[str, tuple[int, ...]]:
    d, f, kv = c.d_model, c.mlp_dim, c.n_kv_head * c.d_head
    shapes = {
        "model.embed_tokens.weight": (c.vocab_size, d),
        "model.norm.weight": (d,),
        "lm_head.weight": (c.vocab_size, d),
    }
    for layer in range(c.n_layer):
        p = f"model.layers.{layer}"
        shapes[f"{p}.input_layernorm.weight"] = (d,)
        shapes[f"{p}.post_attention_layernorm.weight"] = (d,)
        for projection, width in (("q", d), ("k", kv), ("v", kv)):
            base = f"{p}.self_attn.{projection}_proj"
            shapes[f"{base}.weight"] = (width, d)
            if c.family == "qwen2":
                shapes[f"{base}.bias"] = (width,)
        shapes[f"{p}.self_attn.o_proj.weight"] = (d, d)
        shapes[f"{p}.mlp.gate_proj.weight"] = (f, d)
        shapes[f"{p}.mlp.up_proj.weight"] = (f, d)
        shapes[f"{p}.mlp.down_proj.weight"] = (d, f)
    return shapes


def _array(name: str, value, shape: tuple[int, ...]) -> np.ndarray:
    if hasattr(value, "detach"):
        if not value.is_floating_point():
            raise ValueError(f"{name} must be floating point")
        # NumPy cannot convert bfloat16 tensors directly.
        value = value.detach().cpu().float().numpy()
    a = np.asarray(value)
    if a.shape != shape:
        raise ValueError(f"{name} has shape {a.shape}, expected {shape}")
    if a.dtype.kind != "f":
        raise ValueError(f"{name} must be floating point")
    result = np.ascontiguousarray(a, dtype=np.float32)
    if not np.isfinite(result).all():
        raise ValueError(f"{name} contains nonfinite values")
    return result


@dataclass(frozen=True)
class ModernModel:
    config: ModernConfig
    weights: dict[str, np.ndarray]


def load_modern_model(config, state_dict: Mapping) -> ModernModel:
    """Validate a complete causal language model, including embedding ties."""
    c = config if isinstance(config, ModernConfig) else ModernConfig.from_hf(config)
    shapes = _shapes(c)
    extra = state_dict.keys() - shapes.keys()
    if extra:
        raise ValueError(f"Unexpected weight {sorted(extra)[0]}")
    weights = {}
    for name, shape in shapes.items():
        if name not in state_dict:
            if c.tie_word_embeddings and name == "lm_head.weight":
                continue
            raise ValueError(f"Missing weight {name}")
        weights[name] = _array(name, state_dict[name], shape)
    if c.tie_word_embeddings:
        embed = weights["model.embed_tokens.weight"]
        if "lm_head.weight" in weights and not np.array_equal(weights["lm_head.weight"], embed):
            raise ValueError("Tied lm_head.weight differs from token embeddings")
        weights["lm_head.weight"] = embed
    return ModernModel(c, weights)


def tiny_modern_model(family: str, *, seed: int = 63) -> ModernModel:
    """Generate two grouped-query decoder layers with nonzero parameters."""
    qwen = family == "qwen2"
    c = ModernConfig(
        family=family, n_layer=2, n_head=4, n_kv_head=2, d_head=16, d_model=64,
        mlp_dim=128, vocab_size=256, max_seq_len=64, norm_epsilon=1e-6 if qwen else 1e-5,
        rope_theta=1e6 if qwen else 1e4, tie_word_embeddings=qwen,
    )
    rng = np.random.default_rng(seed)
    tensors = {}
    for name, shape in _shapes(c).items():
        if name == "lm_head.weight" and c.tie_word_embeddings:
            continue
        if name.endswith("norm.weight"):
            mean, std = 1.0, .03
        else:
            mean, std = 0.0, .02 if name.endswith(".bias") else .04
        tensors[name] = rng.normal(mean, std, shape).astype(np.float32)
    return load_modern_model(c, tensors)
