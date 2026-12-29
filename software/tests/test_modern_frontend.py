"""Offline checks for Llama and Qwen2 checkpoint conversion and FP32 parity."""
from dataclasses import replace

import numpy as np
import pytest

from taccel.compiler.frontend import load_frontend
from taccel.compiler.frontend.modern import ModernConfig, load_modern_model, tiny_modern_model
from taccel.runtime.modern_reference import reference_logits


def _hf_fields(c):
    return dict(
        model_type=c.family, num_hidden_layers=c.n_layer, num_attention_heads=c.n_head,
        num_key_value_heads=c.n_kv_head, head_dim=c.d_head, hidden_size=c.d_model,
        intermediate_size=c.mlp_dim, vocab_size=c.vocab_size, max_position_embeddings=c.max_seq_len,
        rms_norm_eps=c.norm_epsilon, rope_theta=c.rope_theta, hidden_act="silu",
        tie_word_embeddings=c.tie_word_embeddings,
    )


@pytest.mark.parametrize("family", ["llama", "qwen2"])
def test_dense_reference_matches_transformers_and_cached_steps(family):
    torch = pytest.importorskip("torch")
    hf = pytest.importorskip("transformers")
    cfg_class, lm_class = ((hf.LlamaConfig, hf.LlamaForCausalLM) if family == "llama"
                           else (hf.Qwen2Config, hf.Qwen2ForCausalLM))
    tiny = tiny_modern_model(family)
    fields = _hf_fields(tiny.config)
    fields.pop("model_type")
    config = cfg_class(**fields)
    config._attn_implementation = "eager"
    net = lm_class(config).eval()
    net.load_state_dict({k: torch.from_numpy(v) for k, v in tiny.weights.items()}, strict=True)
    loaded = load_frontend(family, net.config, net.state_dict())
    assert loaded.config == tiny.config
    ids = np.random.default_rng(41).integers(0, 256, (2, 19))
    actual = reference_logits(loaded, ids)
    assert actual.dtype == np.float32
    with torch.inference_mode():
        tokens = torch.from_numpy(ids)
        full = net(input_ids=tokens, use_cache=False).logits.numpy()
        np.testing.assert_allclose(actual, full, rtol=1e-5, atol=2e-6)
        out = net(input_ids=tokens[:, :17], use_cache=True)
        for pos in (17, 18):
            out = net(input_ids=tokens[:, pos:pos+1], past_key_values=out.past_key_values,
                      use_cache=True)
            np.testing.assert_allclose(actual[:, pos], out.logits[:, -1].numpy(), rtol=1e-5, atol=2e-6)


@pytest.mark.parametrize("family", ["llama", "qwen2"])
def test_tiny_fixture_gqa_bias_ties_and_causality(family):
    tiny = tiny_modern_model(family)
    c, w = tiny.config, tiny.weights
    assert load_frontend(family, c, w).config == c
    with pytest.raises(ValueError, match="configuration"):
        load_frontend("llama" if family == "qwen2" else "qwen2", c, w)
    assert [c.kv_head(i) for i in range(4)] == [0, 0, 1, 1]
    with pytest.raises(ValueError, match="query_head"):
        c.kv_head(4)
    bias = [t for name, t in w.items() if name.endswith(".bias")]
    assert len(bias) == (6 if family == "qwen2" else 0)
    assert all(np.any(t) for t in bias)
    assert (w["lm_head.weight"] is w["model.embed_tokens.weight"]) == (family == "qwen2")
    first = reference_logits(tiny, [[0, 1, 2, 3, 4]])
    second = reference_logits(tiny, [[0, 1, 2, 7, 3]])
    np.testing.assert_array_equal(first[:, :3], second[:, :3])
    assert np.any(first[:, 3:] != second[:, 3:])


def test_plain_rope_keys_and_head_shapes():
    config = tiny_modern_model("qwen2").config
    raw = _hf_fields(config)
    raw["rope_parameters"] = {"rope_type": "default", "rope_theta": raw.pop("rope_theta")}
    raw.pop("head_dim")
    assert ModernConfig.from_hf(raw) == config
    one = replace(config, n_kv_head=1)
    all_heads = replace(config, n_kv_head=4)
    assert [one.kv_head(i) for i in range(4)] == [0, 0, 0, 0]
    assert [all_heads.kv_head(i) for i in range(4)] == [0, 1, 2, 3]


@pytest.mark.parametrize("override", [
    {"model_type": "qwen2_moe"}, {"num_key_value_heads": 3}, {"num_attention_heads": 0},
    {"head_dim": 32}, {"hidden_size": 48, "head_dim": 12}, {"intermediate_size": 127},
    {"rms_norm_eps": np.nan}, {"rope_theta": -3}, {"rope_parameters": {"rope_theta": 2}},
    {"rope_scaling": {"type": "linear", "factor": 2.}}, {"partial_rotary_factor": .5},
    {"hidden_act": "gelu"}, {"mlp_bias": True}, {"attention_bias": True},
    {"use_sliding_window": True}, {"layer_types": ["full_attention", "sliding_attention"]},
])
def test_decline_unsupported_configurations(override):
    config = _hf_fields(tiny_modern_model("llama").config)
    with pytest.raises(ValueError):
        ModernConfig.from_hf({**config, **override})


@pytest.mark.parametrize("fault", ["extra", "missing", "shape", "dtype", "nonfinite", "tie"])
def test_malformed_tensors(fault):
    tiny = tiny_modern_model("qwen2")
    w = tiny.weights.copy()
    key = "model.layers.0.self_attn.k_proj.bias"
    if fault == "extra":
        w["model.layers.0.self_attn.o_proj.bias"] = np.zeros(64)
    elif fault == "missing":
        del w[key]
    elif fault == "shape":
        w[key] = np.zeros(64)
    elif fault == "dtype":
        w[key] = np.zeros(32, dtype=np.int8)
    elif fault == "nonfinite":
        w[key][0] = np.nan
    elif fault == "tie":
        w["lm_head.weight"] = -w["model.embed_tokens.weight"]
    with pytest.raises(ValueError):
        load_modern_model(tiny.config, w)


def test_missing_tied_head_and_float16_conversion():
    tiny = tiny_modern_model("qwen2")
    w = {k: v.astype("<f2") for k, v in tiny.weights.items() if k != "lm_head.weight"}
    model = load_modern_model(_hf_fields(tiny.config), w)
    assert all(a.dtype == np.float32 for a in model.weights.values())
    assert model.weights["lm_head.weight"] is model.weights["model.embed_tokens.weight"]
    with pytest.raises(ValueError, match="Missing weight lm_head"):
        load_modern_model(replace(tiny.config, tie_word_embeddings=False), w)


@pytest.mark.parametrize("tokens", [[], [1], [[1.0]], [[-1]], [[256]], [[0] * 65]])
def test_invalid_token_arrays(tokens):
    with pytest.raises(ValueError, match="token IDs"):
        reference_logits(tiny_modern_model("llama"), tokens)
