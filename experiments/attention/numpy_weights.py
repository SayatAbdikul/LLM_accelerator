"""NumPy-only nonzero test model. Independent of the user's real weights."""

import numpy as np


def make():
    cfg = {
        "n_embd": 64,
        "n_layer": 2,
        "n_head": 4,
        "vocab_size": 33,
        "block_size": 64,
        "bias": True,
        "layer_norm_epsilon": 1e-5,
    }
    r = np.random.default_rng(1337)

    def normal(*dims):
        return r.standard_normal(dims, dtype=np.float32) * np.float32(0.1)

    def z(n):
        return np.zeros(n, dtype=np.float32)

    s = {}

    def norm(name):
        s[name + ".weight"] = np.ones(64, dtype=np.float32)
        s[name + ".bias"] = z(64)

    s["lm_head.weight"] = s["transformer.wte.weight"] = np.eye(33, 64, dtype=np.float32)
    s["transformer.wpe.weight"] = normal(64, 64) * np.float32(0.1)
    norm("transformer.ln_f")
    for i in range(2):
        h = f"transformer.h.{i}."
        norm(h + "ln_1")
        norm(h + "ln_2")
        for j in range(4):
            for role in ["query", "key", "value"]:
                s[h + f"attn.c_attn.weight_h{j}_{role}"] = normal(16, 64)
        for name, out, inp in [
            ("attn.c_proj", 64, 64),
            ("mlp.c_fc", 256, 64),
            ("mlp.c_proj", 64, 256),
        ]:
            s[h + name + ".weight"] = normal(out, inp)
            s[h + name + ".bias"] = z(out)
    return {"model_args": cfg, "state_dict": s}
