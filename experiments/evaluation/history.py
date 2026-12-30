"""Build reusable INT8 cache prefixes for small grouped-query decoders."""
from __future__ import annotations

import argparse
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
import numpy as np

from taccel.compiler.frontend.modern import tiny_modern_model
from taccel.compiler.kv_cache import build_kv_cache_layout
from taccel.compiler.modern_data import ModernCache
from taccel.compiler.modern_decoder import ModernDecoder
from tools.verify_modern_decoder import golden

CAPACITY = 1024
POINTS = (128, 256, 512, 960, 961, 1024)
FAMILIES = ("llama", "qwen2")


def hash_bytes(raw):
    return sha256(raw).hexdigest()


def decoder_for(family):
    m = tiny_modern_model(family)
    # Only the positional tables and cache allocation grow. The learned
    # tensor shapes and synthetic parameter sequence remain unchanged.
    return ModernDecoder(replace(m, config=replace(m.config, max_seq_len=CAPACITY)))


def prefix_tokens():
    return np.random.default_rng(41).integers(0, 256, size=(1, CAPACITY), dtype=np.int64)


def advance(decoder, tokens, cache=None):
    p = decoder.compile(tokens, cache=cache)
    return p.outputs(golden(p))[1]


def generate(decoder, directory, points=POINTS, chunk=32):
    """Build one prefix per length. Reserve a private tail token per stream."""
    if not 1 <= chunk <= 64 or not points or not all(3 <= n <= CAPACITY for n in points):
        raise ValueError("Invalid prefix shape")
    directory.mkdir(parents=True, exist_ok=True)
    tokens, cache, pos = prefix_tokens(), None, 0
    for n in sorted(set(points)):
        while pos < n - 2:
            end = min(n - 2, pos + chunk)
            cache = advance(decoder, tokens[:, pos:end], cache)
            pos = end
        if cache.length != pos or not any(cache.data):
            raise ValueError("Empty or incomplete checkpoint")
        meta = dict(model_id=cache.model_id, length=pos, token_sha256=hash_bytes(tokens[:, :pos].astype("<i8").tobytes()),
                    kv_sha256=hash_bytes(cache.data), chunk=chunk)
        (directory / f"{n}.kv").write_bytes(cache.data)
        (directory / f"{n}.json").write_text(json.dumps(meta, indent=2) + "\n")
        print(directory.name, n, "prefix tokens", pos, flush=True)


def branch(decoder, directory, n, batch):
    """Give independent streams the same prefix and distinct final prompt IDs."""
    if not 1 <= batch <= 32 or not 3 <= n <= CAPACITY:
        raise ValueError("Invalid batch or position")
    meta = json.loads((directory / f"{n}.json").read_text())
    raw = (directory / f"{n}.kv").read_bytes()
    c = decoder.packed.config
    layout = build_kv_cache_layout(c, CAPACITY, n_streams=1, pad_streams=True)
    tokens = prefix_tokens()
    if (meta["model_id"] != decoder.packed.model_id or meta["length"] != n-2
            or hash_bytes(raw) != meta["kv_sha256"] or len(raw) != layout.kv_cache_size
            or meta["token_sha256"] != hash_bytes(tokens[:, :n-2].astype("<i8").tobytes())):
        raise ValueError("Checkpoint does not match this model and position")
    # One contiguous span per (layer, key/value, head, stream).
    spans = np.frombuffer(raw, dtype=np.uint8).reshape(-1, layout.stream_span)
    if np.any(spans[:, (n-2)*c.d_head:]):
        raise ValueError("Nonzero padding in cached prefix")
    tiled = np.repeat(spans, batch, axis=0).tobytes()
    shared = ModernCache(meta["model_id"], batch, n-2, tiled)
    tail = (tokens[:, n-2:n] + np.arange(batch)[:, None] * 17) % c.vocab_size
    return advance(decoder, tail[:, :1], shared), tail[:, 1:]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--families", nargs="+", choices=FAMILIES, default=FAMILIES)
    parser.add_argument("--keys", type=int, nargs="+", default=POINTS)
    args = parser.parse_args()
    for family in args.families:
        generate(decoder_for(family), args.out / family, args.keys)
