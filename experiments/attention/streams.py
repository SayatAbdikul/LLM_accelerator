"""Pin a deterministic, nonoverlapping input matrix. No checkpoint or network required."""

import hashlib
import json
import os
from pathlib import Path

os.environ["TOKENIZERS_PARALLELISM"] = "false"
import tokenizers

d = Path(__file__).resolve().parent
root = Path("software/tests/fixtures/generated")
path = root / "wikitext2_stage5_eval.txt"
tok = root / "hf_gpt2/tokenizer.json"
t = tokenizers.Tokenizer.from_file(str(tok))
assert t.get_vocab_size() == 50257 and t.padding is None and t.truncation is None


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


text = path.read_text(encoding="utf-8")


def prefix(n):
    return t.encode(text[:n].rsplit("\n", 1)[0], add_special_tokens=False).ids[:8192]


ids = prefix(65536)
assert len(ids) == 8192 and ids == prefix(98304) and all(0 <= v < 50257 for v in ids)
streams = [ids[k : k + 512] for k in range(0, len(ids), 512)]
assert len(set(map(tuple, streams))) == 16
manifest = {
    "revision": (d / "revision").read_text().strip(),
    "eval_text": str(path),
    "eval_sha256": sha(path.read_bytes()),
    "tokenizer": str(tok),
    "tokenizer_sha256": sha(tok.read_bytes()),
    "tokenizers_version": tokenizers.__version__,
    "add_special_tokens": False,
    "shape": [16, 512],
    "order": "stream-major, contiguous disjoint slices of first 8192 IDs",
    "token_sha256": sha(json.dumps(streams, separators=(",", ":")).encode("ascii")),
    "token_id_by_stream": streams,
}
out = d / "results" / "streams.json"
if out.exists():
    assert json.loads(out.read_text())["token_sha256"] == manifest["token_sha256"]
out.write_text(json.dumps(manifest) + "\n")
print("16 streams, 512 steps per stream.", manifest["token_sha256"])
