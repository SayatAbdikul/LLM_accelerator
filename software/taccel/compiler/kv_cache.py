"""Deterministic decoder KV-cache layout helpers."""
from dataclasses import dataclass
from typing import TYPE_CHECKING, Dict, Iterable, List, Tuple, Union

from .model_config import ModelConfig
from .tiler import pad_dim

if TYPE_CHECKING:
    from .frontend.modern import ModernConfig


M_DRAM_OFF_REACH_BYTES = 0xFFFF * 16
KV_KINDS = ("key", "value")


def normalize_kv_kind(kind: str) -> str:
    aliases = {
        "k": "key",
        "key": "key",
        "v": "value",
        "value": "value",
    }
    try:
        return aliases[str(kind).lower()]
    except KeyError as exc:
        raise ValueError("KV kind must be one of 'key', 'value', 'k', or 'v'") from exc


@dataclass(frozen=True)
class KVCacheEntry:
    bank_id: int
    base_symbol: str
    layer: int
    kind: str
    head: int
    byte_offset: int
    bank_offset: int
    dram_off_units: int
    span_bytes: int
    # Phase 2 lockstep batched decode: which of the n_streams per-stream
    # caches this entry addresses. Always 0 for the single-stream layout.
    stream: int = 0


@dataclass(frozen=True)
class KVCacheBank:
    bank_id: int
    base_symbol: str
    base_offset: int
    size_bytes: int


@dataclass(frozen=True)
class KVCacheLayout:
    max_seq_len: int
    d_head: int
    n_layer: int
    n_head: int
    kv_cache_size: int
    banks: Tuple[KVCacheBank, ...]
    entries: Tuple[KVCacheEntry, ...]
    # M4-B: per-element bytes for the K/V tile element type. 1 byte for
    # INT8 (default; legacy W8A8 path), 4 bytes for FP32 (W8A32 weight-
    # only quantization where K/V tiles are post-DEQUANT FP32). All
    # byte-stride math (head_span, kv_cache_size, per-token offset
    # `position * d_head * elem_bytes`) flows from this field.
    elem_bytes: int = 1
    # Phase 2 lockstep batched decode: number of independent KV streams
    # sharing this cache. Each (layer, kind, head, stream) gets its own
    # bank-aware entry of `stream_span` bytes — laid out exactly like a
    # single-stream head entry, so the 16-bit DMA reach (bank splitting)
    # and the runtime kv_base position patch behave identically per stream.
    # `n_streams=1` (default) is byte-identical to the single-stream layout.
    n_streams: int = 1
    stream_span: int = 0

    def entry(self, layer: int, kind: str, head: int, stream: int = 0) -> KVCacheEntry:
        key = (int(layer), normalize_kv_kind(kind), int(head), int(stream))
        for entry in self.entries:
            if (entry.layer, entry.kind, entry.head, entry.stream) == key:
                return entry
        raise KeyError(
            f"No KV cache entry for layer={layer}, kind={kind!r}, head={head}, "
            f"stream={stream}"
        )

    @property
    def bank_symbols(self) -> Dict[str, int]:
        return {
            bank.base_symbol: bank.base_offset
            for bank in self.banks
        }

    def entries_for_bank(self, bank_id: int) -> Iterable[KVCacheEntry]:
        return (entry for entry in self.entries if entry.bank_id == bank_id)


def build_kv_cache_layout(
    config: Union[ModelConfig, "ModernConfig"],
    max_seq_len: int = None,
    *,
    elem_bytes: int = 1,
    n_streams: int = 1,
    pad_streams: bool = False,
) -> KVCacheLayout:
    """Build the deterministic per-head KV-cache layout.

    Grouped-query decoders use one entry per physical key/value head.
    Set pad_streams to round the space for each stream up to 16 positions
    without changing the logical context length or the next stream's data.

    `elem_bytes` (M4-B + M2-W8A16): 1 for INT8 K/V (legacy W8A8 path),
    2 for FP16 K/V (W8A16 default), 4 for FP32 K/V (W8A32 legacy). All
    byte-stride math scales by this factor: each head's row stride per
    token is `d_head * elem_bytes`, each head's total span is
    `n_streams * stream_span`, and `kv_cache_size = n_layer * 2 *
    n_head * head_span`. The bank-reach check
    `M_DRAM_OFF_REACH_BYTES = 0xFFFF * 16` is applied to the resulting
    (scaled) byte offsets — so W8A32 banks will split sooner than W8A16
    banks at the same `(n_layer, n_head, seq_len)`, which in turn split
    sooner than INT8 banks. Codegen DMAs (`_kv_transfer_bytes`) and the
    bundle's `kv_step_bytes` runtime patch field both scale by
    `elem_bytes`.
    """
    seq_len = int(max_seq_len or config.max_seq_len)
    if seq_len <= 0:
        raise ValueError("max_seq_len must be positive")
    if seq_len > config.max_seq_len:
        raise ValueError("max_seq_len cannot exceed ModelConfig.max_seq_len")
    if config.d_head % 16 != 0:
        raise ValueError("d_head must be 16-byte aligned for KV cache layout")
    if elem_bytes not in (1, 2, 4):
        raise ValueError(f"elem_bytes must be 1 (INT8), 2 (FP16), or 4 (FP32), got {elem_bytes}")
    if n_streams < 1:
        raise ValueError(f"n_streams must be >= 1, got {n_streams}")

    # Each stream owns a `stream_span`-byte cache; a head entry holds
    # `n_streams` of them back to back. `n_streams=1` collapses to the
    # original single-stream `head_span` (byte-identical layout).
    # Grouped-query attention allocates one entry per physical KV head.
    # The logical context limit excludes the optional last tile's padding.
    kv_heads = getattr(config, "n_kv_head", config.n_head)
    if kv_heads <= 0 or config.n_head % kv_heads:
        raise ValueError("KV heads must evenly divide the query heads")
    stream_span = (pad_dim(seq_len) if pad_streams else seq_len) * config.d_head * elem_bytes
    head_span = n_streams * stream_span
    kv_cache_size = config.n_layer * len(KV_KINDS) * kv_heads * head_span

    banks: List[KVCacheBank] = []
    entries: List[KVCacheEntry] = []
    current_bank_id = -1
    current_bank_base = 0
    current_bank_end = 0

    def start_bank(base_offset: int):
        nonlocal current_bank_id, current_bank_base, current_bank_end
        if current_bank_id >= 0:
            banks.append(KVCacheBank(
                bank_id=current_bank_id,
                base_symbol=f"kv_bank{current_bank_id}",
                base_offset=current_bank_base,
                size_bytes=current_bank_end - current_bank_base,
            ))
        current_bank_id += 1
        current_bank_base = base_offset
        current_bank_end = base_offset

    # Stream is the innermost axis: (layer, kind, head)'s `n_streams`
    # per-stream caches are contiguous, each an independent bank-aware entry
    # of `stream_span` bytes. With n_streams=1 this reproduces the original
    # per-head layout exactly (span == head_span, stream 0 only).
    for layer in range(config.n_layer):
        for kind_idx, kind in enumerate(KV_KINDS):
            for head in range(kv_heads):
                for stream in range(n_streams):
                    absolute_offset = (
                        (((layer * len(KV_KINDS) + kind_idx) * kv_heads + head)
                         * n_streams + stream) * stream_span
                    )
                    if current_bank_id < 0:
                        start_bank(absolute_offset)
                    bank_offset = absolute_offset - current_bank_base
                    if bank_offset > M_DRAM_OFF_REACH_BYTES:
                        start_bank(absolute_offset)
                        bank_offset = 0
                    dram_off_units = bank_offset // 16
                    entries.append(KVCacheEntry(
                        bank_id=current_bank_id,
                        base_symbol=f"kv_bank{current_bank_id}",
                        layer=layer,
                        kind=kind,
                        head=head,
                        byte_offset=absolute_offset,
                        bank_offset=bank_offset,
                        dram_off_units=dram_off_units,
                        span_bytes=stream_span,
                        stream=stream,
                    ))
                    current_bank_end = max(current_bank_end, absolute_offset + stream_span)

    if current_bank_id >= 0:
        banks.append(KVCacheBank(
            bank_id=current_bank_id,
            base_symbol=f"kv_bank{current_bank_id}",
            base_offset=current_bank_base,
            size_bytes=current_bank_end - current_bank_base,
        ))

    return KVCacheLayout(
        max_seq_len=seq_len,
        d_head=config.d_head,
        n_layer=config.n_layer,
        n_head=kv_heads,
        kv_cache_size=kv_cache_size,
        banks=tuple(banks),
        entries=tuple(entries),
        elem_bytes=elem_bytes,
        n_streams=n_streams,
        stream_span=stream_span,
    )
