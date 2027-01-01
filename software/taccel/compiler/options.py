"""Explicit compiler targets and independently measurable optimizations."""
from dataclasses import dataclass


@dataclass(frozen=True)
class CompilerOptions:
    """Opt-in candidates; the default is the corrected baseline schedule."""

    indexed_liveness: bool = False
    real_row_fc2_loads: bool = False
    reuse_qkv_quantization: bool = False
    reuse_fc2_quantization: bool = False
    shared_data_layout: bool = False
    deduplicate_data: bool = False
    # Target has the optional one-query MATMUL extension. Older RTL faults
    # on its escape encoding, so enabling it must be an explicit choice.
    qkt_vector: bool = False
    # Shorten one-query GPT-2 decode work to the current causal prefix.
    variable_attention: bool = False
    # Load the next packed head's keys while scoring the current head.
    key_prefetch: bool = False
    # Target includes the optional MATMUL.S direct weight stream.
    stream_gemv: bool = False

    def __post_init__(self):
        if self.variable_attention and not self.qkt_vector:
            raise ValueError("variable_attention requires qkt_vector=True")
        if self.key_prefetch and not self.qkt_vector:
            raise ValueError("key_prefetch requires qkt_vector=True")


COMPILER_TARGETS = frozenset({"rtl-gen2", "research-golden"})
