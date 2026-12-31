"""Runtime sizing for one-query, token-major INT8 attention in decoder bundles."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING

from ..assembler.assembler import ProgramBundle
from ..isa.encoding import encode
from ..isa.instructions import ConfigTileInsn, LoadInsn
from ..isa.opcodes import BUF_WBUF
from .ir import IRGraph
from .tiler import TILE, pad_dim

if TYPE_CHECKING:
    from .codegen import CodeGenerator


@dataclass(frozen=True)
class AttentionSite:
    pc: int
    template: ConfigTileInsn | LoadInsn
    field: str
    units_per_tile: int = 0

    def instruction(self, tiles: int) -> bytes:
        # Always start from the compiled maximum. A new request can shorten
        # the prefix, and the following step must be able to grow it again.
        count = tiles - 1
        if self.field == "xfer_len":
            # The last physical cache tile may end before its 16th row.
            # The compiler's separate zero fill remains at the original end.
            count = min(tiles * self.units_per_tile, self.template.xfer_len)
        return encode(replace(self.template, **{self.field: count}))


@dataclass(kw_only=True)
class VariableAttentionBundle(ProgramBundle):
    """A fixed cache layout and instruction stream with resizable decode work."""
    decode_window: int
    attention_sites: tuple[AttentionSite, ...]
    _tiles: int = field(init=False, default=0, repr=False, compare=False)

    def reset_runtime_images(self) -> None:
        super().reset_runtime_images()
        self._tiles = pad_dim(self.decode_window) // TILE

    def patch_decode_window(self, valid_kv_len: int) -> None:
        if not 1 <= valid_kv_len <= self.decode_window:
            raise ValueError(f"valid_kv_len must be in [1, {self.decode_window}]")
        tiles = pad_dim(valid_kv_len) // TILE
        stream = self._runtime_stream("decode")
        # Only the exact mask changes between tokens in the same tile.
        if tiles == self._tiles:
            return
        for site in self.attention_sites:
            offset = site.pc * 8
            stream[offset:offset + 8] = site.instruction(tiles)
        self._tiles = tiles


def _masked_chains(graph: IRGraph, keys: int, heads: int) -> bool:
    """Only discard score columns if their sole consumer masks the suffix."""
    uses = Counter(name for node in graph for name in node.inputs)
    av_nodes = [node for node in graph if node.op == "matmul_attn_v"]
    scores = [node for node in graph if node.op in {"matmul_qkt", "qkt_dequant"}]
    if len(av_nodes) != heads or len(scores) != heads:
        return False
    for node in graph:
        if node.op == "packed_qkt_matmul" and uses[node.name] != node.attrs.get("n_head"):
            return False
    for av in av_nodes:
        value = graph.get_node(av.inputs[1])
        if (not value or value.op != "kv_load" or uses[value.name] != 1
                or value.attrs.get("kind") != "value" or not value.attrs.get("decode")
                or value.attrs.get("tokens") != keys):
            return False
        softmax = graph.get_node(av.inputs[0])
        if (not softmax or softmax.op != "softmax" or softmax.output_shape != (1, keys)
                or uses[softmax.name] != 1
                or not softmax.attrs.get("masked") or not softmax.attrs.get("runtime_config_attn")):
            return False
        scale = graph.get_node(softmax.inputs[0])
        if not scale or scale.op != "scale_mul" or uses[scale.name] != 1:
            return False
        score = graph.get_node(scale.inputs[0])
        if (not score or score.op not in {"matmul_qkt", "qkt_dequant"}
                or uses[score.name] != 1 or score.output_shape != (1, keys)):
            return False
    return True


def decoder_bundle(cg: CodeGenerator, graph: IRGraph, **kwargs) -> ProgramBundle:
    """Install the entire decode plan or keep the fixed schedule intact."""
    if not cg.options.variable_attention:
        return ProgramBundle(**kwargs)

    roles = Counter(role for role, _, _ in cg.attention_sites)
    windows = {keys for _, _, keys in cg.attention_sites}
    heads = len(cg.runtime_config_attn_sites)
    # A packed head has its own dequant CONFIG_TILE. A single head reuses
    # the vector score CONFIG_TILE. Both use a separate full-width softmax
    # to preserve the reference reduction order.
    if (not heads or len(windows) != 1
            or any(roles[r] != heads for r in ("key", "score", "scale", "value", "quant", "av"))
            or roles["dequant"] != sum(n.op == "qkt_dequant" for n in graph)
            or not _masked_chains(graph, next(iter(windows)), heads)):
        cg.optimization_events.append({"kind": "variable_attention", "enabled": False,
                                       "reason": "requires a complete masked vector decode schedule"})
        return ProgramBundle(**kwargs)

    keys, = windows
    tiles = pad_dim(keys) // TILE
    sites = []
    for role, pc, _ in cg.attention_sites:
        insn = cg.instructions[pc]
        if role in {"key", "value", "scale"}:
            # Each transfer unit is 16 bytes. A 16-key tile holds d_head
            # units of INT8 data or two units of FP16 score scales.
            units = 2 if role == "scale" else cg.config.d_head
            rows = pad_dim(keys) if role == "scale" else min(pad_dim(keys), cg.kv_layout.max_seq_len)
            if (not isinstance(insn, LoadInsn) or insn.buf_id != BUF_WBUF or insn.transpose
                    or insn.xfer_len * 16 != rows * units):
                raise ValueError(f"Unexpected {role} LOAD at decode PC {pc}")
            sites.append(AttentionSite(pc, insn, "xfer_len", units))
        else:
            # AV contracts across the keys. All other sites operate on
            # columns. Packed ACCUM offsets and every buffer pitch stay fixed.
            axis = "K" if role == "av" else "N"
            if (not isinstance(insn, ConfigTileInsn) or insn.M or insn.m_exact != 1
                    or getattr(insn, axis) != tiles - 1):
                raise ValueError(f"Unexpected {role} CONFIG_TILE at decode PC {pc}")
            sites.append(AttentionSite(pc, insn, axis))
    cg.optimization_events.append({"kind": "variable_attention", "enabled": True,
                                   "keys": keys, "heads": heads, "sites": len(sites)})
    return VariableAttentionBundle(**kwargs, decode_window=keys, attention_sites=tuple(sites))
