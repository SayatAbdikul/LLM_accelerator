"""Select an execution path for a single stream's query–key scores."""
from __future__ import annotations

from typing import TYPE_CHECKING

from ..isa.opcodes import ACCUM_SIZE, MATMUL_VECTOR_MAX_KEYS, MATMUL_VECTOR_WIDTHS
from .tiler import TILE, pad_dim

if TYPE_CHECKING:
    from .codegen import CodeGenerator
    from .ir import IRNode


def qkt_service_cycles(heads: int, width: int, keys: int, packed: bool) -> tuple[int, int]:
    """Compare the implemented full-row array and serial vector schedule.

    Use the controller phases in experiments/attention/design/model.py.
    Include the packed query clear and one extra local write per key beat
    for the array transpose. Omit common reads, burst splits, instruction
    issue and quantization. For per-head attention, conservatively ignore
    all copy/transpose savings. These are relative costs in core clocks.
    """
    strips = keys // TILE
    depth = heads * width
    array = strips * (19 + depth + (depth // TILE - 1) + 30 + 65)
    vector = heads * strips * (3 + width + 5 + 5)
    if packed:
        # One full 16-row zero fill, even for a one-head group tail.
        array += depth + strips * depth
    return array, vector


def select_qkt_vector(cg: CodeGenerator, node: IRNode, *, heads: int = 1,
                      source: str = "abuf") -> bool:
    """Record the decision before allocating scratch or emitting instructions."""
    if not cg.options.qkt_vector:
        return False

    packed = node.op == "packed_qkt_matmul"
    rows, cols = node.output_shape if len(node.output_shape) == 2 else (0, 0)
    queries = int(node.attrs.get("query_len", 1 if packed else rows))
    width = int(node.attrs.get("d_head", cg.config.d_head))
    key_len = int(node.attrs.get("key_len", cols))
    keys = pad_dim(key_len)
    layout = cg.kv_layout
    event = {"kind": "qkt_selection", "node": node.name, "source": source,
             "heads": heads, "width": width, "keys": keys, "queries": queries}
    vector = False
    if cg.stream_name != "decode" or queries != 1:
        reason = "requires one decode query per stream"
    elif (layout is None or layout.elem_bytes != 1 or width != layout.d_head
          or width != cg.config.d_head or not 1 <= key_len <= layout.max_seq_len):
        reason = "requires an in-range INT8 cache window"
    elif packed and (source != "raw" or not node.attrs.get("stream_k")):
        reason = "requires streamed packed keys"
    elif not packed and (node.op != "matmul_qkt" or not node.attrs.get("k_int8_from_cache")
                         or heads != 1 or source not in ("raw", "abuf")):
        reason = "requires cached per-head keys"
    elif (not 1 <= heads <= TILE or width not in MATMUL_VECTOR_WIDTHS
          or keys > MATMUL_VECTOR_MAX_KEYS
          or TILE * (keys + width) * 4 > ACCUM_SIZE):
        reason = "outside vector tile limits"
    elif (width * keys > cg.mem.wbuf.largest_free_bytes
          or width * (1 if packed else TILE) > cg.mem.abuf.largest_free_bytes):
        reason = "insufficient contiguous scratch space"
    else:
        array_cost, vector_cost = qkt_service_cycles(heads, width, keys, packed)
        event.update(array_cost=array_cost, vector_cost=vector_cost)
        vector = vector_cost < array_cost
        reason = "lower modeled cost" if vector else "array cheaper or tied"

    event.update(mode="vector" if vector else "array", reason=reason)
    cg.optimization_events.append(event)
    return vector
