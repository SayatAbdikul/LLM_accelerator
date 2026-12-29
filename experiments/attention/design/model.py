"""Analytical model for query-key scoring. Units are core clocks, bytes and INT8 MACs."""

from dataclasses import dataclass
from functools import lru_cache

ABUF = 128 * 1024
WBUF = 256 * 1024
ACCUM = 64 * 1024
MODES = ("full", "active", "partition", "paired", "gemv")
LAYOUTS = ("resident", "raw", "prepared")
PHASES = ("prime", "feed", "pause", "flush", "drain")


def spacing(interval):
    """Measured AXI slave spacing with ready high. Interval 1 is a special case."""
    if type(interval) is not int or interval < 1:
        raise ValueError("positive beat interval required")
    return interval if interval == 1 else interval + 1


def pages(start, beats):
    """Number of 256-beat pages touched. Both arguments are in 16-byte beats."""
    if start < 0 or beats < 1:
        raise ValueError("invalid page span")
    return 1 + (start % 256 + beats - 1) // 256


@lru_cache(maxsize=512)
def load(beats, transpose, interval, start=0):
    """Exposed DMA wait for one LOAD followed by SYNC, including page splits."""
    if transpose not in (0, 16, 32, 64) or (transpose and beats % transpose):
        raise ValueError("unsupported transpose shape")
    if beats > 65535:
        raise ValueError("length does not fit the instruction")
    bursts = pages(start, beats)
    if transpose:
        # 16-key stripes never exceed one page. A non-aligned stripe can straddle a page.
        bursts = beats // transpose + (bursts - 1 if start % transpose else 0)
    wait = beats * spacing(interval) + bursts - 1 + (beats if transpose else 0)
    return wait, bursts


def predict_probe(case):
    """Predict the specific microprogram in probe.py from input dimensions alone."""
    i = case["interval"]
    delay = spacing(i) - 1
    if case["kind"] == "load":
        wait, bursts = load(case["beats"], case["transpose"], i, case["offset"] // 16)
        return {
            "cycles": wait + 19 + 2 * delay,
            "wait_dma": wait,
            "read_beats": case["beats"],
            "bursts": bursts,
            "write_beats": 0,
            "busy": 0,
        }
    g, n, d = case["group"], case["keys"], case["width"]
    prompt = case["kind"] == "prompt"
    if prompt and (g != 1 or case["active"]):
        raise ValueError("prompt uses one dense tile")
    rows = g if case["active"] else 16
    a = resident("active" if case["active"] else "full", g, n, d, g)
    offset = rows * g * d // 16
    wait, bursts = load(offset, 0, i)
    for _ in range(g):
        beats = n * d // 16
        cost, count = load(beats, d, i, offset)
        wait += cost
        bursts += count
        offset += beats
    writes = (16 if prompt else g) * n // 4
    # One result STORE. The issue of the following SYNC hides part of this wait.
    wait += 2 * writes - 1 + 2 * (pages(offset, writes) - 1) - delay
    control = 39 + 13 * g + (5 + 2 * g) * delay
    return {
        "cycles": a["cycles"] + wait + control,
        "wait_dma": wait,
        "read_beats": offset,
        "bursts": bursts,
        "write_beats": writes,
        "busy": a["cycles"],
    }


def strip(mode, g, d, queries=1):
    """Single group, single 16-key output strip. Query rows share the same K."""
    if mode not in MODES or g < 1 or g > {"paired": 2, "gemv": 1}.get(mode, 16):
        raise ValueError("mode or group")
    if not 1 <= queries <= 16 or d < 16 or d % 16:
        raise ValueError("shape")
    blocks = d // 16
    if mode in ("active", "full"):
        if queries > 1 and g != 1:
            raise ValueError("prompt tile cannot use the single-query head pack")
        rows = 16 if mode == "full" else max(queries, g)
        tiles = blocks * g
        return {
            "prime": rows + 3,
            "feed": 16 * tiles,
            "pause": tiles - 1,
            "flush": rows + 14,
            "drain": 1 + 4 * rows,
            "b_reads": rows + 16 * (tiles - 1),
            "w_reads": 16 * tiles,
            "writes": 4 * rows,
            "issued_macs": 16 * rows * g * d,
        }
    if mode == "gemv":
        one = {
            "prime": 3,
            "feed": d,
            "pause": 0,
            "flush": 5,
            "drain": 5,
            "b_reads": d,
            "w_reads": d,
            "writes": 4,
            "issued_macs": 16 * d,
        }
    else:
        one = {
            "prime": g + 3,
            "feed": d if mode == "paired" else g * d,
            "pause": blocks - 1,
            "flush": 15,
            "drain": 1 + 4 * g,
            "b_reads": g * blocks,
            "w_reads": g * d,
            "writes": 4 * g,
            "issued_macs": 16 * g * d,
        }
    return {k: v * queries for k, v in one.items()}


def resident(mode, heads, keys, width, group, queries=1):
    """Stream one layer. Resident means each group is already in the required layout."""
    if heads < 1 or not 1 <= group <= min(heads, 16) or keys < 16 or keys % 16:
        raise ValueError("aligned positive span and valid group required")
    total = {}
    for left in range(heads, 0, -group):
        for k, v in strip(mode, min(group, left), width, queries).items():
            total[k] = total.get(k, 0) + v * (keys // 16)
    total["cycles"] = sum(total[k] for k in PHASES)
    total["useful_macs"] = heads * keys * width * queries
    return total


@dataclass(frozen=True)
class Work:
    heads: int
    width: int
    keys: int
    queries: int = 1
    interval: int = 1
    layout: str = "raw"
    live: int | None = None
    overlap: bool = False

    def __post_init__(self):
        if (
            self.heads < 1
            or self.width not in (16, 32, 64)
            or self.keys < 16
            or self.keys % 16
        ):
            raise ValueError("use a full 16-key stripe and a supported head width")
        if self.layout not in LAYOUTS or not 1 <= self.queries <= 16:
            raise ValueError("layout or query count")
        if self.live is not None and not self.queries <= self.live <= self.keys:
            raise ValueError("invalid live length")
        if 64 * (self.keys + self.width) > ACCUM:
            raise ValueError("score and AV buffers require a different tiling")
        spacing(self.interval)


def max_group(work, mode):
    if mode not in MODES:
        raise ValueError("invalid mode")
    limit = {"gemv": 1, "paired": 2}.get(mode, 16)
    if work.queries > 1 and mode in ("full", "active"):
        limit = 1
    return min(
        work.heads, limit, WBUF // (work.keys * work.width), ABUF // (16 * work.width)
    )


def estimate(work, mode, group):
    """Service cycles for QK, excluding common frontend and downstream softmax/AV.

    Inputs are quantized on chip. A packed query still needs an initial clear.
    Consecutive groups may overlap only with two disjoint operand regions.
    """
    if not 1 <= group <= max_group(work, mode):
        raise ValueError("group exceeds the operand capacity")
    n, d, q = work.keys, work.width, work.queries
    report = resident(mode, work.heads, n, d, group, q)
    raw = work.layout == "raw"
    transposed = d if raw and mode != "gemv" else 0
    k_beats = n * d // 16
    key_wait = 0
    if work.layout != "resident":
        key_wait = load(k_beats, transposed, work.interval)[0]
    # A 16-byte beat carries 16 INT8 elements. The baseline's compiler emits
    # a single zero-fill load per multi-head group before diagonal quantization.
    groups = [min(group, h) for h in range(work.heads, 0, -group)]
    loads = 0
    clear_bytes = 0
    clear_wait = 0
    saved = 0
    last = 0
    prior_size = 0
    for g in groups:
        clear = 0
        if g > 1 and mode in ("full", "active"):
            clear = (16 if mode == "full" else g) * g * d
            clear_wait += load(clear // 16, 0, work.interval)[0]
        clear_bytes += clear
        transfer = g * key_wait
        loads += transfer
        # One-step lookahead. Only key DMA overlaps, never a clear or result write.
        if work.overlap and mode != "paired" and (g + prior_size) * n * d <= WBUF:
            saved += min(transfer, last)
        phases = strip(mode, g, d, q)
        last = sum(phases[k] for k in ("feed", "pause", "flush")) * (n // 16)
        prior_size = g
    read = work.heads * n * d if work.layout != "resident" else 0
    live = work.live or n
    live_products = work.heads * d * (q * live - q * (q - 1) // 2)
    report.update(
        mode=mode,
        group=group,
        groups=len(groups),
        operand_wait=loads,
        clear_wait=clear_wait,
        clear_bytes=clear_bytes,
        key_bytes=read,
        bytes_in=read + clear_bytes,
        output_bytes=16 * report["writes"],
        overlapped=saved,
        score_cycles=report["cycles"] + loads + clear_wait - saved,
        live_macs=live_products,
        padded_macs=report["issued_macs"] - live_products,
        wbuf_peak=group * n * d,
        abuf_operand=16 * group * d,
        accum_reserved=64 * (n + d),
    )
    return report


def choices(work):
    return [
        estimate(work, mode, g)
        for mode in MODES
        for g in range(1, max_group(work, mode) + 1)
    ]


def select(work, allowed=MODES):
    """Prefer a supported existing implementation in a tie."""
    candidates = [c for c in choices(work) if c["mode"] in allowed]
    if not candidates:
        raise ValueError("no legal candidate")
    return min(
        candidates,
        key=lambda c: (c["score_cycles"], MODES.index(c["mode"]), c["group"]),
    )
