"""Cycle simulation of a single query per head with resident INT8 operands.

Each output strip starts empty, receives synchronous SRAM responses one tick
after issue, then writes four INT32 values per port-A transaction. No DMA
or host cycles are included. The caller checks buffer capacity.

The chained-array schedules are "full" and "active". "partition" rotates one
weight read per tick among independently enabled rows. "paired" advances up
to two rows together, borrowing WBUF port A and excluding simultaneous DMA.
Both alternatives require independent row injection and horizontal skew.
"gemv" uses one 16-lane dot pipeline with untransposed keys.

issued_macs counts product slots in logical data rows during feed. It includes
off-diagonal padding and excludes pipeline bubbles. It does not estimate
physical switching activity. All read and write counters count 16-byte beats.
"""

from collections import deque
from functools import lru_cache
from hashlib import sha256
from itertools import islice
from random import Random
from struct import pack_into


class _Ports:
    def __init__(self, dual):
        self.limit = 2 if dual else 1
        self.counts = {
            "cycles": 0,
            "prime": 0,
            "feed": 0,
            "pause": 0,
            "flush": 0,
            "drain": 0,
            "b_reads": 0,
            "w_reads": 0,
            "writes": 0,
            "issued_macs": 0,
        }
        self.pending_b = None
        self.pending_w = ()
        self.scratch = [[None] * 16 for _ in range(2)]

    def tick(self, phase, *, b=None, w=(), macs=0, write=False):
        # A read tag names a tile and a destination row in the scratch bank.
        if self.pending_b is not None:
            tile, row = self.pending_b
            self.scratch[tile % 2][row] = tile
        ready = self.pending_w
        if (phase == "feed") != bool(ready):
            raise RuntimeError("missing or unconsumed weight response")
        if len(w) > self.limit or (write and len(w) > 1) or macs > 256:
            raise RuntimeError("port or multiplier capacity exceeded")
        self.pending_b, self.pending_w = b, w
        c = self.counts
        c["cycles"] += 1
        c[phase] += 1
        c["b_reads"] += b is not None
        c["w_reads"] += len(w)
        c["writes"] += write
        c["issued_macs"] += macs
        return ready


class _Row:
    """Each enabled tick moves a token by one column after the initial skew."""

    def __init__(self, skew, check):
        self.skew = skew
        self.pending = deque()
        self.acc = [0] * 16 if check else None

    def shift(self, token):
        self.pending.appendleft(token)
        if self.acc is not None:
            for col, pair in enumerate(islice(self.pending, self.skew, None)):
                if pair is not None:
                    scalar, weights = pair
                    self.acc[col] += scalar * weights[col]
        if len(self.pending) == self.skew + 16:
            self.pending.pop()


def _mesh(port, mode, group, width, data, dense_rows=1):
    independent = mode in ("partition", "paired")
    rows = 16 if mode == "full" else max(group, dense_rows)
    lanes = [_Row(0 if independent else r, data is not None) for r in range(rows)]
    blocks = width // 16
    tiles = blocks if independent else blocks * group

    port.tick("prime")  # reset output tile
    for r in range(rows):
        port.tick("prime", b=(0, r))
    port.tick("prime")  # latch last activation

    for t in range(tiles):
        dims = range((t % blocks) * 16, (t % blocks + 1) * 16)
        if mode == "paired":
            requests = [tuple((h, k) for h in range(group)) for k in dims]
        elif mode == "partition":
            requests = [((h, k),) for k in dims for h in range(group)]
        else:
            requests = [((t // blocks, k),) for k in dims]

        port.tick("pause" if t else "prime", w=requests[0])
        for i in range(len(requests)):
            # The original active-row prototype still prefetches all 16 rows.
            prefetch = group if independent else 16
            b = (t + 1, i) if t + 1 < tiles and i < prefetch else None
            w = requests[i + 1] if i + 1 < len(requests) else ()
            enabled = len(requests[i]) if independent else rows
            ready = port.tick("feed", b=b, w=w, macs=16 * enabled)
            for h, k in ready:
                if data is not None:
                    queries, keys = data
                    weights = [vec[k] for vec in keys[h]]
                for r in (h,) if independent else range(rows):
                    if port.scratch[t % 2][r] != t:
                        raise RuntimeError(
                            "activation consumed before its read completed"
                        )
                    token = True
                    if data is not None:
                        # Block-diagonal query packing inserts zeros outside this head.
                        token = (queries[h][k] if r == h else 0, weights)
                    lanes[r].shift(token)

    # Rows advance together during the zero-input flush, including in partition mode.
    while any(any(lane.pending) for lane in lanes):
        port.tick("flush")
        for lane in lanes:
            lane.shift(None)
    return [lane.acc for lane in lanes]


def _gemv(port, width, data):
    # One input register, four registered pairwise sums, then accumulation.
    pipe = [None] * 5
    output = [0] * 16
    requests = [(col, block) for col in range(16) for block in range(width // 16)]
    port.tick("prime")  # reset
    port.tick("prime")  # configure address strides
    port.tick("prime", b=(0, 0), w=(requests[0],))
    i = 0
    while i < len(requests) or any(pipe):
        incoming = None
        if i < len(requests):
            i += 1
            nxt = requests[i] if i < len(requests) else None
            ((col, block),) = port.tick(
                "feed", b=(nxt[1], 0) if nxt else None, w=(nxt,) if nxt else (), macs=16
            )
            if port.scratch[block % 2][0] != block:
                raise RuntimeError("query and key arrived out of step")
            terms = None
            if data is not None:
                q, k = data[0][0], data[1][0][col]
                terms = [q[j] * k[j] for j in range(16 * block, 16 * (block + 1))]
            incoming = (col, terms)
        else:
            port.tick("flush")

        retiring = pipe.pop()
        if retiring and data is not None:
            col, (value,) = retiring
            output[col] += value
        if data is not None:
            for stage, item in enumerate(pipe):
                if item:
                    col, terms = item
                    pipe[stage] = (
                        col,
                        [x + y for x, y in zip(terms[::2], terms[1::2])],
                    )
        pipe.insert(0, incoming)
    return [output]


def _strip(mode, group, width, data=None, dense_rows=1):
    port = _Ports(mode == "paired")
    scores = (
        _gemv(port, width, data)
        if mode == "gemv"
        else _mesh(port, mode, group, width, data, dense_rows)
    )
    port.tick("drain")  # set output base
    for row in scores:
        for _ in range(0, 16, 4):
            port.tick("drain", write=True)
    return port.counts, scores


@lru_cache(maxsize=128)
def _timing(mode, group, width):
    # Disjoint strips have identical timing after the complete drain and reset.
    return _strip(mode, group, width)[0]


def _vector(label, width):
    return memoryview(Random(label).randbytes(width)).cast("b")


def simulate(mode, *, heads, keys, width, group=1, seed=None):
    """Return phase, transfer and operation counts for one stream and layer.

    keys is the executed key span. Pass a padded multiple of 16. useful_macs
    refers to that span. Supply an integer seed to check every live dot product
    against a scalar reference and hash head-major little-endian INT32 scores.
    """
    if mode not in ("full", "active", "partition", "paired", "gemv"):
        raise ValueError("unsupported mode")
    if any(type(v) is not int or v < 1 for v in (heads, keys, width, group)):
        raise ValueError("dimensions and group must be positive integers")
    if width % 16 or keys % 16 or width > 4096 or heads > 4096:
        raise ValueError("use aligned keys and width, with width and heads <= 4096")
    limit = {"gemv": 1, "paired": 2}.get(mode, 16)
    if group > limit:
        raise ValueError("head group exceeds mode capacity")
    if seed is not None and (type(seed) is not int or heads * keys * width > 2**24):
        raise ValueError(
            "numerical checks require an integer seed and <= 2**24 products"
        )

    total = {"useful_macs": heads * keys * width}
    if seed is not None:
        packed = bytearray(4 * heads * keys)
    for first in range(0, heads, group):
        g = min(group, heads - first)
        if seed is None:
            for key, value in _timing(mode, g, width).items():
                total[key] = total.get(key, 0) + value * (keys // 16)
            continue

        indices = range(first, first + g)
        q = [_vector(f"{seed}:q:{h}", width) for h in indices]
        for offset in range(0, keys, 16):
            k = [
                [
                    _vector(f"{seed}:k:{h}:{j}", width)
                    for j in range(offset, offset + 16)
                ]
                for h in indices
            ]
            counts, scores = _strip(mode, g, width, (q, k))
            for key, value in counts.items():
                total[key] = total.get(key, 0) + value
            for r, h in enumerate(indices):
                for col, vec in enumerate(k[r]):
                    expected = sum(x * y for x, y in zip(q[r], vec))
                    actual = scores[r][col]
                    if actual != expected:
                        raise RuntimeError(
                            f"score mismatch at head {h}, key {offset + col}"
                        )
                    pack_into("<i", packed, ((h * keys) + offset + col) * 4, actual)
            if any(any(row) for row in scores[g:]):
                raise RuntimeError("nonzero padding row")
    if seed is not None:
        total.update(
            checked_scores=heads * keys, score_sha256=sha256(packed).hexdigest()
        )
    return total


@lru_cache(maxsize=256)
def _move(beats, stripe, interval):
    """Advance the SRAM/AXI service timeline of an aligned head or zero-fill."""
    tick = 0
    for index in range(beats):
        # The first beat uses the special back-to-back path at interval 1.
        if interval > 1:
            tick += 1  # deassert valid
            tick += interval - 1  # outstanding slave timer
        tick += 1
        if stripe and (index + 1) % stripe == 0:
            tick += stripe  # local transpose writes
        if index + 1 < beats and (
            (stripe and (index + 1) % stripe == 0) or (index + 1) % 256 == 0
        ):
            tick += 1
    return tick


@lru_cache(maxsize=256)
def _query_rows(mode, count, width, q):
    if mode in ("active", "full"):
        return _strip(mode, count, width, dense_rows=q)[0]
    return {k: v * q for k, v in _timing(mode, count, width).items()}


def schedule(w, mode, group):
    """Simulate service of legal work in order, using a single-group lookahead."""
    from collections import Counter

    groups = []
    for h in range(w.heads):
        if h % group == 0:
            groups.append([])
        groups[-1].append(h)
    values = Counter()
    elapsed = 0
    ready = 0
    peak = 0
    for j, heads in enumerate(groups):
        g = len(heads)
        block = w.width * w.keys
        peak = max(peak, block * g)
        if w.layout != "resident":
            for _ in heads:
                ready += _move(
                    block // 16,
                    w.width if mode != "gemv" and w.layout == "raw" else 0,
                    w.interval,
                )
        elapsed = max(ready, elapsed)
        if mode in ("active", "full") and g > 1:
            size = w.width * g * (g if mode == "active" else 16)
            elapsed += _move(size // 16, 0, w.interval)
        counts = _query_rows(mode, g, w.width, w.queries)
        window = 0
        for k, v in counts.items():
            values[k] += v * (w.keys // 16)
            if k in ("feed", "pause", "flush"):
                window += v * (w.keys // 16)
        elapsed += counts["cycles"] * (w.keys // 16)
        ready = elapsed
        if (
            j + 1 < len(groups)
            and w.overlap
            and mode != "paired"
            and w.layout != "resident"
        ):
            combined = (g + len(groups[j + 1])) * block
            if combined <= 262144:
                ready -= window
                peak = max(peak, combined)
    values["score_cycles"] = elapsed
    values["max_live_wbuf_bytes"] = peak
    return dict(values)
