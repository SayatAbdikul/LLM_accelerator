#!/usr/bin/env python3
"""Compute the record-name half of torch's '.data/serialization_id' as libc++ (macOS) computes it,
write a copy of the Linux-made checkpoint with only that 40-byte record (and its CRC-32) replaced,
and print the copy's SHA-256.  The copy is accepted only if that SHA-256 equals the pinned
checkpoint_sha256: SHA-256 equality means it is byte-for-byte the pinned file.

libc++ pieces emulated: std::hash<std::string> (CityHash64, the 64-bit branch of __murmur2_or_cityhash)
and the insertion/rehash order of std::unordered_set (__hash_table).
usage: libcxx_id.py NAMES.txt INPUT.pt OUTPUT.pt
"""
import hashlib, math, struct, sys, zipfile, zlib

M = (1 << 64) - 1
K0, K1, K2, K3 = 0xc3a5c85c97cb3127, 0xb492b66fbe98f273, 0x9ae16a3b2f90404f, 0xc949d7c7509e6557

def rot(v, s): return v if s == 0 else ((v >> s) | (v << (64 - s))) & M
def shift_mix(v): return v ^ (v >> 47)
def u64(b, o): return struct.unpack_from("<Q", b, o)[0]
def u32(b, o): return struct.unpack_from("<I", b, o)[0]

def hash_len_16(u, v):
    mul = 0x9ddfea08eb382d69
    a = ((u ^ v) * mul) & M; a ^= a >> 47
    b = ((v ^ a) * mul) & M; b ^= b >> 47
    return (b * mul) & M

def cityhash64(s):
    n = len(s)
    if n <= 16:
        if n > 8:
            a, b = u64(s, 0), u64(s, n - 8)
            return hash_len_16(a, rot((b + n) & M, n)) ^ b
        if n >= 4:
            a, b = u32(s, 0), u32(s, n - 4)
            # libc++ ABI v1 (Apple): '__len + (__a << 3)' shifts in uint32_t, dropping the top three bits
            # (only _LIBCPP_ABI_FIX_CITYHASH_IMPLEMENTATION widens it first).
            return hash_len_16((n + ((a << 3) & 0xffffffff)) & M, b)
        if n > 0:
            a, b, c = s[0], s[n >> 1], s[n - 1]
            y = (a + (b << 8)) & 0xffffffff; z = (n + (c << 2)) & 0xffffffff
            return (shift_mix((y * K2 ^ z * K3) & M) * K2) & M
        return K2
    if n <= 32:
        a = (u64(s, 0) * K1) & M; b = u64(s, 8)
        c = (u64(s, n - 8) * K2) & M; d = (u64(s, n - 16) * K0) & M
        return hash_len_16((rot((a - b) & M, 43) + rot(c, 30) + d) & M, (a + rot(b ^ K3, 20) - c + n) & M)
    raise ValueError("record name longer than 32 bytes: branch not needed here")

def is_prime(n):
    if n < 2: return False
    i = 2
    while i * i <= n:
        if n % i == 0: return False
        i += 1
    return True

def next_prime(n):
    while not is_prime(n): n += 1
    return n

def constrain(h, bc): return h & (bc - 1) if not (bc & (bc - 1)) else (h if h < bc else h % bc)
def is_pow2(bc): return bc > 2 and not (bc & (bc - 1))

class Node:
    __slots__ = ("h", "key", "next")
    def __init__(self, h=0, key=None): self.h, self.key, self.next = h, key, None

class HashTable:
    """libc++ __hash_table with unique keys and max_load_factor 1.0."""
    def __init__(self): self.p1, self.buckets, self.size = Node(), [], 0
    def do_rehash(self, nbc):
        self.buckets = [None] * nbc
        pp = self.p1; cp = pp.next
        if cp is None: return
        chash = constrain(cp.h, nbc); self.buckets[chash] = pp; phash = chash
        pp = cp; cp = cp.next
        while cp is not None:
            chash = constrain(cp.h, nbc)
            if chash == phash:
                pp = cp
            elif self.buckets[chash] is None:
                self.buckets[chash] = pp; pp = cp; phash = chash
            else:
                pp.next = cp.next
                cp.next = self.buckets[chash].next
                self.buckets[chash].next = cp
            cp = pp.next
    def rehash(self, n):
        if n == 1: n = 2
        elif n & (n - 1): n = next_prime(n)
        if n > len(self.buckets): self.do_rehash(n)
    def insert(self, key):
        h = cityhash64(key); bc = len(self.buckets)
        if bc:
            chash = constrain(h, bc); nd = self.buckets[chash]
            if nd is not None:
                nd = nd.next
                while nd is not None and (nd.h == h or constrain(nd.h, bc) == chash):
                    if nd.h == h and nd.key == key: return False
                    nd = nd.next
        node = Node(h, key)
        if self.size + 1 > bc * 1.0 or bc == 0:
            self.rehash(max(2 * bc + (0 if is_pow2(bc) else 1), int(math.ceil(float(self.size + 1) / 1.0))))
            bc = len(self.buckets)
        chash = constrain(h, bc)
        pn = self.buckets[chash]
        if pn is None:
            pn = self.p1
            node.next = pn.next; pn.next = node
            self.buckets[chash] = pn
            if node.next is not None:
                self.buckets[constrain(node.next.h, bc)] = node
        else:
            node.next = pn.next; pn.next = node
        self.size += 1
        return True
    def __iter__(self):
        n = self.p1.next
        while n is not None:
            yield n; n = n.next

def hash_combine(seed, value): return (seed ^ ((value + 0x9e3779b9 + ((seed << 6) & M) + (seed >> 2)) & M)) & M

def main():
    names_path, src, dst = sys.argv[1:4]
    table = HashTable()
    for line in open(names_path, "rb").read().splitlines():
        assert table.insert(line)
    combined = 0
    for node in table: combined = hash_combine(combined, node.h)
    data = bytearray(open(src, "rb").read())
    info = [i for i in zipfile.ZipFile(src).infolist() if i.filename.endswith("/.data/serialization_id")]
    assert len(info) == 1 and info[0].file_size == 40 and info[0].compress_type == 0
    info = info[0]
    off = info.header_offset
    assert data[off:off + 4] == b"PK\x03\x04"
    name_len, extra_len = struct.unpack_from("<HH", data, off + 26)
    start = off + 30 + name_len + extra_len
    old = bytes(data[start:start + 40])
    new = (f"{combined:020d}" + old[20:].decode()).encode()
    assert len(new) == 40 and old[:20] != new[:20]
    old_crc, new_crc = zlib.crc32(old), zlib.crc32(new)
    assert old_crc == info.CRC
    data[start:start + 40] = new
    old_le, new_le = struct.pack("<I", old_crc), struct.pack("<I", new_crc)
    patched = []
    if u32(data, off + 14) == old_crc:                       # local header copy, if filled in
        data[off + 14:off + 18] = new_le; patched.append("local header")
    if data[start + 40:start + 44] == b"PK\x07\x08":         # data descriptor
        assert data[start + 44:start + 48] == old_le
        data[start + 44:start + 48] = new_le; patched.append("data descriptor")
    name = info.filename.encode()
    cd = data.rfind(b"PK\x01\x02", 0, len(data))
    while cd != -1 and data[cd + 46:cd + 46 + len(name)] != name:
        cd = data.rfind(b"PK\x01\x02", 0, cd)
    assert cd != -1 and data[cd + 16:cd + 20] == old_le
    data[cd + 16:cd + 20] = new_le; patched.append("central directory")
    open(dst, "wb").write(data)
    print("linux id  :", old.decode()); print("libc++ id :", new.decode())
    print("crc fields:", ", ".join(patched), f"{old_crc:08x} -> {new_crc:08x}")
    print("bytes changed:", sum(a != b for a, b in zip(open(src, 'rb').read(), data)))
    print("sha256    :", hashlib.sha256(data).hexdigest())

if __name__ == "__main__":
    main()
