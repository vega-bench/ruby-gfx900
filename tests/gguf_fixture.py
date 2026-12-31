#!/usr/bin/env python3
"""GGUF fixture writer shared by the in-tree case suites (tests/configneg.py, tests/kindcontract.py).

A metadata-only GGUF still has to be internally consistent: the loader walks the tensor list, checks each offset against
the running size at 32-byte alignment, and then reads the data section.

Run: not a suite; import it.
"""
import struct

STR, U32, I32, F32, ARR, U64, I64, F64 = 8, 4, 5, 6, 9, 10, 11, 12   # gguf.h: UINT64 = 10, INT64 = 11, FLOAT64 = 12


def s(t):
    b = t.encode()
    return struct.pack("<Q", len(b)) + b


def kv(key, typ, val, elem = None):
    if typ == STR:
        return s(key) + struct.pack("<I", typ) + s(val)
    if typ == ARR:
        body = b"".join(struct.pack({U32: "<I", I32: "<i", F32: "<f"}[elem], v) for v in val)
        return s(key) + struct.pack("<I", typ) + struct.pack("<I", elem) + struct.pack("<Q", len(val)) + body
    return s(key) + struct.pack("<I", typ) + struct.pack(
        {U32: "<I", I32: "<i", F32: "<f", U64: "<Q", I64: "<q", F64: "<d"}[typ], val)


def write_gguf(path, meta, tensors, esz = 2):
    """Every fixture tensor is f16 (esz 2) unless the caller says otherwise."""
    align_of = 32
    head = [b"GGUF" + struct.pack("<I", 3) + struct.pack("<Q", len(tensors)) + struct.pack("<Q", len(meta))] + list(meta)
    infos, off = [], 0
    for name, dims in tensors:
        off = ((off + align_of - 1) // align_of) * align_of
        infos.append(s(name) + struct.pack("<I", len(dims)) + b"".join(struct.pack("<Q", d) for d in dims) +
                     struct.pack("<I", 1) + struct.pack("<Q", off))
        n = 1
        for d in dims:
            n *= d
        off += n * esz
    body = b"".join(head + infos)
    data_start = ((len(body) + align_of - 1) // align_of) * align_of
    open(path, "wb").write(body + b"\0" * (data_start - len(body)) + b"\0" * off)
