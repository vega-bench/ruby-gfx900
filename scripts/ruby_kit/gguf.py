"""A bounded, read-only GGUF header reader (v2 / v3, little endian, as ggml reads them): metadata and the tensor table,
never the weights. A GGUF is untrusted input: every count and length is checked against a limit and the file's size.
"""
import os
import re
import stat
import struct

MAX_HEADER = 256 << 20          # the header (tokenizer included) of the biggest models is about 25 MB
MAX_KV, MAX_TENSORS = 100_000, 100_000
MAX_NAME, MAX_STRING, MAX_KEEP_ARRAY = 256, 4096, 4096
MAX_ARRAY = 20_000_000
MAX_PARTS = 512

# ggml type id: (name, values a block, bytes a block)
TYPES = {0: ("F32", 1, 4), 1: ("F16", 1, 2), 2: ("Q4_0", 32, 18), 3: ("Q4_1", 32, 20), 6: ("Q5_0", 32, 22), 7: ("Q5_1", 32, 24),
         8: ("Q8_0", 32, 34), 9: ("Q8_1", 32, 36), 10: ("Q2_K", 256, 84), 11: ("Q3_K", 256, 110), 12: ("Q4_K", 256, 144),
         13: ("Q5_K", 256, 176), 14: ("Q6_K", 256, 210), 15: ("Q8_K", 256, 292), 16: ("IQ2_XXS", 256, 66), 17: ("IQ2_XS", 256, 74),
         18: ("IQ3_XXS", 256, 98), 19: ("IQ1_S", 256, 50), 20: ("IQ4_NL", 32, 18), 21: ("IQ3_S", 256, 110), 22: ("IQ2_S", 256, 82),
         23: ("IQ4_XS", 256, 136), 24: ("I8", 1, 1), 25: ("I16", 1, 2), 26: ("I32", 1, 4), 27: ("I64", 1, 8), 28: ("F64", 1, 8),
         29: ("IQ1_M", 256, 56), 30: ("BF16", 1, 2), 34: ("TQ1_0", 256, 54), 35: ("TQ2_0", 256, 66), 39: ("MXFP4", 32, 17),
         40: ("NVFP4", 64, 36), 41: ("Q1_0", 128, 18), 42: ("Q2_0", 64, 18), 43: ("F8_E4M3", 1, 1)}
_SCALAR = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}


class GGUFError(ValueError):
    """the file is not a GGUF this reader accepts (the message says why)."""


class Tensor:
    __slots__ = ("name", "type", "n_dims", "ne", "nbytes", "offset", "f32")

    def __init__(self, name, typ, ne, nbytes, offset):
        self.name, self.type, self.nbytes, self.offset = name, typ, nbytes, offset
        self.f32 = False      # loads as fp32 rows whatever its type is (fit.py)
        self.ne = tuple(ne) + (1,) * (4 - len(ne))
        self.n_dims = max([i + 1 for i in range(4) if self.ne[i] > 1] or [1])    # as ggml_n_dims


class _Reader:
    def __init__(self, f, size):
        self.f, self.size, self.pos = f, size, 0
        self.limit = min(size, MAX_HEADER)

    def take(self, n):
        if n < 0 or self.pos + n > self.limit:
            raise GGUFError("the header is cut off (an incomplete download?)" if self.pos + n > self.size
                            else "the header is larger than %d MB" % (MAX_HEADER >> 20))
        b = self.f.read(n)
        if len(b) != n:
            raise GGUFError("the header is cut off (an incomplete download?)")
        self.pos += n
        return b

    def skip(self, n):
        if n < 0 or self.pos + n > self.limit:
            self.take(n)
        self.f.seek(n, 1)
        self.pos += n

    def num(self, c):
        return struct.unpack("<" + c, self.take(struct.calcsize("<" + c)))[0]

    def string(self, most, what):
        n = self.num("Q")
        if n > most:
            raise GGUFError("%s of %d bytes" % (what, n))
        return self.take(n).decode("utf-8", "replace")

    def value(self, t):
        """a metadata value: scalars, strings to MAX_STRING and number arrays to MAX_KEEP_ARRAY; else ("array", n) or
        ("string", n), what was skipped."""
        if t in _SCALAR:
            return self.num(_SCALAR[t])
        if t == 8:
            n = self.num("Q")
            if n > MAX_STRING:
                self.skip(n)
                return ("string", n)
            return self.take(n).decode("utf-8", "replace")
        if t != 9:
            raise GGUFError("unknown metadata type %d" % t)
        et, n = self.num("I"), self.num("Q")
        if n > MAX_ARRAY:
            raise GGUFError("a metadata array of %d entries" % n)
        if et in _SCALAR:
            w = struct.calcsize("<" + _SCALAR[et])
            if n > MAX_KEEP_ARRAY:
                self.skip(n * w)
                return ("array", n)
            return list(struct.unpack("<%d%s" % (n, _SCALAR[et]), self.take(n * w)))
        if et != 8:
            raise GGUFError("a metadata array of type %d" % et)
        for _ in range(n):
            self.skip(self.num("Q"))
        return ("array", n)


class File:
    """one GGUF file: meta {key: value}, tensors [Tensor], size, short (bytes missing at the end)."""

    def __init__(self, path):
        self.path = path
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_BINARY", 0))
        with os.fdopen(fd, "rb", buffering=1 << 20) as f:
            st = os.fstat(f.fileno())
            if not stat.S_ISREG(st.st_mode):
                raise GGUFError("not a regular file")
            self.size = st.st_size
            self._read(_Reader(f, self.size))

    def _read(self, r):
        if self.size < 24 or r.take(4) != b"GGUF":
            raise GGUFError("not a GGUF file")
        self.version = r.num("I")
        if self.version not in (2, 3):
            raise GGUFError("GGUF version %s is not supported (2 and 3 are)" % (
                self.version if self.version < 1000 else "of a big-endian file"))
        nt, nkv = r.num("Q"), r.num("Q")
        if nt > MAX_TENSORS or nkv > MAX_KV:
            raise GGUFError("%d tensors and %d metadata entries" % (nt, nkv))
        self.meta = {}
        for _ in range(nkv):
            k = r.string(MAX_NAME * 4, "a metadata key")
            if k in self.meta:
                raise GGUFError("metadata key %r twice" % k)
            self.meta[k] = r.value(r.num("I"))
        align = self.meta.get("general.alignment", 32)
        if not isinstance(align, int) or align < 8 or align > 1 << 20 or align & (align - 1):
            raise GGUFError("general.alignment %r" % (align,))
        self.tensors, names, end = [], set(), 0
        for _ in range(nt):
            name = r.string(MAX_NAME, "a tensor name")
            nd = r.num("I")
            if name in names:
                raise GGUFError("tensor %r twice" % name)
            if not 1 <= nd <= 4:
                raise GGUFError("tensor %r has %d dimensions" % (name, nd))
            names.add(name)
            ne = [r.num("Q") for _ in range(nd)]
            typ, off = r.num("I"), r.num("Q")
            if typ not in TYPES:
                raise GGUFError("tensor %r has the unknown type %d" % (name, typ))
            tn, blck, bs = TYPES[typ]
            total = 1
            for d in ne:
                total *= d
            if min(ne) < 1 or total > 1 << 46:
                raise GGUFError("tensor %r has the shape %s" % (name, ne))
            if ne[0] % blck:
                raise GGUFError("tensor %r: rows of %d are not whole %s blocks" % (name, ne[0], tn))
            nbytes = total // blck * bs
            if off % align or off > 1 << 50:
                raise GGUFError("tensor %r has a bad offset" % name)
            end = max(end, off + nbytes)
            self.tensors.append(Tensor(name, typ, ne, nbytes, off))
        data = (r.pos + align - 1) // align * align
        self.short = max(0, data + end - self.size) if self.tensors else 0


PART = re.compile(r"-(\d{5})-of-(\d{5})\.gguf\Z")


class Model:
    """a model as the engine opens it: file 1 and, for a split model, the other files next to it (found by file 1's own
    name, never by a name taken from the metadata). missing: part files that are not there."""

    def __init__(self, path):
        f = File(path)
        self.path, self.files, self.missing = path, [f], []
        self.meta, self.tensors = f.meta, list(f.tensors)
        n, no = self._int("split.count", 1), self._int("split.no", 0)
        if n > 1:
            m = PART.search(os.path.basename(path))
            if n > MAX_PARTS or not m or int(m[2]) != n:
                raise GGUFError("part of a %d-file model, but not named NAME-0000k-of-%05d.gguf" % (n, n))
            if no != 0:
                raise GGUFError("this is file %d of %d: give the first one (%s)" % (
                    no + 1, n, os.path.basename(path)[:m.start()] + "-00001-of-%05d.gguf" % n))
            stem = path[:len(path) - len(m[0])]
            seen = {t.name for t in self.tensors}
            for k in range(2, n + 1):
                p = "%s-%05d-of-%05d.gguf" % (stem, k, n)
                if not os.path.exists(p):
                    self.missing.append(p)
                    continue
                g = File(p)
                if any(t.name in seen for t in g.tensors):
                    raise GGUFError("%s repeats a tensor of an earlier file" % os.path.basename(p))
                seen.update(t.name for t in g.tensors)
                self.files.append(g)
                self.tensors += g.tensors
        self.by_name = {t.name: t for t in self.tensors}
        arch = self.meta.get("general.architecture")
        self.arch = arch if isinstance(arch, str) and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}", arch) else ""

    def _int(self, k, d):
        v = self.meta.get(k, d)
        if isinstance(v, bool) or not isinstance(v, int):
            raise GGUFError("%s is not a number" % k)
        return v

    @property
    def size(self):
        return sum(f.size for f in self.files)

    @property
    def short(self):
        return sum(f.short for f in self.files)

    def key(self, k):
        return self.arch + k if k.startswith(".") else k

    def get(self, k, d=None):
        """a number (bools as 0 / 1); d when the key is absent; GGUFError when it is something else (or absent, no d)."""
        v = self.meta.get(self.key(k))
        if v is None:
            if d is None:
                raise GGUFError("no metadata key %s" % self.key(k))
            return d
        if not isinstance(v, (int, float)):
            raise GGUFError("%s is not a number" % self.key(k))
        return v

    def dim(self, k, d=None, most=1 << 24):
        """a size or count: an integer from 0 to most."""
        v = int(self.get(k, d))
        if not 0 <= v <= most:
            raise GGUFError("%s = %d" % (self.key(k), v))
        return v

    def array(self, k, n):
        """a list of n numbers; one number stands for n of them, as in the engine."""
        v = self.meta.get(self.key(k))
        if isinstance(v, (int, float)):
            return [int(v)] * n
        if not isinstance(v, list) or len(v) != n:
            raise GGUFError("%s is not a list of %d numbers" % (self.key(k), n))
        return [int(x) for x in v]

    def tensor(self, name):
        t = self.by_name.get(name)
        if t is None:
            raise GGUFError("no tensor %s%s" % (name, " (a part file is missing)" if self.missing else ""))
        return t
