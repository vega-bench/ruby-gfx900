#!/usr/bin/env python3
"""Offline tests of the tools in scripts/ruby_kit: no GPU, no network, no real model, a few seconds.

  tests/kit_test.py                 run them
  tests/kit_test.py --write DIR     write the made-up GGUFs, to run g9-info --fit on them again (GOLD below came from that)

The GGUFs have real headers (shapes of Qwen3.8-27B and Qwen4-35B-A3B) and no weights: their data is a hole in the file."""
import contextlib
import io
import json
import http.server
import os
import re
import struct
import subprocess
import sys
import tempfile
import threading
import unittest
import unittest.mock
from pathlib import Path
from unittest import mock

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import ruby  # noqa: E402
from ruby_kit import bench, clients, common, doctor, fit, gguf, planner, top, transcript, tuning  # noqa: E402

TID = {v[0]: k for k, v in gguf.TYPES.items()}
SECRET = "sk-test-0123456789abcdef"

# g9-info --fit 16.98 / 34.16 of ghcr.io/g0ldd1/ruby-gfx906:2.2.1 on the files of --write (CPU only):
# (KV, MTP) -> weights GB, buffers GB, KiB a token, most context at 16.98 and at 34.16 GB free
GOLD = {
    "dense.gguf": {("f16", True): ("10.60", "3.78", "68.1", 36864, 282624), ("f16", False): ("10.42", "3.78", "64.1", 41984, 303104),
                   ("q8_0", True): ("10.60", "3.78", "36.2", 69632, 532480), ("q8_0", False): ("10.42", "3.78", "34.1", 78848, 571392)},
    "dense-q4.gguf": {("f16", False): ("14.28", "3.78", "64.1", 0, 244736), ("q8_0", False): ("14.28", "3.78", "34.1", 0, 460800)},
    "moe.gguf": {("f16", True): ("22.48", "2.47", "25.6", 0, 351232), ("f16", False): ("21.94", "2.47", "23.2", 0, 409600),
                 ("q8_0", True): ("22.48", "2.46", "15.2", 0, 589824), ("q8_0", False): ("21.94", "2.46", "13.9", 0, 686080)},
    "moe-iq2.gguf": {("f16", True): ("15.78", "2.47", "25.6", 0, 607232), ("f16", False): ("15.40", "2.47", "23.2", 0, 684032),
                     ("q8_0", True): ("15.78", "2.46", "15.2", 0, 1018880), ("q8_0", False): ("15.40", "2.46", "13.9", 0, 1146880)},
}


# g9-info --fit 16.98 on glimmer.gguf (CPU only): (KV, G9_GL_TS_LM, rank of G9_TSPLIT or -1) -> weights GB, buffers GB, KiB a token, most context
GOLD_GLIMMER = {
    ("f16", "0", -1): ("17.80", "2.70", "13.0", 0),
    ("f16", "0", 0): ("9.62", "1.90", "6.5", 820224),
    ("f16", "0", 1): ("8.19", "1.88", "6.5", 1037312),
    ("f16", "1", 0): ("8.91", "1.89", "6.5", 928768),
    ("f16", "1", 1): ("8.91", "1.89", "6.5", 928768),
    ("q8_0", "0", -1): ("17.80", "2.65", "6.9", 0),
    ("q8_0", "0", 0): ("9.62", "1.88", "3.5", 1048576),
    ("q8_0", "0", 1): ("8.19", "1.86", "3.5", 1048576),
    ("q8_0", "1", 0): ("8.91", "1.87", "3.5", 1048576),
    ("q8_0", "1", 1): ("8.91", "1.87", "3.5", 1048576),
}


# ---------------------------------------------------------------------------------------------------- made-up GGUF files

def enc(v):
    if isinstance(v, bool):
        return 7, struct.pack("<?", v)
    if isinstance(v, int):
        return (4, struct.pack("<I", v)) if 0 <= v < 1 << 32 else (11, struct.pack("<q", v))
    if isinstance(v, float):
        return 6, struct.pack("<f", v)
    if isinstance(v, str):
        b = v.encode()
        return 8, struct.pack("<Q", len(b)) + b
    t = enc(v[0])[0]
    return 9, struct.pack("<IQ", t, len(v)) + b"".join(enc(x)[1] for x in v)


def write_gguf(path, meta, tensors, version=3, cut=0, count=None):
    """tensors: [(name, type, shape)]; the data is a hole. cut: bytes missing at the end."""
    kv = b"".join(struct.pack("<Q", len(k)) + k.encode() + struct.pack("<I", enc(v)[0]) + enc(v)[1] for k, v in meta.items())
    info, off = b"", 0
    for name, typ, ne in tensors:
        _, blck, bs = gguf.TYPES[TID[typ]]
        n = 1
        for d in ne:
            n *= d
        info += struct.pack("<Q", len(name)) + name.encode() + struct.pack("<I%dQIQ" % len(ne), len(ne), *ne, TID[typ], off)
        off = (off + n // blck * bs + 31) // 32 * 32
    head = b"GGUF" + struct.pack("<IQQ", version, len(tensors) if count is None else count, len(meta)) + kv + info
    head += b"\0" * (-len(head) % 32)
    end = len(head) + off - cut
    with open(path, "wb") as f:
        if os.name == "nt":                                  # elsewhere a file has holes without asking
            import ctypes
            import msvcrt
            n = ctypes.c_ulong()
            if not ctypes.windll.kernel32.DeviceIoControl(ctypes.c_void_p(msvcrt.get_osfhandle(f.fileno())), 0x900C4, None, 0, None, 0, ctypes.byref(n), None):
                raise unittest.SkipTest("no files with holes on this disk")
        f.write(head)
        if end > len(head):
            f.seek(end - 1)
            f.write(b"\0")
    return path


def dense(E=5120, F=17408, n=64, mtp=True, ffn=("IQ2_S", "IQ3_XXS"), gdn="IQ3_XXS"):
    """Qwen3.8-27B's shapes, a type for each kind of matrix."""
    p = "qwen35."
    meta = {"general.architecture": "qwen35", "general.name": "Made-up 27B", p + "block_count": n + mtp, p + "context_length": 262144,
            p + "embedding_length": E, p + "feed_forward_length": F, p + "attention.head_count": 24, p + "attention.head_count_kv": 4,
            p + "rope.dimension_sections": [11, 11, 10, 0], p + "rope.freq_base": 1e7, p + "attention.layer_norm_rms_epsilon": 1e-6,
            p + "attention.key_length": 256, p + "attention.value_length": 256, p + "nextn_predict_layers": int(mtp), p + "ssm.conv_kernel": 4,
            p + "ssm.state_size": 128, p + "ssm.group_count": 16, p + "ssm.time_step_rank": 48, p + "ssm.inner_size": 6144,
            p + "full_attention_interval": 4, p + "rope.dimension_count": 64}
    T = [("output.weight", "Q4_K", (E, 248320)), ("output_norm.weight", "F32", (E,)), ("token_embd.weight", "Q2_K", (E, 248320))]
    for i in range(n + mtp):
        b = "blk.%d." % i
        T += [(b + "attn_norm.weight", "F32", (E,)), (b + "post_attention_norm.weight", "F32", (E,)), (b + "ffn_gate.weight", ffn[0], (E, F)),
              (b + "ffn_up.weight", ffn[0], (E, F)), (b + "ffn_down.weight", ffn[1], (F, E))]
        if i < n and (i + 1) % 4:
            T += [(b + "attn_qkv.weight", gdn, (E, 10240)), (b + "attn_gate.weight", "IQ4_XS", (E, 6144)), (b + "ssm_out.weight", "Q4_K", (6144, E)),
                  (b + "ssm_a", "F32", (48,)), (b + "ssm_dt.bias", "F32", (48,)), (b + "ssm_norm.weight", "F32", (128,)),
                  (b + "ssm_alpha.weight", "Q8_0", (E, 48)), (b + "ssm_beta.weight", "Q4_K", (E, 48)), (b + "ssm_conv1d.weight", "F32", (4, 10240))]
        else:
            T += [(b + "attn_q.weight", "Q2_K", (E, 12288)), (b + "attn_k.weight", "Q4_K", (E, 1024)), (b + "attn_v.weight", "Q4_K", (E, 1024)),
                  (b + "attn_output.weight", "Q5_K", (6144, E)), (b + "attn_q_norm.weight", "F32", (256,)), (b + "attn_k_norm.weight", "F32", (256,))]
        if i == n:
            T += [(b + "nextn.eh_proj.weight", "Q6_K", (2 * E, E)), (b + "nextn.enorm.weight", "F32", (E,)), (b + "nextn.hnorm.weight", "F32", (E,)),
                  (b + "nextn.shared_head_norm.weight", "F32", (E,))]
    return meta, T


def moe(exps="Q4_K", n=40, table=True):
    """Qwen4-35B-A3B's shapes. The n-gram table is a tenth of the real one."""
    E, p = 2048, "qwen4exp."
    recr = [i < n and (i + 1) % 4 != 0 for i in range(n + 1)]
    rows = [1000003] * 16
    meta = {"general.architecture": "qwen4exp", "general.name": "Made-up 35B", p + "block_count": n + 1, p + "context_length": 1048576,
            p + "embedding_length": E, p + "attention.head_count": 16, p + "attention.head_count_kv": 2, p + "rope.dimension_sections": [11, 11, 10, 0],
            p + "rope.freq_base": 1e7, p + "attention.layer_norm_rms_epsilon": 1e-6, p + "expert_count": 256, p + "expert_used_count": 8,
            p + "attention.key_length": 256, p + "attention.value_length": 256, p + "expert_feed_forward_length": 512,
            p + "expert_shared_feed_forward_length": 512, p + "nextn_predict_layers": 1, p + "ssm.conv_kernel": 4, p + "ssm.state_size": 128,
            p + "ssm.group_count": 16, p + "ssm.time_step_rank": 32, p + "ssm.inner_size": 4096, p + "attention.recurrent_layers": recr,
            p + "rope.dimension_count": 64, p + "hyper_connection.count": 4, p + "hyper_connection.low_rank": 256, p + "attention.indexer.head_count": 4,
            p + "attention.indexer.key_length": 128, p + "attention.indexer.top_k": 2048, p + "attention.compress_ratios": [0 if r else 4 for r in recr],
            p + "ple.layers": [1], p + "ple.ngram_size": 3, p + "ple.heads_per_ngram": 8, p + "ple.conv_kernel": 4, p + "ple.eos_token_id": 248044,
            p + "embedding_length_per_layer_input": 128, p + "ple.layer_multipliers": [23703573157769, 20109073645365, 8052911324071],
            p + "ple.head_offsets": [i * 1000003 for i in range(16)], p + "ple.head_vocab_sizes": rows}
    T = [("output.weight", "Q6_K", (E, 248320)), ("token_embd.weight", "IQ4_NL", (E, 248320)), ("output_hc_down.weight", "Q8_0", (4 * E, 256)),
         ("output_hc_norm.weight", "F32", (4 * E,)), ("output_hc_up.weight", "Q8_0", (256, 4 * E))]
    for i in range(n + 1):
        b = "blk.%d." % i
        T += [(b + "ffn_gate_inp.weight", "F32", (E, 256)), (b + "ffn_gate_inp_shexp.weight", "F32", (E,)), (b + "ffn_gate_exps.weight", exps, (E, 512, 256)),
              (b + "ffn_up_exps.weight", exps, (E, 512, 256)), (b + "ffn_down_exps.weight", "Q5_K", (512, E, 256)), (b + "ffn_gate_shexp.weight", "Q8_0", (E, 512)),
              (b + "ffn_up_shexp.weight", "Q8_0", (E, 512)), (b + "ffn_down_shexp.weight", "Q8_0", (512, E))]
        for w in ("attn", "ffn"):
            T += [(b + "hc_%s_down_inject.weight" % w, "Q8_0", (4 * E, 260)), (b + "hc_%s_norm.weight" % w, "F32", (4 * E,)), (b + "hc_%s_up.weight" % w, "Q8_0", (256, 4 * E))]
        if recr[i]:
            T += [(b + "attn_qkv_gate.weight", "Q8_0", (E, 12288)), (b + "ssm_beta_alpha.weight", "Q8_0", (E, 64)), (b + "ssm_conv1d.weight", "F32", (4, 8192)),
                  (b + "ssm_out.weight", "Q8_0", (4096, E)), (b + "ssm_a", "F32", (32,)), (b + "ssm_dt.bias", "F32", (32,)), (b + "ssm_norm.weight", "F32", (128,))]
        else:
            T += [(b + "attn_q.weight", "Q8_0", (E, 8192)), (b + "attn_k.weight", "Q8_0", (E, 512)), (b + "attn_v.weight", "Q8_0", (E, 512)),
                  (b + "attn_output.weight", "Q8_0", (4096, E)), (b + "attn_q_norm.weight", "F32", (256,)), (b + "attn_k_norm.weight", "F32", (256,)),
                  (b + "indexer.k_proj.weight", "BF16", (E, 128)), (b + "indexer.q_proj.weight", "BF16", (E, 512)), (b + "indexer.k_norm.weight", "F32", (128,)),
                  (b + "indexer.q_norm.weight", "F32", (128,))]
        if i == 1:
            T += [(b + "ple_conv1d.weight", "F16", (4, 4 * E)), (b + "ple_key.weight", "BF16", (E, 4 * E)), (b + "ple_value.weight", "BF16", (E, E))]
            T += [(b + "ple_norm_%s.weight" % x, "F32", (4 * E,)) for x in ("conv", "key", "query")]
        if i == n:
            T += [(b + "nextn.eh_proj.weight", "Q5_K", (2 * E, E)), (b + "nextn.enorm.weight", "F32", (E,)), (b + "nextn.hnorm.weight", "F32", (4 * E,)),
                  (b + "nextn.hc_head_down.weight", "Q5_K", (4 * E, 256)), (b + "nextn.hc_head_norm.weight", "F32", (4 * E,)), (b + "nextn.hc_head_up.weight", "Q5_K", (256, 4 * E))]
    if table:
        T.append((fit.PLE, "IQ4_NL", (128, 16 * 1000003)))
    return meta, T


def glimmer(n=52):
    """Muse Glimmer 1.5 30B's shapes."""
    E, F, V, p = 6656, 19968, 202048, "muse-glimmer."
    meta = {"general.architecture": "muse-glimmer", "general.name": "Made-up Glimmer", p + "block_count": n, p + "context_length": 1048576, p + "embedding_length": E,
            p + "feed_forward_length": F, p + "attention.head_count": 32, p + "attention.head_count_kv": 2, p + "rope.freq_base": 5e5,
            p + "attention.layer_norm_rms_epsilon": 1e-5, p + "attention.key_length": 128, p + "attention.value_length": 128, p + "final_logit_softcapping": 20.0,
            p + "logit_scale": 0.196, p + "attention.sliding_window": 2048, p + "attention.sliding_window_pattern": [i % 4 < 3 for i in range(n)]}
    T = [("output.weight", "Q8_0", (E, V)), ("output_norm.weight", "F32", (E,)), ("token_embd.weight", "Q8_0", (E, V))]
    for i in range(n):
        b = "blk.%d." % i
        T += [(b + "attn_gate.weight", "Q8_0", (E, 4096)), (b + "attn_k.weight", "Q8_0", (E, 256)), (b + "attn_output.weight", "Q8_0", (4096, E)),
              (b + "attn_q.weight", "Q8_0", (E, 4096)), (b + "attn_v.weight", "Q8_0", (E, 256)), (b + "ffn_down.weight", "Q4_K", (F, E)),
              (b + "ffn_gate.weight", "Q4_K", (E, F)), (b + "ffn_up.weight", "Q4_K", (E, F)), (b + "attn_k_norm.weight", "F32", (128,)), (b + "attn_q_norm.weight", "F32", (128,))]
        T += [(b + x + ".weight", "F32", (E,)) for x in ("attn_norm", "ffn_norm", "post_attention_norm", "post_ffw_norm")]
    return meta, T


def head_file(path, E=2048, n=40):
    """a separate MTP head: the tensors of block n of moe()."""
    meta, T = moe()
    meta = dict(meta, **{"qwen4exp.embedding_length": E})
    return write_gguf(path, meta, [t for t in T if t[0].startswith("blk.%d." % n)])


def write_all(d):
    write_gguf(os.path.join(d, "dense.gguf"), *dense())
    write_gguf(os.path.join(d, "dense-q4.gguf"), *dense(mtp=False, ffn=("Q4_K", "Q4_K"), gdn="Q4_K"))
    write_gguf(os.path.join(d, "moe.gguf"), *moe())
    write_gguf(os.path.join(d, "moe-iq2.gguf"), *moe("IQ2_XXS"))
    write_gguf(os.path.join(d, "glimmer.gguf"), *glimmer())


# ----------------------------------------------------------------------------------------------------------- a stub server

class Stub(http.server.BaseHTTPRequestHandler):
    """a Ruby server's read-only pages and chat, with a key; state is set on the class."""
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def send(self, code, body, ctype="application/json", headers=()):
        b = body if isinstance(body, bytes) else (body if isinstance(body, str) else json.dumps(body)).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(b)))
        for h in headers:
            self.send_header(*h)
        self.end_headers()
        self.wfile.write(b)

    def allowed(self):
        S = self.server
        S.seen.append((self.path, self.headers.get("Authorization")))
        if S.key and self.path != "/health" and self.headers.get("Authorization") != "Bearer " + S.key:
            self.send(401, {"error": {"message": "invalid API key"}})
            return False
        return True

    def do_GET(self):
        S = self.server
        if not self.allowed():
            return
        if self.path in S.pages:
            v = S.pages[self.path]
            return self.send(*v) if isinstance(v, tuple) else self.send(200, v() if callable(v) else v)
        self.send(404, {"error": {"message": "not found"}})

    def do_POST(self):
        S = self.server
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if not self.allowed():
            return
        S.posts.append(body)
        n = sum(len(str(m.get("content")).split()) for m in body["messages"])
        out = min(body["max_tokens"], 200)
        self.send(200, {"choices": [{"message": {"role": "assistant", "content": "ok"}}], "timings": {
            "prompt_n": n, "cache_n": 0, "prompt_ms": n * 1.0, "predicted_n": out, "predicted_ms": out * 20.0, "predicted_per_second": 50.0,
            "draft_accepted_per_cycle": 0.8}})


DIAG = {"ruby": {"version": "2.2.1", "commit": "abc1234"}, "uptime_s": 9, "model": {"file": "Made-up-27B-IQ3_XXS.gguf", "alias": "private-name", "arch": "qwen35", "quant": "IQ3_XXS", "size_bytes": 1},
        "server": {"ctx": 34816, "slots": 1, "mtp": "1", "kv": "q8_0", "kv_host": False, "split": "", "mmproj": "", "think_default": True, "requests_running": 0},
        "system": {"kernel": "6.8.0", "rocm": "7.14"}, "gpus": [{"index": 0, "name": "AMD Instinct MI50", "pci": "0000:0e:00.0", "vram_total": 16 << 30, "vram_used": 15 << 30,
                                                                "busy_percent": 90, "sclk_mhz": 1700, "sclk_top_mhz": 1725, "power_cap_w": 150, "power_cap_start_w": 225, "edge_c": 61}],
        "throttle": {"active": False, "events": 0, "last": "", "seconds_ago": -1}, "log": ["fit: --ctx 99999 does not fit in 17.0 GB free; using --ctx 34816 (the most that fits)", "\x1b[31mred\x1b[0m"]}
METRICS = "# HELP x y\nllamacpp:requests_processing 0\nllamacpp:requests_deferred 0\nruby_ctx_tokens 34816\nruby_slots 2\nruby_requests_total 10\nruby_request_errors_total 2\nllamacpp:prompt_tokens_total 1000\n"


@contextlib.contextmanager
def stub(key=None, **pages):
    s = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Stub)
    s.key, s.seen, s.posts = key, [], []
    s.pages = {"/health": {"status": "ok"}, "/v1/models": {"data": [{"id": "ruby", "n_ctx": 131072, "meta": {"vision": True}}]}, "/v1/diag": DIAG, "/metrics": (200, METRICS, "text/plain"), "/slots": []}
    s.pages.update(pages.pop("pages", {}))
    s.url = "http://127.0.0.1:%d" % s.server_address[1]
    threading.Thread(target=s.serve_forever, args=(0.01,), daemon=True).start()
    try:
        yield s
    finally:
        s.shutdown()
        s.server_close()


def call(*argv, env=None):
    """(exit code, stdout + stderr) of `ruby argv...`, in this process."""
    out = io.StringIO()
    keep = {k: v for k, v in os.environ.items() if not k.startswith(("RUBY_", "G9_", "HIP_", "ROCR_", "CUDA_", "PI_", "CODEX_", "CLAUDE_", "XDG_", "HERMES_"))}
    with mock.patch.dict(os.environ, dict(keep, **(env or {})), clear=True), contextlib.redirect_stdout(out), contextlib.redirect_stderr(out), mock.patch("sys.stdin", None):
        try:
            rc = ruby.main(list(argv))
        except SystemExit as e:
            rc = e.code
    return rc or 0, out.getvalue()


class Case(unittest.TestCase):
    maxDiff = None

    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.models = os.path.join(cls._tmp.name, "models")
        os.mkdir(cls.models)
        write_all(cls.models)

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def setUp(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.dir = t.name

    def path(self, *p):
        return os.path.join(self.models, *p)

    def kit(self, *argv, env=None):
        return call(*argv, "--models-dir", self.models, "--registry", os.path.join(self.dir, "reg.json"), env=env)

    def registry(self):
        with open(os.path.join(self.dir, "reg.json")) as f:
            return json.load(f)["models"]


# ----------------------------------------------------------------------------------------------------------------- tests

class Header(Case):
    def bad(self, data, want):
        p = os.path.join(self.dir, "x.gguf")
        with open(p, "wb") as f:
            f.write(data)
        with self.assertRaisesRegex(gguf.GGUFError, want):
            gguf.Model(p)

    def test_damaged_headers(self):
        self.bad(b"", "not a GGUF")
        self.bad(b"GGUF" + b"\0" * 40, "version")
        self.bad(b"GGUF" + struct.pack("<IQQ", 3, 1 << 60, 0), "tensors")
        self.bad(b"GGUF" + struct.pack("<IQQ", 3, 0, 1 << 60), "metadata entries")
        self.bad(b"GGUF" + struct.pack("<IQQ", 3, 0, 1) + struct.pack("<Q", 1 << 40), "metadata key of")
        k = struct.pack("<Q", 1) + b"k"
        self.bad(b"GGUF" + struct.pack("<IQQ", 3, 0, 1) + k + struct.pack("<IIQ", 9, 4, 1 << 50), "array of")
        self.bad(b"GGUF" + struct.pack("<IQQ", 3, 0, 1) + k + struct.pack("<IIQ", 9, 9, 1), "array of type 9")
        self.bad(b"GGUF" + struct.pack("<IQQ", 3, 0, 1) + k + struct.pack("<IQ", 8, 1 << 40), "cut off")
        self.bad(b"GGUF" + struct.pack("<IQQ", 3, 0, 2) + (k + struct.pack("<II", 4, 7)) * 2, "twice")
        self.bad(b"GGUF" + struct.pack("<IQQ", 3, 1, 0) + k + struct.pack("<IQIQ", 1, 33, 8, 0), "whole Q8_0 blocks")
        self.bad(b"GGUF" + struct.pack("<IQQ", 3, 1, 0) + k + struct.pack("<IQIQ", 1, 32, 4, 0), "unknown type 4")
        self.bad(b"GGUF" + struct.pack("<IQQ", 3, 1, 0) + k + struct.pack("<IQQIQ", 2, 1 << 40, 1 << 40, 0, 0), "shape")

    def test_every_cut_is_refused(self):
        p = write_gguf(os.path.join(self.dir, "a.gguf"), {"general.architecture": "qwen35", "a.list": [1, 2, 3], "a.s": "text"}, [("t", "F32", (8,))])
        with open(p, "rb") as f:
            whole = f.read()
        for n in range(len(whole)):                           # refused in the header, reported in the data
            with open(p, "wb") as f:
                f.write(whole[:n])
            try:
                self.assertGreater(gguf.Model(p).short, 0)
            except gguf.GGUFError:
                pass

    @unittest.skipUnless(hasattr(os, "mkfifo"), "no named pipes here")
    def test_a_pipe_does_not_hang(self):
        p = os.path.join(self.dir, "pipe.gguf")
        os.mkfifo(p)
        with self.assertRaisesRegex(gguf.GGUFError, "regular file"):
            gguf.Model(p)

    def test_unfinished_download(self):
        p = write_gguf(os.path.join(self.dir, "cut.gguf"), *dense(), cut=5_000_000)
        rc, out = call("inspect", p)
        self.assertEqual(rc, 1)
        self.assertIn("ends 5.0 MB early", out)

    def test_split_files(self):
        meta, T = moe()
        a, b = os.path.join(self.dir, "m-00001-of-00002.gguf"), os.path.join(self.dir, "m-00002-of-00002.gguf")
        write_gguf(a, dict(meta, **{"split.count": 2, "split.no": 0}), T[:-1])
        rc, out = call("inspect", a)
        self.assertEqual(rc, 1)
        self.assertIn("m-00002-of-00002.gguf is missing", out)
        write_gguf(b, {"split.count": 2, "split.no": 1}, T[-1:])
        self.assertEqual(call("inspect", a)[0], 0)
        rc, out = call("inspect", b)
        self.assertIn("give the first one (m-00001-of-00002.gguf)", out)

    def test_names_from_a_file_are_printed_clean(self):
        meta, T = dense()
        p = write_gguf(os.path.join(self.dir, "e.gguf"), dict(meta, **{"general.name": "x\x1b]0;gone\x07\u202egnp"}), T)
        out = call("inspect", p)[1]
        self.assertNotIn("\x1b", out)
        self.assertNotIn("\u202e", out)


class Fit(Case):
    def test_engine_figures(self):
        """the same figures g9-info gave for these files."""
        self.assertTrue(GOLD)
        for name, rows in GOLD.items():
            m = gguf.Model(self.path(name))
            c = fit.config(m)
            for (kv, mtp), want in rows.items():
                p = fit.plan(m, c, kv, 1, mtp)
                got = ("%.2f" % (p.weights / 1e9), "%.2f" % (p.buffers() / 1e9), "%.1f" % p.kib(), p.max_ctx(int(16.98e9)), p.max_ctx(int(34.16e9)))
                self.assertEqual(got, want, (name, kv, mtp))

    def test_glimmer_figures(self):
        """one card and both cards of G9_TSPLIT, as g9-info gives them: (KV, G9_GL_TS_LM, rank, -1 one card)."""
        m = gguf.Model(self.path("glimmer.gguf"))
        c = fit.config(m)
        for (kv, lm, rank), want in GOLD_GLIMMER.items():
            with mock.patch.dict(os.environ, {"G9_GL_TS_LM": lm}):
                p = fit.plan(m, c, kv) if rank < 0 else fit.tensor_plans(m, c, kv)[rank]
            got = ("%.2f" % (p.weights / 1e9), "%.2f" % (p.buffers() / 1e9), "%.1f" % p.kib(), min(p.max_ctx(int(16.98e9)), 1048576))
            self.assertEqual(got, want, (kv, lm, rank))
        one, four = fit.tensor_plans(m, c, "f16", 1)[0], fit.tensor_plans(m, c, "f16", 4)[0]    # the server's wide pass
        self.assertEqual(four.fixed - one.fixed, 40 * (202048 * 4 + 16 * 256 * 130 * 4))

    def test_split_checkpoints_are_in_system_memory(self):
        m = gguf.Model(self.path("dense.gguf"))
        c = fit.config(m)
        whole = fit.qwen_part(m, c, "f16", 0, True, None, 0, c.n_layer, True)
        for p in fit.tensor_plans(m, c):
            self.assertLessEqual(p.per_slot, whole.per_slot)    # one state, not one and four checkpoints
        m = gguf.Model(self.path("moe.gguf"))
        c = fit.config(m)
        whole = fit.qwen_part(m, c, "f16", 0, True, None, 0, c.n_layer, True)
        self.assertLessEqual(fit.row_plan(m, c, "f16", 1, True, None).per_slot, whole.per_slot)

    def test_row_split_halves_what_the_loader_halves(self):
        m = gguf.Model(self.path("moe.gguf"))
        c = fit.config(m)
        whole = fit.plan(m, c)
        cut = [t for t in m.tensors if t.name == "output.weight" or t.name.endswith((".attn_q.weight", ".attn_k.weight", ".attn_v.weight")) or
               fit.block(t.name) < c.n_layer and t.name.endswith(("_exps.weight", ".attn_qkv_gate.weight", ".ssm_beta_alpha.weight", ".ssm_conv1d.weight", ".ssm_a", ".ssm_dt.bias"))]
        half = sum(fit.mat_bytes(t) for t in cut) / 2
        self.assertAlmostEqual(whole.weights - fit.row_plan(m, c, "f16", 1, True, None).weights, half, delta=256 * len(cut))

    def test_lookup_table_in_its_own_file(self):
        """the engine takes a Qwen4 split without the part that holds only the n-gram table when G9_PLE names another copy."""
        d = os.path.join(self.dir, "ple")
        os.mkdir(d)
        meta, T = moe(table=False)
        first = write_gguf(os.path.join(d, "m-00001-of-00002.gguf"), dict(meta, **{"split.count": 2, "split.no": 0, "split.tensors.count": len(T) + 1}), T)
        table = write_gguf(os.path.join(d, "table.gguf"), meta, [(fit.PLE, "IQ4_NL", (128, 16 * 1000003))])
        self.assertTrue(planner.Loaded(first).problems)
        self.assertFalse(planner.Loaded(first, lookup=table).problems)
        args = ("configure", first, "--layout", "single", "--ctx", "8192", "--json", "--vram", "32", "--registry", os.path.join(d, "none.json"))
        self.assertNotEqual(call(*args)[0], 0)
        rc, out = call(*args, env={"G9_PLE": table})
        self.assertEqual(rc, 0, out)
        self.assertGreater(json.loads(out)["host_breakdown"]["lookup_gib"], 1)
        write_gguf(first, dict(meta, **{"split.count": 2, "split.no": 0, "split.tensors.count": len(T) + 2}), T)    # more than the table is missing
        self.assertTrue(planner.Loaded(first, lookup=table).problems)

    def test_glimmer_on_two_cards(self):
        args = ("configure", self.path("glimmer.gguf"), "--layout", "tensor", "--kv", "q8_0", "--slots", "2", "--ctx", "32768", "--vram", "16,16", "--registry",
                os.path.join(self.dir, "none.json"))
        rc, out = call(*args)
        self.assertEqual(rc, 0, out)
        self.assertIn("G9_TSPLIT=0,1", out)
        self.assertNotIn("G9_GL_TS_LM", out)
        self.assertNotIn("--mtp-file", out)
        rc, out = call(*args, env={"G9_GL_TS_LM": "1"})
        self.assertEqual(rc, 0, out)
        self.assertIn("G9_GL_TS_LM=1", out)

    def test_need_and_max_agree(self):
        for name in ("dense.gguf", "moe.gguf"):
            m = gguf.Model(self.path(name))
            c = fit.config(m)
            for slots in (1, 2, 4):
                p = fit.plan(m, c, "q8_0", slots)
                free = int(34.16e9)
                mx = p.max_ctx(free, slots)
                self.assertLessEqual(p.need(mx, slots), free)
                self.assertGreater(p.need(mx + 1024, slots), free)

    def test_split_covers_the_model(self):
        for name in ("dense.gguf", "moe.gguf"):
            m = gguf.Model(self.path(name))
            c = fit.config(m)
            whole = fit.qwen_part(m, c, False, 0, True, None, 0, c.n_layer, True)
            K, a, b, mx = fit.split_plan(m, c, int(16.98e9), int(16.98e9))
            self.assertEqual(a.weights + b.weights, whole.weights)
            self.assertGreater(mx, fit.plan(m, c).max_ctx(int(16.98e9)))
            self.assertGreaterEqual(K, 2 if c.qwen4 else 1)     # the n-gram block stays on the first card

    def test_head_file(self):
        d = os.path.join(self.dir, "m")
        os.mkdir(d)
        p = write_gguf(os.path.join(d, "moe.gguf"), *moe())
        L = planner.Loaded(p)
        self.assertIsNone(L.head)
        head_file(os.path.join(d, "mtp-a.gguf"))
        self.assertEqual(os.path.basename(planner.Loaded(p).head.path), "mtp-a.gguf")
        with open(os.path.join(d, "mtp-junk.gguf"), "wb") as f:
            f.write(b"junk")
        L = planner.Loaded(p)
        self.assertEqual(os.path.basename(L.head.path), "mtp-a.gguf")
        self.assertIn("mtp-junk.gguf does not fit", L.head_note)
        head_file(os.path.join(d, "mtp-b.gguf"))
        L = planner.Loaded(p)
        self.assertIsNone(L.head)
        self.assertIn("several MTP heads match", L.head_note)

    def test_unknown_layout_and_types(self):
        meta, T = dense()
        p = write_gguf(os.path.join(self.dir, "a.gguf"), meta, [t for t in T if t[0] != "blk.5.attn_qkv.weight"])
        self.assertIn("no tensor blk.5.attn_qkv.weight", call("inspect", p)[1])
        p = write_gguf(os.path.join(self.dir, "b.gguf"), meta, [(n, "TQ1_0" if n == "blk.5.ffn_up.weight" else t, s) for n, t, s in T])
        self.assertIn("no GPU kernel for 1 of its matrices", call("inspect", p)[1])
        p = write_gguf(os.path.join(self.dir, "c.gguf"), {"general.architecture": "llama"}, [("t", "F32", (8,))])
        rc, out = call("inspect", p)
        self.assertIn("architecture llama is not supported", out)
        p = write_gguf(os.path.join(self.dir, "d.gguf"), {"general.architecture": "qwen35", "general.type": "adapter"}, [("t", "F32", (8,))])
        self.assertIn("LoRA adapter", call("inspect", p)[1])
        meta["qwen35.attention.head_count"] = 0
        p = write_gguf(os.path.join(self.dir, "z.gguf"), meta, T)
        self.assertIn("Ruby would refuse it", call("inspect", p)[1])


class Configure(Case):
    def plan(self, name, vram, *more):
        rc, out = self.kit("configure", self.path(name), "--vram", vram, *more)
        return rc, out

    def entry(self, name, vram, *more):
        rc, out = self.plan(name, vram, "--save", "m", "--yes", *more)
        self.assertEqual(rc, 0, out)
        return self.registry()["m"]

    def test_16_gb(self):
        e = self.entry("dense.gguf", "16")
        self.assertEqual((e["split"], e["kv"], e["slots"], e["mtp"], e["ctx"]), (False, "f16", 1, "auto", 36864))
        self.assertIn("a q8_0 cache holds 68K", self.plan("dense.gguf", "16")[1])
        e = self.entry("dense.gguf", "15.6")                                     # f16 would leave under 32K
        self.assertEqual((e["kv"], e["mtp"]), ("q8_0", "auto"))
        self.assertGreater(e["ctx"], 32768)

    def test_32_gb(self):
        e = self.entry("dense.gguf", "32")
        self.assertEqual((e["split"], e["kv"], e["ctx"]), (False, "f16", 131072))
        e = self.entry("moe.gguf", "32")
        self.assertEqual((e["split"], e["ctx"], e["arch"]), (False, 131072, "qwen4"))

    def test_two_16_gb(self):
        e = self.entry("moe.gguf", "16,16")
        self.assertTrue(e["split"])
        self.assertGreaterEqual(e["ctx"], 65536)
        self.assertIn("--one-card", self.plan("dense.gguf", "16,16")[1])
        self.assertFalse(self.entry("dense.gguf", "16,16", "--one-card")["split"])

    def test_mixed_cards(self):
        """the bigger card is used, wherever it is, and the command names it."""
        for vram, dev in (("32,16", None), ("16,32", "1")):
            rc, out = self.plan("moe.gguf", vram)
            self.assertEqual(rc, 0, out)
            self.assertIn("one card (card %s)" % (dev or "0"), out)
            self.assertEqual("HIP_VISIBLE_DEVICES=1" in out, dev == "1")
        a, b = self.entry("dense-q4.gguf", "32,16", "--split", "--kv", "f16"), self.entry("dense-q4.gguf", "16,32", "--split", "--kv", "f16")
        self.assertEqual(a["ctx"], b["ctx"])

    def test_no_fit(self):
        rc, out = self.plan("moe.gguf", "16")
        self.assertEqual(rc, 1)
        self.assertIn("does not fit these cards", out)
        rc, out = self.plan("dense.gguf", "16", "--ctx", "200000")
        self.assertEqual(rc, 1)
        self.assertRegex(out, r"--ctx 200000 does not fit: the most here is \d+")
        self.assertEqual(self.plan("dense.gguf", "32", "--slots", "8")[0], 0)     # one card or a layer split takes 8

    def test_the_router_plans_with_the_same_fit(self):
        """a saved entry fits by ruby serve's own sum, and one step more of context does not when the card was full."""
        for name, vram, more in (("dense.gguf", "16", ()), ("dense.gguf", "16,16", ("--split",)), ("moe.gguf", "16,16", ()), ("moe.gguf", "32", ("--slots", "4")),
                                 ("moe.gguf", "32", ("--slots", "2", "--kv", "q8_0")), ("dense-q4.gguf", "32", ("--slots", "3"))):
            e = self.entry(name, vram, *more)
            cards = ruby.detect_cards(vram)
            self.assertNotEqual(ruby.entry_fit(e, cards), "no", (name, vram, more))
            L = planner.Loaded(self.path(name))
            f = planner.ways(L, cards, kv=e["kv"], slots=e["slots"], split=e["split"])[0]
            real = max(p.need(e["ctx"], e["slots"]) for p in f.plans.values()) / 1e9
            self.assertAlmostEqual(ruby.need_gb(e["vram"], e["ctx"], e["kv"], e["split"]), real, delta=0.004)

    def test_command_and_script(self):
        sh = os.path.join(self.dir, "run it.sh")
        rc, out = self.plan("dense.gguf", "16", "--write", sh, "--name", "my model; rm -rf x")
        self.assertEqual(rc, 0, out)
        with open(sh) as f:
            text = f.read()
        self.assertIn("-e MODEL=dense.gguf", text)
        self.assertIn("-v %s:/models" % ruby.shlex.quote(self.models), text)
        self.assertIn("ALIAS='my model; rm -rf x'", text)
        if os.name == "posix":
            subprocess.run(["sh", "-n", sh], check=True)
        self.assertEqual(self.plan("dense.gguf", "16", "--write", sh)[0], 1)       # it exists, and nobody answers
        self.assertEqual(self.plan("dense.gguf", "16", "--write", sh, "--yes")[0], 0)
        self.assertEqual(len([f for f in os.listdir(self.dir) if "ruby-backup" in f]), 1)


class Doctor(Case):
    def test_registry_faults_and_fixes(self):
        ok = json.loads(json.dumps({"title": "t", "arch": "qwen", "file": "dense.gguf", "kv": "q8_0", "slots": 1, "mtp": "auto", "ctx": 16384, "files": ["dense.gguf"],
                                    "vram": {"weights_gb": 12, "buffers_gb": 3.8, "kv_kib": 68}}))
        reg = {"version": 1, "models": {"fine": ok, "long": dict(ok, ctx=200000), "gone": dict(ok, file="gone.gguf"),
                                        "guess": dict(ok, vram=dict(ok["vram"], estimate=True)), "blind": dict(ok, mmproj="none.gguf", files=["dense.gguf", "none.gguf"])}}
        p = os.path.join(self.dir, "reg.json")
        with open(p, "w") as f:
            json.dump(reg, f)
        with stub() as s:
            rc, out = self.kit("doctor", "--url", s.url, "--vram", "16")
            self.assertEqual(rc, 1)
            for want in ("gone.gguf is missing", "context 200000 does not fit: the most is", "a guess from the file size", "none.gguf (vision projector) is missing", "Ruby can fix these"):
                self.assertIn(want, out)
            with open(p) as f:
                self.assertEqual(json.load(f), reg)                                 # looking changes nothing
            self.assertIn("needs an answer", self.kit("doctor", "--url", s.url, "--vram", "16", "--fix")[1])
            rc, out = self.kit("doctor", "--url", s.url, "--vram", "16", "--fix", "--yes")
            self.assertEqual(rc, 0, out)
            self.assertEqual(s.posts, [])                                            # it never sends a request to the model
        m = self.registry()
        self.assertEqual(m["fine"], ok)
        self.assertEqual(m["long"]["ctx"], GOLD["dense.gguf"]["q8_0", True][3])
        self.assertNotIn("estimate", m["guess"]["vram"])
        self.assertIsNone(m["blind"]["mmproj"])
        self.assertIn("gone", m)                                                     # not a safe thing to decide
        self.assertEqual(len([f for f in os.listdir(self.dir) if "ruby-backup" in f]), 1)

    def test_server(self):
        with stub() as s:
            rc, out = call("doctor", "--server-only", "--url", s.url)
        self.assertEqual(rc, 0, out)
        for want in ("Ruby 2.2.1 (abc1234)", "power cap went from 225 W to 150 W", "does not fit in 17.0 GB free", "2 of 10 requests ended in an error"):
            self.assertIn(want, out)
        self.assertNotIn("\x1b", out)

    def test_server_down_and_key(self):
        rc, out = call("doctor", "--server-only", "--url", "http://127.0.0.1:1")
        self.assertEqual(rc, 1)
        self.assertIn("no answer from", out)
        with stub(key=SECRET) as s:
            rc, out = call("doctor", "--server-only", "--url", s.url)
            self.assertIn("wants an API key", out)
            rc, out = call("doctor", "--server-only", "--url", s.url, "--key-env", "K", env={"K": SECRET})
            self.assertEqual(rc, 0, out)
            self.assertNotIn(SECRET, out)

    def test_hostile_server(self):
        for page in ([], "text", {"server": 5, "gpus": [1, None, {"index": "x"}], "throttle": [], "log": {"a": 1}}, {"gpus": "x", "log": [1, 2]}):
            with stub(pages={"/v1/diag": lambda page=page: page, "/v1/models": lambda page=page: page}) as s:
                rc, out = call("doctor", "--server-only", "--url", s.url)
                self.assertNotIn("Traceback", out)
                call("top", "--once", "--interval", "0.2", "--url", s.url)
        with stub(pages={"/v1/models": (302, "", "text/plain", [("Location", "http://127.0.0.1:9/steal")])}) as s:
            rc, out = call("doctor", "--server-only", "--url", s.url)
            self.assertIn("HTTP 302", out)                                           # not followed: the key stays here


class Clients(Case):
    def client(self, name, *more, env=None, s=None):
        return call("client", name, "--url", s.url, "--path", os.path.join(self.dir, "c"), *more, env=env)

    def read(self):
        with open(os.path.join(self.dir, "c"), encoding="utf-8") as f:
            return f.read()

    def test_new_files(self):
        with stub() as s:
            for name in clients.CLIENTS:
                p = os.path.join(self.dir, name)
                rc, out = call("client", name, "--url", s.url, "--path", p, "--yes")
                self.assertEqual(rc, 0, out)
                with open(p) as f:
                    text = f.read()
                self.assertIn(s.url, text)
                self.assertIn("131072", text if name != "claude-code" else text + "131072")
                rc, out = call("client", name, "--url", s.url, "--path", p, "--yes")   # again: nothing to do (YAML is never rewritten)
                self.assertIn("already says this" if name != "hermes" else "does not rewrite YAML", out)
            self.assertEqual(s.posts, [])

    def test_the_rest_of_a_config_stays(self):
        old = {"theme": "dark", "providers": {"other": {"apiKey": SECRET, "baseUrl": "https://x"}, "ruby": {"compat": {"mine": 1}, "models": [{"id": "old"}]}}}
        with open(os.path.join(self.dir, "c"), "w") as f:
            json.dump(old, f)
        with stub() as s:
            rc, out = self.client("pi", s=s)
            self.assertEqual(rc, 1)
            self.assertEqual(json.loads(self.read()), old)                          # nobody answered
            rc, out = self.client("pi", "--dry-run", s=s)
            self.assertEqual((rc, json.loads(self.read())), (0, old))
            rc, out = self.client("pi", "--yes", s=s)
        self.assertEqual(rc, 0, out)
        self.assertNotIn(SECRET, out)
        new = json.loads(self.read())
        self.assertEqual((new["theme"], new["providers"]["other"], new["providers"]["ruby"]["compat"]), ("dark", old["providers"]["other"], {"mine": 1}))
        self.assertEqual([m["id"] for m in new["providers"]["ruby"]["models"]], ["ruby", "old"])
        keep = [f for f in os.listdir(self.dir) if "ruby-backup" in f]
        with open(os.path.join(self.dir, keep[0])) as f:
            self.assertEqual(json.load(f), old)

    def test_a_container_keeps_nothing(self):
        with stub() as s, mock.patch.object(clients, "in_container", lambda: True):
            rc, out = call("client", "pi", "--url", s.url, "--yes", env={"PI_CODING_AGENT_DIR": self.dir})
        self.assertEqual((rc, os.listdir(self.dir)), (1, []))
        self.assertIn('"baseUrl"', out)

    def test_a_file_with_comments_is_left_alone(self):
        for name in ("pi", "opencode"):
            with open(os.path.join(self.dir, "c"), "w") as f:
                f.write('{\n  // mine\n  "a": 1\n}\n')
            with stub() as s:
                rc, out = self.client(name, "--yes", s=s)
            self.assertEqual(rc, 1)
            self.assertIn("// mine", self.read())

    def test_keys_are_named_never_written(self):
        with stub(key=SECRET) as s:
            for name in clients.CLIENTS:
                p = os.path.join(self.dir, name)
                rc, out = call("client", name, "--url", s.url, "--path", p, "--yes", "--key-env", "MY_KEY", env={"MY_KEY": SECRET})
                self.assertEqual(rc, 0, out)
                with open(p) as f:
                    text = f.read()
                self.assertNotIn(SECRET, text + out)
                self.assertIn("MY_KEY", text + out)
            rc, out = call("client", "pi", "--url", s.url, "--key-env", SECRET, "--path", os.path.join(self.dir, "x"))
            self.assertEqual(rc, 1)
            self.assertNotIn(SECRET, out)

    def test_claude_code_never_sends_the_account_token(self):
        with stub() as s:
            self.client("claude-code", "--yes", s=s)
            self.assertEqual(json.loads(self.read())["env"]["ANTHROPIC_AUTH_TOKEN"], "none")
        with stub(pages={"/v1/models": {"data": [{"id": "ruby", "n_ctx": 32768}]}}) as s:
            rc, out = self.client("claude-code", "--yes", s=s)
            self.assertNotIn("AUTO_COMPACT", self.read())
            self.assertIn("long tasks will overflow", out)
            self.assertIn("64,000", self.client("hermes", "--yes", s=s)[1])

    def test_hostile_model_name(self):
        for bad in ('x"\nbase_url = "http://evil', "a\u202eb", "x" * 300, 5):
            with stub(pages={"/v1/models": {"data": [{"id": bad, "n_ctx": 131072}]}}) as s:
                for name in clients.CLIENTS:
                    rc, out = call("client", name, "--url", s.url, "--path", os.path.join(self.dir, "n"), "--yes")
                    self.assertEqual(rc, 1, out)
        self.assertEqual(os.listdir(self.dir), [])

    def test_redaction(self):
        for line in ('  "apiKey": "%s",' % SECRET, "+ api_key = '%s'" % SECRET, '"Authorization": "Bearer abcdefgh1234"', "x: " + SECRET, 'password: "hunter2"'):
            self.assertIn("<hidden>", common.redact(line))
            self.assertNotRegex(common.redact(line), "abcdefgh|hunter2|0123456789")
        for line in ('"apiKey": "none",', '"apiKey": "$MY_KEY"', '"apiKey": "{env:K}"', 'env_key = "K"', '"maxTokens": 100', '"maxTokensField": "max_tokens"', '"model": "x"'):
            self.assertEqual(common.redact(line), line)

    def test_addresses(self):
        self.assertEqual(common.check_url("localhost:8080/v1/"), "http://localhost:8080")
        for bad in ("http://u:p@h", "ftp://h", "http://h?key=1", "http://h/\nX: y", "file:///etc/passwd", "http://"):
            with self.assertRaises(common.KitError):
                common.check_url(bad)


class Bench(Case):
    def test_result(self):
        with stub() as s:
            out_file = os.path.join(self.dir, "r.md")
            rc, out = call("bench", "--url", s.url, "--runs", "2", "--yes", "--out", out_file)
        self.assertEqual(rc, 0, out)
        with open(out_file) as f:
            text = f.read()
        for want in ("Card: AMD Instinct MI50 16 GB", "Power cap: 150 W", "Cooling: (fill in)", "61 C at the start", "Ruby commit: abc1234 (version 2.2.1)",
                     "Model file: Made-up-27B-IQ3_XXS.gguf (IQ3_XXS)", "llama.cpp build: not run", "| decode, code | 50.0 tok/s |", "| prompt reading, 8K | 1000 tok/s |"):
            self.assertIn(want, text)
        for private in ("private-name", s.url, "0000:0e:00.0", os.uname().nodename if hasattr(os, "uname") else "\0"):
            self.assertNotIn(private, text)
        first = [p["messages"][0]["content"][:10] for p in s.posts]
        self.assertEqual(len(set(first)), len(first))                                # no prompt starts like another
        self.assertEqual(len(s.posts), 11)

    def test_busy_and_unasked(self):
        with stub(pages={"/metrics": (200, METRICS.replace("processing 0", "processing 1"), "text/plain")}) as s:
            rc, out = call("bench", "--url", s.url, "--yes")
            self.assertEqual((rc, s.posts), (1, []))
        with stub() as s:
            self.assertEqual((call("bench", "--url", s.url)[0], s.posts), (1, []))


class Top(Case):
    def test_rates(self):
        t = [0]

        def slots():
            t[0] += 1
            return [{"id": 0, "id_task": 7, "is_processing": True, "n_prompt_tokens": 900, "n_prompt_tokens_cache": 100, "n_prompt_tokens_processed": 800,
                     "next_token": [{"n_decoded": 100 * t[0]}]}, {"id": 1, "is_processing": False}]
        with stub(pages={"/slots": slots}) as s:
            rc, out = call("top", "--once", "--interval", "0.5", "--url", s.url)
        self.assertEqual(rc, 0, out)
        v = float(re.search(r"writing now: ([\d.]+) tok/s", out)[1])
        self.assertTrue(100 < v <= 200, out)
        self.assertIn("card 0 [", out)
        self.assertIn("   1  idle", out)


class Catalog(Case):
    def test_catalog(self):
        rc, out = call("catalog")
        self.assertEqual(rc, 0)
        man = ruby.load_manifest()["models"]
        for key in man:
            self.assertIn(key, out)
            rows = json.loads(call("catalog", key, "--json")[1])
            self.assertEqual([q["quant"] for q in rows[0]["quants"]], list(man[key]["quants"]))
            self.assertEqual(call("catalog", key)[0], 0)
        self.assertEqual(call("catalog", "nope")[0], 1)


class Transcript(Case):
    def test_round_trip(self):
        env = {"RUBY_STATE": os.path.join(self.dir, "state")}
        req = {"model": "x", "messages": [{"role": "system", "content": "be brief"}, {"role": "user", "content": "hi \x1b[31m"}], "tools": [{"type": "function"}], "api_key": SECRET, "temperature": 1}
        p = os.path.join(self.dir, "req.json")
        with open(p, "w") as f:
            json.dump(req, f)
        rc, out = call("transcript", "save", "one", p, env=env)
        self.assertEqual(rc, 0, out)
        f = os.path.join(self.dir, "state", "transcripts", "one.json")
        with open(f) as g:
            self.assertEqual(json.load(g), {k: req[k] for k in ("model", "messages", "tools")})
        if os.name == "posix":
            self.assertEqual((os.stat(f).st_mode & 0o777, os.stat(os.path.dirname(f)).st_mode & 0o777), (0o600, 0o700))
        self.assertIn("one", call("transcript", "list", env=env)[1])
        self.assertNotIn("\x1b", call("transcript", "show", "one", env=env)[1])
        with stub() as s:
            rc, out = call("transcript", "restore", "one", "--url", s.url, env=env)
            self.assertEqual(rc, 0, out)
            self.assertEqual((s.posts[0]["messages"], s.posts[0]["tools"], s.posts[0]["max_tokens"], s.posts[0]["model"]), (req["messages"], req["tools"], 1, "ruby"))
        self.assertIn("were still there", out)
        for bad in ("../x", "a/b", "", ".hidden", "x" * 80):
            self.assertEqual(call("transcript", "show", bad, env=env)[0], 1)
        with open(p, "w") as g:
            g.write('{"cwd": "/x"}\n{"role": "user", "content": "from the harness"}\n')
        self.assertEqual(call("transcript", "save", "two", p, env=env)[0], 0)
        for text in ("{}", "[]", "nope", '{"messages": [{"role": "root"}]}', '{"messages": "x"}', "[" * 100000):
            with open(p, "w") as g:
                g.write(text)
            self.assertEqual(call("transcript", "save", "bad", p, env=env)[0], 1)


class Tuning(Case):
    def good(self, **kw):
        d = {"ruby_profile": 1, "model": {"file": "dense.gguf", "arch": "qwen35", "size_bytes": os.path.getsize(self.path("dense.gguf"))}, "cards_gb": [16],
             "settings": {"ctx": 16384, "kv": "q8_0", "slots": 1, "mtp": "auto", "split": False}, "env": {"G9_NGRAM": "4"}, "about": "x"}
        d.update(kw)
        return d

    def file(self, d):
        p = os.path.join(self.dir, "p.json")
        with open(p, "w") as f:
            f.write(d if isinstance(d, str) else json.dumps(d))
        return p

    def test_import_and_export(self):
        rc, out = self.kit("profile", "import", self.file(self.good()), "--name", "mine", "--vram", "16", "--yes")
        self.assertEqual(rc, 0, out)
        e = self.registry()["mine"]
        self.assertEqual((e["ctx"], e["kv"], e["env"], e["file"]), (16384, "q8_0", {"G9_NGRAM": "4"}, "dense.gguf"))
        a, env = ruby.server_args(e, self.models)
        self.assertEqual(env["G9_NGRAM"], "4")
        rc, out = self.kit("profile", "export", "mine", "--vram", "16")
        self.assertEqual(rc, 0, out)
        d = json.loads(out)
        self.assertEqual((d["settings"], d["env"], d["model"]), (self.good()["settings"], {"G9_NGRAM": "4"}, self.good()["model"]))
        self.assertNotIn(self.dir, out)

    def test_refused(self):
        S = self.good()["settings"]
        for d in ("[]", "{", "[" * 50000, {}, self.good(extra=1), self.good(command="rm"), self.good(env={"LD_PRELOAD": "/x.so"}), self.good(env={"G9_NGRAM": "4; rm"}),
                  self.good(env={"G9_NGRAM": 99}), self.good(env={"G9_FIT_QSA": "0"}), self.good(env={"G9_R8_FUSE": 1}), self.good(settings=dict(S, ctx=10**9)),
                  self.good(settings=dict(S, ctx=True)), self.good(settings=dict(S, args=["--x"])), self.good(settings=dict(S, kv="q4")), self.good(settings=dict(S, slots=99)),
                  self.good(model=dict(self.good()["model"], file="../../etc/x.gguf")), self.good(model=dict(self.good()["model"], file="/abs.gguf")),
                  self.good(model=dict(self.good()["model"], size_bytes=5)), self.good(settings=dict(S, ctx=200000)), self.good(about="x" * 2000)):
            rc, out = self.kit("profile", "import", self.file(d), "--name", "bad", "--vram", "16", "--yes")
            self.assertEqual(rc, 1, (d, out))
            self.assertNotIn("Traceback", out)
        self.assertFalse(os.path.exists(os.path.join(self.dir, "reg.json")))

    def test_every_setting_is_documented(self):
        with open(os.path.join(ROOT, "docs", "env.md"), encoding="utf-8") as f:
            text = f.read()
        for k in tuning.ENV:
            self.assertIn(k, text)


class Command(Case):
    def test_old_commands_without_the_kit(self):
        """a copy of ruby.py alone (an old image layout) still lists and pulls."""
        import shutil
        shutil.copy(os.path.join(ROOT, "scripts", "ruby.py"), self.dir)
        shutil.copy(os.path.join(ROOT, "models", "manifest.json"), self.dir)
        r = subprocess.run([sys.executable, "-B", os.path.join(self.dir, "ruby.py"), "list", "--vram", "32", "--models-dir", self.dir], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        r = subprocess.run([sys.executable, "-B", os.path.join(self.dir, "ruby.py"), "--help"], capture_output=True, text=True)
        self.assertIn("not installed", r.stdout)

    def test_image_has_the_kit(self):
        with open(os.path.join(ROOT, "Dockerfile")) as f:
            self.assertIn("COPY scripts/ruby_kit /usr/local/lib/ruby/ruby_kit", f.read())
        with open(os.path.join(ROOT, "docker", "entrypoint.sh")) as f:
            line = re.search(r"^\s*(pull\|\S+)\) exec python3", f.read(), re.M)[1].split("|")
        from ruby_kit import COMMANDS
        self.assertEqual(sorted(line), sorted(["pull", "list", "add", "remove", "serve", *COMMANDS]))



class ImageContext(unittest.TestCase):
    """the image is built without tests/: a target from there may only be asked for where that folder exists"""
    def test_targets_from_tests(self):
        with open(os.path.join(ROOT, "CMakeLists.txt")) as f:
            lines = f.read().splitlines()
        depth, bad = [], []
        for line in lines:
            code = line.strip()
            if code.startswith("if"):
                depth.append("/tests)" in code or "G9_GLIMMER_TESTS" in code)
            elif code.startswith("endif"):
                depth.pop()
            elif code.startswith("add_executable(") and " tests/" in code and not any(depth):
                bad.append(code)
        self.assertEqual(bad, [])
        self.assertEqual(depth, [])


class Engines(unittest.TestCase):
    SHIPPED = []   # engines written for one model that this release has: none, only the place to plug one in (docs/engine-slot.md)

    def test_only_the_named_engines_ship(self):
        root = Path(__file__).resolve().parents[1] / "engines"
        self.assertEqual(sorted(p.name for p in root.iterdir() if p.is_dir()), self.SHIPPED)
        self.assertTrue((root.parent / "src/engine/engine.h").is_file())


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--write":
        os.makedirs(sys.argv[2], exist_ok=True)
        write_all(sys.argv[2])
    else:
        unittest.main()
