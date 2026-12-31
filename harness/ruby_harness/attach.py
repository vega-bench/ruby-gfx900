"""@file attachments: pictures, documents and video in a message. Standard library first; Pillow, pdftotext, pypdf and
ffmpeg are used when they are there.

    @photo.png         a picture (png, jpg, webp, gif, bmp), downscaled with Pillow when it is installed
    @notes.md          text and code inline; .html stripped to text; .docx, .xlsx, .pptx read with zipfile;
                       .pdf through pdftotext, else pypdf
    @clip.mp4          a video as N frames (--frames, default 8; 1 a second for short clips), each after its time
                       <1.5 seconds>, plus the subtitles when the file has a subtitle track; needs ffmpeg. A server that says
                       it takes video natively (Ruby: meta.video on /v1/models) gets a video_url instead, with --frames as max_frames.

Pictures go only to a model that can see: Ruby says so on /v1/diag (a projector loaded), others on /v1/models
("capabilities"), the config can say "vision": true/false, and otherwise the first refusal teaches it."""
import base64, html.parser, io, os, re, shutil, subprocess, zipfile
import xml.etree.ElementTree as ET

from .ui import DIM, PINK, c

IMAGES = {".png": "png", ".jpg": "jpeg", ".jpeg": "jpeg", ".webp": "webp", ".gif": "gif", ".bmp": "bmp"}
VIDEOS = {".mp4": "mp4", ".mov": "quicktime", ".mkv": "x-matroska", ".webm": "webm", ".avi": "x-msvideo", ".m4v": "mp4"}
DOCS = {".html", ".htm", ".docx", ".xlsx", ".pptx", ".pdf"}
W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
A = "{http://schemas.openxmlformats.org/drawingml/2006/main}"
S = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
MAX_SIDE, BIG = 1280, 4 * 2**20


class _Text(html.parser.HTMLParser):
    BLOCK = {"p", "div", "br", "li", "tr", "h1", "h2", "h3", "h4", "h5", "h6", "section", "article", "table", "pre"}

    def __init__(self):
        super().__init__()
        self.out, self.skip = [], 0

    def handle_starttag(self, tag, attrs):
        if tag in ("script", "style", "noscript", "head"): self.skip += 1
        elif tag in self.BLOCK: self.out.append("\n")

    def handle_endtag(self, tag):
        if tag in ("script", "style", "noscript", "head"): self.skip = max(0, self.skip - 1)
        elif tag in self.BLOCK: self.out.append("\n")

    def handle_data(self, data):
        if not self.skip: self.out.append(data)


def _xml(z, name): return ET.fromstring(z.read(name))


def _num(name): return [int(x) for x in re.findall(r"\d+", name)] or [0]


def read_document(path):
    """The text of a document, or raises ValueError with what is missing."""
    ext = os.path.splitext(path)[1].lower()
    if ext in (".html", ".htm"):
        p = _Text()
        with open(path, encoding="utf-8", errors="replace") as f: p.feed(f.read())
        return re.sub(r"\n\s*\n+", "\n\n", "".join(p.out)).strip()
    if ext == ".pdf":
        tool = shutil.which("pdftotext")
        if tool:
            r = subprocess.run([tool, "-layout", path, "-"], capture_output=True, timeout=120)
            if r.returncode == 0: return r.stdout.decode("utf-8", "replace").strip()
            raise ValueError("pdftotext could not read it: %s" % r.stderr.decode("utf-8", "replace").strip()[:200])
        try: import pypdf
        except ImportError: raise ValueError("reading a PDF needs pdftotext (poppler-utils) on PATH, or pip install pypdf")
        return "\n\n".join((pg.extract_text() or "") for pg in pypdf.PdfReader(path).pages).strip()
    try: z = zipfile.ZipFile(path)
    except zipfile.BadZipFile: raise ValueError("not a valid %s file" % ext)
    with z:
        if ext == ".docx":
            body = _xml(z, "word/document.xml")
            return "\n".join("".join(t.text or "" for t in p.iter(W + "t")) for p in body.iter(W + "p")).strip()
        if ext == ".pptx":
            slides = sorted((n for n in z.namelist() if re.fullmatch(r"ppt/slides/slide\d+\.xml", n)), key=_num)
            return "\n\n".join("## Slide %d\n" % i + "\n".join("".join(t.text or "" for t in p.iter(A + "t")) for p in _xml(z, s).iter(A + "p"))
                               for i, s in enumerate(slides, 1)).strip()
        if ext == ".xlsx":
            shared = [("".join(t.text or "" for t in si.iter(S + "t"))) for si in _xml(z, "xl/sharedStrings.xml").iter(S + "si")] \
                if "xl/sharedStrings.xml" in z.namelist() else []
            names = [s.get("name") for s in _xml(z, "xl/workbook.xml").iter(S + "sheet")] if "xl/workbook.xml" in z.namelist() else []
            out = []
            for i, s in enumerate(sorted((n for n in z.namelist() if re.fullmatch(r"xl/worksheets/sheet\d+\.xml", n)), key=_num)):
                rows = []
                for row in _xml(z, s).iter(S + "row"):
                    cells = []
                    for cell in row.iter(S + "c"):
                        # empty cells are left out of the file: the reference ("C2") says which column this one is
                        at = 0
                        for ch in re.match(r"[A-Z]{0,3}", cell.get("r") or "").group(): at = at * 26 + ord(ch) - 64
                        if len(cells) < at <= 16384: cells += [""] * (at - 1 - len(cells))
                        v, t = cell.find(S + "v"), cell.get("t")
                        if t == "s" and v is not None: cells.append(shared[int(v.text)])
                        elif t == "inlineStr": cells.append("".join(x.text or "" for x in cell.iter(S + "t")))
                        else: cells.append(v.text if v is not None and v.text else "")
                    rows.append("\t".join(cells))
                out.append("## %s\n%s" % (names[i] if i < len(names) else "Sheet%d" % (i + 1), "\n".join(rows)))
            return "\n\n".join(out).strip()
    raise ValueError("unknown document type %s" % ext)


def image_part(path):
    """(an image_url part, a note or None)."""
    ext = os.path.splitext(path)[1].lower()
    with open(path, "rb") as f: data = f.read()
    fmt, note = IMAGES[ext], None
    try:
        from PIL import Image
        im = Image.open(io.BytesIO(data))
        if max(im.size) > MAX_SIDE or ext in (".bmp", ".gif"):
            im.thumbnail((MAX_SIDE, MAX_SIDE))
            alpha = im.mode in ("RGBA", "LA", "P") and ext != ".gif"
            buf = io.BytesIO()
            im.convert("RGBA" if alpha else "RGB").save(buf, "PNG" if alpha else "JPEG", quality=90)
            data, fmt = buf.getvalue(), "png" if alpha else "jpeg"
            note = "downscaled to %dx%d" % im.size
    except ImportError:
        if len(data) > BIG: note = "%.1f MB sent as it is (pip install pillow to downscale big pictures)" % (len(data) / 2**20)
    except Exception: pass   # not a picture Pillow knows: send it as it is and let the server judge
    return {"type": "image_url", "image_url": {"url": "data:image/%s;base64,%s" % (fmt, base64.b64encode(data).decode())}}, note


def video_parts(path, frames):
    """(parts, a note): timestamped frames, then the subtitles if any. Raises ValueError without ffmpeg."""
    ff = shutil.which("ffmpeg")
    if not ff: raise ValueError("attaching a video needs ffmpeg on PATH (frames are sampled with it)")
    dur, probe = 0.0, shutil.which("ffprobe")
    if probe:
        r = subprocess.run([probe, "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", path], capture_output=True, timeout=60)
        try: dur = float(r.stdout.strip() or 0)
        except ValueError: pass
    if not dur:
        m = re.search(rb"Duration: (\d+):(\d+):([\d.]+)", subprocess.run([ff, "-i", path], capture_output=True, timeout=60).stderr)
        if m: dur = int(m.group(1)) * 3600 + int(m.group(2)) * 60 + float(m.group(3))
    times = [float(t) for t in range(frames) if t < dur] if dur < frames else [dur * (i + 0.5) / frames for i in range(frames)]
    parts = []
    for t in times or [0.0]:
        r = subprocess.run([ff, "-v", "error", "-ss", "%.3f" % t, "-i", path, "-frames:v", "1", "-vf", "scale='min(768,iw)':-2",
                            "-f", "image2pipe", "-c:v", "mjpeg", "-q:v", "3", "pipe:1"], capture_output=True, timeout=120)
        if r.returncode or not r.stdout: continue
        parts += [{"type": "text", "text": "<%.1f seconds>" % t},   # Qwen3-VL's timestamps, as Ruby's own video path writes them
                  {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(r.stdout).decode()}}]
    if not parts: raise ValueError("ffmpeg could not read a frame from it")
    subs = subprocess.run([ff, "-v", "error", "-i", path, "-map", "0:s:0", "-f", "srt", "pipe:1"], capture_output=True, timeout=120)
    text = re.sub(r"(?m)^\d+\s*$|^[\d:,]+ --> [\d:,]+\s*$", "", subs.stdout.decode("utf-8", "replace")).strip() if subs.returncode == 0 else ""
    if text: parts.append({"type": "text", "text": "Subtitles of the video:\n" + re.sub(r"\n{2,}", "\n", text)[:20000]})
    return parts, "%d frames of %.1f s%s" % (len(parts) // 2, dur, ", with subtitles" if text else "")


def _entry(h): return next((m for m in h.models if m.get("id") == h.model), {}) or {}


def _caps(h):
    m = _entry(h)
    caps = m.get("capabilities") or (m.get("meta") or {}).get("capabilities") or []
    return {str(x).lower() for x in (caps if isinstance(caps, list) else [caps])} | ({"vision"} if m.get("type") == "vlm" else set())


def vision(h):
    """True, False, or None (not known: try it)."""
    if h.cfg.get("vision") is not None: return bool(h.cfg["vision"])
    if h.model in h.vision_seen: return h.vision_seen[h.model]
    if h.provider and h.provider.label == "Anthropic": return True
    meta = _entry(h).get("meta") or {}
    if isinstance(meta.get("vision"), bool): return meta["vision"]   # Ruby with --mmproj: meta.vision
    caps = _caps(h)
    if "vision" in caps or "image" in caps: return True
    if getattr(h, "diag_ok", False):
        d = h.get("/v1/diag") or {}
        if "mmproj" in d.get("server", {}): return bool(d["server"]["mmproj"])
    return None


def native_video(h):
    if h.cfg.get("native_video") is not None: return bool(h.cfg["native_video"])
    meta = _entry(h).get("meta") or {}
    if isinstance(meta.get("video"), bool): return meta["video"]   # Ruby: true with a Qwen3-VL projector and ffmpeg on the server
    if "video" in _caps(h): return True
    return bool(getattr(h, "diag_ok", False) and (h.get("/v1/diag") or {}).get("server", {}).get("video"))


def has_media(msgs):
    return any(isinstance(m.get("content"), list) and any(p.get("type") in ("image_url", "video_url") for p in m["content"]) for m in msgs)


def refused(h, msgs):   # a server error on a request with pictures: maybe the model cannot see
    if has_media(msgs) and vision(h) is None:
        h.vision_seen[h.model] = False
        print(c(PINK, "  (the server refused the pictures: %s may have no vision. Ruby: start it with MMPROJ / --mmproj. "
                      "Pictures are now left out for this model; \"vision\": true in the config overrides)" % h.model))


def register(h):
    h.vision_seen = {}

    def attach(h, msg):
        text = msg["content"]
        refs = []
        for m in re.finditer(r"(?<![\w@])@([^\s\"'<>]+)", text):
            ref = m.group(1).rstrip(".,;:!?)")
            try: p = h.resolve(ref)
            except PermissionError as e: print(c(PINK, "  (%s)" % e)); continue
            if os.path.isfile(p) and ref not in [r for r, _ in refs]: refs.append((ref, p))
        if not refs: return None
        docs, media, budget = [], [], int((h.ctx or 32768) * 1.75)   # documents may take about half the context
        for ref, p in refs:
            ext = os.path.splitext(p)[1].lower()
            try:
                if ext in IMAGES:
                    if vision(h) is False:
                        print(c(PINK, "  (%s left out: %s cannot see pictures)" % (ref, h.model))); continue
                    part, note = image_part(p)
                    media += [{"type": "text", "text": "[picture %s]" % ref}, part]
                    print(c(DIM, "  (attached %s%s)" % (ref, ", " + note if note else "")))
                elif ext in VIDEOS:
                    if native_video(h):
                        with open(p, "rb") as f: data = base64.b64encode(f.read()).decode()
                        part = {"url": "data:video/%s;base64,%s" % (VIDEOS[ext], data)}
                        if h.cfg.get("frames"): part["max_frames"] = int(h.cfg["frames"])   # else the server's default
                        media += [{"type": "text", "text": "[video %s]" % ref}, {"type": "video_url", "video_url": part}]
                        print(c(DIM, "  (attached %s as video)" % ref)); continue
                    if vision(h) is False:
                        print(c(PINK, "  (%s left out: %s cannot see pictures, and a video goes as frames)" % (ref, h.model))); continue
                    parts, note = video_parts(p, int(h.cfg.get("frames", 8)))
                    media += [{"type": "text", "text": "[video %s: %s]" % (ref, note)}] + parts
                    print(c(DIM, "  (attached %s: %s)" % (ref, note)))
                else:
                    if ext in DOCS: body = read_document(p)
                    else:
                        with open(p, "rb") as f: raw = f.read(budget * 4 + 1)
                        if b"\0" in raw[:8192]: raise ValueError("not text, a picture, a video or a document type I can read")
                        try: body = raw.decode("utf-8")
                        except UnicodeDecodeError: raise ValueError("not UTF-8 text")
                    room = budget - sum(len(d) for d in docs)
                    if len(body) > room:
                        hint = ("; /index %s lets retrieve search all of it" % (os.path.dirname(ref) or ".")) if "retrieve" in h.tools else \
                               ("; a server with an embedding model could search all of it (retrieve)")
                        print(c(PINK, "  (%s is about %d tokens, more than fits: sent the first %d%%%s)" % (
                            ref, len(body) // 3.5, 100 * max(room, 0) // len(body), hint)))
                        body = body[:max(room, 0)] + "\n[... the rest of %s is cut]" % ref
                    else: print(c(DIM, "  (attached %s, %d characters)" % (ref, len(body))))
                    docs.append("\n\n<file name=\"%s\">\n%s\n</file>" % (ref, body))
            except (ValueError, OSError, ET.ParseError, KeyError, subprocess.TimeoutExpired) as e:
                print(c(PINK, "  (cannot attach %s: %s)" % (ref, e)))
        text += "".join(docs)
        return {"role": "user", "content": [{"type": "text", "text": text}] + media if media else text}

    def connect(h):
        miss = [x for x, ok in (("PDF: needs pdftotext or pypdf", shutil.which("pdftotext") or _has("pypdf")),
                                ("video: needs ffmpeg", shutil.which("ffmpeg"))) if not ok]
        v = vision(h)
        see = "pictures" if v is not False else c(DIM, "no pictures (text-only model)")
        h.banner_rows.append(("@file", see + ", documents, video" + (c(DIM, " (%s)" % "; ".join(miss)) if miss else "")))

    h.on("user_message", attach)
    h.on("connect", connect)


def _has(mod):
    try: __import__(mod); return True
    except ImportError: return False
