"""Backends. A provider has: label, can_think, headers(), models() -> [{"id", ...}], and chat(req, out) -> (msg, stats):
it streams one reply for req = {model, messages, tools, think} (messages and tools in OpenAI's format), calls
out("think" | "text", piece) as pieces arrive, and returns the assistant message (OpenAI format, tool_calls included)
and stats (usage, timings, finish, t_first). Register another with h.add_provider("name", Class) and --provider name."""
import json, re, time

from .core import ServerError, cut_off, http, sse

KEEP = ("role", "content", "tool_calls", "tool_call_id", "name")


class OpenAI:
    """Any OpenAI-compatible /v1/chat/completions: Ruby, llama.cpp, Ollama, vLLM, LM Studio, OpenAI, OpenRouter.
    Thinking (think_format, else guessed): chat-template = chat_template_kwargs.enable_thinking (Ruby, llama.cpp,
    vLLM), openai = reasoning_effort, openrouter = reasoning.enabled, none = no switch (reasoning is still shown)."""
    def __init__(self, h):
        self.h, self.fmt, self.label = h, h.cfg.get("think_format"), "OpenAI-compatible"

    @property
    def can_think(self): return self.fmt != "none"

    def headers(self): return {"Authorization": "Bearer " + self.h.key} if self.h.key else {}

    def models(self):
        data = json.load(http(self.h.url, "/v1/models", headers=self.headers(), timeout=60)).get("data") or []
        owners, u = {m.get("owned_by") for m in data}, self.h.url
        if not self.fmt:
            self.fmt = ("openai" if "api.openai.com" in u else "openrouter" if "openrouter.ai" in u else
                        "chat-template" if owners & {"ruby", "llamacpp", "vllm"} or any("ruby" in m for m in data) else "none")
        self.label = ("Ruby" if "ruby" in owners or any("ruby" in m for m in data) else "llama.cpp" if "llamacpp" in owners else
                      "vLLM" if "vllm" in owners else "OpenAI" if "api.openai.com" in u else "OpenRouter" if "openrouter.ai" in u else
                      "Ollama" if ":11434" in u or "library" in owners else "LM Studio" if ":1234" in u else "OpenAI-compatible")
        return data

    def chat(self, req, out):
        keep = KEEP + (("reasoning_content",) if self.fmt == "chat-template" else ())
        body = {"model": req["model"], "messages": [{k: v for k, v in m.items() if k in keep} for m in req["messages"]],
                "stream": True, "stream_options": {"include_usage": True}}
        if req["tools"]: body["tools"] = req["tools"]
        if self.fmt == "chat-template": body["chat_template_kwargs"] = {"enable_thinking": req["think"]}
        elif self.fmt == "openai" and req["think"]: body["reasoning_effort"] = "medium"
        elif self.fmt == "openrouter": body["reasoning"] = {"enabled": req["think"]}
        st, reasoning, content, calls, done = {}, "", "", {}, False
        for event, d in sse(http(self.h.url, "/v1/chat/completions", body, self.headers())):
            if event == "done": done = True; break
            if "error" in d:
                e = d["error"]
                raise ServerError("the server said: %s" % (e.get("message") if isinstance(e, dict) else e))
            for k in ("usage", "timings"):
                if d.get(k): st[k] = d[k]
            ch = (d.get("choices") or [{}])[0]
            st["finish"] = ch.get("finish_reason") or st.get("finish")
            delta = ch.get("delta") or {}
            think = delta.get("reasoning_content") or delta.get("reasoning")
            if "t_first" not in st and (think or delta.get("content") or delta.get("tool_calls")): st["t_first"] = time.time()
            if isinstance(think, str) and think: reasoning += think; out("think", think)
            if delta.get("content"): content += delta["content"]; out("text", delta["content"])
            for tc in delta.get("tool_calls") or []:
                call = calls.setdefault(tc.get("index", 0), {"id": "", "type": "function", "function": {"name": "", "arguments": ""}})
                call["id"] = tc.get("id") or call["id"]
                fn = tc.get("function") or {}
                call["function"]["name"] += fn.get("name") or ""
                call["function"]["arguments"] += fn.get("arguments") or ""
        if not (done or st.get("finish")): raise cut_off()   # some servers send a finish reason and no [DONE]
        msg = {"role": "assistant", "content": content}
        if reasoning: msg["reasoning_content"] = reasoning
        if calls:
            msg["tool_calls"] = [calls[i] for i in sorted(calls)]
            for i, call in enumerate(msg["tool_calls"]): call["id"] = call["id"] or "call_%d" % i
        return msg, st


class Anthropic:
    """Anthropic's Messages API (/v1/messages, x-api-key). Messages are kept in OpenAI's format and converted here;
    thinking blocks (with their signatures) go back with the tool results, as the API asks."""
    label, can_think = "Anthropic", True

    def __init__(self, h): self.h = h

    def headers(self): return {"x-api-key": self.h.key or "", "anthropic-version": "2023-06-01"}

    def models(self):
        data = json.load(http(self.h.url, "/v1/models", headers=self.headers(), timeout=60)).get("data") or []
        return [{"id": m["id"], "owned_by": "anthropic"} for m in data]

    @staticmethod
    def convert(messages):
        system, out = "", []
        for m in messages:
            role = m["role"]
            if role == "system": system += m["content"]; continue
            if role == "tool":
                block = {"type": "tool_result", "tool_use_id": m["tool_call_id"], "content": m["content"] or "(empty)"}
                prev = out[-1]["content"] if out and out[-1]["role"] == "user" and isinstance(out[-1]["content"], list) else None
                if prev and prev[0].get("type") == "tool_result": prev.append(block)
                else: out.append({"role": "user", "content": [block]})
                continue
            if role == "user":
                cont = m["content"]
                if isinstance(cont, list):
                    blocks = []
                    for p in cont:
                        if p["type"] == "text": blocks.append({"type": "text", "text": p["text"]})
                        else:
                            mt, data = re.match(r"data:([^;]+);base64,(.*)", p["image_url"]["url"], re.S).groups()
                            blocks.append({"type": "image", "source": {"type": "base64", "media_type": mt, "data": data}})
                    cont = blocks
                out.append({"role": "user", "content": cont})
                continue
            blocks = list(m.get("anthropic_thinking") or [])
            if m.get("content"): blocks.append({"type": "text", "text": m["content"]})
            for tc in m.get("tool_calls") or []:
                try: args = json.loads(tc["function"]["arguments"] or "{}")
                except ValueError: args = {}
                blocks.append({"type": "tool_use", "id": tc["id"], "name": tc["function"]["name"], "input": args})
            out.append({"role": "assistant", "content": blocks or [{"type": "text", "text": "(no reply)"}]})
        return system, out

    def chat(self, req, out):
        system, msgs = self.convert(req["messages"])
        body = {"model": req["model"], "max_tokens": int(self.h.cfg.get("max_tokens", 8192)), "messages": msgs, "stream": True}
        if system: body["system"] = system
        if req["tools"]:
            body["tools"] = [{"name": t["function"]["name"], "description": t["function"]["description"],
                              "input_schema": t["function"]["parameters"]} for t in req["tools"]]
        if req["think"]: body["thinking"] = {"type": "enabled", "budget_tokens": min(4096, body["max_tokens"] // 2)}
        blocks, st, u, done = {}, {}, {}, False
        for event, d in sse(http(self.h.url, "/v1/messages", body, self.headers())):
            t = d.get("type") if d else "message_stop"
            if t == "message_stop": done = True; break
            if t == "error": raise ServerError("the server said: %s" % d.get("error", {}).get("message"))
            if t == "message_start":
                mu = d["message"].get("usage", {})
                u["prompt_tokens"] = mu.get("input_tokens", 0) + mu.get("cache_read_input_tokens", 0) + mu.get("cache_creation_input_tokens", 0)
            elif t == "content_block_start":
                b = blocks[d["index"]] = dict(d["content_block"])
                if b["type"] == "text": b.setdefault("text", "")
                elif b["type"] == "thinking": b.setdefault("thinking", "")
                elif b["type"] == "tool_use": b["json"] = ""
            elif t == "content_block_delta":
                b, x = blocks[d["index"]], d["delta"]
                st.setdefault("t_first", time.time())
                if x["type"] == "text_delta": b["text"] += x["text"]; out("text", x["text"])
                elif x["type"] == "thinking_delta": b["thinking"] += x["thinking"]; out("think", x["thinking"])
                elif x["type"] == "signature_delta": b["signature"] = b.get("signature", "") + x["signature"]
                elif x["type"] == "input_json_delta": b["json"] += x["partial_json"]
            elif t == "message_delta":
                st["finish"] = d.get("delta", {}).get("stop_reason")
                u["completion_tokens"] = d.get("usage", {}).get("output_tokens", 0)
        if not (done or st.get("finish")): raise cut_off()
        u["total_tokens"] = u.get("prompt_tokens", 0) + u.get("completion_tokens", 0)
        st["usage"] = u
        bl = [blocks[i] for i in sorted(blocks)]
        msg = {"role": "assistant", "content": "".join(b["text"] for b in bl if b["type"] == "text")}
        thinking = [{k: v for k, v in b.items() if k != "json"} for b in bl if b["type"] in ("thinking", "redacted_thinking")]
        if thinking: msg["anthropic_thinking"] = thinking
        calls = [{"id": b["id"], "type": "function", "function": {"name": b["name"], "arguments": b["json"] or "{}"}} for b in bl if b["type"] == "tool_use"]
        if calls: msg["tool_calls"] = calls
        return msg, st


def register(h):
    h.add_provider("openai", OpenAI)
    h.add_provider("anthropic", Anthropic)
