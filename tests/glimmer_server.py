#!/usr/bin/env python3
"""Run against an idle local Muse Glimmer g9-server with --mmproj.

Usage: python3 tests/glimmer_server.py PORT [--model ALIAS] [--expect-dflash]
If ALIAS is omitted, use the model advertised by /v1/models.
"""

import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen


CHAT_TIMEOUT = 120
# A cold CPU image encode can spend about 100 seconds before prefill.
IMAGE_TIMEOUT = 300


def require(condition, detail):
    if not condition:
        raise AssertionError(detail)


def user(content):
    return {"role": "user", "content": content}


def run(port, model, expect_dflash):
    def request(path, body=None, timeout=CHAT_TIMEOUT):
        req = Request(f"http://127.0.0.1:{port}{path}")
        if body is not None:
            req = Request(req.full_url, json.dumps(body).encode(),
                          {"Content-Type": "application/json"})
        try:
            with urlopen(req, timeout=timeout) as response:
                return response.read()
        except HTTPError as exc:
            raise RuntimeError(f"{path}: HTTP {exc.code}: {exc.read().decode()}") from exc

    def slot():
        slots = json.loads(request("/slots", timeout=5))
        require(len(slots) == 1, f"expected one slot, got {slots!r}")
        return slots[0]

    def chat(messages, max_tokens=64, thinking=False, *, timeout=CHAT_TIMEOUT, **options):
        reply = json.loads(request("/v1/chat/completions", {
            "model": model, "messages": messages, "temperature": 0,
            "max_tokens": max_tokens, "enable_thinking": thinking, **options,
        }, timeout=timeout))
        require(reply["object"] == "chat.completion" and reply["model"] == model
                and reply["id"].startswith("chatcmpl-"), f"bad completion envelope: {reply!r}")
        choice, = reply["choices"]
        message = choice["message"]
        require(choice["index"] == 0 and message["role"] == "assistant", f"bad choice: {choice!r}")
        usage = reply["usage"]
        require(usage["prompt_tokens"] > 0 and 0 < usage["completion_tokens"] <= max_tokens
                and usage["total_tokens"] == usage["prompt_tokens"] + usage["completion_tokens"],
                f"bad usage: {usage!r}")
        for key in ("content", "reasoning_content"):
            text = message.get(key) or ""
            require("<|" not in text and "<atem:" not in text, f"raw template output: {message!r}")
        return choice, reply

    def text_reply(choice, finish="stop"):
        text = choice["message"].get("content")
        require(choice["finish_reason"] == finish and isinstance(text, str)
                and text.strip() and not choice["message"].get("tool_calls"),
                f"expected a text reply ending in {finish}: {choice!r}")
        return text

    def wait_for(predicate, future, detail):
        deadline = time.monotonic() + 20
        while time.monotonic() < deadline:
            if future.done():
                future.result()
                break
            value = predicate()
            if value:
                return value
            time.sleep(0.02)
        raise AssertionError(detail)

    models = json.loads(request("/v1/models"))["data"]
    if model is None:
        model = models[0]["id"]
    require(any(item["id"] == model for item in models), f"{model!r} missing from /v1/models")
    initial = slot()
    require(initial["is_processing"] is False, f"server is busy: {initial!r}")
    if expect_dflash:
        require(initial["speculative"] is True, f"DFlash-2 was not loaded: {initial!r}")

    short = [user("What is the capital of France? Reply with only the city name.")]
    choice, short_alone = chat(short)
    text = text_reply(choice)
    require(text.strip().rstrip(".").casefold() == "paris", f"unexpected capital: {text!r}")
    print("PASS glimmer.openai", flush=True)

    tools = [{"type": "function", "function": {
        "name": "lookup_order",
        "description": "Look up an order and return its delivery code.",
        "parameters": {"type": "object", "properties": {"order_id": {"type": "string"}},
                       "required": ["order_id"]},
    }}]
    history = [user("Call lookup_order for order A123. Then reply with only the delivery code from its result.")]
    choice, _ = chat(history, max_tokens=256, thinking=True, reasoning_effort="low", tools=tools)
    assistant = choice["message"]
    require(choice["finish_reason"] == "tool_calls" and len(assistant.get("tool_calls", [])) == 1,
            f"expected one tool call: {choice!r}")
    call, = assistant["tool_calls"]
    function = call["function"]
    require(call["type"] == "function" and isinstance(call["id"], str) and call["id"]
            and function["name"] == "lookup_order"
            and json.loads(function["arguments"]) == {"order_id": "A123"},
            f"bad tool call: {call!r}")
    code = "VIOLET-7391"
    history.extend([assistant, {"role": "tool", "tool_call_id": call["id"],
                               "content": json.dumps({"delivery_code": code})}])
    choice, _ = chat(history, max_tokens=256, thinking=True, reasoning_effort="low", tools=tools)
    text = text_reply(choice)
    require(text.strip().rstrip(".") == code, f"follow-up missed the tool result: {text!r}")
    print("PASS glimmer.tool_round_trip", flush=True)

    long = [user("List every integer from 1 to 500 in ascending order, separated by commas. "
                 "Start immediately with 1 and do not abbreviate the list.")]
    choice, long_alone = chat(long, max_tokens=192)
    text_reply(choice, finish="length")

    def active_task():
        current = slot()
        return current["id_task"] if current["is_processing"] else None

    def queued_on(task):
        metrics = request("/metrics", timeout=5).decode().splitlines()
        return ("llamacpp:requests_processing 1" in metrics
                and "llamacpp:requests_deferred 1" in metrics
                and active_task() == task)

    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(chat, long, max_tokens=192)
        task = wait_for(active_task, first, "long request never occupied the slot")
        second = pool.submit(chat, short)
        wait_for(lambda: queued_on(task), first, "short request never queued behind the active slot")
        for label, future, alone in (("long", first, long_alone), ("short", second, short_alone)):
            _, reply = future.result()
            for key in ("choices", "usage"):
                require(reply[key] == alone[key],
                        f"{label} queued {key} differs: {reply[key]!r} vs {alone[key]!r}")
    require(slot()["is_processing"] is False, "slot did not return to idle")
    print("PASS glimmer.single_slot_queue", flush=True)

    png = Path(__file__).with_name("img") / "shapes.png"
    url = "data:image/png;base64," + base64.b64encode(png.read_bytes()).decode("ascii")
    choice, reply = chat([user([
        {"type": "image_url", "image_url": {"url": url}},
        {"type": "text", "text": "What color is the circle in the upper left? Reply with only the color."},
    ])], timeout=IMAGE_TIMEOUT)
    text = text_reply(choice)
    require(text.strip().rstrip(".").casefold() == "red", f"unexpected image answer: {text!r}")
    require(reply["timings"].get("image_rows", 0) > 0, f"no image rows: {reply['timings']!r}")
    print("PASS glimmer.image", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("port", type=int)
    parser.add_argument("--model")
    parser.add_argument("--expect-dflash", action="store_true")
    args = parser.parse_args()
    run(args.port, args.model, args.expect_dflash)
