"""Opt-in #1 smoke runner module. Requires authenticated, idle Qwen with checkpoints."""
import secrets


def run(client):
    chat, responses = "/v1/chat/completions", "/v1/responses"
    owner = {"X-Ruby-Session": secrets.token_hex(32)}
    other = {"X-Ruby-Session": secrets.token_hex(32)}
    key = secrets.token_hex(12)
    body = dict(prompt_cache_key=key, temperature=0, max_tokens=2, logprobs=True,
                messages=[dict(role="user", content="Reply with 7. " * 24)])
    client.expect("POST", chat, dict(body, prompt_cache_retention="24h"))   # no session: a plain OpenAI request
    client.expect("POST", chat, dict(body, prompt_cache_reset=True), status=400)
    client.expect("POST", chat, dict(body, prompt_cache_reset=1), status=400, headers=owner)

    def ask(headers, **changes):
        result = client.expect("POST", chat, dict(body, **changes), headers=headers)
        usage = result["usage"]
        n = usage["prompt_tokens_details"]["cached_tokens"]
        assert 0 <= n < usage["prompt_tokens"]
        assert n == result["timings"]["cache_n"]
        assert n + result["timings"]["prompt_n"] == usage["prompt_tokens"]
        choice = result["choices"][0]
        return n, choice["message"], choice["logprobs"]

    cold = ask(owner)
    warm = ask(owner)
    assert cold[0] == 0 and warm[0] > 0 and cold[1:] == warm[1:]
    assert ask(other)[0] == 0
    assert ask(owner, prompt_cache_key=key + "B")[0] == 0
    assert ask(owner, prompt_cache_reset=True)[0] == 0
    assert ask(owner)[0] > 0

    # Stateless client resends a tool call and result. Count-only reset must have no side effects.
    request = dict(prompt_cache_key=key + "tools", temperature=0, max_output_tokens=2,
                   tools=[dict(type="function", name="count", parameters={"type": "object", "properties": {}})],
                   input=[dict(role="user", content="Use count and return its value."),
                          dict(type="function_call", name="count", call_id="call_A", arguments="{}"),
                          dict(type="function_call_output", call_id="call_A", output="7")])

    def respond():
        response = client.expect("POST", responses, request, headers=owner)
        assert response["prompt_cache_key"] == request["prompt_cache_key"]
        usage = response["usage"]
        n = usage["input_tokens_details"]["cached_tokens"]
        assert 0 <= n < usage["input_tokens"]
        return n

    assert respond() == 0
    client.expect("POST", responses + "/input_tokens", dict(request, prompt_cache_reset=True), headers=owner)
    assert respond() > 0
    request["input"].extend([dict(role="assistant", content="7"), dict(role="user", content="Repeat it.")])
    assert respond() > 0
