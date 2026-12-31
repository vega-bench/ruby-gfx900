// sdk-responses.mjs PORT: the OpenAI JS SDK (the one pi uses) against g9-server's /v1/responses: a plain response, a
// streamed one (the SDK's own event accumulation, which checks the item ids and indexes), a streamed tool round trip
// with the reply's output items sent back as input, the token count, and the error format.
// G9_TEST_OPENAI: path of the SDK's index.mjs.
const { default: OpenAI } = await import(process.env.G9_TEST_OPENAI);
const client = new OpenAI({ baseURL: `http://127.0.0.1:${process.argv[2]}/v1`, apiKey: "x", timeout: 600000, maxRetries: 0 });
const say = (ok, name, detail) => console.log(`${ok ? "PASS" : "FAIL"} D.sdk-responses.${name} ${String(detail).replace(/\n/g, "\\n").slice(0, 140)}`);
const base = { model: "m", max_output_tokens: 512, temperature: 0, reasoning: { effort: "none" } };
const text = (r) => r.output.filter((x) => x.type === "message").flatMap((x) => x.content).map((c) => c.text ?? "").join("");
try {
  const a = await client.responses.create({ ...base, input: "What is the capital of France? One word." });
  say(a.status === "completed" && text(a).trim() !== "" && a.output_text === text(a) && a.store === false, "create", `${a.status}: ${text(a)}`);
  const b = await client.responses.stream({ ...base, input: "What is the capital of France? One word." }).finalResponse();
  say(text(b) === text(a) && b.status === a.status && b.usage.output_tokens === a.usage.output_tokens, "stream-equal", text(b));
  const tools = [{ type: "function", name: "get_weather", description: "Current weather for a city", strict: false,
    parameters: { type: "object", properties: { city: { type: "string" } }, required: ["city"] } }];
  const q = [{ role: "user", content: "What is the weather in Paris right now? Use the get_weather tool." }];
  const t = await client.responses.stream({ ...base, tools, input: q }).finalResponse();
  const fc = t.output.find((x) => x.type === "function_call");
  let city = "";
  try { city = JSON.parse(fc.arguments).city ?? ""; } catch {}
  say(t.status === "completed" && fc && fc.name === "get_weather" && /paris/i.test(city), "stream-function-call", JSON.stringify(fc));
  if (fc) {
    const r = await client.responses.create({ ...base, tools, input: [...q, ...t.output,
      { type: "function_call_output", call_id: fc.call_id, output: '{"city": "Paris", "temp_c": 18, "sky": "cloudy"}' }] });
    say(r.status === "completed" && /18/.test(text(r)), "tool-round-trip", text(r));
  }
  const n = await client.post("/responses/input_tokens", { body: { model: "m", input: q, tools } });
  say(n.input_tokens > 0, "input-tokens", n.input_tokens);
} catch (e) { say(false, "error", e.message ?? e); }
try {
  await client.responses.create({ model: "m", input: "x", previous_response_id: "resp_1" });
  say(false, "error-type", "no error");
} catch (e) { say(e.status === 400 && e.error?.type === "invalid_request_error", "error-type", `${e.status} ${e.error?.type}`); }
