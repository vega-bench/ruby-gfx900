// In-process SDK compatibility test. Fetch is always intercepted, with no real API key.
import {strict as assert} from "node:assert";
import {readFileSync} from "node:fs";
const {default: OpenAI} = await import(process.env.G9_TEST_OPENAI);
const sse=readFileSync(0, "utf8");
const events=sse.split("\n").filter(s=>s.startsWith("data: ")).map(s=>JSON.parse(s.slice(6)));
assert.deepEqual(events.map(e=>e.sequence_number), events.map((_,i)=>i));
assert.deepEqual(events.map(e=>e.type),["response.created","response.in_progress","response.output_item.added",
    "response.custom_tool_call_input.delta","response.custom_tool_call_input.done","response.output_item.done","response.completed"]);
const sdk=new OpenAI({apiKey:"fixture",baseURL:"http://127.0.0.1:1/v1",maxRetries:0,fetch:async(url,opts)=>{
    assert.equal(String(url),"http://127.0.0.1:1/v1/responses");
    assert.equal(JSON.parse(opts.body).stream,true);
    return new Response(sse,{headers:{"content-type":"text/event-stream"}});
}});
const r=await sdk.responses.stream({model:"ruby",input:"fixture",store:false}).finalResponse();
assert.equal(r.status,"completed");
assert.equal(r.output[0].type,"custom_tool_call");
assert.equal(r.output[0].call_id,"call_fixture");
assert.equal(r.output[0].input,"*** Begin Patch\n*** Add File: sample.txt\n+hello\n*** End Patch\n");
assert.equal(r.output[0].input,events[3].delta);
assert.equal(r.output[0].input,events[4].input);
assert.equal(r.usage.output_tokens_details.reasoning_tokens,0);
assert.equal(r.usage.input_tokens_details.cached_tokens,32);
assert.equal(r.usage.total_tokens,100);
console.log("PASS Responses SDK replay, patch and usage");
