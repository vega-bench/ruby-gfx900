// Muse Glimmer 1.5 chat format: see glimmer_chat.h. The renderer follows the GGUF's chat template statement by
// statement; the comments name the template's macros.
#include "glimmer_chat.h"
#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstring>
#include <ctime>
#include <map>
#include <set>
#include <stdexcept>
#include <string_view>

namespace g9::glimmer {

const char * const kBosText = "<|begin_of_text|>";
const char * const kGenPrompt = "<|start|>assistant";
const char * const kImagePlaceholder = "<|patch|>";
const char * const kVideoPlaceholder = "<|video|>";
const char * const kImageStartText = "<|image_start|>";
const char * const kImageEndText = "<|image_end|>";

static const char * const kEom = "<|eom|>";
static const char * const kEot = "<|eot|>";
static const char * const kStart = "<|start|>";
static const char * const kMessage = "<|message|>";

const std::vector<std::string> & stop_strings() {
    static const std::vector<std::string> s = {"<|start|>user", "<|start|>tool", "<|start|>system", "<|start|>developer"};
    return s;
}

// ---------------------------------------------------------------- effort

const char * effort_name(Effort e) {
    switch (e) {
        case Effort::Low: return "low";
        case Effort::Medium: return "medium";
        case Effort::High: return "high";
        default: return "xhigh";
    }
}

int effort_strength(Effort e) {   // reasoning_effort_map
    switch (e) {
        case Effort::Low: return 8;
        case Effort::Medium: return 32;
        case Effort::High: return 256;
        default: return 512;
    }
}

EffortChoice effort_from_client(const std::string & want) {
    std::string w = want;
    for (auto & c : w) c = (char) tolower((unsigned char) c);
    EffortChoice r;
    if (w == "none" || w == "off") { r.level = Effort::Low; r.off = true; }
    else if (w == "minimal" || w == "low") r.level = Effort::Low;
    else if (w == "medium") r.level = Effort::Medium;
    else if (w == "high") r.level = Effort::High;
    else if (w == "xhigh" || w == "max") r.level = Effort::XHigh;
    else throw std::invalid_argument("reasoning_effort must be one of none, minimal, low, medium, high, xhigh, max");
    return r;
}

// ---------------------------------------------------------------- string helpers

static void replace_all(std::string & s, const std::string & from, const std::string & to) {
    if (from.empty()) return;
    size_t i = 0;
    while ((i = s.find(from, i)) != std::string::npos) { s.replace(i, from.size(), to); i += to.size(); }
}

static bool is_py_space(unsigned char c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\v' || c == '\f' || (c >= 0x1c && c <= 0x1f); }

static std::string trim(const std::string & s) {   // jinja's trim: str.strip() (ASCII whitespace here)
    size_t a = 0, b = s.size();
    while (a < b && is_py_space((unsigned char) s[a])) ++a;
    while (b > a && is_py_space((unsigned char) s[b - 1])) --b;
    return s.substr(a, b - a);
}

static bool starts_with(const std::string & s, size_t at, const char * p) {
    const size_t n = strlen(p);
    return at <= s.size() && s.size() - at >= n && s.compare(at, n, p) == 0;
}

std::string esc(const std::string & s) {
    std::string r = s;
    replace_all(r, "<|", "< |");
    replace_all(r, "<image>", "< image>");
    replace_all(r, "<video>", "< video>");
    return r;
}

static std::string esc_header(const std::string & s) {
    std::string r = esc(s);
    replace_all(r, "\r", " ");
    replace_all(r, "\n", " ");
    return r;
}

static std::string esc_attr(const std::string & s) {
    std::string r = esc_header(s);
    replace_all(r, "&", "&amp;");
    replace_all(r, "\"", "&quot;");
    replace_all(r, "'", "&#39;");
    replace_all(r, "<", "&lt;");
    replace_all(r, ">", "&gt;");
    return r;
}

static std::string unesc_attr(const std::string & s) {
    std::string r;
    r.reserve(s.size());
    for (size_t i = 0; i < s.size();) {
        if (s[i] == '&') {
            static const std::pair<const char *, char> ents[] = {{"&amp;", '&'}, {"&quot;", '"'}, {"&#39;", '\''}, {"&lt;", '<'}, {"&gt;", '>'}};
            bool hit = false;
            for (auto & e : ents) if (starts_with(s, i, e.first)) { r += e.second; i += strlen(e.first); hit = true; break; }
            if (hit) continue;
        }
        r += s[i++];
    }
    return r;
}

// JSON string escaping as Python's json.dumps(ensure_ascii=False) and nlohmann: \" \\ \b \f \n \r \t, other control
// characters as \u00xx; everything else (UTF-8 included) as is
static void json_escape_into(std::string & out, const char * p, size_t n) {
    static const char hex[] = "0123456789abcdef";
    for (size_t i = 0; i < n; ++i) {
        const unsigned char c = (unsigned char) p[i];
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) { out += "\\u00"; out += hex[c >> 4]; out += hex[c & 15]; }
                else out += (char) c;
        }
    }
}

static std::string json_str(const std::string & s) {
    std::string r = "\"";
    json_escape_into(r, s.data(), s.size());
    return r + "\"";
}

// the length of s[from, to) that is whole UTF-8 characters, writing them to out with any invalid byte as U+FFFD.
// final = false: a character cut off at `to` is left out (the next piece may complete it); true: it becomes U+FFFD.
static size_t utf8_take(const std::string & s, size_t from, size_t to, bool final, std::string & out) {
    size_t i = from;
    while (i < to) {
        const unsigned char c = (unsigned char) s[i];
        int n = c < 0x80 ? 0 : (c >> 5) == 6 ? 1 : (c >> 4) == 14 ? 2 : (c >> 3) == 30 ? 3 : -1;
        if (n == 0) { out += (char) c; ++i; continue; }
        if (n < 0) { out += "\xEF\xBF\xBD"; ++i; continue; }
        bool bad = false;
        size_t k = 1;
        for (; k <= (size_t) n; ++k) {
            if (i + k >= to) break;
            if ((((unsigned char) s[i + k]) & 0xC0) != 0x80) { bad = true; break; }
        }
        if (!bad && k <= (size_t) n) {   // cut off at `to`
            if (!final) return i - from;
            out += "\xEF\xBF\xBD";    // one U+FFFD for the cut-off sequence (its lead and continuation bytes)
            i += k;
            continue;
        }
        if (bad) { out += "\xEF\xBF\xBD"; ++i; continue; }
        out.append(s, i, n + 1);
        i += n + 1;
    }
    return i - from;
}

// ---------------------------------------------------------------- tojson (Hugging Face's)

static std::string scalar_dump(const json & v) {
    return v.dump(-1, ' ', false, json::error_handler_t::replace);
}

static void tojson_into(std::string & out, const json & v) {
    if (v.is_object()) {
        if (v.empty()) { out += "{}"; return; }
        out += '{';
        bool first = true;
        for (auto it = v.begin(); it != v.end(); ++it) {
            if (!first) out += ", ";
            first = false;
            out += json_str(it.key());
            out += ": ";
            tojson_into(out, it.value());
        }
        out += '}';
    } else if (v.is_array()) {
        if (v.empty()) { out += "[]"; return; }
        out += '[';
        bool first = true;
        for (auto & x : v) {
            if (!first) out += ", ";
            first = false;
            tojson_into(out, x);
        }
        out += ']';
    } else if (v.is_string()) {
        out += json_str(v.get<std::string>());
    } else if (v.is_null()) {
        out += "null";
    } else {
        out += scalar_dump(v);
    }
}

std::string tojson(const json & v) {
    std::string s;
    tojson_into(s, v);
    return s;
}

// a value as jinja's `| string` prints it (Python str())
static std::string py_str(const json & v) {
    if (v.is_string()) return v.get<std::string>();
    if (v.is_null()) return "None";
    if (v.is_boolean()) return v.get<bool>() ? "True" : "False";
    if (v.is_number()) return scalar_dump(v);
    return tojson(v);   // a mapping / list prints as its repr; tojson is the nearest (and never reached by the template)
}

static bool truthy(const json & v) {
    if (v.is_null()) return false;
    if (v.is_boolean()) return v.get<bool>();
    if (v.is_string() || v.is_array() || v.is_object()) return !v.empty();
    if (v.is_number_float()) return v.get<double>() != 0.0;
    if (v.is_number()) return v.get<int64_t>() != 0;
    return true;
}

static const json & get(const json & o, const char * k) {
    static const json null_v;
    if (!o.is_object()) return null_v;
    auto it = o.find(k);
    return it == o.end() ? null_v : *it;
}
static bool has(const json & o, const char * k) { return o.is_object() && o.contains(k); }
static std::string str_or(const json & v, const std::string & d = "") { return v.is_string() ? v.get<std::string>() : v.is_null() ? d : py_str(v); }

// ---------------------------------------------------------------- tool definitions

static const json & fn_of(const json & tool) {   // tool.function if defined else tool
    return has(tool, "function") ? tool.at("function") : tool;
}

static bool is_namespace(const json & tool) { return get(tool, "type").is_string() && get(tool, "type").get<std::string>() == "namespace"; }

// a loose tool deferred: the template reads fn.defer_loading; the tool's own flag and g9_not_listed count too
static bool loose_deferred(const json & tool) {
    return truthy(get(fn_of(tool), "defer_loading")) || truthy(get(tool, "defer_loading")) || has(tool, "g9_not_listed");
}

static const char * const kDeferredFn = "[deferred: use tool_search to load full schema]";

static std::string params_text(const json & fn) {
    const json & p0 = get(fn, "parameters");
    const json p = truthy(p0) ? p0 : json::object();
    if (p.is_object() && p.empty()) return "{\"type\": \"object\", \"properties\": {}, \"additionalProperties\": false}";
    if (p.is_object() && !p.contains("additionalProperties")) {
        std::string s = tojson(p);
        s.pop_back();
        return s + ", \"additionalProperties\": false}";
    }
    return tojson(p);
}

static std::string desc_of(const json & fn) {
    const json & d = get(fn, "description");
    return truthy(d) ? str_or(d) : std::string();
}

// fn_line(name, fn, deferred)
static std::string fn_line(const std::string & name, const json & fn, bool deferred, DeferMode mode) {
    std::string desc = desc_of(fn);
    if (deferred) {
        desc = (mode == DeferMode::StubNameOnly ? std::string() : desc + " ") + kDeferredFn;
        return "\n{\"name\": " + esc(json_str(name)) + ", \"description\": " + esc(json_str(desc)) + ", \"defer_loading\": true}";
    }
    return "\n{\"name\": " + esc(json_str(name)) + ", \"description\": " + esc(json_str(desc)) + ", \"parameters\": " + esc(params_text(fn)) + "}";
}

static bool sameas_false(const json & v) { return v.is_boolean() && !v.get<bool>(); }

static std::string render_tool_defs(const json & tools, DeferMode mode) {
    std::string s =
        "In this environment you have access to a set of tools you can use to answer the user's question.\n\n"
        "You can invoke a function by writing a \"<atem:function_calls>\" block like the following:\n"
        "<atem:function_calls>\n<atem:invoke name=\"$FUNCTION_NAME\">\n<atem:parameter name=\"$PARAMETER_NAME\">$PARAMETER_VALUE</atem:parameter>\n...\n</atem:invoke>\n</atem:function_calls>\n\n"
        "String and scalar parameters should be specified as is, while lists and objects should use JSON format. Note that spaces for string values are not stripped. The output is not expected to be valid XML and is parsed with regular expressions.\n"
        "Here are the functions available in JSONSchema format:\n";
    std::string meta, fns;
    bool loose = false;
    for (auto & tool : tools) {
        if (is_namespace(tool)) {
            const bool ns_deferred = truthy(get(tool, "defer_loading"));
            std::string ns_desc = truthy(get(tool, "description")) ? str_or(get(tool, "description")) : std::string();
            const json & mem0 = get(tool, "tools");
            const json members = truthy(mem0) ? mem0 : json::array();
            bool ft = false, ff = false;
            for (auto & m : members) {
                const json & d = get(fn_of(m), "defer_loading");
                const bool f = sameas_false(d);
                ft = ft || !f;
                ff = ff || f;
            }
            if (ns_deferred)
                ns_desc = mode == DeferMode::StubNameOnly ? std::string("[deferred: use tool_search to load descriptions and schemas]")
                                                          : (ns_desc.empty() ? std::string() : ns_desc + " ") + "[deferred: use tool_search to discover functions]";
            meta += "\n{\"name\": " + esc(json_str(str_or(get(tool, "name")))) + ", \"description\": " + esc(json_str(ns_desc)) +
                    (ns_deferred ? ", \"has_deferred_functions\": true}" : "}");
            for (auto & m : members) {
                const json & mfn = fn_of(m);
                const bool eager = ft && ff && has(mfn, "defer_loading") && sameas_false(mfn.at("defer_loading"));
                if (!ns_deferred || eager || mode == DeferMode::StubNameOnly) {
                    const bool def = ns_deferred ? !eager : truthy(get(mfn, "defer_loading"));
                    fns += fn_line(str_or(get(tool, "name")) + "." + str_or(get(mfn, "name")), mfn, def, mode);
                }
            }
        } else {
            const json & fn = fn_of(tool);
            if (!loose) meta += "\n{\"name\": \"\", \"description\": \"\"}";
            loose = true;
            fns += fn_line(str_or(get(fn, "name")), fn, loose_deferred(tool), mode);
        }
    }
    s += "// Tool metadata" + meta + "\n// Function schemas" + fns;
    s += "\n\n";
    s += "Here are examples of how to call functions in the tool set. To make parallel tool calls, emit each call as its own message (one tool call per message) in consecutive messages, as shown below:\n"
         "(If the tool namespace is not specified, invoke the function directly as `example_function_name_1` rather than `example_tool_name_1.example_function_name_1`)\n\n"
         "to=example_tool_name_1.example_function_name_1\n\n"
         "<atem:function_calls>\n<atem:invoke name=\"example_tool_name_1.example_function_name_1\">\n"
         "<atem:parameter name=\"example_parameter_1\">value_1</atem:parameter>\n"
         "</atem:invoke>\n</atem:function_calls>\n\n"
         "to=example_tool_name_2.example_function_name_2\n\n"
         "<atem:function_calls>\n<atem:invoke name=\"example_tool_name_2.example_function_name_2\">\n"
         "<atem:parameter name=\"example_parameter_2\">This is the value for the second parameter\nthat can span\n\"multiple\" lines\n</atem:parameter>\n"
         "<atem:parameter name=\"example_parameter_3\">value_3</atem:parameter>\n"
         "</atem:invoke>\n</atem:function_calls>\n\n"
         "Tool Use Constraints:\n"
         "You can only invoke one tool call in a single message. To invoke multiple tools in parallel, emit them across separate messages in the same assistant turn, one per message.";
    return s;
}

static std::string render_valid_recipients(const json & tools) {
    std::vector<std::string> rec = {"\"self\"", "\"commentary\""};
    std::string s = "Use the appropriate recipient for each message:\n\n";
    s += "- \"self\": private reasoning and tool planning.\n";
    s += "- \"commentary\": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.\n";
    if (truthy(tools)) {
        std::set<std::string> names;   // unique, sorted by code point (bytes of UTF-8)
        bool have_first = false;
        for (auto & tool : tools) {
            if (is_namespace(tool)) names.insert(str_or(get(tool, "name")) + ".*");
            else if (!have_first) {
                have_first = true;
                names.insert("[func_name] (e.g., " + str_or(get(fn_of(tool), "name")) + ")");
            }
        }
        for (auto & n : names) rec.push_back("\"" + esc_header(n) + "\"");
        s += "- \"tool\" or \"[tool name]\": the name of the tool to call.\n";
    }
    rec.push_back("\"user\"");
    s += "- \"user\": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.\n";
    s += "\n# Valid recipients: ";
    for (size_t i = 0; i < rec.size(); ++i) s += (i ? ", " : "") + rec[i];
    return s + ".";
}

std::string deferred_tool_text(const std::string & name, const json & tool, bool with_schema) {
    std::string s = "Loaded tool: " + name;
    if (with_schema && tool.is_object()) {
        std::string line = fn_line(name, fn_of(tool), false, DeferMode::Omit);   // "\n{...}", esc'd as the system list
        s += line;
    }
    return s;
}

// ---------------------------------------------------------------- render

namespace {
struct Ctx {
    const RenderOptions & opt;
    std::map<std::string, json> all_tools;  // name -> tool, every loose tool (tool_reference parts look them up)
    std::set<std::string> shown;
    std::vector<json> media;
};
}  // namespace

static std::string render_content(Ctx & cx, const json & content) {
    if (content.is_string()) return esc(content.get<std::string>());
    if (content.is_null()) return "";
    std::string out;
    if (!content.is_array()) return esc(py_str(content));
    for (auto & part : content) {
        if (!part.is_object()) continue;
        const std::string t = str_or(get(part, "type"));
        if (t == "image" || t == "input_image" || t == "image_url") { out += kImagePlaceholder; cx.media.push_back(part); }
        else if (t == "video" || t == "input_video" || t == "video_url") { out += kVideoPlaceholder; cx.media.push_back(part); }
        else if (t == "text" || t == "input_text" || t == "output_text") out += esc(has(part, "text") ? py_str(part.at("text")) : std::string());
        else if (t == "tool_reference") {   // not the template's: Claude Code's ToolSearch result (see DeferMode::Omit)
            const json & n = has(part, "tool_name") ? part.at("tool_name") : get(part, "name");
            const std::string name = n.is_string() ? n.get<std::string>() : std::string();
            const auto it = cx.all_tools.find(name);
            const bool first = cx.shown.insert(name).second;   // the schema once, at the first reference
            if (!out.empty()) out += "\n";
            out += esc(deferred_tool_text(name, it != cx.all_tools.end() ? it->second : json(), first));
        }
    }
    return out;
}

static json args_object(const json & tc) {
    const json & a = get(get(tc, "function"), "arguments");
    if (a.is_object()) return a;
    if (a.is_string()) {
        try {
            json j = json::parse(a.get<std::string>());
            if (j.is_object()) return j;
        } catch (const std::exception &) {}
    }
    throw std::invalid_argument("tool_call.function.arguments must be a JSON object (or a string holding one)");
}

static std::string render_atem(const json & tc) {
    const json args = args_object(tc);
    std::string s = "<atem:function_calls>\n<atem:invoke name=\"" + esc_attr(str_or(get(get(tc, "function"), "name"))) + "\">\n";
    for (auto it = args.begin(); it != args.end(); ++it) {
        s += "<atem:parameter name=\"" + esc_attr(it.key()) + "\">";
        const json & v = it.value();
        if (v.is_boolean()) s += v.get<bool>() ? "true" : "false";
        else if (v.is_null()) s += "null";
        else if (v.is_object() || v.is_array()) s += esc(tojson(v));
        else s += esc(py_str(v));
        s += "</atem:parameter>\n";
    }
    return s + "</atem:invoke>\n</atem:function_calls>";
}

static std::string today_local() {
    const std::time_t t = std::time(nullptr);
    std::tm tm{};
    localtime_r(&t, &tm);
    char b[32];
    std::strftime(b, sizeof b, "%Y-%m-%d", &tm);
    return b;
}

static std::string role_of(const json & m) { return str_or(get(m, "role")); }

Rendered render(const json & messages_in, const json & tools_in, const RenderOptions & opt) {
    Ctx cx{opt, {}, {}, {}};
    Rendered r;
    const json messages = messages_in.is_array() ? messages_in : json::array();

    // the tools the system prompt lists
    json tools = json::array();
    if (tools_in.is_array())
        for (auto & t : tools_in) {
            if (!is_namespace(t)) {
                const std::string n = str_or(get(fn_of(t), "name"));
                cx.all_tools[n] = t;
                if (opt.deferred == DeferMode::Omit && loose_deferred(t)) {
                    r.deferred_omitted.push_back(n);
                    continue;
                }
            }
            tools.push_back(t);
        }

    std::string out = opt.add_bos ? kBosText : "";
    std::string instructions;
    size_t rest = 0;
    if (!messages.empty() && (role_of(messages[0]) == "system" || role_of(messages[0]) == "developer")) {
        instructions = render_content(cx, get(messages[0], "content"));
        replace_all(instructions, "Reasoning effort", "Reasoning strength");
        replace_all(instructions, "Reasoning Effort", "Reasoning Strength");
        replace_all(instructions, "reasoning effort", "reasoning strength");
        replace_all(instructions, "REASONING EFFORT", "REASONING STRENGTH");
        rest = 1;
    }
    std::vector<std::string> parts = {"You are an open source large language model trained by Meta Superintelligence Labs",
                                      "Knowledge cutoff: " + opt.cutoff_date + "."};
    const std::string date = opt.current_date ? *opt.current_date : today_local();
    if (!date.empty()) parts.push_back("Current date: " + date + ".");
    if (!instructions.empty()) parts.push_back(instructions);
    if (!tools.empty()) parts.push_back(trim(render_tool_defs(tools, opt.deferred)));
    {
        const json & rf = opt.response_format;
        if (rf.is_object() && str_or(get(rf, "type")) == "json_schema" && get(rf, "json_schema").is_object() &&
            get(get(rf, "json_schema"), "schema").is_object())
            parts.push_back("In your final response to the user's latest message the output must adhere to the following json schema: " +
                            esc(tojson(rf.at("json_schema").at("schema"))));
    }
    {
        std::string low = instructions;
        for (auto & c : low) c = (char) tolower((unsigned char) c);
        const Effort e = opt.no_think ? Effort::Low : opt.effort;
        if (low.find("reasoning strength:") == std::string::npos) parts.push_back("Reasoning strength: " + std::to_string(effort_strength(e)) + ".");
    }
    parts.push_back(trim(render_valid_recipients(tools)));
    out += "<|start|>system<|message|>";
    for (size_t i = 0; i < parts.size(); ++i) out += (i ? "\n\n" : "") + parts[i];
    out += kEot;
    r.system_end = out.size();

    for (size_t i = rest; i < messages.size(); ++i) {
        const json & m = messages[i];
        const std::string role = role_of(m);
        const bool last = i + 1 == messages.size();
        const char * end_token = (!last && role_of(messages[i + 1]) == role) ? kEom : kEot;
        if (role == "system" || role == "developer") {
            out += "<|start|>" + role + "<|message|>" + render_content(cx, get(m, "content")) + kEot;
        } else if (role == "user") {
            out += "<|start|>user<|message|>";
            if (truthy(get(m, "render_timestamp")) && truthy(get(m, "timestamp")) && get(m, "timestamp").is_string())
                out += "[" + esc_header(m.at("timestamp").get<std::string>()) + "] ";
            out += render_content(cx, get(m, "content")) + kEot;
        } else if (role == "tool") {
            std::string tname = truthy(get(m, "name")) ? str_or(get(m, "name")) : std::string();
            if (tname.empty()) {
                const json & tcid = get(m, "tool_call_id");
                std::string name = truthy(tcid) ? str_or(tcid) : std::string();
                for (auto & mm : messages) {
                    const json & tcs = get(mm, "tool_calls");
                    if (!truthy(tcs) || !tcs.is_array()) continue;
                    for (auto & tc : tcs)
                        if (!tcid.is_null() && has(tc, "id") && tc.at("id") == tcid) name = str_or(get(get(tc, "function"), "name"));
                }
                tname = name;
            }
            if (tname.empty()) throw std::invalid_argument("tool message has no name and no matching tool_call_id");
            out += "<|start|>tool " + esc_header(tname) + "<|message|><tool_output name=\"" + esc_attr(tname) + "\">\n";
            out += render_content(cx, get(m, "content"));
            out += "\n</tool_output><|eot|>";
        } else if (role == "assistant") {
            const json & rc = get(m, "reasoning_content");
            const json & reasoning = truthy(rc) ? rc : get(m, "reasoning");
            const bool has_reasoning = truthy(reasoning);
            if (has_reasoning) out += "<|start|>assistant to=self<|message|>" + esc(py_str(reasoning)) + kEom;
            const std::string body = render_content(cx, get(m, "content"));
            const json & tcs = get(m, "tool_calls");
            if (truthy(tcs) && tcs.is_array()) {
                if (!body.empty()) out += "<|start|>assistant to=commentary<|message|>" + body + kEom;
                for (size_t k = 0; k < tcs.size(); ++k) {
                    out += "<|start|>assistant to=" + esc_header(str_or(get(get(tcs[k], "function"), "name"))) + "<|message|>";
                    out += render_atem(tcs[k]);
                    out += k + 1 == tcs.size() ? end_token : kEom;
                }
            } else if (!body.empty() || !has_reasoning) {
                const json & rcp = get(m, "recipient");
                const std::string recipient = truthy(rcp) ? str_or(rcp) : "user";
                bool end_turn;
                if (recipient == "user") end_turn = true;
                else if (recipient == "self" || recipient == "commentary") end_turn = false;
                else if (!get(m, "end_turn").is_null()) end_turn = truthy(get(m, "end_turn"));
                else end_turn = false;
                out += "<|start|>assistant to=" + esc_header(recipient) + "<|message|>" + body + (end_turn ? kEot : kEom);
            }
        }
    }
    if (opt.add_generation_prompt) {
        r.generation_prompt = kGenPrompt;
        if (opt.no_think && !(tools_in.is_array() && !tools_in.empty())) {
            r.generation_prompt += " to=user<|message|>";
            r.prefilled_recipient = "user";
        }
        out += r.generation_prompt;
    }
    r.prompt = std::move(out);
    r.media = std::move(cx.media);
    return r;
}

// ---------------------------------------------------------------- vision helpers

std::vector<int32_t> image_tokens(int n_rows, int32_t row_placeholder) {
    std::vector<int32_t> t;
    t.reserve((size_t) std::max(0, n_rows) + 2);
    t.push_back(tok::kImageStart);
    for (int i = 0; i < n_rows; ++i) t.push_back(row_placeholder);
    t.push_back(tok::kImageEnd);
    return t;
}

std::pair<int, int> image_grid(int img_w, int img_h, int patch_hw, int max_tokens) {   // llama.cpp muse_glimmer_grid_size
    double i_nph = (double) img_h / patch_hw, i_npw = (double) img_w / patch_hw;
    const double ratio = i_nph > 0.0 ? i_npw / i_nph : 1.0;
    if (i_nph * i_npw > (double) max_tokens) {
        i_nph = std::sqrt((double) max_tokens / ratio);
        i_npw = i_nph * ratio;
    }
    const int hs[2] = {(int) std::floor(i_nph), (int) std::ceil(i_nph)};
    const int ws[2] = {(int) std::floor(i_npw), (int) std::ceil(i_npw)};
    const double target_ar = (double) img_h / (double) img_w;
    int bh = -1, bw = -1;
    double bd = 0.0;
    for (int a = 0; a < 2; ++a)
        for (int b = 0; b < 2; ++b) {
            const int nph = hs[a], npw = ws[b];
            if (nph < 1 || npw < 1 || nph * npw > max_tokens) continue;
            const double d = std::fabs((double) nph / (double) npw - target_ar);
            if (bh < 0 || d < bd || (d == bd && nph * npw > bh * bw)) { bh = nph; bw = npw; bd = d; }
        }
    if (bh < 0) { bh = std::max(1, (int) std::lround(i_nph)); bw = std::max(1, (int) std::lround(i_npw)); }
    return {bw, bh};
}

// ---------------------------------------------------------------- parser

namespace {

const char * const kTerms[] = {"<|eom|>", "<|eot|>", "<|end_of_text|>", "<|start|>"};

// the longest suffix of s[from, end) that is a proper prefix of one of pats (it may still become that pattern)
size_t holdback(const std::string & s, size_t from, size_t end, const char * const * pats, size_t np) {
    size_t best = 0;
    const size_t avail = end - from;
    for (size_t k = 0; k < np; ++k) {
        const size_t pl = strlen(pats[k]);
        for (size_t L = std::min(avail, pl - 1); L > best; --L)
            if (s.compare(end - L, L, pats[k], L) == 0) { best = L; break; }
    }
    return best;
}

// may a value of this JSON schema be a string (so the parameter's text is taken as is)?
// 1: yes, 0: no, -1: unknown (no schema for it)
int may_be_string(const json & sch) {
    if (!sch.is_object()) return 1;
    if (sch.contains("type")) {
        const json & t = sch.at("type");
        if (t.is_string()) return t.get<std::string>() == "string" ? 1 : 0;
        if (t.is_array()) {
            for (auto & x : t) if (x.is_string() && x.get<std::string>() == "string") return 1;
            return 0;
        }
    }
    for (const char * k : {"anyOf", "oneOf"})
        if (sch.contains(k) && sch.at(k).is_array()) {
            for (auto & b : sch.at(k)) if (may_be_string(b) == 1) return 1;
            return 0;
        }
    if (sch.contains("enum") && sch.at("enum").is_array()) {
        for (auto & x : sch.at("enum")) if (x.is_string()) return 1;
        return 0;
    }
    if (sch.contains("const")) return sch.at("const").is_string() ? 1 : 0;
    return 1;   // any value ({} or only $ref / allOf): a string is allowed
}

std::string trim_ws(const std::string & s) { return trim(s); }

struct ToolIndex {
    std::map<std::string, json> props;   // tool name -> its parameters.properties (object)
    bool any = false;
    void build(const json & tools) {
        if (!tools.is_array()) return;
        for (auto & t : tools) {
            if (is_namespace(t)) {
                const json & mem = get(t, "tools");
                if (!mem.is_array()) continue;
                for (auto & m : mem) add(str_or(get(t, "name")) + "." + str_or(get(fn_of(m), "name")), fn_of(m));
            } else add(str_or(get(fn_of(t), "name")), fn_of(t));
        }
    }
    void add(const std::string & name, const json & fn) {
        any = true;
        const json & p = get(get(fn, "parameters"), "properties");
        props[name] = p.is_object() ? p : json::object();
    }
    bool known(const std::string & name) const { return props.count(name) > 0; }
    int string_param(const std::string & tool, const std::string & param) const {
        auto it = props.find(tool);
        if (it == props.end() || !it->second.contains(param)) return -1;
        return may_be_string(it->second.at(param));
    }
};

// a completed parameter's value as JSON text
std::string value_json(const std::string & v, int is_str) {
    if (is_str == 1) return json_str(v);
    const std::string t = trim_ws(v);
    if (is_str == -1 && (t.empty() || (t[0] != '{' && t[0] != '['))) return json_str(v);   // unknown: only an object / list is read
    try {
        const json j = json::parse(t);
        return j.dump(-1, ' ', false, json::error_handler_t::replace);
    } catch (const std::exception &) {
        return json_str(v);
    }
}

const char * const kInvoke = "<atem:invoke name=\"";
const char * const kInvokeEnd = "</atem:invoke>";
const char * const kParam = "<atem:parameter name=\"";
const char * const kParamEnd = "</atem:parameter>";

enum class Kind { Reasoning, Content, Tool, ToolAsText };

}  // namespace

struct StreamParser::Impl {
    ParseOptions opt;
    ToolIndex ix;
    std::string buf;
    size_t pos = 0;           // where the current header or body starts
    bool in_body = false;
    bool done = false;
    size_t consumed = std::string::npos;
    std::string recipient;
    Kind kind = Kind::Content;
    size_t body_start = 0, emitted_to = 0, scan_from = 0;
    bool sep_done = false;    // this message's text started (its "\n\n" separator, if any, written)
    size_t n_calls = 0;       // this message's calls, the last ones of msg.tool_calls
    Msg msg;

    // Where reading a tool message's ATEM block stands. What was read is never read again, so a long argument (a Write's
    // file) costs its length once, however many pieces it comes in.
    enum class Atem { Seek, Params, Value } st = Atem::Seek;   // before an <atem:invoke>; inside it; inside a parameter's value
    size_t at = 0;            // buf up to here is done with
    size_t value_start = 0;
    std::string pname;        // the open parameter
    int is_str = 0;           // may_be_string() of it
    bool first = true, str_open = false;   // no parameter written yet; the open string value's opening quote is written

    explicit Impl(ParseOptions o) : opt(std::move(o)) {
        ix.build(opt.tools);
        if (!opt.prefilled_recipient.empty()) begin_body(opt.prefilled_recipient, 0);
    }

    void begin_body(const std::string & rcp, size_t from) {
        recipient = rcp;
        if (rcp == "self") kind = opt.extract_reasoning ? Kind::Reasoning : Kind::Content;
        else if (rcp.empty() || rcp == "user" || rcp == "commentary") kind = Kind::Content;
        else kind = ix.any ? Kind::Tool : Kind::ToolAsText;
        in_body = true;
        body_start = emitted_to = scan_from = from;
        sep_done = false;
        n_calls = 0;
        st = Atem::Seek;
        at = from;
    }

    void emit_text(Delta & d, const std::string & s) {
        if (s.empty()) return;
        const bool reasoning = kind == Kind::Reasoning;
        std::string & tgt = reasoning ? msg.reasoning : msg.content;
        std::string & dt = reasoning ? d.reasoning : d.content;
        if (!sep_done) {
            sep_done = true;
            if (!tgt.empty()) { tgt += "\n\n"; dt += "\n\n"; }
        }
        tgt += s;
        dt += s;
    }

    size_t find_to(const char * pat, size_t from, size_t end) const { return std::string_view(buf.data(), end).find(pat, from); }
    // nothing before the last strlen(pat) - 1 bytes of buf[0, end) can be the start of pat any more
    void scanned(const char * pat, size_t end) { at = std::max(at, end - std::min(end, strlen(pat) - 1)); }

    void open_call(Delta & d, const std::string & name) {
        ToolCall c;
        c.name = name;
        c.recipient = recipient;
        ToolCallDelta td;
        td.index = msg.tool_calls.size();
        td.name = name;
        msg.tool_calls.push_back(c);
        d.tool_calls.push_back(td);
        ++n_calls;
        first = true;
        add_args(d, "{");
    }
    void add_args(Delta & d, const std::string & s) {   // to the last call
        if (s.empty()) return;
        const size_t ix_ = msg.tool_calls.size() - 1;
        msg.tool_calls[ix_].arguments += s;
        if (d.tool_calls.empty() || d.tool_calls.back().index != ix_) { ToolCallDelta td; td.index = ix_; d.tool_calls.push_back(td); }
        d.tool_calls.back().arguments += s;
    }
    void close_call(Delta & d) {
        add_args(d, "}");
        msg.tool_calls.back().complete = true;
    }

    // a tool message's body up to `end`. A call shows once its name is whole, its arguments as they come: a string
    // parameter's text as it streams, any other once its </atem:parameter> is read. The closing } is written at
    // </atem:invoke> and nowhere else: a call cut off before it (max_tokens, an early <|eot|>) stays without, so its
    // arguments are not JSON and nobody runs half a command or writes half a file (StreamGuard::unfinished_call).
    void read_atem(Delta & d, size_t end, bool final) {
        for (;;) {
            if (st == Atem::Seek) {
                const size_t k = find_to(kInvoke, at, end);
                if (k == std::string::npos) { scanned(kInvoke, end); return; }
                const size_t ns = k + strlen(kInvoke), q = find_to("\">", ns, end);
                if (q == std::string::npos) { at = k; return; }
                open_call(d, unesc_attr(buf.substr(ns, q - ns)));
                at = q + 2;
                st = Atem::Params;
            }
            if (st == Atem::Params) {
                const size_t pe = find_to(kParam, at, end), ie = find_to(kInvokeEnd, at, end);
                if (ie != std::string::npos && (pe == std::string::npos || ie < pe)) {
                    close_call(d);
                    at = ie + strlen(kInvokeEnd);
                    st = Atem::Seek;
                    continue;
                }
                if (pe == std::string::npos) { scanned(kParam, end); return; }   // the longer of the two tags
                const size_t pn = pe + strlen(kParam), pq = find_to("\">", pn, end);
                if (pq == std::string::npos) { at = pe; return; }
                pname = unesc_attr(buf.substr(pn, pq - pn));
                is_str = ix.string_param(msg.tool_calls.back().name, pname);
                str_open = false;
                at = value_start = pq + 2;
                st = Atem::Value;
            }
            const size_t ve = find_to(kParamEnd, at, end);
            const bool whole = ve != std::string::npos;
            const std::string key = (first ? "" : ",") + json_str(pname) + ":";
            std::string v, out;
            if (is_str == 1) {   // a string so far: its text, less what may be the start of </atem:parameter>
                static const char * const pats[] = {kParamEnd};
                if (!str_open) { out = key + "\""; str_open = true; }
                at += utf8_take(buf, at, whole ? ve : end - holdback(buf, at, end, pats, 1), whole || final, v);
                json_escape_into(out, v.data(), v.size());
                if (whole) out += "\"";
            } else if (whole) {
                utf8_take(buf, value_start, ve, true, v);
                out = key + value_json(v, is_str);
            } else scanned(kParamEnd, end);
            add_args(d, out);
            if (!whole) return;
            first = false;
            at = ve + strlen(kParamEnd);
            st = Atem::Params;
        }
    }

    // the body read up to `end`; final: there is no more of it; closed: a delimiter ended it (else the reply did)
    void emit_body(Delta & d, size_t end, bool final, bool closed) {
        if (kind == Kind::Tool) {
            read_atem(d, end, final);
            if (!final || n_calls > 0) return;
            if (ix.known(recipient)) {
                // no call in the body. A closed message without any ATEM text is a call without arguments; one that was cut
                // off, or closed inside <atem:function_calls> or <atem:invoke ..>, is a call we did not get
                static const char * const tag[] = {"<atem:"};
                open_call(d, recipient);
                if (closed && find_to(tag[0], body_start, end) == std::string::npos && holdback(buf, body_start, end, tag, 1) == 0) close_call(d);
                return;
            }
            kind = Kind::Content;   // a recipient that is no tool: the text is the reply's
        }
        std::string s;
        emitted_to += utf8_take(buf, emitted_to, end, final, s);
        emit_text(d, s);
    }

    Delta step(bool final) {
        Delta d;
        while (!done) {
            if (!in_body) {
                size_t h = pos;
                if (h >= buf.size()) { if (final) done = true; break; }
                // optional <|start|> + role
                if (buf.compare(h, std::string::npos, kStart, std::min(strlen(kStart), buf.size() - h)) == 0 && buf.size() - h < strlen(kStart)) {
                    if (final) done = true;
                    break;   // a cut-off <|start|>
                }
                if (starts_with(buf, h, kStart)) {
                    h += strlen(kStart);
                    static const std::string asst = "assistant";
                    const size_t avail = buf.size() - h;
                    if (avail < asst.size()) {
                        if (buf.compare(h, avail, asst, 0, avail) != 0 || final) { done = true; break; }
                        break;   // wait
                    }
                    if (buf.compare(h, asst.size(), asst) != 0) { done = true; break; }   // another role's message: the turn is over
                    h += asst.size();
                }
                const size_t m = buf.find(kMessage, h);
                const size_t term = [&] {
                    size_t t = std::string::npos;
                    for (auto x : kTerms) { const size_t f = buf.find(x, h); if (f < t) t = f; }
                    return t;
                }();
                if (m == std::string::npos || term < m) {
                    // no header (yet): a long run without <|message|>, or a delimiter first, is a header-less reply
                    if (term != std::string::npos || buf.size() - h > 256 || final) {
                        if (term == std::string::npos && final && buf.size() - h <= 256 && trim(buf.substr(h)).rfind("to=", 0) == 0) {
                            done = true;   // the reply ended inside a header: nothing to show
                            break;
                        }
                        begin_body("user", h);
                        continue;
                    }
                    break;   // wait for <|message|>
                }
                std::string hdr = trim(buf.substr(h, m - h));
                std::string rcp;
                if (hdr.rfind("to=", 0) == 0) {
                    rcp = hdr.substr(3);
                    const size_t sp = rcp.find_first_of(" \t\r\n");
                    if (sp != std::string::npos) rcp.resize(sp);
                }
                begin_body(rcp.empty() ? "user" : rcp, m + strlen(kMessage));
                continue;
            }
            // in a body: look for its delimiter
            size_t t = std::string::npos, tl = 0;
            int which = -1;
            const size_t from = scan_from > body_start + 16 ? scan_from - 16 : body_start;
            for (int k = 0; k < 4; ++k) {
                const size_t f = buf.find(kTerms[k], from);
                if (f < t) { t = f; tl = strlen(kTerms[k]); which = k; }
            }
            if (t != std::string::npos) {
                emit_body(d, t, true, true);
                in_body = false;
                if (which == 3) { pos = t; consumed = t; }                 // <|start|> without <|eom|>
                else { pos = t + tl; consumed = pos; }
                if (which == 1 || which == 2) done = true;                 // <|eot|>, <|end_of_text|>
                else if (kind == Kind::Tool && n_calls > 0 && !opt.parallel_tool_calls) done = true;
                continue;
            }
            if (final) { emit_body(d, buf.size(), true, false); in_body = false; done = true; break; }
            const size_t hb = holdback(buf, std::max(emitted_to, body_start), buf.size(), kTerms, 4);
            emit_body(d, buf.size() - hb, false, false);
            scan_from = buf.size();
            break;
        }
        return d;
    }
};

StreamParser::StreamParser(ParseOptions opt) : p_(new Impl(std::move(opt))) {}
StreamParser::~StreamParser() { delete p_; }
StreamParser::StreamParser(StreamParser && o) noexcept : p_(o.p_) { o.p_ = nullptr; }
StreamParser & StreamParser::operator=(StreamParser && o) noexcept { std::swap(p_, o.p_); return *this; }

Delta StreamParser::feed(const std::string & piece) {
    if (p_->done) return {};
    p_->buf += piece;
    return p_->step(false);
}

Delta StreamParser::finish() {
    if (p_->done) return {};
    return p_->step(true);
}

const Msg & StreamParser::msg() const { return p_->msg; }
bool StreamParser::done() const { return p_->done; }
size_t StreamParser::consumed() const { return p_->consumed; }

Msg parse(const std::string & text, const ParseOptions & opt, bool partial, size_t * end_at) {
    StreamParser sp(opt);
    sp.feed(text);
    if (!partial) sp.finish();
    if (end_at) *end_at = sp.consumed();
    return sp.msg();
}

// ---------------------------------------------------------------- grammars

namespace {

const char * const kInvokeOpen = "<atem:function_calls>";
const char * const kInvokeClose = "</atem:function_calls>";
constexpr int kArgsSet = 6;   // parameters whose use a grammar tracks (2^n rules)

std::string lit(const std::string & s) {   // a GBNF literal
    std::string r = "\"";
    for (char c : s) {
        if (c == '\n') r += "\\n";
        else if (c == '\r') r += "\\r";
        else if (c == '"' || c == '\\') { r += '\\'; r += c; }
        else r += c;
    }
    return r + "\"";
}

struct Gbnf {
    const SchemaGbnf & to_gbnf;
    std::string out;
    std::map<std::string, std::string> schemas;   // a schema's text -> its root rule
    explicit Gbnf(const SchemaGbnf & f) : to_gbnf(f) {}

    void rule(const std::string & name, const std::string & body) { out += name + " ::= " + body + "\n"; }

    // a schema's grammar under rule names of its own: two tools' "#/$defs/Item" are not the same rule
    std::string schema(const json & sch) {
        const std::string key = sch.dump(-1, ' ', false, json::error_handler_t::replace);
        const auto it = schemas.find(key);
        if (it != schemas.end()) return it->second;
        const std::string g = to_gbnf(sch), pre = "j" + std::to_string(schemas.size()) + "-";
        const auto word = [](char c) { return isalnum((unsigned char) c) || c == '-'; };
        std::string r;
        for (size_t i = 0; i < g.size();) {
            const char c = g[i];
            if (c == '"' || c == '[' || c == '{') {   // a literal, a character class, a repetition: as they are
                const char e = c == '"' ? '"' : c == '[' ? ']' : '}';
                size_t k = i + 1;
                while (k < g.size() && g[k] != e) k += g[k] == '\\' ? 2 : 1;
                k = std::min(k + 1, g.size());
                r.append(g, i, k - i);
                i = k;
            } else if (word(c)) {
                size_t k = i;
                while (k < g.size() && word(g[k])) ++k;
                r += pre;
                r.append(g, i, k - i);
                i = k;
            } else { r += c; ++i; }
        }
        out += r;
        if (!r.empty() && r.back() != '\n') out += '\n';
        return schemas[key] = pre + "root";
    }

    // any text that does not hold one of pats (an Aho-Corasick automaton: one rule a state, each may end the text). The
    // patterns are the format's own markup: none has a character that needs an escape in a [class]
    void text_without(const std::string & name, const std::vector<std::string> & pats) {
        std::set<std::string> prefixes = {""};
        std::set<char> chars;
        for (auto & p : pats) for (size_t i = 0; i < p.size(); ++i) { prefixes.insert(p.substr(0, i)); chars.insert(p[i]); }
        std::map<std::string, std::string> id;
        for (auto & p : prefixes) id[p] = id.empty() ? name : name + "-" + std::to_string(id.size());   // "" sorts first
        std::string other = "[^";
        other.append(chars.begin(), chars.end());
        other += "]";
        for (auto & p : prefixes) {
            std::string body = "| " + other + " " + name;
            std::string home;   // the characters that lead back to the start
            for (char c : chars) {
                std::string s = p + c;
                bool whole = false;
                for (auto & x : pats) whole = whole || (s.size() >= x.size() && s.compare(s.size() - x.size(), x.size(), x) == 0);
                if (whole) continue;
                while (!prefixes.count(s)) s.erase(0, 1);
                if (s.empty()) home += c;
                else body += " | " + lit(std::string(1, c)) + " " + id[s];
            }
            if (!home.empty()) body += " | [" + home + "] " + name;
            rule(id[p], body);
        }
    }
    void text_rule() { text_without("text", std::vector<std::string>(std::begin(kTerms), std::end(kTerms))); }

    // one parameter of a call; sch null: a parameter the schema does not name
    std::string value(const json & sch, const json & params) {
        if (may_be_string(sch) == 1) return "value " + lit(kParamEnd);
        json s = sch;
        for (const char * k : {"$defs", "definitions"}) if (has(params, k) && !s.contains(k)) s[k] = params.at(k);   // what its $refs name
        std::string r;
        try { r = schema(s); } catch (const std::exception &) { r = schema(json::object()); }
        return r + " " + lit(kParamEnd);
    }

    // tool k: NAME"> and what follows to </atem:function_calls>, as rule "inv<k>"
    void tool(int k, const std::string & name, const json & fn) {
        const std::string t = "inv" + std::to_string(k);
        const json & params = get(fn, "parameters");
        const json & props = get(params, "properties");
        const json & req = get(params, "required");
        struct Param { std::string rule; bool required; };
        std::vector<Param> ps;
        if (props.is_object())
            for (auto it = props.begin(); it != props.end(); ++it) {
                bool rq = false;
                if (req.is_array()) for (auto & x : req) rq = rq || (x.is_string() && x.get<std::string>() == it.key());
                const std::string v = value(it.value(), params), r = t + "-p" + std::to_string(ps.size());
                rule(r, lit(kParam + esc_attr(it.key()) + "\">") + " " + v + " ws");
                ps.push_back({r, rq});
            }
        std::vector<std::string> loose;   // may come at any time, any number of times
        std::vector<Param> set;           // tracked
        const int nr = (int) std::count_if(ps.begin(), ps.end(), [](const Param & p) { return p.required; });
        for (auto & p : ps) {
            if ((int) ps.size() <= kArgsSet || (p.required && nr <= kArgsSet)) set.push_back(p);
            else loose.push_back(p.rule);
        }
        const json & more = get(params, "additionalProperties");   // the prompt says false where the schema says nothing
        if (more.is_object() || (more.is_boolean() && more.get<bool>())) {
            rule(t + "-px", lit(kParam) + " [^\"<>]+ " + lit("\">") + " value " + lit(kParamEnd) + " ws");
            loose.push_back(t + "-px");
        }
        unsigned need = 0;
        for (size_t i = 0; i < set.size(); ++i) need |= set[i].required ? 1u << i : 0;
        const auto state = [&](unsigned m) { return t + "-a" + std::to_string(m); };
        rule(t, lit(esc_attr(name) + "\">") + " ws " + state(0));
        for (unsigned m = 0; m < 1u << set.size(); ++m) {
            std::string b;
            const auto alt = [&](const std::string & x) { b += (b.empty() ? "" : " | ") + x; };
            if ((m & need) == need) alt("close");
            for (size_t i = 0; i < set.size(); ++i) if (!(m >> i & 1)) alt(set[i].rule + " " + state(m | 1u << i));
            for (auto & x : loose) alt(x + " " + state(m));
            rule(state(m), b);
        }
    }
};

}  // namespace

std::string json_grammar(const json & schema, const std::string & prefilled, const SchemaGbnf & to_gbnf) {
    Gbnf g(to_gbnf);
    const std::string root = g.schema(schema);
    if (prefilled == "user") { g.rule("root", root); return g.out; }
    g.rule("root", prefilled == "self" ? "text next turn" : "turn");
    g.rule("turn", lit(" to=") + " ( " + lit("self<|message|>") + " text next turn | " + lit("user<|message|>") + " " + root + " )");
    g.rule("next", lit("<|eom|><|start|>assistant"));
    g.text_rule();
    return g.out;
}

std::string tool_grammar(const json & tools, const GrammarOptions & opt, const SchemaGbnf & to_gbnf) {
    Gbnf g(to_gbnf);
    std::vector<std::string> names;
    const auto add = [&](const std::string & name, const json & fn) {
        if (name.empty()) return;
        g.tool((int) names.size(), name, fn);
        names.push_back(name);
    };
    if (tools.is_array())
        for (auto & t : tools) {
            if (is_namespace(t)) {
                const json & mem = get(t, "tools");
                if (mem.is_array()) for (auto & m : mem) if (!str_or(get(fn_of(m), "name")).empty()) add(str_or(get(t, "name")) + "." + str_or(get(fn_of(m), "name")), fn_of(m));
            } else add(str_or(get(fn_of(t), "name")), fn_of(t));
        }
    if (names.empty()) return "";
    std::string call = lit("tool<|message|>") + " open any", any;
    for (size_t k = 0; k < names.size(); ++k) {
        const std::string inv = "inv" + std::to_string(k);
        call += " | " + lit(esc_header(names[k]) + "<|message|>") + " open " + inv;
        any += (k ? " | " : "") + inv;
    }
    g.rule("call", call);
    g.rule("any", any);
    g.rule("open", lit(kInvokeOpen) + " ws " + lit(kInvoke));
    g.rule("close", lit(kInvokeEnd) + " ws " + lit(kInvokeClose));
    g.rule("ws", "[ \\t\\n]{0,4}");
    g.rule("next", lit("<|eom|><|start|>assistant"));
    const std::string self = lit("self<|message|>") + " text next turn";
    if (opt.required) {
        g.rule("turn", lit(" to=") + " ( " + self + " | call" + (opt.parallel_tool_calls ? " more" : "") + " )");
        if (opt.parallel_tool_calls) g.rule("more", "( next " + lit(" to=") + " call more )?");
    } else {
        g.rule("turn", lit(" to=") + " ( " + self + " | ( " + lit("user") + " | " + lit("commentary") + " ) " + lit("<|message|>") + " text more | call" +
                       (opt.parallel_tool_calls ? " more" : "") + " )");
        g.rule("more", "( next turn )?");
    }
    if (opt.prefilled_recipient.empty()) g.rule("root", "turn");
    else g.rule("root", opt.required || opt.prefilled_recipient == "self" ? "text next turn" : "text more");
    g.text_rule();
    std::vector<std::string> stop(std::begin(kTerms), std::end(kTerms));   // the parser ends a message there, in a value too
    stop.push_back(kParamEnd);
    g.text_without("value", stop);
    return g.out;
}

std::string reply_grammar(const json & schema, const json & tools, const GrammarOptions & opt, bool with_tools, const SchemaGbnf & to_gbnf) {
    const bool have_tools = tools.is_array() && !tools.empty();
    if (schema.is_null()) return have_tools && with_tools ? tool_grammar(tools, opt, to_gbnf) : std::string();
    if (have_tools) throw std::invalid_argument("response_format json_object / json_schema cannot be combined with tools");
    return json_grammar(schema, opt.prefilled_recipient, to_gbnf);
}

bool grammar_release(const std::string & reply, const std::string & piece) {
    if (piece.size() > 4 && piece.compare(0, 2, "<|") == 0 && piece.compare(piece.size() - 2, 2, "|>") == 0) return false;   // a control token
    const size_t v = reply.rfind(kParam), m = reply.rfind(kMessage), c = reply.rfind(kParamEnd);
    if (v == std::string::npos || (m != std::string::npos && m > v)) return false;
    if (c == std::string::npos || c < v) {   // inside a value: does the piece finish a delimiter spelled out?
        for (auto t : kTerms) {
            const size_t keep = std::min(reply.size() - v, strlen(t) - 1);
            if ((reply.substr(reply.size() - keep) + piece).find(t) != std::string::npos) return true;
        }
        return false;
    }
    const size_t end = c + strlen(kParamEnd);
    if (reply.size() - end > 24) return false;
    std::string t = reply.substr(end) + piece;
    t.erase(0, std::min(t.size(), t.find_first_not_of(" \t\r\n")));
    if (t.empty()) return false;
    for (const char * next : {kParam, kInvokeEnd}) if (t.compare(0, strlen(next), next, std::min(t.size(), strlen(next))) == 0) return false;
    return true;
}

// ---------------------------------------------------------------- thinking budget

void ThinkBudget::feed(int32_t token, const std::string & piece) {
    if (token == tok::kStart || token == tok::kEom) { in_body_ = self_ = false; head_.clear(); return; }
    if (token == tok::kMessage && !in_body_) {
        const size_t at = head_.find("to=");
        self_ = at != std::string::npos && trim(head_.substr(at + 3)) == "self";
        in_body_ = true;
        tail_.clear();
        return;
    }
    if (!in_body_) { head_ += piece; return; }
    if (!self_) return;
    ++n_;
    tail_ += piece;
    if (tail_.size() > 4) tail_.erase(0, tail_.size() - 4);
    std::string whole;
    if (budget_ > 0 && n_ >= budget_ && utf8_take(tail_, 0, tail_.size(), false, whole) == tail_.size()) due_ = true;
}

int think_budget(int max_new, int client) {
    const int b = max_new >= 128 ? max_new - std::min(std::max(512, max_new / 4), max_new / 2) : 0;
    return client > 0 ? (b ? std::min(b, client) : client) : b;
}

std::string think_wrap_text(const std::string & msg) { return "\n\n" + esc(msg); }
std::string think_wrap_close(bool tools) { return std::string(kEom) + kGenPrompt + (tools ? "" : " to=user<|message|>"); }

}  // namespace g9::glimmer
