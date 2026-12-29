#include <cstdlib>
#include "parsers.h"

common_chat_params common_chat_params_init_qwen3_coder(const common_chat_template &          tmpl,
                                                              const autoparser::generation_params & inputs) {
    common_chat_params data;

    const std::string GEN_PREFIX = "<|im_start|>assistant\n";

    data.prompt            = common_chat_template_direct_apply_impl(tmpl, inputs);
    data.generation_prompt = common_chat_template_generation_prompt_given(tmpl, inputs, data.prompt.str());
    data.format            = COMMON_CHAT_FORMAT_PEG_NATIVE;

    auto supports_reasoning = tmpl.source().find("<think>") != std::string::npos;

    data.supports_thinking = supports_reasoning;
    data.preserved_tokens  = {
        "<tool_call>",
        "</tool_call>",
    };

    auto is_qwen3_coder  = !supports_reasoning;

    if (supports_reasoning) {
        data.thinking_start_tag = "<think>";
        // Support both </think> and <tool_call> as reasoning end sequences.
        // The newline variant comes first so it is included in the forced message
        // <function= is omitted, as it is a workaround for Qwen3-Coder which is not a thinking model
        data.thinking_end_tags = { "\n</think>", "</think>", "<tool_call>" };
        data.preserved_tokens.insert(data.preserved_tokens.end(), { "<think>", "</think>" });
    }

    data.message_delimiters = {
        { COMMON_CHAT_ROLE_ASSISTANT, "<|im_start|>assistant"             },
        { COMMON_CHAT_ROLE_TOOL,      "<|im_start|>user\n<tool_response>" }, // Qwen3-Coder, Qwen3.5, Nemotron Nano 3
        { COMMON_CHAT_ROLE_TOOL,      "<|im_start|>tool_response"         }, // StepFun-3.5-Flash
        { COMMON_CHAT_ROLE_USER,      "<|im_start|>user"                  },
        { COMMON_CHAT_ROLE_SYSTEM,    "<|im_start|>system"                },
    };

    auto has_tools           = inputs.tools.is_array() && !inputs.tools.empty();
    auto has_response_format = inputs.json_schema.is_object() && !inputs.json_schema.empty();
    auto extract_reasoning   = inputs.reasoning_format != COMMON_REASONING_FORMAT_NONE;
    auto include_grammar     = has_response_format || (has_tools && inputs.tool_choice != COMMON_CHAT_TOOL_CHOICE_NONE);

    if (inputs.has_continuation()) {
        const auto & msg = inputs.continue_msg;

        data.generation_prompt = GEN_PREFIX;
        if (supports_reasoning) {
            data.generation_prompt += "<think>\n" + msg.reasoning_content;
            if (inputs.continue_final_message == COMMON_CHAT_CONTINUATION_CONTENT) {
                data.generation_prompt += "\n</think>\n\n";
            }
        }
        if (inputs.continue_final_message == COMMON_CHAT_CONTINUATION_CONTENT) {
            data.generation_prompt += msg.render_content();
        }

        data.prompt.append(data.generation_prompt);
    }

    std::vector<std::string> tool_call_starts = { "<tool_call>" };

    if (is_qwen3_coder) {
        // Match complete <function=name> opener for Qwen3-Coder models that occasionally omit the
        // starting <tool_call>. The model may hallucinate a tool name, but it is preferable over
        // constraining on <function which may occur in valid content generation, e.g. #include <functional>
        foreach_function(inputs.tools, [&](size_t, const json & tool) {
            const std::string name = tool.at("function").at("name");
            tool_call_starts.push_back("<function=" + name + ">");
        });
    }

    data.parser = build_chat_peg_parser([&](common_chat_peg_builder & p) {
        auto generation_prompt = p.literal(GEN_PREFIX);

        // The template strips the newline before </think>, so leave it out of the reasoning
        // ruby: a call ends an unclosed think block only with its <function= line; a thought that just names <tool_call>
        // ended the reasoning, and the real call after </think> came out as text
        auto think_body  = p.until_one_of({ "\n</think>", "</think>", "<tool_call>\n<function=" });
        auto think_close = p.literal("\n</think>") | p.literal("</think>") | p.peek(p.literal("<tool_call>\n<function="));

        auto reasoning_extracted = p.optional("<think>" + p.space() + p.reasoning(think_body) + think_close);
        auto reasoning_skipped   = p.optional("<think>" + p.space() + think_body + think_close);

        auto reasoning = p.eps();
        if (supports_reasoning && extract_reasoning) {
            reasoning = reasoning_extracted;
        }

        // Response format parser
        if (has_response_format) {
            // The answer must be bare JSON, so the think block is consumed even when it is not extracted
            if (supports_reasoning && !extract_reasoning) {
                reasoning = reasoning_skipped;
            }
            return generation_prompt + (reasoning << p.content(p.schema(p.json(), "response-format", inputs.json_schema)));
        }

        // Tool call parser
        if (has_tools && inputs.tool_choice != COMMON_CHAT_TOOL_CHOICE_NONE) {
            auto arg_close  = p.tool_arg_close(p.literal("\n</parameter>\n"));
            // ruby: a string value ends at a </parameter> line followed by the next parameter or the end of the function,
            // so a value that itself holds a </parameter> line (an XML file, a note about this format) still parses.
            // Upstream ended it at the first such line: the rest failed the call, and the reply came out as text.
            // The grammar (the ac delimiter) is unchanged; the sampler lets go of it at such a line (release_if_cut).
            // The close looks ahead too: streamed, "...\n</parameter>\n</" must not close the value before the next bytes
            // tell </function> from </a> (a closed value cannot grow: the client would get a cut-off argument).
            auto arg_close_str = p.tool_arg_close(p.literal("\n</parameter>\n") + p.peek(p.literal("<parameter=") | p.literal("</function>")));
            auto arg_string = p.rule("xml-arg-string",
                p.ac(p.tool_arg_string_value(p.until_one_of({ "\n</parameter>\n<parameter=", "\n</parameter>\n</function>" })) +
                     arg_close_str, "\n</parameter>\n"));

            auto tool_choice = p.choice();
            foreach_function(inputs.tools, [&](size_t tool_index, const json & tool) {
                const auto & function = tool.at("function");
                std::string  name     = function.at("name");

                std::vector<common_peg_parser> required_args;
                std::vector<common_peg_parser> optional_args;

                foreach_parameter(function, [&](size_t param_index, const common_chat_schema_property & param, const common_chat_schema_document_ptr & doc) {
                    auto rule_name = "tool-" + std::to_string(tool_index) + "-arg-" + std::to_string(param_index);

                    auto arg_open = p.tool_arg_open("<parameter=" + p.tool_arg_name(p.literal(param.name)) + ">\n");

                    auto types = param.schema->value_types();

                    auto arg_value = p.eps();
                    if (!types.has(common_chat_schema::TYPE_STRING)) {
                        auto value = p.schema(p.json(), rule_name + "-schema", doc, *param.schema);
                        // Qwen also emits Python booleans; the mapper already normalizes them.
                        if (param.schema->kind() == common_chat_schema::KIND_BOOLEAN) value = value | p.python_bool();
                        arg_value = p.tool_arg_json_value(value) + arg_close;
                    } else if (types.is_only(common_chat_schema::TYPE_STRING)) {
                        arg_value = arg_string;
                    } else {
                        // The string alternative accepts any text, so the grammar only keeps the raw string
                        // rule. The parser still tries the JSON alternatives first to type the value.
                        auto json_value = p.choice();
                        if (types.has(common_chat_schema::TYPE_OBJECT)) {
                            json_value |= p.json_object();
                        }
                        if (types.has(common_chat_schema::TYPE_ARRAY)) {
                            json_value |= p.json_array();
                        }
                        if (types.has(common_chat_schema::TYPE_NUMBER) || types.has(common_chat_schema::TYPE_INTEGER)) {
                            json_value |= p.json_number();
                        }
                        if (types.has(common_chat_schema::TYPE_BOOLEAN)) {
                            json_value |= p.json_bool();
                        }
                        if (types.has(common_chat_schema::TYPE_NULL)) {
                            json_value |= p.json_null();
                        }
                        arg_value = p.gbnf(p.atomic(p.tool_arg_json_value(json_value) + arg_close) | arg_string, "xml-arg-string");
                    }

                    auto arg_rule = p.rule(rule_name, p.tool_arg(arg_open + arg_value));

                    (param.required ? required_args : optional_args).push_back(arg_rule);
                });

                // ruby: all arguments in any order. Upstream takes the required ones in any order but the optional ones only
                // after them; Qwen does write an optional one first (read: offset before path), which failed the whole call,
                // and a streaming client got it with half its arguments. Ruby samples without a grammar.
                // ruby: each argument at most once and every required one before </function> (2.1.3 took any number of
                // any of them, so a call missing a required argument, or with one twice, passed the grammar and the
                // parser). The rules track which arguments the call has: with at most G9_ARGS_SET_MAX (8) arguments every
                // one of them (a rule a subset); with more, the required ones only (at most 8 of them; the optional ones
                // any number of times, as before); past that, as before. G9_ARGS_SET_MAX=0: as before for every tool.
                static const int set_max = getenv("G9_ARGS_SET_MAX") ? atoi(getenv("G9_ARGS_SET_MAX")) : 8;
                std::vector<common_peg_parser> all_args = required_args;
                all_args.insert(all_args.end(), optional_args.begin(), optional_args.end());
                const int n_req = (int) required_args.size(), n_all = (int) all_args.size();
                auto args = all_args.empty() ? p.eps() : p.zero_or_more(p.choice(all_args));
                if (set_max > 0 && n_all > 0 && n_all <= set_max) {
                    // S(m): the arguments not in m, each once, any order; may end once m holds every required one
                    // (bits 0..n_req-1). Built from the full set down, so each rule names only rules made before it.
                    const unsigned full = (1u << n_all) - 1, req = (1u << n_req) - 1;
                    std::vector<common_peg_parser> S(full + 1, p.eps());
                    for (int m = (int) full; m >= 0; --m) {
                        auto alt = p.choice();
                        for (int a = 0; a < n_all; ++a)
                            if (!(m & (1u << a))) alt |= all_args[a] + S[m | (1u << a)];
                        // may end here: optional, not an empty alternative (GBNF reads "a | " then a newline as one rule)
                        const bool done = ((unsigned) m & req) == req;
                        S[m] = (unsigned) m == full ? p.eps()
                             : p.rule("tool-" + std::to_string(tool_index) + "-args-" + std::to_string(m), done ? p.optional(alt) : alt);
                    }
                    args = S[0];
                } else if (set_max > 0 && n_req > 0 && n_req <= set_max) {
                    // T(m): any number of optional arguments, then (m short of the required ones) one required one not in m
                    // and T of the larger set; once m holds them all, optional ones only
                    const unsigned req = (1u << n_req) - 1;
                    auto opt = optional_args.empty() ? p.eps() : p.zero_or_more(p.choice(optional_args));
                    std::vector<common_peg_parser> T(req + 1, p.eps());
                    T[req] = p.rule("tool-" + std::to_string(tool_index) + "-args-done", opt);
                    for (int m = (int) req - 1; m >= 0; --m) {
                        auto alt = p.choice();
                        for (int a = 0; a < n_req; ++a)
                            if (!(m & (1u << a))) alt |= required_args[a] + T[m | (1u << a)];
                        T[m] = p.rule("tool-" + std::to_string(tool_index) + "-args-" + std::to_string(m), opt + alt);
                    }
                    args = T[0];
                }

                auto func = p.tool(p.tool_open("<function=" + p.tool_name(p.literal(name)) + ">\n") +
                                   p.tool_args(args) +
                                   p.tool_close(p.literal("</function>\n")));

                tool_choice |= p.rule("tool-" + std::to_string(tool_index), func);
            });

            auto min_calls = inputs.tool_choice == COMMON_CHAT_TOOL_CHOICE_REQUIRED ? 1 : 0;

            auto tool_call_body = tool_choice + "</tool_call>" + p.space();
            auto tool_call      = p.rule("tool-call", "<tool_call>\n" + tool_call_body);

            // Qwen3-Coder models may occasionally omit the <tool_call> token.
            auto tool_call_first = is_qwen3_coder ?
                p.rule("tool-call-first", p.optional(p.literal("<tool_call>\n")) + tool_call_body) :
                tool_call;

            auto calls      = inputs.parallel_tool_calls ? tool_call_first + p.zero_or_more(tool_call) : tool_call_first;
            auto tool_calls = p.trigger_rule("tool-call-root", p.repeat(calls, min_calls, 1));

            // The templates separate content from the tool calls with one or two newlines,
            // stop the content before them
            std::vector<std::string> content_ends;
            for (const auto & start : tool_call_starts) {
                content_ends.insert(content_ends.end(), { "\n\n" + start, "\n" + start, start });
            }

            return generation_prompt +
                   (reasoning << p.content(p.until_one_of(content_ends)) << tool_calls);
        }

        // Content only parser
        return generation_prompt + (reasoning << p.content(p.rest()));
    });

    if (include_grammar) {
        data.grammar_lazy = !has_response_format && has_tools && inputs.tool_choice == COMMON_CHAT_TOOL_CHOICE_AUTO;

        data.grammar = build_grammar([&](const common_grammar_builder & builder) {
            data.parser.build_grammar(builder, data.grammar_lazy);
        });

        if (data.grammar_lazy) {
            for (const auto & start : tool_call_starts) {
                data.grammar_triggers.push_back({ COMMON_GRAMMAR_TRIGGER_TYPE_WORD, start });
            }
        }
    }

    return data;
}
