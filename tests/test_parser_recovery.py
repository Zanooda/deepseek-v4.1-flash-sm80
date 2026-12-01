"""CPU-only regression tests for Patch 0007 (DeepSeek-V4 / V4.1 malformed tool-call recovery)."""

from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from vllm.entrypoints.openai.chat_completion.protocol import (
    ChatCompletionToolsParam,
)
from vllm.parser.deepseek_v4 import (
    DSML_INVOKE_END as V4_INVOKE_END,
    DSML_INVOKE_PREFIX as V4_INVOKE_PREFIX,
    DSML_PARAM_CLOSE as V4_PARAM_CLOSE,
    DSML_PARAM_START as V4_PARAM_START,
    DSML_TOOL_END as V4_TOOL_END,
    DSML_TOOL_START as V4_TOOL_START,
    DeepSeekV4Parser,
)
from vllm.parser.deepseek_v41 import (
    DSML_INVOKE_END,
    DSML_INVOKE_PREFIX,
    DSML_PARAM_CLOSE,
    DSML_PARAM_START,
    DSML_TOOL_END,
    DSML_TOOL_START,
    DeepSeekV41Parser,
)


def _make_tokenizer(special_tokens=None):
    tok = MagicMock()
    tok.get_vocab.return_value = {}
    if special_tokens:
        tok.all_special_tokens = list(special_tokens.keys())
        tok.all_special_ids = list(special_tokens.values())
    else:
        tok.all_special_tokens = []
        tok.all_special_ids = []
    return tok


def _make_tool(name: str, properties: dict, required: list[str] | None = None):
    return ChatCompletionToolsParam.model_validate(
        {
            "type": "function",
            "function": {
                "name": name,
                "parameters": {
                    "type": "object",
                    "properties": properties,
                    "required": (
                        required if required is not None else list(properties.keys())
                    ),
                },
            },
        }
    )


def _make_req(tools=None, tool_choice=None, thinking=False):
    return SimpleNamespace(
        tools=tools,
        tool_choice=tool_choice,
        chat_template_kwargs={"thinking": thinking},
    )


def _v41_invoke(name: str, *params: tuple[str, str, str]) -> str:
    body = "\n".join(
        f'{DSML_PARAM_START} name="{k}" string="{s}">{v}{DSML_PARAM_CLOSE}'
        for k, s, v in params
    )
    return f'{DSML_INVOKE_PREFIX}{name}">\n{body}\n{DSML_INVOKE_END}'


def _v4_invoke(name: str, *params: tuple[str, str, str]) -> str:
    body = "\n".join(
        f'{V4_PARAM_START} name="{k}" string="{s}">{v}{V4_PARAM_CLOSE}'
        for k, s, v in params
    )
    return f'{V4_INVOKE_PREFIX}{name}">\n{body}\n{V4_INVOKE_END}'


def _stream_extract(parser, text: str, req, chunk_size: int = 5):
    """Feed text in fixed-size chunks through extract_tool_calls_streaming."""
    content_parts: list[str] = []
    calls: dict[int, dict[str, str]] = {}
    prev = ""
    for i in range(0, len(text), chunk_size):
        delta = text[i : i + chunk_size]
        cur = prev + delta
        dm = parser.extract_tool_calls_streaming(
            prev, cur, delta, [], [], [], req
        )
        prev = cur
        if dm is None:
            continue
        if dm.content:
            content_parts.append(dm.content)
        for tc in dm.tool_calls or []:
            slot = calls.setdefault(tc.index, {"name": "", "arguments": ""})
            if tc.function and tc.function.name:
                slot["name"] += tc.function.name
            if tc.function and tc.function.arguments:
                slot["arguments"] += tc.function.arguments
    fin = parser.finish_streaming()
    if fin is not None:
        if fin.content:
            content_parts.append(fin.content)
        for tc in fin.tool_calls or []:
            slot = calls.setdefault(tc.index, {"name": "", "arguments": ""})
            if tc.function and tc.function.name:
                slot["name"] += tc.function.name
            if tc.function and tc.function.arguments:
                slot["arguments"] += tc.function.arguments
    return "".join(content_parts), [calls[k] for k in sorted(calls)]


# ---------------------------------------------------------------------------
# 1. Provisional DSML wrapper recovery & prose protection (0003..0006)
# ---------------------------------------------------------------------------

def test_v4_valid_and_missing_start_wrapper():
    tool = _make_tool("get_weather", {"city": {"type": "string"}})
    req = _make_req(tools=[tool])
    parser = DeepSeekV4Parser(_make_tokenizer(), tools=[tool], chat_template_kwargs={"thinking": False})

    # Missing start wrapper + trailing outer closer swallowed
    res = parser.extract_tool_calls(_v4_invoke("get_weather", ("city", "true", "Seoul")) + "\n" + V4_TOOL_END, req)
    assert res.tools_called is True
    assert len(res.tool_calls) == 1
    assert res.tool_calls[0].function.name == "get_weather"
    assert json.loads(res.tool_calls[0].function.arguments) == {"city": "Seoul"}
    assert not (res.content or "").strip()


def test_undeclared_orphan_invoke_stays_content():
    tool = _make_tool("get_weather", {"city": {"type": "string"}})
    req = _make_req(tools=[tool])
    parser = DeepSeekV41Parser(_make_tokenizer(), tools=[tool], chat_template_kwargs={"thinking": False})

    text = "Example: " + _v41_invoke("not_a_tool", ("x", "true", "y"))
    res = parser.extract_tool_calls(text, req)
    assert res.tools_called is False
    assert "not_a_tool" in (res.content or "")


def test_tool_choice_none_disables_recovery():
    tool = _make_tool("get_weather", {"city": {"type": "string"}})
    req = _make_req(tools=[tool], tool_choice="none")
    parser = DeepSeekV41Parser(_make_tokenizer(), tools=[tool], chat_template_kwargs={"thinking": False})

    text = _v41_invoke("get_weather", ("city", "true", "Seoul"))
    res = parser.extract_tool_calls(text, req)
    assert res.tools_called is False
    assert "get_weather" in (res.content or "")


def test_valid_name_without_invoke_end_stays_content():
    tool = _make_tool("get_weather", {"city": {"type": "string"}})
    req = _make_req(tools=[tool])
    parser = DeepSeekV41Parser(_make_tokenizer(), tools=[tool], chat_template_kwargs={"thinking": False})

    # Missing invoke_end (only TOOL_END or EOF) must NOT commit provisional recovery
    text = f'{DSML_INVOKE_PREFIX}get_weather">\n{DSML_PARAM_START} name="city" string="true">Seoul{DSML_PARAM_CLOSE}\n{DSML_TOOL_END}'
    res = parser.extract_tool_calls(text, req)
    assert res.tools_called is False
    assert "Seoul" in (res.content or "")


def test_recovered_invoke_preserves_trailing_content_and_parallel():
    t1 = _make_tool("get_weather", {"city": {"type": "string"}})
    t2 = _make_tool("get_time", {"tz": {"type": "string"}})
    req = _make_req(tools=[t1, t2])
    parser = DeepSeekV41Parser(_make_tokenizer(), tools=[t1, t2], chat_template_kwargs={"thinking": False})

    text = (
        _v41_invoke("get_weather", ("city", "true", "Seoul"))
        + "\nAlso checking time:\n"
        + _v41_invoke("get_time", ("tz", "true", "KST"))
    )
    res = parser.extract_tool_calls(text, req)
    assert res.tools_called is True
    assert [c.function.name for c in res.tool_calls] == ["get_weather", "get_time"]
    assert "Also checking time:" in (res.content or "")


def test_truncated_recovery_drops_eos_special_token():
    tool = _make_tool("get_weather", {"city": {"type": "string"}})
    req = _make_req(tools=[tool])
    tok = _make_tokenizer({"<｜end▁of▁sentence｜>": 1})
    parser = DeepSeekV41Parser(tok, tools=[tool], chat_template_kwargs={"thinking": False})

    text = f'{DSML_INVOKE_PREFIX}get_weather">\npartial<｜end▁of▁sentence｜>'
    res = parser.extract_tool_calls(text, req)
    assert res.tools_called is False
    assert "<｜end▁of▁sentence｜>" not in (res.content or "")
    assert "partial" in (res.content or "")


# ---------------------------------------------------------------------------
# 2. Near-miss V4.1 wrapper spellings (0012)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "start_tag,end_tag",
    [
        (DSML_TOOL_START, DSML_TOOL_END),
        ("<｜DSML｜ tool_calls>", DSML_TOOL_END),
        ("<｜DSML｜calls>", "</｜DSML｜calls>"),
        ("<｜DSML｜_calls>", "</｜DSML｜_calls>"),
    ],
)
def test_lenient_v41_wrapper_spellings(start_tag, end_tag):
    tool = _make_tool("get_weather", {"city": {"type": "string"}})
    req = _make_req(tools=[tool])
    parser = DeepSeekV41Parser(_make_tokenizer(), tools=[tool], chat_template_kwargs={"thinking": False})

    text = f"{start_tag}\n{_v41_invoke('get_weather', ('city', 'true', 'Berlin'))}\n{end_tag}"
    res = parser.extract_tool_calls(text, req)
    assert res.tools_called is True
    assert len(res.tool_calls) == 1
    assert res.tool_calls[0].function.name == "get_weather"
    assert json.loads(res.tool_calls[0].function.arguments) == {"city": "Berlin"}
    assert not (res.content or "").strip()


# ---------------------------------------------------------------------------
# 3. Hybrid XML/DSML & fused-parameter healing (0014)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "text,expected_args",
    [
        (
            'Running check.\n<invoke name="bash">\n<parameter name="command">ls -la</parameter>\n</invoke>',
            {"command": "ls -la"},
        ),
        (
            'Running check.\n<parameter name="bash">uname -a</parameter>\n</invoke>',
            {"command": "uname -a"},
        ),
        (
            'Running check.\n<｜DSML｜ calls>\n<invoke name="bash">\n<parameter name="command">echo 1</parameter>\n<parameter name="timeout">30</parameter>\n</invoke>\n</｜DSML｜ calls>',
            {"command": "echo 1", "timeout": 30},
        ),
    ],
)
def test_hybrid_xml_tool_call_is_healed(text, expected_args):
    bash = _make_tool(
        "bash",
        {"command": {"type": "string"}, "timeout": {"type": "integer"}},
        required=["command"],
    )
    req = _make_req(tools=[bash])
    parser = DeepSeekV41Parser(_make_tokenizer(), tools=[bash], chat_template_kwargs={"thinking": False})

    res = parser.extract_tool_calls(text, req)
    assert res.tools_called is True
    assert len(res.tool_calls) == 1
    assert res.tool_calls[0].function.name == "bash"
    assert json.loads(res.tool_calls[0].function.arguments) == expected_args
    assert "Running check." in (res.content or "")


@pytest.mark.parametrize("chunk_size", [1, 3, 7, 19])
def test_hybrid_xml_tool_call_is_healed_streaming(chunk_size):
    bash = _make_tool("bash", {"command": {"type": "string"}}, required=["command"])
    req = _make_req(tools=[bash])
    parser = DeepSeekV41Parser(_make_tokenizer(), tools=[bash], chat_template_kwargs={"thinking": False})

    text = 'Hi\n<invoke name="bash">\n<parameter name="command">pwd</parameter>\n</invoke>\n</calls>'
    content, calls = _stream_extract(parser, text, req, chunk_size=chunk_size)
    assert len(calls) == 1
    assert calls[0]["name"] == "bash"
    assert json.loads(calls[0]["arguments"]) == {"command": "pwd"}
    assert "Hi" in content
    assert "</calls>" not in content


def test_plain_parameter_markup_in_prose_is_not_a_tool_call():
    bash = _make_tool("bash", {"command": {"type": "string"}}, required=["command"])
    req = _make_req(tools=[bash])
    parser = DeepSeekV41Parser(_make_tokenizer(), tools=[bash], chat_template_kwargs={"thinking": False})

    text = 'Use <parameter name="unknown_key">foo</parameter> in XML docs.'
    res = parser.extract_tool_calls(text, req)
    assert res.tools_called is False
    assert "unknown_key" in (res.content or "")


# ---------------------------------------------------------------------------
# 4. Headless tool-call recovery by parameter inference (0017)
# ---------------------------------------------------------------------------

def test_headless_tool_call_is_recovered_by_inference():
    bash = _make_tool("bash", {"command": {"type": "string"}}, required=["command"])
    read = _make_tool("read_file", {"file_path": {"type": "string"}}, required=["file_path"])
    req = _make_req(tools=[bash, read])
    parser = DeepSeekV41Parser(_make_tokenizer(), tools=[bash, read], chat_template_kwargs={"thinking": False})

    text = 'Let me check.\n<parameter name="file_path">/etc/hosts</parameter>\n</invoke>\n</calls>'
    res = parser.extract_tool_calls(text, req)
    assert res.tools_called is True
    assert len(res.tool_calls) == 1
    assert res.tool_calls[0].function.name == "read_file"
    assert json.loads(res.tool_calls[0].function.arguments) == {"file_path": "/etc/hosts"}
    assert "Let me check." in (res.content or "")
    assert "</calls>" not in (res.content or "")


@pytest.mark.parametrize("chunk_size", [2, 5, 13])
def test_headless_tool_call_is_recovered_streaming(chunk_size):
    bash = _make_tool("bash", {"command": {"type": "string"}}, required=["command"])
    read = _make_tool("read_file", {"file_path": {"type": "string"}}, required=["file_path"])
    req = _make_req(tools=[bash, read])
    parser = DeepSeekV41Parser(_make_tokenizer(), tools=[bash, read], chat_template_kwargs={"thinking": False})

    text = '<parameter name="command">git status</parameter>\n</invoke>'
    _content, calls = _stream_extract(parser, text, req, chunk_size=chunk_size)
    assert len(calls) == 1
    assert calls[0]["name"] == "bash"
    assert json.loads(calls[0]["arguments"]) == {"command": "git status"}


def test_unidentifiable_headless_block_is_restored_as_text():
    t1 = _make_tool("tool_a", {"shared": {"type": "string"}})
    t2 = _make_tool("tool_b", {"shared": {"type": "string"}})
    req = _make_req(tools=[t1, t2])
    parser = DeepSeekV41Parser(_make_tokenizer(), tools=[t1, t2], chat_template_kwargs={"thinking": False})

    # Ambiguous parameter matches both tools -> must restore as text, never guess
    text = '<parameter name="shared">val</parameter>\n</invoke>'
    res = parser.extract_tool_calls(text, req)
    assert res.tools_called is False
    assert "shared" in (res.content or "")


# ---------------------------------------------------------------------------
# 5. Streaming repeated-key self-heal, truncation (#62259/#48007), plain close,
#    malformed TOOL_PREAMBLE (#62051), and nullable-string streaming (#70619)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("chunk_size", [1, 3, 7, 19])
def test_streaming_repeated_closed_key_self_heals_valid_json(chunk_size):
    todo = _make_tool(
        "todo",
        {
            "op": {"type": "string", "enum": ["init", "start", "done"]},
            "i": {"type": "string"},
            "items": {"type": "array", "items": {"type": "string"}},
        },
        required=["op", "i"],
    )
    req = _make_req(tools=[todo])
    parser = DeepSeekV41Parser(_make_tokenizer(), tools=[todo], chat_template_kwargs={"thinking": False})

    # Repeated string key `op` (model corrects its first value on a second tag)
    text1 = (
        f"{DSML_TOOL_START}\n"
        f'{DSML_INVOKE_PREFIX}todo">\n'
        f'{DSML_PARAM_START} name="op" string="true">Prepare build steps{DSML_PARAM_CLOSE}\n'
        f'{DSML_PARAM_START} name="op" string="true">init{DSML_PARAM_CLOSE}\n'
        f'{DSML_PARAM_START} name="i" string="true">Init{DSML_PARAM_CLOSE}\n'
        f"{DSML_INVOKE_END}\n{DSML_TOOL_END}"
    )
    _content, calls = _stream_extract(parser, text1, req, chunk_size=chunk_size)
    assert len(calls) == 1
    assert calls[0]["name"] == "todo"
    assert json.loads(calls[0]["arguments"]) == {"op": "init", "i": "Init"}

    # Repeated `op` after non-string `items`
    parser2 = DeepSeekV41Parser(_make_tokenizer(), tools=[todo], chat_template_kwargs={"thinking": False})
    text2 = (
        f"{DSML_TOOL_START}\n"
        f'{DSML_INVOKE_PREFIX}todo">\n'
        f'{DSML_PARAM_START} name="op" string="true">Update configuration{DSML_PARAM_CLOSE}\n'
        f'{DSML_PARAM_START} name="items" string="false">["a", "b"]{DSML_PARAM_CLOSE}\n'
        f'{DSML_PARAM_START} name="op" string="true">init{DSML_PARAM_CLOSE}\n'
        f"{DSML_INVOKE_END}\n{DSML_TOOL_END}"
    )
    _content2, calls2 = _stream_extract(parser2, text2, req, chunk_size=chunk_size)
    assert len(calls2) == 1
    assert calls2[0]["name"] == "todo"
    assert json.loads(calls2[0]["arguments"]) == {"op": "init", "items": ["a", "b"]}


@pytest.mark.parametrize("chunk_size", [1, 4, 11])
def test_truncated_and_unclosed_dsml_param_produces_valid_json(chunk_size):
    respond = _make_tool(
        "respond",
        {"title": {"type": "string"}, "summary": {"type": "string"}},
        required=["title", "summary"],
    )
    req = _make_req(tools=[respond])

    # Case A: max_tokens cutoff mid-string (no </parameter>, no </invoke>)
    truncated = (
        f"{DSML_TOOL_START}\n"
        f'{DSML_INVOKE_PREFIX}respond">\n'
        f'{DSML_PARAM_START} name="title" string="true">TCP Handshake{DSML_PARAM_CLOSE}\n'
        f'{DSML_PARAM_START} name="summary" string="true">Step 1: SYN, Step 2: SYN-ACK'
    )
    p_stream = DeepSeekV41Parser(_make_tokenizer(), tools=[respond], chat_template_kwargs={"thinking": False})
    _content, calls = _stream_extract(p_stream, truncated, req, chunk_size=chunk_size)
    assert len(calls) == 1
    assert json.loads(calls[0]["arguments"]) == {
        "title": "TCP Handshake",
        "summary": "Step 1: SYN, Step 2: SYN-ACK",
    }

    p_nonstream = DeepSeekV41Parser(_make_tokenizer(), tools=[respond], chat_template_kwargs={"thinking": False})
    res = p_nonstream.extract_tool_calls(truncated, req)
    assert res.tools_called is True
    assert json.loads(res.tool_calls[0].function.arguments) == {
        "title": "TCP Handshake",
        "summary": "Step 1: SYN, Step 2: SYN-ACK",
    }

    # Case B: model omits </｜DSML｜ parameter> right before </｜DSML｜ invoke>
    omitted_close = (
        f"{DSML_TOOL_START}\n"
        f'{DSML_INVOKE_PREFIX}respond">\n'
        f'{DSML_PARAM_START} name="title" string="true">Short Title'
        f"{DSML_INVOKE_END}\n{DSML_TOOL_END}"
    )
    p_stream2 = DeepSeekV41Parser(_make_tokenizer(), tools=[respond], chat_template_kwargs={"thinking": False})
    _c2, calls2 = _stream_extract(p_stream2, omitted_close, req, chunk_size=chunk_size)
    assert len(calls2) == 1
    assert json.loads(calls2[0]["arguments"]) == {"title": "Short Title"}

    p_ns2 = DeepSeekV41Parser(_make_tokenizer(), tools=[respond], chat_template_kwargs={"thinking": False})
    res2 = p_ns2.extract_tool_calls(omitted_close, req)
    assert res2.tools_called is True
    assert json.loads(res2.tool_calls[0].function.arguments) == {"title": "Short Title"}


@pytest.mark.parametrize("chunk_size", [1, 5, 13])
def test_plain_parameter_close_after_dsml_open_does_not_leak(chunk_size):
    todo = _make_tool("todo", {"op": {"type": "string"}, "i": {"type": "string"}})
    req = _make_req(tools=[todo])
    text = (
        f"{DSML_TOOL_START}\n"
        f'{DSML_INVOKE_PREFIX}todo">\n'
        f'{DSML_PARAM_START} name="op" string="true">init</parameter>\n'
        f'{DSML_PARAM_START} name="i" string="true">Init{DSML_PARAM_CLOSE}\n'
        f"{DSML_INVOKE_END}\n{DSML_TOOL_END}"
    )
    p_stream = DeepSeekV41Parser(_make_tokenizer(), tools=[todo], chat_template_kwargs={"thinking": False})
    _content, calls = _stream_extract(p_stream, text, req, chunk_size=chunk_size)
    assert len(calls) == 1
    assert json.loads(calls[0]["arguments"]) == {"op": "init", "i": "Init"}

    p_ns = DeepSeekV41Parser(_make_tokenizer(), tools=[todo], chat_template_kwargs={"thinking": False})
    res = p_ns.extract_tool_calls(text, req)
    assert res.tools_called is True
    assert json.loads(res.tool_calls[0].function.arguments) == {"op": "init", "i": "Init"}


@pytest.mark.parametrize("chunk_size", [3, 11])
def test_malformed_tool_preamble_preserves_inner_text_and_ignores_empty_wrapper(chunk_size):
    tool = _make_tool("WebFetch", {"url": {"type": "string"}})
    req = _make_req(tools=[tool])

    # Issue #62051 row 1: block with no invoke must not drop inner text
    malformed = f"Hi\n\n{DSML_TOOL_START}\n<url>https://x.com</url>\n{DSML_TOOL_END}\nDone."
    p_s = DeepSeekV41Parser(_make_tokenizer(), tools=[tool], chat_template_kwargs={"thinking": False})
    content, calls = _stream_extract(p_s, malformed, req, chunk_size=chunk_size)
    assert calls == []
    assert "Hi" in content
    assert "<url>https://x.com</url>" in content
    assert "Done." in content

    p_ns = DeepSeekV41Parser(_make_tokenizer(), tools=[tool], chat_template_kwargs={"thinking": False})
    res = p_ns.extract_tool_calls(malformed, req)
    assert res.tools_called is False
    assert "<url>https://x.com</url>" in (res.content or "")
    assert "Done." in (res.content or "")

    # Empty whitespace-only wrapper still produces no spurious content
    empty_wrap = f"{DSML_TOOL_START}\n   \n{DSML_TOOL_END}"
    p_empty = DeepSeekV41Parser(_make_tokenizer(), tools=[tool], chat_template_kwargs={"thinking": False})
    res_empty = p_empty.extract_tool_calls(empty_wrap, req)
    assert res_empty.tools_called is False
    assert not (res_empty.content or "").strip()


@pytest.mark.parametrize(
    "schema_prop",
    [
        {"type": ["string", "null"]},
        {"anyOf": [{"type": "string"}, {"type": "null"}]},
    ],
)
def test_nullable_string_argument_streams_incrementally(schema_prop):
    tool = _make_tool("write_file", {"note": schema_prop}, required=["note"])
    req = _make_req(tools=[tool])

    # Long string starting with 'nullable...' must stream in multiple chunks before close
    body = "nullable-" + ("abcdefghij" * 20)
    text = (
        f"{DSML_TOOL_START}\n"
        f'{DSML_INVOKE_PREFIX}write_file">\n'
        f'{DSML_PARAM_START} name="note" string="true">{body}{DSML_PARAM_CLOSE}\n'
        f"{DSML_INVOKE_END}\n{DSML_TOOL_END}"
    )
    parser = DeepSeekV41Parser(_make_tokenizer(), tools=[tool], chat_template_kwargs={"thinking": False})
    arg_chunks = []
    prev = ""
    for i in range(0, len(text), 4):
        delta = text[i : i + 4]
        cur = prev + delta
        dm = parser.extract_tool_calls_streaming(prev, cur, delta, [], [], [], req)
        prev = cur
        if dm and dm.tool_calls:
            for tc in dm.tool_calls:
                if tc.function and tc.function.arguments:
                    arg_chunks.append(tc.function.arguments)
    fin = parser.finish_streaming()
    if fin and fin.tool_calls:
        for tc in fin.tool_calls:
            if tc.function and tc.function.arguments:
                arg_chunks.append(tc.function.arguments)

    assert len(arg_chunks) > 10, f"Expected incremental streaming, got {len(arg_chunks)} chunks"
    assert json.loads("".join(arg_chunks)) == {"note": body}

    # Exact literal "null" still coerces to JSON null
    text_null = (
        f"{DSML_TOOL_START}\n"
        f'{DSML_INVOKE_PREFIX}write_file">\n'
        f'{DSML_PARAM_START} name="note" string="false">null{DSML_PARAM_CLOSE}\n'
        f"{DSML_INVOKE_END}\n{DSML_TOOL_END}"
    )
    p_null = DeepSeekV41Parser(_make_tokenizer(), tools=[tool], chat_template_kwargs={"thinking": False})
    _c, calls_null = _stream_extract(p_null, text_null, req, chunk_size=3)
    assert len(calls_null) == 1
    assert json.loads(calls_null[0]["arguments"]) == {"note": None}
