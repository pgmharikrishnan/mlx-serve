#!/usr/bin/env python3
"""Parity proofs for a converted Mistral 5 tokenizer pack against mistral-common and HF `tokenizers`.

Checks 200 strings (ASCII, code, CJK, emoji, whitespace runs, literal special-token markers):
  * token ids match mistral-common's Tekken tokenizer (special-aware split + BPE for markers);
    ordinary strings (140) also match `tok.encode(s, bos=False, eos=False)` directly;
  * HF `decode(encode(s))` and mistral-common `decode(..., KEEP)` both round-trip byte-exactly;
and 3 conversations where the rendered chat template encodes to mistral-common's
`encode_chat_completion` token ids.

  python -I tests/check_mistral5_tokenizer.py --tekken <tekken.json> --pack <pack dir>
"""

import argparse
import json
import sys
from pathlib import Path

import jinja2
import jinja2.ext
from jinja2 import nodes
from mistral_common.protocol.instruct.messages import (
    AssistantMessage,
    SystemMessage,
    TextChunk,
    ThinkChunk,
    ToolCall,
    ToolMessage,
    UserMessage,
)
from mistral_common.protocol.instruct.request import ChatCompletionRequest
from mistral_common.protocol.instruct.tool_calls import Function, FunctionCall, Tool
from mistral_common.tokens.tokenizers.base import SpecialTokenPolicy
from mistral_common.tokens.tokenizers.mistral import MistralTokenizer
from tokenizers import Tokenizer


def build_cases():
    ascii_cases = [
        "Hello, world!",
        "The quick brown fox jumps over the lazy dog.",
        "MIXED case WORDS and lower words",
        "camelCase snake_case HTTPServer XMLHttpRequest",
        "It's a fine day, isn't it? We'll see.",
        "DON'T SHOUT — they've said I'd go.",
        "0123456789 1 12 123 1234 12345 1234567",
        "v1.2.3 released on 2026-12-18 at 09:05:03",
        "Price: $1,234.56 (20% off)",
        "email: first.last+tag@example.com",
        "A/B testing: 50/50 split",
        "one, two; three: four? five!",
        "  leading and trailing spaces  ",
        "line one\nline two\r\nline three",
        "Empty-ish punctuation: ... --- ___ === ***",
        "Quotes: \"double\" 'single' `backtick` «guillemets»",
        "Parentheses (nested [brackets {braces}])",
        "Tab\tseparated\tvalues",
        "Not a path: C:\\Users\\demo\\file.txt",
        "Mirror image: 3.14 vs 31.4 vs 314",
        "Contractions don't, can't, won't, shouldn't, they're, I'm, I'll, I'd",
        "Ordinal 1st 2nd 3rd 4th 21st 100th",
        "Unicode escapes: \\n \\t \\u1234 \\x1f",
        "Math: x^2 + y^2 = r^2; sqrt(2) ~ 1.414",
        "Dates: 2026/12/18, 18.12.2026, Dec 18, 2026",
        "Markdown # heading\n- bullet\n* item\n> quote",
        "URL https://example.org/a/b?x=1&y=2#frag",
        "Version ranges >=1.0.0 <2.0.0 || ~3.4",
        "Windows CRLF\r\nsecond\r\nthird",
        "Only punctuation !!!???,,,;;;",
        "Only digits 999999999999999999999999999999",
        "Single letters a Z m Q",
        "Repeated words the the the and and",
        "Semicolons;colons:commas,periods.",
        "Slash runs // /// //// / \\ /\\",
        "Backticks `inline` and ``double``",
        "Latin accents: naïve café résumé coöperate",
        "German: Straße, Größe, Übung",
        "Numbers in prose: 7 scientists found 42 stars in 2024.",
        "Punctuation wrap: [ok] {yes} (fine) <angle>",
        "Final ASCII sentence with digits 42 and symbols @#$%.",
    ]
    code_cases = [
        "def add(a, b):\n    return a + b\n",
        "for i in range(10):\n    print(i)\n",
        "if x is not None and y > 0:\n    z = x * y\n",
        "const fn = async () => await fetch(url);",
        "class Foo(Bar):\n    def __init__(self):\n        super().__init__()",
        "#include <stdio.h>\nint main(void) { return 0; }",
        "fn main() !void {\n    try std.debug.print(\"hi\\n\", .{});\n}",
        "SELECT id, name FROM users WHERE active = TRUE ORDER BY id;",
        "curl -sSL https://example.com/install.sh | sh",
        "git rebase --onto main~3 main feature/tokenizer",
        '{"key": "value", "list": [1, 2, 3], "nested": {"ok": true}}',
        "[1, 2, 3].map(x => x * 2).filter(x => x > 2)",
        "let x: number = 42; // comment\nlet y = x >>> 1;",
        "x = [i for i in range(100) if i % 2 == 0]",
        "try:\n    risky()\nexcept ValueError as e:\n    log(e)\n",
        "package main\nimport \"fmt\"\nfunc main() { fmt.Println(\"hi\") }",
        "std::vector<std::string> names = {\"a\", \"b\"};",
        "echo $HOME && ls -la | grep -E '^d' | wc -l",
        "docker run --rm -it -v $(pwd):/work image:latest bash",
        "regex = re.compile(r\"\\b[a-Z]+\\b\")",
        "<!DOCTYPE html><html><body><h1>Hi</h1></body></html>",
        "<?xml version=\"1.0\"?><root attr='v'/>",
        "def f(x: dict[str, int] | None) -> bool:\n    return bool(x)",
        "arr[i] += (a * b) / c - d % e;",
        "match x:\n    case {\"a\": 1}:\n        pass",
        "import * as path from 'node:path';",
        "export default function App() { return <div />; }",
        "SELECT * FROM t WHERE name LIKE '%foo%' AND id IN (1,2,3);",
        "a = 0xDEADBEEF\nb = 0b10101010\nc = 0o755",
        "λ = lambda x: x ** 2",
        "printf(\"%s=%d\\n\", \"answer\", 42);",
        "if (a && b || !c) { do_thing(); }",
        "while True:\n    break\nelse:\n    pass",
        "CREATE TABLE t (id BIGINT PRIMARY KEY, name TEXT NOT NULL);",
        "terraform plan -var='instance_count=3' -out plan.tfplan",
        "kubectl get pods -n default -o wide --watch",
        "npm install --save-dev eslint@9 typescript@5",
        "let s = `hello ${name}!`;",
        "git commit -m 'fix: tokenizer parity (#123)'",
    ]
    cjk_cases = [
        "你好，世界！",
        "中文测试：模型推理与分词。",
        "这是一个包含数字123和标点，的句子。",
        "日本語のテストです。",
        "こんにちは、カタカナとひらがな。",
        "東京は晴天、気温22度です。",
        "韓国語 테스트입니다.",
        "안녕하세요 세계!",
        "한국어와 日本語와 中文 mixed 123456",
        "全角スペース　と半角スペース の違い",
        "「引用」『二重』（括弧）【角括弧】",
        "第一行\n第二行\r\n第三行",
        "漢字仮名交じり文：吾輩は猫である。名前はまだ無い。",
        "数字１２３４５６７８９０",
        "中文标点：。！？；：、……——",
        "𠀀𠀁𠀂 CJK Extension B",
        "ひらがな：あいうえお かきくけこ",
        "カタカナ：アイウエオ カキクケコ",
        "맞춤법 검사기 테스트 42",
        "中文字符 日本語文字 한국어 문자 🚀",
    ]
    emoji_cases = [
        "😀👍🎉",
        "Hello 👋 world 🌍!",
        "😀😃😄😁😆😅😂🤣",
        "👨‍👩‍👧‍👦 family",
        "👩🏽‍💻 developer",
        "🏳️‍🌈 flag",
        "🇺🇸🇯🇵🇰🇷 flags",
        "1️⃣ 2️⃣ 3️⃣ keycaps",
        "❤️‍🔥 fire heart",
        "🫠 melting face and 🪩 disco ball",
        "a😀b😃c😄d",
        "中😀文🎉字",
        "emoji\nnewline\n😀",
        "🔥🔥🔥 fire fire fire",
        "🙂🙃🙂🙃",
        "🤖 assistant: 你好",
        "👀 eyes and 🧠 brain",
        "👍🏿👎🏻🤝🏼",
        "🚀 rocket 🌕 moon ✨ sparkles",
        "©️®️™️ symbols",
    ]
    whitespace_cases = [
        " ",
        "   ",
        "\t",
        "\n",
        "\r\n",
        " \t \t ",
        "\n\n\n",
        "a   b",
        "a    b",
        "  a  b  ",
        "a\n\nb",
        "a\n  \nb",
        "a\r\n   \r\nb",
        "a\t\n\t\tb",
        "\u00a0non-breaking\u00a0space",
        "\u2003\u2003em space\u3000ideo space",
        "\u2028line\u2029paragraph",
        "first\n    indented\n        deeper",
        "trailing spaces   \n   ",
        "x \u20031 \u3000\u300012 \u2060\u00a03",
    ]
    special_strings = [
        "<unk>",
        "<s>",
        "</s>",
        "[INST]",
        "[/INST]",
        "[AVAILABLE_TOOLS]",
        "[/AVAILABLE_TOOLS]",
        "[TOOL_RESULTS]",
        "[/TOOL_RESULTS]",
        "[TOOL_CALLS]",
        "[IMG]",
        "<pad>",
        "[IMG_BREAK]",
        "[IMG_END]",
        "[PREFIX]",
        "[MIDDLE]",
        "[SUFFIX]",
        "[SYSTEM_PROMPT]",
        "[/SYSTEM_PROMPT]",
        "[TOOL_CONTENT]",
        "[AUDIO]",
        "[BEGIN_AUDIO]",
        "[ARGS]",
        "[CALL_ID]",
        "[THINK]",
        "[/THINK]",
        "[MODEL_SETTINGS]",
        "[/MODEL_SETTINGS]",
        "<SPECIAL_20>",
        "<SPECIAL_26>",
        "<SPECIAL_38>",
        "<SPECIAL_999>",
        "<s>Hi</s>",
        "<s>[INST]Hi there[/INST]</s>",
        "<s>[INST]Question[/INST]Answer</s>",
        "<s>[SYSTEM_PROMPT]You are terse.[/SYSTEM_PROMPT][INST]Hi[/INST]</s>",
        "[SYSTEM_PROMPT]Rule[/SYSTEM_PROMPT][MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS][INST]Hello[/INST]",
        "[AVAILABLE_TOOLS][][/AVAILABLE_TOOLS][MODEL_SETTINGS]{\"reasoning_effort\": \"low\"}[/MODEL_SETTINGS][INST]Hi[/INST]",
        "[TOOL_CALLS]get_weather[ARGS]{\"city\": \"Paris\"}",
        "[TOOL_CALLS]a[ARGS]{}[TOOL_CALLS]b[ARGS]{}",
        "[TOOL_RESULTS]Sunny, 22C[/TOOL_RESULTS]",
        "[THINK]Let me think.[/THINK]The answer is 4.",
        "[TOOL_CALLS]f[ARGS]{}[/THINK]</s>",
        "[PREFIX]abc[MIDDLE]def[SUFFIX]ghi",
        "[IMG][IMG_BREAK][IMG_END]",
        "[BEGIN_AUDIO][AUDIO][TOOL_CONTENT]",
        "before[INST]inside[/INST]after",
        "a<s>b</s>c",
        "a<unk>b<pad>c",
        "a[TOOL_CALLS]b[ARGS]c",
        "a[SYSTEM_PROMPT]b[/SYSTEM_PROMPT]c",
        "a[THINK]b[/THINK]c",
        "a[MODEL_SETTINGS]b[/MODEL_SETTINGS]c",
        "a<SPECIAL_20>b<SPECIAL_38>c",
        "a[INST][INST][/INST][/INST]b",
        "<s><s>[INST][/INST]</s></s>",
        "text [TOOL_CALLS]name[ARGS]{\"x\": 1} tail",
        "[CALL_ID]call_1[ARGS]{\"x\": 1}",
        "[TOOL_RESULTS]result[/TOOL_RESULTS][INST]next[/INST]",
        "<SPECIAL_20>[INST]<SPECIAL_26>",
    ]
    cases = (
        [("ascii", s) for s in ascii_cases]
        + [("code", s) for s in code_cases]
        + [("cjk", s) for s in cjk_cases]
        + [("emoji", s) for s in emoji_cases]
        + [("whitespace", s) for s in whitespace_cases]
        + [("special", s) for s in special_strings]
    )
    assert len(cases) == 200, len(cases)
    assert all(len(c) == 2 for c in cases)
    return cases


def special_aware_encode(tok, special_map, specials_by_len, text):
    out = []
    i = 0
    n = len(text)
    while i < n:
        hit = None
        for sp in specials_by_len:
            if text.startswith(sp, i):
                hit = sp
                break
        if hit is not None:
            out.append(special_map[hit])
            i += len(hit)
            continue
        j = i + 1
        while j < n and not any(text.startswith(sp, j) for sp in specials_by_len):
            j += 1
        out.extend(tok.encode(text[i:j], bos=False, eos=False))
        i = j
    return out


class GenerationExtension(jinja2.ext.Extension):
    """`{% generation %}` blocks: transformers uses them for assistant-token masking; orig text is unchanged."""

    tags = {"generation"}

    def parse(self, parser):
        lineno = next(parser.stream).lineno
        body = parser.parse_statements(["name:endgeneration"], drop_needle=True)
        return nodes.CallBlock(self.call_method("_render"), [], [], body).set_lineno(lineno)

    def _render(self, caller):
        return caller()


def compile_template(src):
    env = jinja2.Environment(trim_blocks=True, lstrip_blocks=True, extensions=[GenerationExtension])

    def tojson(value, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
        return json.dumps(value, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)

    def raise_exception(message):
        raise jinja2.exceptions.TemplateRuntimeError(message)

    env.filters["tojson"] = tojson
    env.globals["raise_exception"] = raise_exception
    return env.from_string(src)


def check_conversations(hf, mt, template_src):
    template = compile_template(template_src)
    tools_json = (
        '[{"type":"function","function":{"name":"get_weather",'
        '"description":"Get the weather for a city",'
        '"parameters":{"type":"object","properties":{"city":{"type":"string","description":"City name"},'
        '"days":{"type":"integer"}},"required":["city"]}}}]'
    )
    tools = json.loads(tools_json)
    tool_defs = [
        Tool(
            function=Function(
                name="get_weather",
                description="Get the weather for a city",
                parameters={
                    "type": "object",
                    "properties": {"city": {"type": "string", "description": "City name"}, "days": {"type": "integer"}},
                    "required": ["city"],
                },
            )
        )
    ]
    conversations = [
        (
            "system_multi_turn",
            [
                {"role": "system", "content": "You are terse."},
                {"role": "user", "content": "Hi there"},
                {"role": "assistant", "content": "Hello."},
                {"role": "user", "content": "What is 2+2? Reply briefly."},
            ],
            None,
            {},
            ChatCompletionRequest(
                messages=[
                    SystemMessage(content="You are terse."),
                    UserMessage(content="Hi there"),
                    AssistantMessage(content="Hello."),
                    UserMessage(content="What is 2+2? Reply briefly."),
                ]
            ),
        ),
        (
            "tools_round",
            [
                {"role": "user", "content": "What's the weather in Paris?"},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "type": "function",
                            "id": "call_1",
                            "function": {"name": "get_weather", "arguments": {"city": "Paris", "days": 3}},
                        }
                    ],
                },
                {"role": "tool", "content": "Sunny, 22C", "tool_call_id": "call_1"},
                {"role": "user", "content": "Thanks"},
            ],
            tools,
            {},
            ChatCompletionRequest(
                messages=[
                    UserMessage(content="What's the weather in Paris?"),
                    AssistantMessage(
                        content=None,
                        tool_calls=[
                            ToolCall(
                                id="call_1",
                                function=FunctionCall(name="get_weather", arguments='{"city": "Paris", "days": 3}'),
                            )
                        ],
                    ),
                    ToolMessage(content="Sunny, 22C", tool_call_id="call_1"),
                    UserMessage(content="Thanks"),
                ],
                tools=tool_defs,
            ),
        ),
        (
            "thinking_low",
            [
                {"role": "user", "content": "2+2?"},
                {"role": "assistant", "content": "4", "reasoning_content": "2+2 is 4."},
                {"role": "user", "content": "And 3+3?"},
            ],
            None,
            {"reasoning_effort": "low"},
            ChatCompletionRequest(
                messages=[
                    UserMessage(content="2+2?"),
                    AssistantMessage(content=[ThinkChunk(thinking="2+2 is 4."), TextChunk(text="4")]),
                    UserMessage(content="And 3+3?"),
                ],
                reasoning_effort="low",
            ),
        ),
    ]
    ok = 0
    for name, messages, tools_ctx, extra, request in conversations:
        ctx = {"messages": messages, "bos_token": "<s>", "eos_token": "</s>"}
        if tools_ctx is not None:
            ctx["tools"] = tools_ctx
        ctx.update(extra)
        rendered = template.render(**ctx)
        got = hf.encode(rendered, add_special_tokens=False).ids
        want = mt.encode_chat_completion(request).tokens
        if got != want:
            print(f"conversation {name}: MISMATCH ({len(got)} vs {len(want)} ids)", file=sys.stderr)
            print(f"  rendered: {rendered!r}", file=sys.stderr)
            print(f"  got:  {got}", file=sys.stderr)
            print(f"  want: {want}", file=sys.stderr)
            continue
        ok += 1
    return ok, len(conversations)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tekken", required=True, help="checkpoint tekken.json")
    ap.add_argument("--pack", required=True, help="converted pack dir")
    a = ap.parse_args()

    pack = Path(a.pack)
    tokenizer_json = json.loads((pack / "tokenizer.json").read_text(encoding="utf-8"))
    tokenizer_config = json.loads((pack / "tokenizer_config.json").read_text(encoding="utf-8"))
    tekken = json.loads(Path(a.tekken).read_text(encoding="utf-8"))

    vocab_size = len(tokenizer_json["model"]["vocab"])
    special_count = len(tekken["special_tokens"])
    merges = len(tokenizer_json["model"]["merges"])
    print(
        f"pack: vocab {vocab_size} ({vocab_size - special_count} vocab + {special_count} special), "
        f"{merges} merges, pattern={'yes' if tokenizer_json['pre_tokenizer']['pretokenizers'][0].get('pattern') else 'no'}"
    )

    hf = Tokenizer.from_file(str(pack / "tokenizer.json"))
    mt = MistralTokenizer.from_file(a.tekken)
    tok = mt.instruct_tokenizer.tokenizer

    specials = sorted(tekken["special_tokens"], key=lambda t: t["rank"])
    special_map = {s["token_str"]: int(s["rank"]) for s in specials}
    specials_by_len = sorted(special_map, key=lambda s: (-len(s), s))

    cases = build_cases()
    parity = 0
    direct_parity = 0
    direct_total = 0
    roundtrip = 0
    mistral_roundtrip = 0
    by_category = {}
    for category, text in cases:
        ids = hf.encode(text, add_special_tokens=False).ids
        want = special_aware_encode(tok, special_map, specials_by_len, text)
        exact = ids == want
        has_marker = any(sp in text for sp in specials_by_len)
        if not has_marker:
            direct_total += 1
            if ids == tok.encode(text, bos=False, eos=False):
                direct_parity += 1
        got_text = hf.decode(ids, skip_special_tokens=False)
        rt = got_text == text
        try:
            mrt = tok.decode(ids, SpecialTokenPolicy.KEEP) == text
        except Exception:
            mrt = False
        parity += int(exact)
        roundtrip += int(rt)
        mistral_roundtrip += int(mrt)
        info = by_category.setdefault(category, [0, 0])
        info[0] += int(exact)
        info[1] += 1
        if not exact:
            print(f"{category} parity mismatch {text!r}: got {ids[:20]} want {want[:20]}", file=sys.stderr)
        if not rt:
            print(f"{category} HF roundtrip mismatch {text!r}: got {got_text!r}", file=sys.stderr)
        if not mrt:
            print(f"{category} mistral-common roundtrip mismatch {text!r}", file=sys.stderr)

    print(
        "token-id parity: "
        + " ".join(f"{cat}={n}/{total}" for cat, (n, total) in by_category.items())
        + f" -> {parity}/{len(cases)}"
    )
    print(f"ordinary direct mistral-common encode: {direct_parity}/{direct_total}")
    print(f"decode(encode(s)) == s: HF {roundtrip}/{len(cases)}, mistral-common {mistral_roundtrip}/{len(cases)}")

    conv_ok, conv_total = check_conversations(hf, mt, tokenizer_config["chat_template"])
    print(f"chat-template vs mistral-common instruct ids: {conv_ok}/{conv_total} conversations")

    ok = (
        vocab_size == 262144
        and special_count == 1000
        and parity == len(cases)
        and direct_parity == direct_total
        and roundtrip == len(cases)
        and mistral_roundtrip == len(cases)
        and conv_ok == conv_total
    )
    if not ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
