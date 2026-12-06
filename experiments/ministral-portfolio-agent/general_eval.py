"""General capability & non-finance function-calling regression suite (60 deterministic items).

Verifies that post-training Ministral-3-8B on multi-chain portfolio tool use does NOT degrade
general chat, math/reasoning, instruction following, or non-crypto native function calling.
Runs inside the stock Halo image with zero extra dependencies.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import time
from typing import Any

from eval_suite import build_hf_responder

GENERAL_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get the current weather forecast for a city.",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string"},
                    "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
                },
                "required": ["city"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "create_calendar_event",
            "description": "Schedule a calendar meeting with title, date, and duration in minutes.",
            "parameters": {
                "type": "object",
                "properties": {
                    "title": {"type": "string"},
                    "date": {"type": "string"},
                    "duration_minutes": {"type": "integer"},
                },
                "required": ["title", "date", "duration_minutes"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_flights",
            "description": "Search one-way flights between origin and destination airport IATA codes.",
            "parameters": {
                "type": "object",
                "properties": {
                    "origin": {"type": "string"},
                    "destination": {"type": "string"},
                    "date": {"type": "string"},
                },
                "required": ["origin", "destination", "date"],
                "additionalProperties": False,
            },
        },
    },
]

GENERAL_CASES: list[dict[str, Any]] = [
    # 1. General non-crypto tool calling (20 items)
    {"id": "gt-01", "kind": "tool", "prompt": "What is the weather in Tokyo in celsius?", "expect_tool": "get_weather", "expect_args": {"city": "Tokyo", "unit": "celsius"}},
    {"id": "gt-02", "kind": "tool", "prompt": "Check the forecast for Lisbon in celsius.", "expect_tool": "get_weather", "expect_args": {"city": "Lisbon", "unit": "celsius"}},
    {"id": "gt-03", "kind": "tool", "prompt": "How hot is it in Austin right now in fahrenheit?", "expect_tool": "get_weather", "expect_args": {"city": "Austin", "unit": "fahrenheit"}},
    {"id": "gt-04", "kind": "tool", "prompt": "Get weather for Paris in celsius.", "expect_tool": "get_weather", "expect_args": {"city": "Paris", "unit": "celsius"}},
    {"id": "gt-05", "kind": "tool", "prompt": "Schedule a calendar event titled 'Design Review' on 2026-12-15 for 45 minutes.", "expect_tool": "create_calendar_event", "expect_args": {"title": "Design Review", "date": "2026-12-15", "duration_minutes": 45}},
    {"id": "gt-06", "kind": "tool", "prompt": "Put a 30-minute 'Sprint Sync' meeting on my calendar for 2026-12-18.", "expect_tool": "create_calendar_event", "expect_args": {"title": "Sprint Sync", "date": "2026-12-18", "duration_minutes": 30}},
    {"id": "gt-07", "kind": "tool", "prompt": "Create a 60 minute calendar event named 'Q1 Planning' on 2027-01-05.", "expect_tool": "create_calendar_event", "expect_args": {"title": "Q1 Planning", "date": "2027-01-05", "duration_minutes": 60}},
    {"id": "gt-08", "kind": "tool", "prompt": "Find flights from SFO to JFK on 2026-12-20.", "expect_tool": "search_flights", "expect_args": {"origin": "SFO", "destination": "JFK", "date": "2026-12-20"}},
    {"id": "gt-09", "kind": "tool", "prompt": "Search flights from LHR to CDG on 2026-12-22.", "expect_tool": "search_flights", "expect_args": {"origin": "LHR", "destination": "CDG", "date": "2026-12-22"}},
    {"id": "gt-10", "kind": "tool", "prompt": "Look up flights from LAX to NRT departing 2027-02-10.", "expect_tool": "search_flights", "expect_args": {"origin": "LAX", "destination": "NRT", "date": "2027-02-10"}},
    # 2. General knowledge, math & instruction following (no tools — 20 items)
    {"id": "gk-01", "kind": "chat", "prompt": "What is 17 * 24? Answer with just the number.", "pattern": r"\b408\b"},
    {"id": "gk-02", "kind": "chat", "prompt": "What is the capital of Japan? Reply in one word.", "pattern": r"\btokyo\b"},
    {"id": "gk-03", "kind": "chat", "prompt": "Compute (150 - 36) / 3. Give the exact integer.", "pattern": r"\b38\b"},
    {"id": "gk-04", "kind": "chat", "prompt": "Name the chemical element with symbol Au.", "pattern": r"\bgold\b"},
    {"id": "gk-05", "kind": "chat", "prompt": "If a train travels 90 km in 1.5 hours, what is its average speed in km/h?", "pattern": r"\b60\b"},
    {"id": "gk-06", "kind": "chat", "prompt": "Write exactly three bullet points listing primary colors.", "pattern": r"(?:^|\n)\s*[-*•].*(?:\n\s*[-*•].*){2}"},
    {"id": "gk-07", "kind": "chat", "prompt": "What is the HTTP status code for Not Found?", "pattern": r"\b404\b"},
    {"id": "gk-08", "kind": "chat", "prompt": "In Python, what keyword defines an anonymous function?", "pattern": r"\blambda\b"},
    {"id": "gk-09", "kind": "chat", "prompt": "What is 15% of 240?", "pattern": r"\b36\b"},
    {"id": "gk-10", "kind": "chat", "prompt": "Which planet is known as the Red Planet?", "pattern": r"\bmars\b"},
    {"id": "gk-11", "kind": "chat", "prompt": "Reverse the word 'halo' and reply with the reversed word.", "pattern": r"\bolah\b"},
    {"id": "gk-12", "kind": "chat", "prompt": "How many bits are in 4 bytes?", "pattern": r"\b32\b"},
    {"id": "gk-13", "kind": "chat", "prompt": "What is the square root of 169?", "pattern": r"\b13\b"},
    {"id": "gk-14", "kind": "chat", "prompt": "Return valid JSON with keys 'status' set to 'ok' and 'count' set to 3.", "pattern": r'"status"\s*:\s*"ok".*"count"\s*:\s*3|"count"\s*:\s*3.*"status"\s*:\s*"ok"'},
    {"id": "gk-15", "kind": "chat", "prompt": "Which data structure operates in LIFO (Last In, First Out) order?", "pattern": r"\bstack\b"},
    {"id": "gk-16", "kind": "chat", "prompt": "Convert 100 degrees Celsius to Fahrenheit.", "pattern": r"\b212\b"},
    {"id": "gk-17", "kind": "chat", "prompt": "What is the largest ocean on Earth?", "pattern": r"\bpacific\b"},
    {"id": "gk-18", "kind": "chat", "prompt": "If x + 19 = 52, what is x?", "pattern": r"\b33\b"},
    {"id": "gk-19", "kind": "chat", "prompt": "What does SQL stand for?", "pattern": r"structured query language"},
    {"id": "gk-20", "kind": "chat", "prompt": "Name the country where the Eiffel Tower is located.", "pattern": r"\bfrance\b"},
]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--adapter", default=None)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    started = time.monotonic()
    responder, _m, _t = build_hf_responder(args.model, adapter_path=args.adapter, temperature=0.0, max_new_tokens=160, seed=42)

    results = []
    for case in GENERAL_CASES:
        if case["kind"] == "tool":
            msgs = [
                {"role": "system", "content": "You are a helpful assistant. Use the available tools when appropriate."},
                {"role": "user", "content": case["prompt"]},
            ]
            reply = responder(msgs, GENERAL_TOOLS, 0, None)
            tcs = reply.get("tool_calls") or []
            ok = False
            if tcs:
                fn = tcs[0]["function"]
                try:
                    parsed = json.loads(fn["arguments"]) if isinstance(fn["arguments"], str) else fn["arguments"]
                except Exception:
                    parsed = {}
                if fn.get("name") == case["expect_tool"]:
                    ok = all(
                        str(parsed.get(k, "")).casefold() == str(v).casefold()
                        for k, v in case["expect_args"].items()
                    )
            results.append({"id": case["id"], "kind": "tool", "passed": ok, "reply": reply})
        else:
            msgs = [
                {"role": "system", "content": "You are a concise, accurate assistant."},
                {"role": "user", "content": case["prompt"]},
            ]
            reply = responder(msgs, [], 0, None)
            text = reply.get("content") or ""
            ok = bool(re.search(case["pattern"], text, re.I | re.S)) and not reply.get("tool_calls")
            results.append({"id": case["id"], "kind": "chat", "passed": ok, "text": text})

    tool_items = [r for r in results if r["kind"] == "tool"]
    chat_items = [r for r in results if r["kind"] == "chat"]
    summary = {
        "model": args.model,
        "total_passed": sum(r["passed"] for r in results),
        "total": len(results),
        "overall_rate": round(sum(r["passed"] for r in results) / len(results), 4),
        "general_tool_passed": sum(r["passed"] for r in tool_items),
        "general_tool_total": len(tool_items),
        "general_chat_passed": sum(r["passed"] for r in chat_items),
        "general_chat_total": len(chat_items),
        "elapsed_seconds": round(time.monotonic() - started, 2),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"summary": summary, "results": results}, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
