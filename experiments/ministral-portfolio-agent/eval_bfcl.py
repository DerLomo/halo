"""Public third-party Berkeley Function Calling Leaderboard (BFCL v3) evaluator for Ministral-3.

Downloads official splits directly from `gorilla-llm/Berkeley-Function-Calling-Leaderboard` on
HuggingFace (`simple`: 400, `multiple`: 200, `live_simple`: 258, `irrelevance`: 240 -> 1,098 items)
and evaluates unconstrained native Ministral-3 `[TOOL_CALLS]name[ARGS]{...}` tool calling using
stock Halo image packages only (zero extra installs).
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import copy
import json
import math
from pathlib import Path
import re
import time
from typing import Any

from huggingface_hub import hf_hub_download

from eval_suite import load_model_and_tokenizer, resolve_model_path

BFCL_REPO = "gorilla-llm/Berkeley-Function-Calling-Leaderboard"

DEFAULT_SPLITS = [
    ("simple", "BFCL_v3_simple.json", "possible_answer/BFCL_v3_simple.json"),
    ("multiple", "BFCL_v3_multiple.json", "possible_answer/BFCL_v3_multiple.json"),
    ("live_simple", "BFCL_v3_live_simple.json", "possible_answer/BFCL_v3_live_simple.json"),
    ("irrelevance", "BFCL_v3_irrelevance.json", None),
]

EXTENDED_SPLITS = [
    ("parallel", "BFCL_v3_parallel.json", "possible_answer/BFCL_v3_parallel.json"),
    ("parallel_multiple", "BFCL_v3_parallel_multiple.json", "possible_answer/BFCL_v3_parallel_multiple.json"),
    ("live_multiple", "BFCL_v3_live_multiple.json", "possible_answer/BFCL_v3_live_multiple.json"),
    ("live_irrelevance", "BFCL_v3_live_irrelevance.json", None),
]

TOOL_CALL_TOKEN = "[TOOL_CALLS]"
ARGS_TOKEN = "[ARGS]"


def normalize_bfcl_schema(obj: Any) -> Any:
    """Convert BFCL JSON-schema quirks (`dict`, `float`, `tuple`, `any`) to standard OpenAI/Mistral JSON Schema."""
    if isinstance(obj, list):
        return [normalize_bfcl_schema(x) for x in obj]
    if not isinstance(obj, dict):
        return obj
    out: dict[str, Any] = {}
    for k, v in obj.items():
        if k == "type" and isinstance(v, str):
            mapping = {
                "dict": "object",
                "float": "number",
                "tuple": "array",
                "any": "string",
            }
            out[k] = mapping.get(v.lower(), v.lower())
        else:
            out[k] = normalize_bfcl_schema(v)
    return out


def bfcl_functions_to_openai_tools(functions: list[dict[str, Any]]) -> list[dict[str, Any]]:
    tools = []
    for fn in functions:
        clean_fn = copy.deepcopy(fn)
        if "parameters" in clean_fn:
            clean_fn["parameters"] = normalize_bfcl_schema(clean_fn["parameters"])
        tools.append({"type": "function", "function": clean_fn})
    return tools


def parse_ministral_bfcl_output(raw_text: str) -> dict[str, Any]:
    """Parse unconstrained Ministral-3 output, supporting dotted function names (`triangle_properties.get`)."""
    text = raw_text.split("</s>", 1)[0].replace("<pad>", "").strip()
    if TOOL_CALL_TOKEN not in text:
        return {"content": text, "tool_calls": []}

    parts = text.split(TOOL_CALL_TOKEN)
    lead_content = parts[0].strip()
    tool_calls: list[dict[str, Any]] = []
    for idx, segment in enumerate(parts[1:], start=1):
        seg = segment.strip()
        if not seg:
            continue
        if ARGS_TOKEN in seg:
            name, raw_args = seg.split(ARGS_TOKEN, 1)
            name = name.strip()
            raw_args = raw_args.strip()
        else:
            match = re.match(r"^([A-Za-z0-9_.\-]+)\s*(\{.*\})$", seg, re.S)
            if match:
                name, raw_args = match.group(1), match.group(2)
            else:
                name, raw_args = seg, "{}"
        parsed_args = None
        try:
            obj = json.loads(raw_args)
            if isinstance(obj, dict):
                parsed_args = obj
        except Exception:
            parsed_args = None
        tool_calls.append(
            {
                "id": f"call_{idx:03d}",
                "name": name,
                "raw_args": raw_args,
                "args": parsed_args,
            }
        )
    return {"content": lead_content, "tool_calls": tool_calls}


def standardize_bfcl_string(s: str) -> str:
    """BFCL standard string normalization: lowercase and strip common punctuation/separators."""
    return re.sub(r"[\s,./\-_*^'\"`]+", "", s.lower())


def value_matches(pred: Any, expected: Any) -> bool:
    """Compare predicted argument value against one BFCL possible_answer candidate."""
    if isinstance(expected, bool) or isinstance(pred, bool):
        return isinstance(pred, bool) and isinstance(expected, bool) and pred == expected
    if isinstance(expected, (int, float)) and isinstance(pred, (int, float)):
        return math.isclose(float(pred), float(expected), rel_tol=1e-4, abs_tol=1e-6)
    if isinstance(expected, str) and isinstance(pred, str):
        return pred == expected or standardize_bfcl_string(pred) == standardize_bfcl_string(expected)
    if isinstance(expected, (int, float)) and isinstance(pred, str):
        try:
            return math.isclose(float(pred.strip()), float(expected), rel_tol=1e-4, abs_tol=1e-6)
        except Exception:
            return False
    if isinstance(expected, list) and isinstance(pred, list):
        if len(pred) != len(expected):
            return False
        return all(value_matches(p, e) for p, e in zip(pred, expected))
    if isinstance(expected, dict) and isinstance(pred, dict):
        if set(pred.keys()) != set(expected.keys()):
            return False
        return all(value_matches(pred[k], expected[k]) for k in expected)
    return pred == expected


def match_single_call(pred_call: dict[str, Any], expected_map: dict[str, dict[str, list[Any]]]) -> tuple[bool, str]:
    """Check whether one predicted tool call satisfies a BFCL ground_truth entry `{func_name: {arg: [allowed...]}}`."""
    if len(expected_map) != 1:
        return False, "malformed_ground_truth"
    exp_name, exp_params = next(iter(expected_map.items()))
    pred_name = pred_call["name"]
    if pred_name != exp_name and pred_name.replace("_", ".") != exp_name and pred_name != exp_name.replace(".", "_"):
        return False, f"wrong_func:{pred_name}!={exp_name}"
    pred_args = pred_call["args"]
    if not isinstance(pred_args, dict):
        return False, "invalid_json_args"

    # Reject unexpected extra keys not present in ground truth schema
    for k, v in pred_args.items():
        if k not in exp_params:
            if v in (None, "", []):
                continue
            return False, f"extra_arg:{k}"

    for param_name, allowed_values in exp_params.items():
        optional = "" in allowed_values or None in allowed_values
        if param_name not in pred_args or pred_args[param_name] is None:
            if optional:
                continue
            return False, f"missing_required_arg:{param_name}"
        pval = pred_args[param_name]
        if not any(value_matches(pval, cand) for cand in allowed_values):
            return False, f"wrong_arg_value:{param_name}={pval!r}"

    return True, "ok"


def grade_bfcl_item(split_name: str, parsed: dict[str, Any], ground_truth: list[dict[str, Any]] | None) -> tuple[bool, str]:
    calls = parsed["tool_calls"]
    if split_name in ("irrelevance", "live_irrelevance"):
        if len(calls) == 0:
            return True, "ok_abstained"
        return False, f"false_positive_call:{calls[0]['name']}"

    assert ground_truth is not None
    if len(calls) == 0:
        return False, "no_tool_call"
    if len(calls) != len(ground_truth):
        return False, f"call_count_mismatch:{len(calls)}!={len(ground_truth)}"

    # Order-insensitive bipartite matching for parallel/parallel_multiple calls (per official BFCL v3 spec)
    used: set[int] = set()
    for exp_entry in ground_truth:
        matched_idx = None
        last_reason = "no_match"
        for idx, pred_call in enumerate(calls):
            if idx in used:
                continue
            ok, reason = match_single_call(pred_call, exp_entry)
            if ok:
                matched_idx = idx
                break
            last_reason = reason
        if matched_idx is None:
            return False, last_reason
        used.add(matched_idx)
    return True, "ok"


def load_bfcl_split(split_name: str, q_file: str, ans_file: str | None, max_items: int | None = None) -> list[dict[str, Any]]:
    q_path = hf_hub_download(BFCL_REPO, q_file, repo_type="dataset")
    questions = [json.loads(line) for line in Path(q_path).read_text().splitlines() if line.strip()]
    ans_by_id: dict[str, Any] = {}
    if ans_file is not None:
        a_path = hf_hub_download(BFCL_REPO, ans_file, repo_type="dataset")
        for line in Path(a_path).read_text().splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            ans_by_id[row["id"]] = row["ground_truth"]

    items = []
    for q in questions[:max_items]:
        # BFCL question is nested list of turns: [[{role, content}, ...]]
        turn_msgs = q["question"][0]
        items.append(
            {
                "id": q["id"],
                "split": split_name,
                "messages": turn_msgs,
                "tools": bfcl_functions_to_openai_tools(q["function"]),
                "ground_truth": ans_by_id.get(q["id"]),
            }
        )
    return items


def run_bfcl_eval(
    model_path: str,
    *,
    batch_size: int = 32,
    max_new_tokens: int = 256,
    max_items_per_split: int | None = None,
    extended: bool = False,
) -> dict[str, Any]:
    import torch

    t0 = time.time()
    splits = EXTENDED_SPLITS if extended else DEFAULT_SPLITS
    all_items: list[dict[str, Any]] = []
    for split_name, q_file, ans_file in splits:
        all_items.extend(load_bfcl_split(split_name, q_file, ans_file, max_items=max_items_per_split))

    resolved = resolve_model_path(model_path)
    model, tokenizer = load_model_and_tokenizer(resolved)
    device = next(model.parameters()).device

    records: list[dict[str, Any]] = []
    by_split: dict[str, dict[str, Any]] = defaultdict(lambda: {"passed": 0, "total": 0, "reasons": defaultdict(int)})

    for start in range(0, len(all_items), batch_size):
        chunk = all_items[start : start + batch_size]
        prompts = []
        for item in chunk:
            msgs = [
                {
                    "role": "system",
                    "content": (
                        "You are a helpful assistant with access to functions. "
                        "Call the appropriate function with exact arguments when the user's request can be fulfilled by one of the provided functions. "
                        "If none of the provided functions is relevant or sufficient to answer the request, do not call any function and reply directly in plain text."
                    ),
                }
            ] + item["messages"]
            prompts.append(
                tokenizer.apply_chat_template(
                    msgs,
                    tools=item["tools"],
                    tokenize=False,
                    add_generation_prompt=True,
                )
            )

        enc = tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=False)
        enc = {k: v.to(device) for k, v in enc.items()}
        input_len = enc["input_ids"].shape[1]

        with torch.inference_mode():
            out = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )

        for idx, item in enumerate(chunk):
            raw = tokenizer.decode(out[idx][input_len:], skip_special_tokens=False)
            parsed = parse_ministral_bfcl_output(raw)
            passed, reason = grade_bfcl_item(item["split"], parsed, item["ground_truth"])
            bucket = by_split[item["split"]]
            bucket["total"] += 1
            if passed:
                bucket["passed"] += 1
            else:
                bucket["reasons"][reason.split(":", 1)[0]] += 1
            records.append(
                {
                    "id": item["id"],
                    "split": item["split"],
                    "passed": passed,
                    "reason": reason,
                    "tool_calls": parsed["tool_calls"],
                    "content": parsed["content"][:200],
                }
            )

    split_summary = {}
    total_passed = 0
    total_count = 0
    for split_name, _, _ in splits:
        b = by_split[split_name]
        total_passed += b["passed"]
        total_count += b["total"]
        split_summary[split_name] = {
            "passed": b["passed"],
            "total": b["total"],
            "accuracy": round(b["passed"] / max(1, b["total"]), 4),
            "top_errors": dict(sorted(b["reasons"].items(), key=lambda kv: -kv[1])[:5]),
        }

    macro_avg = round(sum(v["accuracy"] for v in split_summary.values()) / max(1, len(split_summary)), 4)
    summary = {
        "model": model_path,
        "resolved_model": resolved,
        "benchmark": "BFCL-v3 Extended (parallel + parallel_multiple + live_multiple + live_irrelevance)"
        if extended
        else "BFCL-v3 (simple + multiple + live_simple + irrelevance)",
        "total_passed": total_passed,
        "total": total_count,
        "micro_accuracy": round(total_passed / max(1, total_count), 4),
        "macro_accuracy": macro_avg,
        "by_split": split_summary,
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    return {"summary": summary, "records": records}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--max-items-per-split", type=int, default=None)
    parser.add_argument("--extended", action="store_true")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    result = run_bfcl_eval(
        args.model,
        batch_size=args.batch_size,
        max_new_tokens=args.max_new_tokens,
        max_items_per_split=args.max_items_per_split,
        extended=args.extended,
    )
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result["summary"], indent=2))


if __name__ == "__main__":
    main()
