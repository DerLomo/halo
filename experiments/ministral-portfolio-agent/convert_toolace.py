"""Convert public `Team-ACE/ToolACE` into native OpenAI/Mistral SFT rows & SMPO abstention pairs.

Produces:
1. `toolace_sft.jsonl`:
   - `n_abstention` (default 1,400) tool-provided abstention/irrelevance rows (`tools=[...]` declared,
     assistant answers directly in plain text with ZERO tool calls) — directly fixes BFCL irrelevance!
   - `n_positive` (default 1,600) diverse positive tool-calling rows (single-turn + multi-turn) across
     thousands of unseen non-crypto APIs, parsed cleanly with Python `ast.parse`.
2. `toolace_abstention_smpo.jsonl`:
   - `n_smpo` (default 320) preference pairs where `tools=[...]` are declared and irrelevant,
     `chosen` = plain-text abstention, and `rejected` = false-positive call to a declared tool!
"""

from __future__ import annotations

import argparse
import ast
import copy
import json
from pathlib import Path
import random
import re
from typing import Any

from huggingface_hub import hf_hub_download

MARKER = "Here is a list of functions in JSON format that you can invoke:\n"


def normalize_schema(obj: Any) -> Any:
    if isinstance(obj, list):
        return [normalize_schema(x) for x in obj]
    if not isinstance(obj, dict):
        return obj
    out: dict[str, Any] = {}
    for k, v in obj.items():
        if k == "required" and v is None:
            continue
        if k == "type" and isinstance(v, str):
            out[k] = {"dict": "object", "float": "number", "tuple": "array", "any": "string"}.get(v.lower(), v.lower())
        else:
            out[k] = normalize_schema(v)
    return out


def extract_tools_from_system(sys_text: str) -> list[dict[str, Any]] | None:
    if MARKER not in sys_text:
        return None
    tail = sys_text.split(MARKER, 1)[1].strip()
    # Find the JSON list `[...]` at the start of tail
    start = tail.find("[")
    if start == -1:
        return None
    dec = json.JSONDecoder()
    try:
        fns, _ = dec.raw_decode(tail[start:])
    except Exception:
        return None
    if not isinstance(fns, list) or not fns:
        return None
    tools = []
    for fn in fns:
        if not isinstance(fn, dict) or not fn.get("name"):
            continue
        clean = copy.deepcopy(fn)
        clean.pop("required", None)
        if "parameters" in clean and isinstance(clean["parameters"], dict):
            clean["parameters"] = normalize_schema(clean["parameters"])
        else:
            clean["parameters"] = {"type": "object", "properties": {}}
        tools.append({"type": "function", "function": clean})
    return tools or None


def parse_toolace_calls(text: str, valid_names: set[str]) -> list[tuple[str, dict[str, Any]]] | None:
    """Parse ToolACE `[func(k=v, ...), ...]` calls into `(name, args_dict)` pairs."""
    s = text.strip()
    if not (s.startswith("[") and s.endswith("]")):
        return None
    inner = s[1:-1].strip()
    if not inner:
        return None

    # Some ToolACE function names contain spaces or slashes/hyphens, which aren't valid Python identifiers.
    # Replace known function names with safe placeholders before `ast.parse`.
    placeholder_map: dict[str, str] = {}
    rewritten = inner
    for idx, fn_name in enumerate(sorted(valid_names, key=len, reverse=True)):
        if fn_name in rewritten:
            ph = f"__FN_{idx}__"
            placeholder_map[ph] = fn_name
            rewritten = rewritten.replace(f"{fn_name}(", f"{ph}(")

    try:
        tree = ast.parse(f"[{rewritten}]", mode="eval")
    except Exception:
        return None
    if not isinstance(tree.body, ast.List):
        return None

    calls: list[tuple[str, dict[str, Any]]] = []
    for node in tree.body.elts:
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name):
            return None
        fn_name = placeholder_map.get(node.func.id, node.func.id)
        if fn_name not in valid_names:
            return None
        if node.args:
            return None
        kwargs: dict[str, Any] = {}
        for kw in node.keywords:
            if kw.arg is None:
                return None
            try:
                val = ast.literal_eval(kw.value)
            except Exception:
                return None
            kwargs[kw.arg] = val
        calls.append((fn_name, kwargs))
    return calls or None


def synthesize_dummy_args(tool_fn: dict[str, Any]) -> dict[str, Any]:
    props = (tool_fn.get("parameters") or {}).get("properties") or {}
    req = (tool_fn.get("parameters") or {}).get("required") or list(props.keys())[:2]
    args: dict[str, Any] = {}
    for k in req[:3]:
        p = props.get(k, {})
        t = p.get("type", "string")
        if p.get("enum"):
            args[k] = p["enum"][0]
        elif t == "integer":
            args[k] = 1
        elif t == "number":
            args[k] = 1.0
        elif t == "boolean":
            args[k] = True
        elif t == "array":
            args[k] = []
        else:
            args[k] = "default"
    return args


def convert_toolace(
    *,
    n_abstention: int = 1400,
    n_positive: int = 1600,
    n_smpo: int = 320,
    seed: int = 20261207,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    p = hf_hub_download("Team-ACE/ToolACE", "data.json", repo_type="dataset")
    raw_data = json.loads(Path(p).read_text())
    rng = random.Random(seed)
    rng.shuffle(raw_data)

    sys_clean = (
        "You are a helpful assistant with access to functions. "
        "Call the appropriate function with exact arguments when the user's request can be fulfilled by one of the provided functions. "
        "If none of the provided functions is relevant or required parameters are missing, do not call any function and reply clearly in plain text."
    )

    abstention_rows: list[dict[str, Any]] = []
    positive_rows: list[dict[str, Any]] = []
    smpo_rows: list[dict[str, Any]] = []

    for row_idx, r in enumerate(raw_data):
        if len(abstention_rows) >= n_abstention and len(positive_rows) >= n_positive and len(smpo_rows) >= n_smpo:
            break
        tools = extract_tools_from_system(r.get("system", ""))
        if not tools or len(tools) > 20:
            continue
        valid_names = {t["function"]["name"] for t in tools}
        convs = r.get("conversations") or []
        if len(convs) < 2 or convs[0].get("from") != "user":
            continue

        # Case 1: Clean tool-provided abstention (no tool calls anywhere, plain-text assistant reply)
        has_tool_turn = any(c.get("from") == "tool" for c in convs)
        if not has_tool_turn and len(convs) == 2 and convs[1].get("from") == "assistant":
            ans = (convs[1].get("value") or "").strip()
            user_q = (convs[0].get("value") or "").strip()
            if not ans or not user_q or ans.startswith("[") or len(ans) > 1500 or len(user_q) > 1500:
                continue
            msgs = [
                {"role": "system", "content": sys_clean},
                {"role": "user", "content": user_q},
                {"role": "assistant", "content": ans},
            ]
            if len(abstention_rows) < n_abstention:
                abstention_rows.append({"id": f"toolace_abstain_{row_idx}", "archetype": "toolace_abstention", "prompt": msgs, "tools": tools})
            elif len(smpo_rows) < n_smpo:
                # Build an abstention preference pair: chosen = plain-text abstention, rejected = false-positive call
                chosen_tool = rng.choice(tools)["function"]
                fake_args = synthesize_dummy_args(chosen_tool)
                smpo_rows.append(
                    {
                        "id": f"toolace_smpo_abstain_{row_idx}",
                        "source": "toolace_abstention",
                        "prompt": msgs[:2],
                        "chosen": [{"role": "assistant", "content": ans}],
                        "rejected": [
                            {
                                "role": "assistant",
                                "content": "",
                                "tool_calls": [
                                    {
                                        "id": "call_001",
                                        "type": "function",
                                        "function": {
                                            "name": chosen_tool["name"],
                                            "arguments": json.dumps(fake_args, ensure_ascii=False, separators=(",", ":")),
                                        },
                                    }
                                ],
                            }
                        ],
                        "tools": json.dumps(tools, ensure_ascii=False),
                    }
                )
            continue

        # Case 2: Positive tool-calling conversation (single-turn or multi-turn)
        if len(positive_rows) >= n_positive:
            continue
        msgs = [{"role": "system", "content": sys_clean}]
        ok = True
        call_counter = 0
        pending_ids: list[tuple[str, str]] = []
        total_chars = 0
        for turn in convs:
            role = turn.get("from")
            val = (turn.get("value") or "").strip()
            total_chars += len(val)
            if total_chars > 9000 or not val:
                ok = False
                break
            if role == "user":
                msgs.append({"role": "user", "content": val})
            elif role == "assistant":
                parsed_calls = parse_toolace_calls(val, valid_names)
                if parsed_calls:
                    tc_list = []
                    pending_ids = []
                    for fn_name, kwargs in parsed_calls:
                        call_counter += 1
                        cid = f"call_{call_counter:03d}"
                        pending_ids.append((cid, fn_name))
                        tc_list.append(
                            {
                                "id": cid,
                                "type": "function",
                                "function": {
                                    "name": fn_name,
                                    "arguments": json.dumps(kwargs, ensure_ascii=False, separators=(",", ":")),
                                },
                            }
                        )
                    msgs.append({"role": "assistant", "content": "", "tool_calls": tc_list})
                elif val.startswith("["):
                    # Malformed or unparsed bracket call -> skip row cleanly
                    ok = False
                    break
                else:
                    msgs.append({"role": "assistant", "content": val})
            elif role == "tool":
                if not pending_ids:
                    ok = False
                    break
                try:
                    t_objs = json.loads(val)
                except Exception:
                    t_objs = [{"results": val}]
                if not isinstance(t_objs, list):
                    t_objs = [t_objs]
                if len(t_objs) != len(pending_ids):
                    # Map raw tool output to each pending id if counts differ
                    for cid, fn_name in pending_ids:
                        msgs.append({"role": "tool", "tool_call_id": cid, "name": fn_name, "content": val[:2000]})
                else:
                    for (cid, fn_name), obj in zip(pending_ids, t_objs):
                        content_str = json.dumps(obj.get("results", obj) if isinstance(obj, dict) else obj, ensure_ascii=False)
                        msgs.append({"role": "tool", "tool_call_id": cid, "name": fn_name, "content": content_str[:2000]})
                pending_ids = []
            else:
                ok = False
                break

        if ok and len(msgs) >= 3 and msgs[-1]["role"] == "assistant" and call_counter >= 1:
            positive_rows.append({"id": f"toolace_pos_{row_idx}", "archetype": "toolace_positive", "prompt": msgs, "tools": tools})

    sft_rows = abstention_rows + positive_rows
    rng.shuffle(sft_rows)
    return sft_rows, smpo_rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-abstention", type=int, default=1400)
    parser.add_argument("--n-positive", type=int, default=1600)
    parser.add_argument("--n-smpo", type=int, default=320)
    parser.add_argument("--out-dir", default=str(Path(__file__).resolve().parent / "data" / "v2"))
    args = parser.parse_args()

    sft_rows, smpo_rows = convert_toolace(
        n_abstention=args.n_abstention,
        n_positive=args.n_positive,
        n_smpo=args.n_smpo,
    )
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sft_path = out_dir / "toolace_sft.jsonl"
    smpo_path = out_dir / "toolace_abstention_smpo.jsonl"
    sft_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in sft_rows) + "\n")
    smpo_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in smpo_rows) + "\n")
    ab_cnt = sum(1 for r in sft_rows if r["archetype"] == "toolace_abstention")
    pos_cnt = sum(1 for r in sft_rows if r["archetype"] == "toolace_positive")
    print(f"Wrote {len(sft_rows)} ToolACE SFT rows (abstention={ab_cnt}, positive={pos_cnt}) to {sft_path}")
    print(f"Wrote {len(smpo_rows)} ToolACE abstention SMPO pairs to {smpo_path}")


if __name__ == "__main__":
    main()
