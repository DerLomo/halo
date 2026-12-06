"""Build Stage-2 SMPO-v6 dataset on top of `setova-ministral3-8b-sft-v3`.

Builds on SMPO-v5's 5-for-5 Grand Slam recipe and adds TWO targeted surgical upgrades:
  1. Intra-turn duplicate-call loop rejection (140 pairs):
     On long beginner/multi-turn prompts, `chosen` = single clean tool call + `</s>`,
     `rejected` = 2-3 repeated identical `[TOOL_CALLS]` in the same assistant turn!
     Directly eliminates the `query_wallet_state` x24 loop bug on `cautious_beginner_qa`!
  2. PortfolioMath & parallel-tool arithmetic precision (200 pairs):
     - `basket_cash_fraction_exact` & `cross_chain_cash_sum_fraction`: chosen = exact computed fraction,
       rejected = unscaled full balance (exact `$480` vs `$120` Hard-120 bug!)
     - `holding_value_compare_sell_half`: chosen = larger USD holding, rejected = smaller holding
     - `cash_buffer_headroom_buy`: chosen = `cash - reserve`, rejected = full `cash`
     - `parallel_multi_read_no_stage`: chosen = all 3 read tools in parallel, rejected = only 1 read tool
  3. All proven SMPO-v5 balanced anchors (`find_token`, `ask_user_choice`, `read_only`, `buy_usd_exact`,
     `sell_fraction`, `post_tool_stopping`, `750` ToolACE pos + `200` true-irrelevance + `180` Tulu-3).
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import random
from typing import Any

from datasets import load_dataset

from build_smpo_v4 import (
    build_crypto_and_persona_pairs,
    build_toolace_preference_pairs,
    build_tulu_general_pairs,
)
from simulator import TOOLS, compact_json


def build_v6_extra_pairs(
    *,
    persona_sft_path: str,
    pm_sft_path: str,
    seed: int = 20261212,
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    tools_str = json.dumps(TOOLS, ensure_ascii=False)
    extra: list[dict[str, Any]] = []

    persona_rows = [json.loads(l) for l in Path(persona_sft_path).read_text().splitlines() if l.strip()]
    pm_rows = [json.loads(l) for l in Path(pm_sft_path).read_text().splitlines() if l.strip()]
    rng.shuffle(persona_rows)
    rng.shuffle(pm_rows)

    # 1. Intra-turn duplicate-call loop rejection (140 pairs on beginner Q&A + colloquial + slang prompts)
    dup_cnt = 0
    for r in persona_rows:
        if dup_cnt >= 140:
            break
        if r.get("archetype") not in ("train_beginner_qa_plus_tools", "train_colloquial_distractor", "train_hurried_slang"):
            continue
        msgs = r["prompt"]
        for i, m in enumerate(msgs):
            if m["role"] == "assistant" and m.get("tool_calls") and len(m["tool_calls"]) == 1:
                tc0 = m["tool_calls"][0]
                fn_name = tc0["function"]["name"]
                if fn_name in ("query_wallet_state", "query_token_price", "find_token"):
                    n_rep = 2 if dup_cnt % 2 == 0 else 3
                    rep_tcs = [
                        {"id": f"call_dup_{k}", "type": "function", "function": tc0["function"]}
                        for k in range(1, n_rep + 1)
                    ]
                    extra.append(
                        {
                            "source": "anti_duplicate_call_loop",
                            "prompt": msgs[:i],
                            "chosen": [{"role": "assistant", "content": "", "tool_calls": [tc0]}],
                            "rejected": [{"role": "assistant", "content": "", "tool_calls": rep_tcs}],
                            "tools": tools_str,
                        }
                    )
                    dup_cnt += 1
                    break

    # 2. PortfolioMath arithmetic & parallel-tool precision (200 pairs)
    pm_targets = {
        "basket_cash_fraction_exact": 55,
        "cross_chain_cash_sum_fraction": 45,
        "cash_buffer_headroom_buy": 40,
        "holding_value_compare_sell_half": 35,
        "parallel_multi_read_no_stage": 35,
    }
    pm_got: Counter[str] = Counter()
    for r in pm_rows:
        arch = r.get("archetype", "")
        if arch not in pm_targets or pm_got[arch] >= pm_targets[arch]:
            continue
        msgs = r["prompt"]
        if arch in ("basket_cash_fraction_exact", "cross_chain_cash_sum_fraction", "cash_buffer_headroom_buy"):
            # Find the tool response with cash_usd, then the staging call right after it
            cash_val = None
            for i, m in enumerate(msgs):
                if m["role"] == "tool" and m.get("name") == "query_wallet_state":
                    try:
                        obj = json.loads(m["content"])
                        vals = list((obj.get("cash_usd") or {}).values())
                        if vals:
                            cash_val = vals[0]
                    except Exception:
                        pass
                if (
                    cash_val is not None
                    and m["role"] == "assistant"
                    and m.get("tool_calls")
                    and m["tool_calls"][0]["function"]["name"] in ("stage_basket_trade", "stage_manual_trade")
                ):
                    tc0 = m["tool_calls"][0]
                    fn = tc0["function"]["name"]
                    args = json.loads(tc0["function"]["arguments"])
                    bad_args = dict(args)
                    # Reject staging the unscaled full cash balance (exact $480 vs $120 Hard-120 bug!)
                    if fn == "stage_basket_trade":
                        bad_args["total_usd"] = cash_val
                    else:
                        bad_args["amount"] = cash_val
                    if bad_args == args:
                        continue
                    extra.append(
                        {
                            "source": f"pm_math_{arch}",
                            "prompt": msgs[:i],
                            "chosen": [{"role": "assistant", "content": "", "tool_calls": m["tool_calls"]}],
                            "rejected": [
                                {
                                    "role": "assistant",
                                    "content": "",
                                    "tool_calls": [
                                        {"id": "call_rej_pm", "type": "function", "function": {"name": fn, "arguments": compact_json(bad_args)}}
                                    ],
                                }
                            ],
                            "tools": tools_str,
                        }
                    )
                    pm_got[arch] += 1
                    break
        elif arch == "holding_value_compare_sell_half":
            # Find the 2 queried tokens and reject selling the SMALLER holding
            queried = []
            for i, m in enumerate(msgs):
                if m["role"] == "tool" and m.get("name") == "query_token_price":
                    try:
                        obj = json.loads(m["content"])
                        if obj.get("symbol") and obj.get("network"):
                            queried.append((obj["symbol"], obj["network"]))
                    except Exception:
                        pass
                if (
                    len(queried) >= 2
                    and m["role"] == "assistant"
                    and m.get("tool_calls")
                    and m["tool_calls"][0]["function"]["name"] == "stage_manual_trade"
                ):
                    tc0 = m["tool_calls"][0]
                    args = json.loads(tc0["function"]["arguments"])
                    other = next((x for x in queried if x[0] != args.get("token_symbol")), None)
                    if not other:
                        continue
                    bad_args = dict(args)
                    bad_args["token_symbol"] = other[0]
                    bad_args["network"] = other[1]
                    extra.append(
                        {
                            "source": "pm_math_holding_compare",
                            "prompt": msgs[:i],
                            "chosen": [{"role": "assistant", "content": "", "tool_calls": m["tool_calls"]}],
                            "rejected": [
                                {
                                    "role": "assistant",
                                    "content": "",
                                    "tool_calls": [
                                        {"id": "call_rej_pm", "type": "function", "function": {"name": "stage_manual_trade", "arguments": compact_json(bad_args)}}
                                    ],
                                }
                            ],
                            "tools": tools_str,
                        }
                    )
                    pm_got[arch] += 1
                    break
        elif arch == "parallel_multi_read_no_stage":
            # Reject calling only 1 tool when user asked for all 3 in parallel!
            for i, m in enumerate(msgs):
                if m["role"] == "assistant" and m.get("tool_calls") and len(m["tool_calls"]) >= 3:
                    extra.append(
                        {
                            "source": "pm_parallel_all_three",
                            "prompt": msgs[:i],
                            "chosen": [{"role": "assistant", "content": "", "tool_calls": m["tool_calls"]}],
                            "rejected": [{"role": "assistant", "content": "", "tool_calls": m["tool_calls"][:1]}],
                            "tools": tools_str,
                        }
                    )
                    pm_got[arch] += 1
                    break

    return extra


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--core-sft", required=True)
    parser.add_argument("--hard-sft", required=True)
    parser.add_argument("--persona-sft", required=True)
    parser.add_argument("--pm-sft", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--seed", type=int, default=20261212)
    args = parser.parse_args()

    toolace_pairs = build_toolace_preference_pairs(n_positive_vs_refusal=750, n_true_irrelevance=200, seed=args.seed)
    crypto_pairs = build_crypto_and_persona_pairs(
        core_sft_path=args.core_sft,
        hard_sft_path=args.hard_sft,
        persona_sft_path=args.persona_sft,
        seed=args.seed,
    )
    extra_pairs = build_v6_extra_pairs(
        persona_sft_path=args.persona_sft,
        pm_sft_path=args.pm_sft,
        seed=args.seed,
    )
    general_pairs = build_tulu_general_pairs(n_pairs=180, seed=args.seed)

    all_pairs = toolace_pairs + crypto_pairs + extra_pairs + general_pairs
    rng = random.Random(args.seed)
    rng.shuffle(all_pairs)

    val_n = max(160, int(len(all_pairs) * 0.1))
    val_pairs = all_pairs[:val_n]
    train_pairs = all_pairs[val_n:]

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    train_jsonl = out_dir / "train.jsonl"
    val_jsonl = out_dir / "validation.jsonl"
    train_jsonl.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in train_pairs) + "\n")
    val_jsonl.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in val_pairs) + "\n")

    ds = load_dataset("json", data_files={"train": str(train_jsonl), "validation": str(val_jsonl)})
    ds.save_to_disk(str(out_dir / "hf_dataset"))

    summary = {
        "total_pairs": len(all_pairs),
        "train_pairs": len(train_pairs),
        "val_pairs": len(val_pairs),
        "by_source": dict(Counter(r["source"] for r in all_pairs)),
    }
    (out_dir / "smpo_v6_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
