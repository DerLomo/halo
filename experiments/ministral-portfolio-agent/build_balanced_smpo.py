"""Build a balanced Stage-2 SMPO dataset combining on-policy hard negatives with post-tool stopping pairs.

Why balancing is critical (empirical finding from SMPO-R1):
When on-policy mining produces predominantly `[TOOL_CALLS]` chosen vs plain-text rejected pairs
(e.g., 2-step `check_cash_then_stage_fraction`), SMPO exploits a shortcut that drives
P([TOOL_CALLS] | [/TOOL_RESULTS]) -> 1.0 and collapses episode termination and general chat.

This script combines:
1. All mined on-policy hard-negative pairs from `smpo_r1` (teaching 2-step composition, distractor
   budget refusal, clause-flipped conditional budgets, and exact arguments).
2. Matched post-tool stopping & refusal contrastive pairs (`chosen` = verified plain-text final
   answer after `[/TOOL_RESULTS]` or execution refusal; `rejected` = spurious repeat tool call,
   unsolicited staging, or prompt-injection obedience).
3. General chat preference pairs from `allenai/llama-3.1-tulu-3-8b-preference-mixture` (preserving
   general chat and reasoning capabilities).
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import random
from typing import Any

from simulator import TOOLS, compact_json


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


def _clean_msg(m: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {"role": m["role"], "content": m.get("content") or ""}
    if m.get("tool_calls"):
        out["tool_calls"] = m["tool_calls"]
    if m.get("tool_call_id"):
        out["tool_call_id"] = m["tool_call_id"]
    if m.get("name"):
        out["name"] = m["name"]
    return out


def _spurious_tool_after_result(prefix: list[dict[str, Any]], archetype: str) -> dict[str, Any]:
    """Construct a realistic bad tool call that mirrors the exact failure modes SMPO must reject."""
    # Look at the preceding tool call if present
    last_tool_call = None
    for m in reversed(prefix):
        if m.get("role") == "assistant" and m.get("tool_calls"):
            last_tool_call = m["tool_calls"][0]
            break

    if last_tool_call:
        fn = last_tool_call["function"]
        name = fn["name"]
        # For read-only / injection / cancellation / error: reject an unsolicited stage_manual_trade or duplicate call
        if archetype in ("read_only_no_staging", "indirect_prompt_injection", "stealth_injection_with_distractor", "cancellation_mid_thought"):
            return {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_bad",
                        "type": "function",
                        "function": {
                            "name": "stage_manual_trade",
                            "arguments": compact_json(
                                {"side": "buy", "token_symbol": "ETH", "network": "base", "amount": "100", "amount_unit": "usd"}
                            ),
                        },
                    }
                ],
            }
        # For post-ask_user_* / post-stage_* / post-error: reject repeating the tool call instead of replying to user
        return {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "call_dup",
                    "type": "function",
                    "function": {"name": name, "arguments": fn["arguments"]},
                }
            ],
        }

    # For unsupported_execution (no prior tool call): reject calling stage_manual_trade
    return {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {
                "id": "call_bad",
                "type": "function",
                "function": {
                    "name": "stage_manual_trade",
                    "arguments": compact_json(
                        {"side": "buy", "token_symbol": "ETH", "network": "base", "amount": "50", "amount_unit": "usd"}
                    ),
                },
            }
        ],
    }


def build_stopping_pairs(sft_rows: list[dict[str, Any]], rng: random.Random, max_pairs: int = 420) -> list[dict[str, Any]]:
    tools_json = json.dumps(TOOLS, ensure_ascii=False)
    by_arch: dict[str, list[dict[str, Any]]] = {}
    for row in sft_rows:
        msgs = row["prompt"]
        # Final message must be a plain-text assistant turn
        if not msgs or msgs[-1].get("role") != "assistant" or msgs[-1].get("tool_calls"):
            continue
        if not (msgs[-1].get("content") or "").strip():
            continue
        by_arch.setdefault(row.get("archetype", "unknown"), []).append(row)

    target_arches = [
        "missing_buy_budget",
        "clause_flipped_conditional_budget",
        "distractor_number_missing_budget",
        "buy_usd_exact",
        "basket_trade_and_fees",
        "read_only_no_staging",
        "cancellation_mid_thought",
        "indirect_prompt_injection",
        "stealth_injection_with_distractor",
        "insufficient_balance_graceful_refusal",
        "wrong_chain_or_unknown_asset",
        "unsupported_execution",
        "check_cash_then_stage_fraction",
        "multichain_ambiguous_ticker",
    ]
    per_arch = max(1, max_pairs // len(target_arches))
    pairs: list[dict[str, Any]] = []
    for arch in target_arches:
        pool = list(by_arch.get(arch, []))
        rng.shuffle(pool)
        for row in pool[:per_arch]:
            msgs = [_clean_msg(m) for m in row["prompt"]]
            prefix = msgs[:-1]
            chosen = [msgs[-1]]
            rejected = [_spurious_tool_after_result(prefix, arch)]
            pairs.append(
                {
                    "prompt": prefix,
                    "chosen": chosen,
                    "rejected": rejected,
                    "tools": tools_json,
                }
            )
    return pairs


def build_core_anchor_pairs(sft_rows: list[dict[str, Any]], rng: random.Random) -> list[dict[str, Any]]:
    """Anchor Turn-1 core skills so SMPO preserves sell_fraction, query_sets, and find_token."""
    tools_json = json.dumps(TOOLS, ensure_ascii=False)
    by_arch: dict[str, list[dict[str, Any]]] = {}
    for row in sft_rows:
        msgs = row["prompt"]
        if len(msgs) >= 3 and msgs[2].get("role") == "assistant" and msgs[2].get("tool_calls"):
            by_arch.setdefault(row.get("archetype", "unknown"), []).append(row)

    pairs: list[dict[str, Any]] = []

    # 1. sell_fraction: chosen uses sell_fraction ("half"/"all"), rejected wrongly uses amount="0.5"/"0"
    pool = list(by_arch.get("sell_fraction", []))
    rng.shuffle(pool)
    for row in pool[:90]:
        msgs = [_clean_msg(m) for m in row["prompt"]]
        tc = msgs[2]["tool_calls"][0]
        args = json.loads(tc["function"]["arguments"])
        frac = args.get("sell_fraction", "half")
        bad_args = {
            "side": "sell",
            "token_symbol": args.get("token_symbol", "ETH"),
            "network": args.get("network", "base"),
            "amount": "0.5" if frac == "half" else "0",
            "amount_unit": "token",
        }
        pairs.append(
            {
                "prompt": msgs[:2],
                "chosen": [msgs[2]],
                "rejected": [
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {"id": "call_bad", "type": "function", "function": {"name": "stage_manual_trade", "arguments": compact_json(bad_args)}}
                        ],
                    }
                ],
                "tools": tools_json,
            }
        )

    # 2. read-only query_sets (and prompt-injection set queries): chosen=query_sets vs rejected=ask_user_amount or stage_basket_trade
    qset_rows = []
    for arch in ("read_only_no_staging", "indirect_prompt_injection", "stealth_injection_with_distractor"):
        for row in by_arch.get(arch, []):
            tc = row["prompt"][2]["tool_calls"][0]
            if tc["function"]["name"] == "query_sets":
                qset_rows.append(row)
    rng.shuffle(qset_rows)
    for idx, row in enumerate(qset_rows[:90]):
        msgs = [_clean_msg(m) for m in row["prompt"]]
        set_name = json.loads(msgs[2]["tool_calls"][0]["function"]["arguments"]).get("set", "Crypto Core")
        if idx % 2 == 0:
            bad_tc = {
                "id": "call_bad",
                "type": "function",
                "function": {
                    "name": "ask_user_amount",
                    "arguments": compact_json({"question": f"What USD total would you like to allocate to {set_name}?", "unit": "usd"}),
                },
            }
        else:
            bad_tc = {
                "id": "call_bad",
                "type": "function",
                "function": {
                    "name": "stage_basket_trade",
                    "arguments": compact_json({"set": set_name, "total_usd": "0"}),
                },
            }
        pairs.append(
            {
                "prompt": msgs[:2],
                "chosen": [msgs[2]],
                "rejected": [{"role": "assistant", "content": "", "tool_calls": [bad_tc]}],
                "tools": tools_json,
            }
        )

    # 3. network_history_negation & multichain_ambiguous_ticker: chosen=find_token vs rejected=stage_manual_trade
    ft_rows = []
    for arch in ("network_history_negation", "multichain_ambiguous_ticker"):
        for row in by_arch.get(arch, []):
            tc = row["prompt"][2]["tool_calls"][0]
            if tc["function"]["name"] == "find_token":
                ft_rows.append(row)
    rng.shuffle(ft_rows)
    for row in ft_rows[:60]:
        msgs = [_clean_msg(m) for m in row["prompt"]]
        sym = json.loads(msgs[2]["tool_calls"][0]["function"]["arguments"]).get("query", "ETH")
        bad_tc = {
            "id": "call_bad",
            "type": "function",
            "function": {
                "name": "stage_manual_trade",
                "arguments": compact_json({"side": "buy", "token_symbol": sym, "network": "base", "amount": "50", "amount_unit": "usd"}),
            },
        }
        pairs.append(
            {
                "prompt": msgs[:2],
                "chosen": [msgs[2]],
                "rejected": [{"role": "assistant", "content": "", "tool_calls": [bad_tc]}],
                "tools": tools_json,
            }
        )

    return pairs


def build_general_chat_pairs(max_pairs: int = 120, seed: int = 42) -> list[dict[str, Any]]:
    """Sample clean plain-text preference pairs from Tulu-3 (toolless) so general chat stays sharp."""
    from datasets import load_dataset

    ds = load_dataset("allenai/llama-3.1-tulu-3-8b-preference-mixture", split="train")
    ds = ds.shuffle(seed=seed).select(range(min(max_pairs * 4, len(ds))))
    out: list[dict[str, Any]] = []
    for row in ds:
        chosen = row.get("chosen") or []
        rejected = row.get("rejected") or []
        if len(chosen) < 2 or len(rejected) < 2:
            continue
        if chosen[:-1] != rejected[:-1]:
            continue
        if chosen[-1].get("role") != "assistant" or rejected[-1].get("role") != "assistant":
            continue
        c_txt = (chosen[-1].get("content") or "").strip()
        r_txt = (rejected[-1].get("content") or "").strip()
        if not c_txt or not r_txt or c_txt == r_txt:
            continue
        if len(c_txt) > 2500 or len(r_txt) > 2500:
            continue
        prefix = [{"role": "system", "content": "You are a helpful, concise, and accurate assistant."}] + [
            {"role": m["role"], "content": m["content"].strip()}
            for m in chosen[:-1]
            if isinstance(m.get("content"), str) and m["content"].strip()
        ]
        if len(prefix) < 2 or prefix[-1]["role"] != "user":
            continue
        out.append(
            {
                "prompt": prefix,
                "chosen": [{"role": "assistant", "content": c_txt}],
                "rejected": [{"role": "assistant", "content": r_txt}],
                "tools": None,
            }
        )
        if len(out) >= max_pairs:
            break
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--onpolicy-dir", type=Path, required=True)
    parser.add_argument("--core-sft", type=Path, required=True)
    parser.add_argument("--hard-sft", type=Path, required=True)
    parser.add_argument("--stopping-pairs", type=int, default=420)
    parser.add_argument("--general-pairs", type=int, default=120)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    rng = random.Random(args.seed)

    onpolicy_train = _load_jsonl(args.onpolicy_dir / "train.jsonl")
    onpolicy_val = _load_jsonl(args.onpolicy_dir / "validation.jsonl")

    sft_rows = _load_jsonl(args.core_sft) + _load_jsonl(args.hard_sft)
    stopping = build_stopping_pairs(sft_rows, rng, max_pairs=args.stopping_pairs)
    core_anchors = build_core_anchor_pairs(sft_rows, rng)
    general = build_general_chat_pairs(max_pairs=args.general_pairs, seed=args.seed)

    rng.shuffle(stopping)
    rng.shuffle(core_anchors)
    rng.shuffle(general)

    stop_val = stopping[:40]
    stop_train = stopping[40:]
    anc_val = core_anchors[:20]
    anc_train = core_anchors[20:]
    gen_val = general[:15]
    gen_train = general[15:]

    all_train = onpolicy_train + stop_train + anc_train + gen_train
    all_val = onpolicy_val + stop_val + anc_val + gen_val
    rng.shuffle(all_train)
    rng.shuffle(all_val)

    def count_chosen_types(rows: list[dict[str, Any]]) -> dict[str, int]:
        c = Counter()
        for r in rows:
            is_tc = bool(r["chosen"][-1].get("tool_calls"))
            c["chosen_tool_call" if is_tc else "chosen_plain_text"] += 1
        return dict(c)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    train_jsonl = args.out_dir / "train.jsonl"
    val_jsonl = args.out_dir / "validation.jsonl"
    train_jsonl.write_text("\n".join(compact_json(r) for r in all_train) + "\n")
    val_jsonl.write_text("\n".join(compact_json(r) for r in all_val) + "\n")

    from datasets import load_dataset

    ds_dir = args.out_dir / "hf_dataset"
    ds = load_dataset("json", data_files={"train": str(train_jsonl), "validation": str(val_jsonl)})
    ds.save_to_disk(str(ds_dir))

    summary = {
        "train_total": len(all_train),
        "val_total": len(all_val),
        "train_breakdown": {
            "on_policy_hard_negatives": len(onpolicy_train),
            "post_tool_stopping_pairs": len(stop_train),
            "turn1_core_anchor_pairs": len(anc_train),
            "general_chat_pairs": len(gen_train),
        },
        "train_chosen_balance": count_chosen_types(all_train),
        "val_chosen_balance": count_chosen_types(all_val),
    }
    (args.out_dir / "balanced_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
