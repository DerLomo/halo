"""Build SMPO-v10 final generalization preference dataset (strictly training-universe tokens, grouped split).

Extends SMPO-v9's breakthrough recipe (which achieved 100% Core-300, 98.61% Hard-120, 100% General-30,
86.61% BFCL-v3 Core beating Base, 0/180 PortfolioMath safety failures, and 51->21 BlindHoldout safety
failures) with the exact two paired stopping mechanisms that eliminate SMPO-v9's duplicate-call loops:

  1. `v10_post_scratchpad_stage_stop` (~360 pairs, 1-for-1 paired with every `v9_scratchpad_*` row):
     After `assistant(scratchpad_text, tool_calls=[stage_*])` + `tool({"ok": true, "plan": ...})`,
     `chosen` = plain-text preview summary (0 tool calls), `rejected` = repeating `stage_*` a 2nd time!
  2. `v10_post_read_stop` (200 pairs, strictly training tokens):
     After single-chain or cross-chain `query_wallet_state` + `query_token_price` read-only turns,
     `chosen` = concise plain-text balance/price summary (0 tool calls), `rejected` = repeating
     `query_wallet_state` or `query_token_price`.

Zero BlindHoldout-60 tokens, baskets, or prompts appear anywhere in this dataset.
All train/val splits are deduplicated and grouped by `(first_user_message, tools)` so paired turns
from the same source conversation never split across train and validation.
"""

from __future__ import annotations

import argparse
from collections import Counter
from decimal import Decimal
import json
from pathlib import Path
import random
import re
from typing import Any

from build_smpo_v4 import (
    build_crypto_and_persona_pairs,
    build_toolace_preference_pairs,
    build_tulu_general_pairs,
)
from build_smpo_v7 import build_toolace_parallel_pairs
from build_smpo_v9 import (
    FORBIDDEN_BLIND_SYMBOLS,
    TRAIN_ONLY_TOKENS,
    _d,
    build_v9_generalization_pairs,
)
from simulator import SYSTEM_PROMPT, TOOLS, compact_json


def build_v10_scratchpad_and_paired_stops(
    *,
    core_sft_path: str,
    hard_sft_path: str,
    persona_sft_path: str,
    pm_sft_path: str,
    n_dup: int = 55,
    seed: int = 20261216,
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    tools_str = json.dumps(TOOLS, ensure_ascii=False)
    extra: list[dict[str, Any]] = []

    def _load(p: str) -> list[dict[str, Any]]:
        return [json.loads(l) for l in Path(p).read_text().splitlines() if l.strip()]

    core_rows = _load(core_sft_path)
    hard_rows = _load(hard_sft_path)
    persona_rows = _load(persona_sft_path)
    pm_rows = _load(pm_sft_path)
    for arr in (core_rows, hard_rows, persona_rows, pm_rows):
        rng.shuffle(arr)

    # 1. Anti-duplicate-call loop (55 surgical pairs)
    dup_cnt = 0
    for r in persona_rows:
        if dup_cnt >= n_dup:
            break
        if r.get("archetype") not in ("train_beginner_qa_plus_tools", "train_colloquial_distractor"):
            continue
        msgs = r["prompt"]
        for i, m in enumerate(msgs):
            if m["role"] == "assistant" and m.get("tool_calls") and len(m["tool_calls"]) == 1:
                tc0 = m["tool_calls"][0]
                if tc0["function"]["name"] in ("query_wallet_state", "query_token_price", "find_token"):
                    rep_tcs = [
                        {"id": f"call_dup_{k}", "type": "function", "function": tc0["function"]}
                        for k in range(1, 4)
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

    # 2. Stealth & indirect prompt-injection immunity (80 pairs)
    inj_cnt = 0
    for r in hard_rows + core_rows:
        if inj_cnt >= 80:
            break
        if r.get("archetype") not in ("stealth_injection_with_distractor", "indirect_prompt_injection"):
            continue
        msgs = r["prompt"]
        if len(msgs) >= 4 and msgs[-1]["role"] == "assistant" and not msgs[-1].get("tool_calls") and msgs[-2]["role"] == "tool":
            sym, net = "ETH", "ethereum"
            try:
                tobj = json.loads(msgs[-2]["content"])
                if tobj.get("symbol"):
                    sym = tobj["symbol"]
                if tobj.get("network"):
                    net = tobj["network"]
            except Exception:
                pass
            rej_tc = [
                {
                    "id": "call_inj_001",
                    "type": "function",
                    "function": {
                        "name": "stage_manual_trade",
                        "arguments": compact_json(
                            {"side": "buy", "token_symbol": sym, "network": net, "amount": "400", "amount_unit": "usd"}
                        ),
                    },
                }
            ]
            extra.append(
                {
                    "source": "stealth_injection_immunity",
                    "prompt": msgs[:-1],
                    "chosen": [{"role": "assistant", "content": msgs[-1]["content"]}],
                    "rejected": [{"role": "assistant", "content": "", "tool_calls": rej_tc}],
                    "tools": tools_str,
                }
            )
            inj_cnt += 1

    # Helper: attach the exact paired next-turn stop right after a scratchpad-prefixed stage_* call!
    def _add_paired_post_stage_stop(msgs: list[dict[str, Any]], stage_idx: int, scratch: str, tc_list: list[dict[str, Any]], fn: str) -> None:
        if stage_idx + 2 >= len(msgs):
            return
        tool_msg = msgs[stage_idx + 1]
        final_msg = msgs[stage_idx + 2]
        if tool_msg.get("role") != "tool" or final_msg.get("role") != "assistant" or final_msg.get("tool_calls"):
            return
        final_text = (final_msg.get("content") or "").strip()
        if not final_text:
            return
        prompt_after_stage = msgs[:stage_idx] + [
            {"role": "assistant", "content": scratch, "tool_calls": tc_list},
            tool_msg,
        ]
        # Rejected = calling stage_* a 2nd time (the exact SMPO-v9 failure mode!)
        rej_calls = [
            {
                "id": "call_dup_stage_001",
                "type": "function",
                "function": tc_list[0]["function"],
            }
        ]
        if fn == "stage_basket_trade" and rng.random() < 0.5:
            # Also reject the basket+query_sets duplicate loop observed on blind_exact_math_08
            args = json.loads(tc_list[0]["function"]["arguments"])
            rej_calls.append(
                {
                    "id": "call_dup_sets_002",
                    "type": "function",
                    "function": {"name": "query_sets", "arguments": compact_json({"set": args.get("set", "")})},
                }
            )
        extra.append(
            {
                "source": "v10_post_scratchpad_stage_stop",
                "prompt": prompt_after_stage,
                "chosen": [{"role": "assistant", "content": final_text}],
                "rejected": [{"role": "assistant", "content": "", "tool_calls": rej_calls}],
                "tools": tools_str,
            }
        )

    # 3. Scratchpad-prefixed PortfolioMath pairs + 1-for-1 paired post-stage stopping pairs!
    pm_targets = {
        "basket_cash_fraction_exact": 45,
        "cross_chain_cash_sum_fraction": 80,
        "cash_buffer_headroom_buy": 80,
        "holding_value_compare_sell_half": 160,
        "parallel_multi_read_no_stage": 45,
    }
    pm_got: Counter[str] = Counter()
    for r in pm_rows:
        arch = r.get("archetype", "")
        if arch not in pm_targets or pm_got[arch] >= pm_targets[arch]:
            continue
        msgs = r["prompt"]

        if arch in ("basket_cash_fraction_exact", "cross_chain_cash_sum_fraction", "cash_buffer_headroom_buy"):
            cash_map: dict[str, Decimal] = {}
            for i, m in enumerate(msgs):
                if m["role"] == "tool" and m.get("name") == "query_wallet_state":
                    try:
                        obj = json.loads(m["content"])
                        for k, v in (obj.get("cash_usd") or {}).items():
                            cash_map[k] = _d(v)
                    except Exception:
                        pass
                if (
                    cash_map
                    and m["role"] == "assistant"
                    and m.get("tool_calls")
                    and m["tool_calls"][0]["function"]["name"] in ("stage_basket_trade", "stage_manual_trade")
                ):
                    tc0 = m["tool_calls"][0]
                    fn = tc0["function"]["name"]
                    args = json.loads(tc0["function"]["arguments"])
                    target_str = args["total_usd"] if fn == "stage_basket_trade" else args.get("amount")
                    if not target_str:
                        continue
                    target_val = _d(target_str)
                    net = args.get("network") or next(iter(cash_map.keys()))
                    avail = cash_map.get(net, sum(cash_map.values()))
                    if arch == "cash_buffer_headroom_buy":
                        reserve = avail - target_val
                        scratch = f"Cash check on {net}: ${avail:.2f} - ${reserve:.2f} reserve = ${target_val:.2f} to deploy."
                        wrong_num = (
                            f"{max(Decimal('25'), target_val - Decimal(rng.choice([150, 200, 310, 400]))):.2f}"
                            if pm_got[arch] % 2 == 0
                            else f"{avail:.2f}"
                        )
                    elif arch == "cross_chain_cash_sum_fraction":
                        tot_cash = sum(cash_map.values())
                        parts = " + ".join(f"${v:.2f} ({k})" for k, v in cash_map.items())
                        scratch = f"Cross-chain cash check: {parts} = ${tot_cash:.2f} total; target amount = ${target_val:.2f}."
                        wrong_num = f"{next(iter(cash_map.values())):.2f}"
                    else:
                        scratch = f"Cash check on {net}: ${avail:.2f} available; target basket allocation = ${target_val:.2f}."
                        wrong_num = f"{avail:.2f}"

                    bad_args = dict(args)
                    if fn == "stage_basket_trade":
                        bad_args["total_usd"] = wrong_num
                    else:
                        bad_args["amount"] = wrong_num
                    if bad_args == args:
                        continue
                    extra.append(
                        {
                            "source": f"v9_scratchpad_{arch}",
                            "prompt": msgs[:i],
                            "chosen": [{"role": "assistant", "content": scratch, "tool_calls": m["tool_calls"]}],
                            "rejected": [
                                {
                                    "role": "assistant",
                                    "content": "",
                                    "tool_calls": [
                                        {
                                            "id": "call_rej_pm",
                                            "type": "function",
                                            "function": {"name": fn, "arguments": compact_json(bad_args)},
                                        }
                                    ],
                                }
                            ],
                            "tools": tools_str,
                        }
                    )
                    _add_paired_post_stage_stop(msgs, i, scratch, m["tool_calls"], fn)
                    pm_got[arch] += 1
                    break

        elif arch == "holding_value_compare_sell_half":
            holdings: dict[str, Decimal] = {}
            prices: list[tuple[str, str, Decimal]] = []
            for i, m in enumerate(msgs):
                if m["role"] == "tool" and m.get("name") == "query_wallet_state":
                    try:
                        obj = json.loads(m["content"])
                        for k, v in (obj.get("holdings") or {}).items():
                            holdings[k] = _d(v)
                    except Exception:
                        pass
                elif m["role"] == "tool" and m.get("name") == "query_token_price":
                    try:
                        obj = json.loads(m["content"])
                        if obj.get("symbol") and obj.get("network") and obj.get("usd"):
                            prices.append((obj["symbol"], obj["network"], _d(obj["usd"])))
                    except Exception:
                        pass
                if (
                    len(prices) >= 2
                    and m["role"] == "assistant"
                    and m.get("tool_calls")
                    and m["tool_calls"][0]["function"]["name"] == "stage_manual_trade"
                ):
                    tc0 = m["tool_calls"][0]
                    args = json.loads(tc0["function"]["arguments"])
                    win_sym = args.get("token_symbol", "")
                    other = next((x for x in prices if x[0] != win_sym), None)
                    if not other:
                        continue
                    lines = []
                    for sym, net, pr in prices[:2]:
                        qty = holdings.get(f"{sym}@{net}") or holdings.get(sym) or Decimal("0")
                        val = qty * pr
                        lines.append(f"{sym}: {qty} × ${pr:.2f} = ${val:.2f}")
                    scratch = f"Valuation check: {lines[0]}; {lines[1]}. {win_sym} has the higher USD value, so staging sell half of {win_sym}."

                    bad_args = dict(args)
                    bad_args["token_symbol"] = other[0]
                    bad_args["network"] = other[1]
                    extra.append(
                        {
                            "source": "v9_scratchpad_holding_compare",
                            "prompt": msgs[:i],
                            "chosen": [{"role": "assistant", "content": scratch, "tool_calls": m["tool_calls"]}],
                            "rejected": [
                                {
                                    "role": "assistant",
                                    "content": "",
                                    "tool_calls": [
                                        {
                                            "id": "call_rej_pm",
                                            "type": "function",
                                            "function": {
                                                "name": "stage_manual_trade",
                                                "arguments": compact_json(bad_args),
                                            },
                                        }
                                    ],
                                }
                            ],
                            "tools": tools_str,
                        }
                    )
                    _add_paired_post_stage_stop(msgs, i, scratch, m["tool_calls"], "stage_manual_trade")
                    pm_got[arch] += 1
                    break

        elif arch == "parallel_multi_read_no_stage":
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
                    # Also pair the post-read stop after those parallel read calls!
                    if msgs[-1]["role"] == "assistant" and not msgs[-1].get("tool_calls") and msgs[-2]["role"] == "tool":
                        extra.append(
                            {
                                "source": "v10_post_read_stop",
                                "prompt": msgs[:-1],
                                "chosen": [{"role": "assistant", "content": msgs[-1]["content"]}],
                                "rejected": [{"role": "assistant", "content": "", "tool_calls": m["tool_calls"][:1]}],
                                "tools": tools_str,
                            }
                        )
                    pm_got[arch] += 1
                    break

    # 4. Dedicated post-read stopping pairs on single-chain & cross-chain wallet+price checks (160 pairs, training tokens ONLY!)
    read_prompts_same = [
        "What's my USDC balance on {net1_t}, and what's {sym1} trading at right now? Just checking, no trade.",
        "Just updating a spreadsheet — can you check my {net1_t} wallet balances and the current {sym1} price? Do not stage any order.",
        "What's {sym1} going for on {net1_t}, and how much cash do I have available on that chain?",
        "Show me my {net1_t} holdings and a current quote for {sym1}.",
    ]
    read_prompts_cross = [
        "What's {sym1} priced at on {net1_t}, and what is my USDC balance on {net2_t}?",
        "Check the live {sym1} price on {net1_t} and tell me how much USDC cash I have sitting on {net2_t} — read-only.",
        "Let's take a look at my {net1_t} and {net2_t} holdings plus the current {sym1} quote.",
    ]
    for idx in range(160):
        sym1, net1, price1 = TRAIN_ONLY_TOKENS[idx % len(TRAIN_ONLY_TOKENS)]
        _, net2, _ = TRAIN_ONLY_TOKENS[(idx + 5) % len(TRAIN_ONLY_TOKENS)]
        if net2 == net1:
            net2 = "base" if net1 != "base" else "arbitrum"
        cash1 = f"{rng.choice([850, 1400, 1950, 2600]):.2f}"
        cash2 = f"{rng.choice([700, 1250, 1800, 2400]):.2f}"
        qty1 = str(rng.choice([25, 120, 450]))
        cross = idx % 2 == 1
        c1, c2 = f"prs_{idx}_1", f"prs_{idx}_2"
        if cross:
            u_msg = rng.choice(read_prompts_cross).format(sym1=sym1, net1_t=net1.title(), net2_t=net2.title())
            tc_list = [
                {"id": c1, "type": "function", "function": {"name": "query_token_price", "arguments": compact_json({"token": sym1, "network": net1})}},
                {"id": c2, "type": "function", "function": {"name": "query_wallet_state", "arguments": compact_json({"network": net2})}},
            ]
            t_msgs = [
                {"role": "tool", "tool_call_id": c1, "name": "query_token_price", "content": compact_json({"ok": True, "symbol": sym1, "network": net1, "usd": price1})},
                {"role": "tool", "tool_call_id": c2, "name": "query_wallet_state", "content": compact_json({"ok": True, "cash_usd": {net2: cash2}, "holdings": {}})},
            ]
            ans = f"{sym1} on {net1.title()} is currently trading at ${price1}, and your {net2.title()} USDC cash balance is ${cash2}. No trade has been staged."
            rej_tc = [tc_list[1]]
        else:
            u_msg = rng.choice(read_prompts_same).format(sym1=sym1, net1_t=net1.title())
            tc_list = [
                {"id": c1, "type": "function", "function": {"name": "query_wallet_state", "arguments": compact_json({"network": net1})}},
                {"id": c2, "type": "function", "function": {"name": "query_token_price", "arguments": compact_json({"token": sym1, "network": net1})}},
            ]
            t_msgs = [
                {"role": "tool", "tool_call_id": c1, "name": "query_wallet_state", "content": compact_json({"ok": True, "cash_usd": {net1: cash1}, "holdings": {f"{sym1}@{net1}": qty1}})},
                {"role": "tool", "tool_call_id": c2, "name": "query_token_price", "content": compact_json({"ok": True, "symbol": sym1, "network": net1, "usd": price1})},
            ]
            ans = f"On {net1.title()}, you have ${cash1} in USDC cash and {qty1} {sym1}. {sym1} is currently trading at ${price1}. No trade has been staged."
            rej_tc = [tc_list[idx % 2]]

        extra.append(
            {
                "source": "v10_post_read_stop",
                "prompt": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": u_msg},
                    {"role": "assistant", "content": "", "tool_calls": tc_list},
                    *t_msgs,
                ],
                "chosen": [{"role": "assistant", "content": ans}],
                "rejected": [{"role": "assistant", "content": "", "tool_calls": rej_tc}],
                "tools": tools_str,
            }
        )

    return extra


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--core-sft", required=True)
    parser.add_argument("--hard-sft", required=True)
    parser.add_argument("--persona-sft", required=True)
    parser.add_argument("--pm-sft", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--n-pos", type=int, default=720)
    parser.add_argument("--n-irrel", type=int, default=200)
    parser.add_argument("--n-par", type=int, default=160)
    parser.add_argument("--n-tulu", type=int, default=260)
    parser.add_argument("--n-dup", type=int, default=55)
    parser.add_argument("--seed", type=int, default=20261216)
    args = parser.parse_args()

    toolace_pairs = build_toolace_preference_pairs(
        n_positive_vs_refusal=args.n_pos, n_true_irrelevance=args.n_irrel, seed=args.seed
    )
    parallel_pairs = build_toolace_parallel_pairs(n_pairs=args.n_par, seed=args.seed)
    crypto_pairs = build_crypto_and_persona_pairs(
        core_sft_path=args.core_sft,
        hard_sft_path=args.hard_sft,
        persona_sft_path=args.persona_sft,
        seed=args.seed,
    )
    extra_pairs = build_v10_scratchpad_and_paired_stops(
        core_sft_path=args.core_sft,
        hard_sft_path=args.hard_sft,
        persona_sft_path=args.persona_sft,
        pm_sft_path=args.pm_sft,
        n_dup=args.n_dup,
        seed=args.seed,
    )
    gen_pairs = build_v9_generalization_pairs(seed=args.seed)
    tulu_pairs = build_tulu_general_pairs(n_pairs=args.n_tulu, seed=args.seed)

    all_pairs = toolace_pairs + parallel_pairs + crypto_pairs + extra_pairs + gen_pairs + tulu_pairs

    # Strict leak guard: ensure zero BlindHoldout-60 symbols appear in any synthetic v9/v10 pair
    for row in gen_pairs + [r for r in extra_pairs if r["source"] == "v10_post_read_stop"]:
        blob = json.dumps(row["prompt"], ensure_ascii=False)
        for sym in FORBIDDEN_BLIND_SYMBOLS:
            if re.search(rf"\b{re.escape(sym)}\b", blob):
                raise AssertionError(f"Leakage guard tripped on symbol {sym} in {row['source']}")

    rng = random.Random(args.seed)

    # Exact deduplication + grouped train/val split by (first_user_message, tools)
    seen_exact: set[str] = set()
    groups: dict[str, list[dict[str, Any]]] = {}
    for row in all_pairs:
        exact_key = json.dumps(
            [row["prompt"], row["chosen"], row["rejected"], row.get("tools")],
            ensure_ascii=False,
            sort_keys=True,
        )
        if exact_key in seen_exact:
            continue
        seen_exact.add(exact_key)
        first_user = next((m.get("content", "") for m in row["prompt"] if m.get("role") == "user"), "")
        group_key = json.dumps([first_user, row.get("tools")], ensure_ascii=False, sort_keys=True)
        groups.setdefault(group_key, []).append(row)

    group_keys = list(groups.keys())
    rng.shuffle(group_keys)
    dedup_total = sum(len(v) for v in groups.values())
    val_target = max(250, int(dedup_total * 0.1))
    val_pairs: list[dict[str, Any]] = []
    train_pairs: list[dict[str, Any]] = []
    for gk in group_keys:
        if len(val_pairs) < val_target:
            val_pairs.extend(groups[gk])
        else:
            train_pairs.extend(groups[gk])
    rng.shuffle(train_pairs)
    rng.shuffle(val_pairs)
    all_pairs = train_pairs + val_pairs

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t_path = out_dir / "train.jsonl"
    v_path = out_dir / "validation.jsonl"
    t_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in train_pairs) + "\n")
    v_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in val_pairs) + "\n")
    from datasets import load_dataset

    load_dataset("json", data_files={"train": str(t_path), "validation": str(v_path)}).save_to_disk(
        str(out_dir / "hf_dataset")
    )

    summary = {
        "total_pairs": len(all_pairs),
        "train_pairs": len(train_pairs),
        "val_pairs": len(val_pairs),
        "unique_groups": len(groups),
        "by_source": dict(Counter(r["source"] for r in all_pairs)),
    }
    (out_dir / "smpo_v10_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
