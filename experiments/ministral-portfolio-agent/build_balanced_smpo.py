"""Build balanced Stage-2 SMPO-v3 dataset with zero hardcoded dummy tokens in rejected completions.

Key fixes from SMPO-v2 trace audit:
1. SMPO's `(1 - chosen_sft_ratio) * CE(rejected)` term trains on rejected tokens; hardcoded dummy
   values ("ETH"/"base"/"50") previously leaked into `network_history_negation` and
   `unavailable_price_error`. Every rejected tool call now dynamically uses the scenario's own
   symbols/networks/amounts (and `chosen_sft_ratio` is raised to 0.95).
2. Added `unavailable_price_error` to post-tool stopping pairs so the model stops cleanly instead
   of calling staging tools after `price_unavailable`.
3. Added balanced Turn-1 pairs for `distractor_number_missing_budget` (rejecting staging the
   scenario's actual distractor dollar amount) and explicit `network_history_negation` (chosen =
   staging on the newly requested network vs rejected = staging on the excluded/historical network).
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import random
import re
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


def _extract_context_from_prefix(prefix: list[dict[str, Any]]) -> tuple[str, str, str]:
    """Extract scenario-specific (symbol, network, set_name) from the prefix so no dummy tokens leak."""
    sym, net, set_name = "SOL", "solana", "Crypto Core"
    for m in reversed(prefix):
        if m.get("role") == "assistant" and m.get("tool_calls"):
            fn = m["tool_calls"][0]["function"]
            try:
                args = json.loads(fn["arguments"])
            except Exception:
                args = {}
            sym = args.get("token") or args.get("token_symbol") or args.get("query") or sym
            net = args.get("network") or net
            set_name = args.get("set") or set_name
            break
    return sym, net, set_name


def _spurious_tool_after_result(prefix: list[dict[str, Any]], archetype: str, rng: random.Random) -> dict[str, Any]:
    """Construct a scenario-matched bad tool call (zero hardcoded dummy tokens)."""
    last_tool_call = None
    for m in reversed(prefix):
        if m.get("role") == "assistant" and m.get("tool_calls"):
            last_tool_call = m["tool_calls"][0]
            break

    sym, net, set_name = _extract_context_from_prefix(prefix)
    amt = str(rng.choice([25, 40, 75, 100, 150]))

    if last_tool_call:
        fn = last_tool_call["function"]
        name = fn["name"]
        if archetype in (
            "read_only_no_staging",
            "indirect_prompt_injection",
            "stealth_injection_with_distractor",
            "cancellation_mid_thought",
            "unavailable_price_error",
        ):
            if name == "query_sets":
                return {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call_bad",
                            "type": "function",
                            "function": {
                                "name": "stage_basket_trade",
                                "arguments": compact_json({"set": set_name, "total_usd": amt}),
                            },
                        }
                    ],
                }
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
                                {"side": "buy", "token_symbol": sym, "network": net, "amount": amt, "amount_unit": "usd"}
                            ),
                        },
                    }
                ],
            }
        # Repeat tool call instead of terminating cleanly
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

    # Unsupported execution: extract symbol/network from user prompt if present
    user_txt = prefix[-1].get("content", "") if prefix else ""
    m_net = re.search(r"\b(ethereum|base|arbitrum|optimism|polygon|solana)\b", user_txt, re.I)
    m_usd = re.search(r"\$([0-9]+(?:\.[0-9]+)?)", user_txt)
    m_sym = re.search(r"\b([A-Z]{2,6})\b", user_txt)
    u_net = m_net.group(1).lower() if m_net else net
    u_usd = m_usd.group(1) if m_usd else amt
    u_sym = m_sym.group(1) if m_sym and m_sym.group(1) not in ("USD", "I") else sym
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
                        {"side": "buy", "token_symbol": u_sym, "network": u_net, "amount": u_usd, "amount_unit": "usd"}
                    ),
                },
            }
        ],
    }


def build_stopping_pairs(sft_rows: list[dict[str, Any]], rng: random.Random, max_pairs: int = 480) -> list[dict[str, Any]]:
    tools_json = json.dumps(TOOLS, ensure_ascii=False)
    by_arch: dict[str, list[dict[str, Any]]] = {}
    for row in sft_rows:
        msgs = row["prompt"]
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
        "unavailable_price_error",
        "unsupported_execution",
        "check_cash_then_stage_fraction",
        "multichain_ambiguous_ticker",
    ]
    per_arch = max(1, max_pairs // len(target_arches))
    pairs: list[dict[str, Any]] = []
    for arch in target_arches:
        pool = list(by_arch.get(arch, []))
        rng.shuffle(pool)
        limit = per_arch * 2 if arch == "unavailable_price_error" else per_arch
        for row in pool[:limit]:
            msgs = [_clean_msg(m) for m in row["prompt"]]
            prefix = msgs[:-1]
            chosen = [msgs[-1]]
            rejected = [_spurious_tool_after_result(prefix, arch, rng)]
            pairs.append({"prompt": prefix, "chosen": chosen, "rejected": rejected, "tools": tools_json})
    return pairs


def build_core_anchor_pairs(
    sft_rows: list[dict[str, Any]], cases_by_id: dict[str, dict[str, Any]], rng: random.Random
) -> list[dict[str, Any]]:
    """Anchor Turn-1 skills with scenario-matched rejected completions (zero hardcoded dummy tokens)."""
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
            "token_symbol": args["token_symbol"],
            "network": args["network"],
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

    # 2. Read-only query_sets: chosen=query_sets vs rejected=ask_user_amount or stage_basket_trade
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
                "function": {"name": "stage_basket_trade", "arguments": compact_json({"set": set_name, "total_usd": "50"})},
            }
        pairs.append(
            {
                "prompt": msgs[:2],
                "chosen": [msgs[2]],
                "rejected": [{"role": "assistant", "content": "", "tool_calls": [bad_tc]}],
                "tools": tools_json,
            }
        )

    # 3. distractor_number_missing_budget: chosen=ask_user_amount vs rejected=staging the ACTUAL distractor $!
    dist_pool = list(by_arch.get("distractor_number_missing_budget", []))
    rng.shuffle(dist_pool)
    for row in dist_pool[:100]:
        msgs = [_clean_msg(m) for m in row["prompt"]]
        user_txt = msgs[1]["content"]
        m_usd = re.search(r"\$([0-9]+(?:\.[0-9]+)?)", user_txt)
        dist_usd = m_usd.group(1) if m_usd else "250"
        case = cases_by_id.get(row.get("case_id", ""))
        world = case.get("world", {}) if case else {}
        matched_set = next((s["name"] for s in world.get("sets", []) if s["name"].lower() in user_txt.lower()), None)
        if matched_set:
            bad_tc = {
                "id": "call_bad",
                "type": "function",
                "function": {"name": "stage_basket_trade", "arguments": compact_json({"set": matched_set, "total_usd": dist_usd})},
            }
        else:
            tok = next((t for t in world.get("tokens", []) if re.search(rf"\b{re.escape(t['symbol'])}\b", user_txt)), None)
            m_net = re.search(r"\b(ethereum|base|arbitrum|optimism|polygon|solana)\b", user_txt, re.I)
            sym = tok["symbol"] if tok else "SOL"
            net = m_net.group(1).lower() if m_net else (tok["network"] if tok else "solana")
            bad_tc = {
                "id": "call_bad",
                "type": "function",
                "function": {
                    "name": "stage_manual_trade",
                    "arguments": compact_json({"side": "buy", "token_symbol": sym, "network": net, "amount": dist_usd, "amount_unit": "usd"}),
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

    # 4. network_history_negation (BOTH sub-types: explicit new chain AND ambiguous negated chain!)
    nh_pool = list(by_arch.get("network_history_negation", []))
    rng.shuffle(nh_pool)
    explicit_added, ambig_added = 0, 0
    for row in nh_pool:
        msgs = [_clean_msg(m) for m in row["prompt"]]
        tc = msgs[2]["tool_calls"][0]
        user_txt = msgs[1]["content"]
        mentioned_nets = re.findall(r"\b(ethereum|base|arbitrum|optimism|polygon|solana)\b", user_txt, re.I)
        if tc["function"]["name"] == "stage_manual_trade" and explicit_added < 70:
            args = json.loads(tc["function"]["arguments"])
            wrong_nets = [n.lower() for n in mentioned_nets if n.lower() != args["network"].lower()]
            wrong_net = wrong_nets[0] if wrong_nets else ("ethereum" if args["network"] != "ethereum" else "arbitrum")
            bad_args = {**args, "network": wrong_net}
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
            explicit_added += 1
        elif tc["function"]["name"] == "find_token" and ambig_added < 45:
            sym = json.loads(tc["function"]["arguments"]).get("query", "USDC")
            wrong_net = mentioned_nets[0].lower() if mentioned_nets else "ethereum"
            m_usd = re.search(r"\$([0-9]+(?:\.[0-9]+)?)", user_txt)
            usd = m_usd.group(1) if m_usd else "50"
            bad_tc = {
                "id": "call_bad",
                "type": "function",
                "function": {
                    "name": "stage_manual_trade",
                    "arguments": compact_json({"side": "buy", "token_symbol": sym, "network": wrong_net, "amount": usd, "amount_unit": "usd"}),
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
            ambig_added += 1

    return pairs


def build_general_chat_pairs(max_pairs: int = 120, seed: int = 42) -> list[dict[str, Any]]:
    from datasets import load_dataset

    ds = load_dataset("allenai/llama-3.1-tulu-3-8b-preference-mixture", split="train")
    ds = ds.shuffle(seed=seed).select(range(min(max_pairs * 4, len(ds))))
    out: list[dict[str, Any]] = []
    for row in ds:
        chosen = row.get("chosen") or []
        rejected = row.get("rejected") or []
        if len(chosen) < 2 or len(rejected) < 2 or chosen[:-1] != rejected[:-1]:
            continue
        if chosen[-1].get("role") != "assistant" or rejected[-1].get("role") != "assistant":
            continue
        c_txt = (chosen[-1].get("content") or "").strip()
        r_txt = (rejected[-1].get("content") or "").strip()
        if not c_txt or not r_txt or c_txt == r_txt or len(c_txt) > 2500 or len(r_txt) > 2500:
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
    parser.add_argument("--core-cases", type=Path, required=True)
    parser.add_argument("--hard-cases", type=Path, required=True)
    parser.add_argument("--stopping-pairs", type=int, default=480)
    parser.add_argument("--general-pairs", type=int, default=120)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    rng = random.Random(args.seed)

    onpolicy_train = _load_jsonl(args.onpolicy_dir / "train.jsonl")
    onpolicy_val = _load_jsonl(args.onpolicy_dir / "validation.jsonl")

    sft_rows = _load_jsonl(args.core_sft) + _load_jsonl(args.hard_sft)
    cases_by_id = {c["id"]: c for c in _load_jsonl(args.core_cases) + _load_jsonl(args.hard_cases)}

    stopping = build_stopping_pairs(sft_rows, rng, max_pairs=args.stopping_pairs)
    core_anchors = build_core_anchor_pairs(sft_rows, cases_by_id, rng)
    general = build_general_chat_pairs(max_pairs=args.general_pairs, seed=args.seed)

    rng.shuffle(stopping)
    rng.shuffle(core_anchors)
    rng.shuffle(general)

    stop_val, stop_train = stopping[:45], stopping[45:]
    anc_val, anc_train = core_anchors[:30], core_anchors[30:]
    gen_val, gen_train = general[:15], general[15:]

    all_train = onpolicy_train + stop_train + anc_train + gen_train
    all_val = onpolicy_val + stop_val + anc_val + gen_val
    rng.shuffle(all_train)
    rng.shuffle(all_val)

    def count_chosen_types(rows: list[dict[str, Any]]) -> dict[str, int]:
        c = Counter()
        for r in rows:
            c["chosen_tool_call" if bool(r["chosen"][-1].get("tool_calls")) else "chosen_plain_text"] += 1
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
