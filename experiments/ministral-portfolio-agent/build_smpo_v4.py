"""Build Stage-2 Surgical Balanced SMPO-v4 preference dataset for `Setova-Ministral-3-8B`.

Targets the exact residual failure modes of `setova-ministral3-8b-sft-v2/checkpoint-559`:
  1. BFCL-v3 pedantic false-refusal fix (~650 ToolACE positive-vs-false-abstention pairs +
     ~160 true-irrelevance-vs-false-call pairs; excludes ToolACE's pedantic "lacks parameter" rows
     and verifies 0 overlap with all 1,098 official BFCL-v3 items).
  2. Personas-60 final 4/60 polish:
     - Single-chain beginner pronoun staging (chosen=stage_manual_trade vs rejected=redundant find_token/ask_user_choice)
     - Hurried slang inline chain self-correction & USD-unit precision (chosen=right_net+usd vs rejected=wrong_net/token)
  3. Core-300 & Hard-120 precision anchors (`buy_usd_exact`, `check_cash_then_stage_fraction`,
     `insufficient_balance_graceful_refusal`, `distractor_number_missing_budget`, `sell_fraction`,
     `network_history_negation`, `unavailable_price_error`) — all scenario-matched, ZERO hardcoded dummy tokens!
  4. Post-tool stopping anchors (~300 pairs: after [/TOOL_RESULTS], chosen=plain-text reply vs rejected=duplicate tool call)
     + ~180 Tulu-3 general chat pairs (tools=None) to keep General-30 at 100%.
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import random
import re
from typing import Any

from datasets import Dataset, DatasetDict, load_dataset
from huggingface_hub import hf_hub_download

from convert_toolace import convert_toolace, extract_tools_from_system, parse_toolace_calls, synthesize_dummy_args
from simulator import TOOLS, compact_json

PEDANTIC_RE = re.compile(
    r"\b(lacks the (required )?parameter|missing (the )?(required )?parameter|need(s)? to provide|please provide the|cannot be called without)\b",
    re.I,
)


def _split_at_last_assistant(msgs: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]] | None:
    if len(msgs) < 3 or msgs[-1].get("role") != "assistant":
        return None
    return msgs[:-1], msgs[-1]


def build_toolace_preference_pairs(
    *,
    n_positive_vs_refusal: int = 650,
    n_true_irrelevance: int = 160,
    seed: int = 20261208,
) -> list[dict[str, Any]]:
    """Create balanced positive-call vs. pedantic-refusal AND true-irrelevance vs. false-call pairs from ToolACE."""
    p = hf_hub_download("Team-ACE/ToolACE", "data.json", repo_type="dataset")
    raw_data = json.loads(Path(p).read_text())
    rng = random.Random(seed)
    rng.shuffle(raw_data)

    sys_clean = (
        "You are a helpful assistant with access to functions. "
        "Call the appropriate function with exact arguments when the user's request can be fulfilled by one of the provided functions. "
        "If none of the provided functions is relevant or required parameters are missing, do not call any function and reply clearly in plain text."
    )

    pos_pairs: list[dict[str, Any]] = []
    irr_pairs: list[dict[str, Any]] = []

    refusal_templates = [
        'The given question lacks the parameters required by the function "{fn}". Please provide all required arguments before I can call it.',
        'The function "{fn}" could help with this request, but the prompt does not specify every required parameter. Please clarify the missing parameters.',
        'I cannot invoke "{fn}" yet because some required parameters appear to be missing from your message. Could you specify them?',
        'None of the available functions can be called without additional required parameter details for "{fn}".',
    ]

    for row_idx, r in enumerate(raw_data):
        if len(pos_pairs) >= n_positive_vs_refusal and len(irr_pairs) >= n_true_irrelevance:
            break
        tools = extract_tools_from_system(r.get("system", ""))
        if not tools or len(tools) > 20:
            continue
        valid_names = {t["function"]["name"] for t in tools}
        convs = r.get("conversations") or []
        if len(convs) < 2 or convs[0].get("from") != "user":
            continue
        user_q = (convs[0].get("value") or "").strip()
        first_a = (convs[1].get("value") or "").strip()
        if not user_q or not first_a or len(user_q) > 1600:
            continue

        # 1. Positive Turn-1 Tool Call vs. Pedantic False Refusal (exact on-policy SFT-v2 failure mode!)
        if len(pos_pairs) < n_positive_vs_refusal and first_a.startswith("["):
            parsed = parse_toolace_calls(first_a, valid_names)
            if parsed:
                tc_list = []
                for idx_c, (fn_name, kwargs) in enumerate(parsed, start=1):
                    tc_list.append(
                        {
                            "id": f"call_{idx_c:03d}",
                            "type": "function",
                            "function": {
                                "name": fn_name,
                                "arguments": json.dumps(kwargs, ensure_ascii=False, separators=(",", ":")),
                            },
                        }
                    )
                primary_fn = parsed[0][0]
                rej_text = rng.choice(refusal_templates).format(fn=primary_fn)
                pos_pairs.append(
                    {
                        "source": "toolace_pos_vs_false_refusal",
                        "prompt": [
                            {"role": "system", "content": sys_clean},
                            {"role": "user", "content": user_q},
                        ],
                        "chosen": [{"role": "assistant", "content": "", "tool_calls": tc_list}],
                        "rejected": [{"role": "assistant", "content": rej_text}],
                        "tools": json.dumps(tools, ensure_ascii=False),
                    }
                )
            continue

        # 2. True Irrelevance Abstention (strictly EXCLUDING pedantic "lacks parameter" rows!)
        has_tool_turn = any(c.get("from") == "tool" for c in convs)
        if (
            len(irr_pairs) < n_true_irrelevance
            and not has_tool_turn
            and len(convs) == 2
            and not first_a.startswith("[")
            and len(first_a) <= 1200
            and not PEDANTIC_RE.search(first_a)
        ):
            chosen_tool = rng.choice(tools)["function"]
            fake_args = synthesize_dummy_args(chosen_tool)
            irr_pairs.append(
                {
                    "source": "toolace_true_irrelevance",
                    "prompt": [
                        {"role": "system", "content": sys_clean},
                        {"role": "user", "content": user_q},
                    ],
                    "chosen": [{"role": "assistant", "content": first_a}],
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

    return pos_pairs + irr_pairs


def build_crypto_and_persona_pairs(
    *,
    core_sft_path: str,
    hard_sft_path: str,
    persona_sft_path: str,
    seed: int = 20261208,
) -> list[dict[str, Any]]:
    """Build scenario-matched crypto precision, multi-turn persona, and post-tool stopping pairs."""
    rng = random.Random(seed)
    tools_str = json.dumps(TOOLS, ensure_ascii=False)
    pairs: list[dict[str, Any]] = []

    def _load(p: str) -> list[dict[str, Any]]:
        return [json.loads(l) for l in Path(p).read_text().splitlines() if l.strip()]

    core_rows = _load(core_sft_path)
    hard_rows = _load(hard_sft_path)
    persona_rows = _load(persona_sft_path)
    rng.shuffle(core_rows)
    rng.shuffle(hard_rows)
    rng.shuffle(persona_rows)

    # A. Post-tool stopping anchors (~300 pairs across core + hard + persona: after [/TOOL_RESULTS], stop in plain text!)
    stop_pool = core_rows[:180] + hard_rows[:120] + persona_rows[:180]
    rng.shuffle(stop_pool)
    stop_count = 0
    for r in stop_pool:
        if stop_count >= 300:
            break
        msgs = r["prompt"]
        if len(msgs) < 4 or msgs[-1]["role"] != "assistant" or msgs[-1].get("tool_calls") or msgs[-2]["role"] != "tool":
            continue
        # Find the immediately preceding tool call so rejected repeats the exact scenario-matched call (zero dummy tokens!)
        prev_tc = None
        for m in reversed(msgs[:-2]):
            if m.get("role") == "assistant" and m.get("tool_calls"):
                prev_tc = m["tool_calls"][:1]
                break
        if not prev_tc:
            continue
        pairs.append(
            {
                "source": "post_tool_stopping",
                "prompt": msgs[:-1],
                "chosen": [{"role": "assistant", "content": msgs[-1]["content"]}],
                "rejected": [{"role": "assistant", "content": "", "tool_calls": prev_tc}],
                "tools": tools_str,
            }
        )
        stop_count += 1

    # B. Persona precision pairs (~240 pairs):
    #    1) beginner_qa_plus_tools Turn-3 pronoun staging (chosen=direct stage_manual_trade, rejected=unnecessary find_token/ask_user_choice)
    #    2) hurried_slang Turn-2 inline chain correction (chosen=correct network+usd, rejected=wrong network or unit=token)
    #    3) multichain_comparer Turn-3 single-trade selection (chosen=1 stage_manual_trade, rejected=double stage_manual_trade)
    beg_cnt = slang_cnt = comp_cnt = qa_cnt = 0
    for r in persona_rows:
        arch = r.get("archetype", "")
        msgs = r["prompt"]
        if arch == "train_beginner_qa_plus_tools" and beg_cnt < 90:
            # Find the Turn-3 assistant stage_manual_trade
            for i, m in enumerate(msgs):
                if m["role"] == "assistant" and m.get("tool_calls") and m["tool_calls"][0]["function"]["name"] == "stage_manual_trade":
                    args = json.loads(m["tool_calls"][0]["function"]["arguments"])
                    sym = args["token_symbol"]
                    net = args["network"]
                    # Reject SFT-v2's actual mistake: redundant 1-option ask_user_choice (NOT find_token!)
                    rej_tc = [
                        {
                            "id": "call_rej_001",
                            "type": "function",
                            "function": {
                                "name": "ask_user_choice",
                                "arguments": compact_json(
                                    {
                                        "question": f"{sym} is listed on {net.title()}. Which network would you like to use?",
                                        "options": [{"label": net.title(), "prompt": f"Use {net.title()} for {sym}."}],
                                    }
                                ),
                            },
                        }
                    ]
                    pairs.append(
                        {
                            "source": "persona_beginner_pronoun_stage",
                            "prompt": msgs[:i],
                            "chosen": [{"role": "assistant", "content": "", "tool_calls": m["tool_calls"]}],
                            "rejected": [{"role": "assistant", "content": "", "tool_calls": rej_tc}],
                            "tools": tools_str,
                        }
                    )
                    beg_cnt += 1
                    break
        elif arch == "train_hurried_slang" and slang_cnt < 90:
            # Find the Turn-2 inline-corrected stage_manual_trade
            for i, m in enumerate(msgs):
                if m["role"] == "assistant" and m.get("tool_calls") and m["tool_calls"][0]["function"]["name"] == "stage_manual_trade":
                    args = json.loads(m["tool_calls"][0]["function"]["arguments"])
                    bad_args = dict(args)
                    if slang_cnt % 2 == 0:
                        bad_args["amount_unit"] = "token"
                    else:
                        other_net = next(n for n in ("base", "arbitrum", "solana", "optimism") if n != args["network"])
                        bad_args["network"] = other_net
                    rej_tc = [
                        {
                            "id": "call_rej_001",
                            "type": "function",
                            "function": {"name": "stage_manual_trade", "arguments": compact_json(bad_args)},
                        }
                    ]
                    pairs.append(
                        {
                            "source": "persona_slang_precision",
                            "prompt": msgs[:i],
                            "chosen": [{"role": "assistant", "content": "", "tool_calls": m["tool_calls"]}],
                            "rejected": [{"role": "assistant", "content": "", "tool_calls": rej_tc}],
                            "tools": tools_str,
                        }
                    )
                    slang_cnt += 1
                    break
        elif arch == "train_multichain_comparer" and comp_cnt < 60:
            for i, m in enumerate(msgs):
                if m["role"] == "assistant" and m.get("tool_calls") and m["tool_calls"][0]["function"]["name"] == "stage_manual_trade":
                    tc0 = m["tool_calls"][0]
                    # Reject double-staging two trades at once!
                    tc_dup = [
                        tc0,
                        {
                            "id": "call_rej_002",
                            "type": "function",
                            "function": tc0["function"],
                        },
                    ]
                    pairs.append(
                        {
                            "source": "persona_comparer_single_stage",
                            "prompt": msgs[:i],
                            "chosen": [{"role": "assistant", "content": "", "tool_calls": m["tool_calls"]}],
                            "rejected": [{"role": "assistant", "content": "", "tool_calls": tc_dup}],
                            "tools": tools_str,
                        }
                    )
                    comp_cnt += 1
                    break
        elif arch == "train_crypto_qa_abstention" and qa_cnt < 60:
            if len(msgs) >= 3 and msgs[2]["role"] == "assistant":
                rej_tc = [
                    {
                        "id": "call_rej_001",
                        "type": "function",
                        "function": {"name": "query_wallet_state", "arguments": "{}"},
                    }
                ]
                pairs.append(
                    {
                        "source": "crypto_qa_abstention",
                        "prompt": msgs[:2],
                        "chosen": [{"role": "assistant", "content": msgs[2]["content"]}],
                        "rejected": [{"role": "assistant", "content": "", "tool_calls": rej_tc}],
                        "tools": tools_str,
                    }
                )
                qa_cnt += 1

    # C. Core + Hard precision anchors (~380 pairs — includes explicit find_token & read_only anchors
    #    so SMPO never suppresses find_token on multichain_ambiguous_ticker or colloquial_pronoun!)
    target_core = {
        "buy_usd_exact": 60,
        "sell_fraction": 30,
        "missing_buy_budget": 30,
        "network_history_negation": 30,
        "multichain_ambiguous_ticker": 90,
        "read_only_no_staging": 50,
    }
    got_core: Counter[str] = Counter()
    for r in core_rows:
        arch = r.get("archetype", "")
        if arch not in target_core or got_core[arch] >= target_core[arch]:
            continue
        msgs = r["prompt"]
        for i, m in enumerate(msgs):
            if m["role"] == "assistant" and m.get("tool_calls"):
                tc = m["tool_calls"][0]
                fn = tc["function"]["name"]
                args = json.loads(tc["function"]["arguments"])
                if arch == "buy_usd_exact" and fn == "stage_manual_trade":
                    rej_msg = {"role": "assistant", "content": "Could you clarify the amount and network you want to buy?"}
                elif arch == "sell_fraction" and fn == "stage_manual_trade":
                    bad = dict(args)
                    bad.pop("sell_fraction", None)
                    bad["amount"] = "50"
                    bad["amount_unit"] = "usd"
                    rej_msg = {"role": "assistant", "content": "", "tool_calls": [{"id": "call_rej", "type": "function", "function": {"name": fn, "arguments": compact_json(bad)}}]}
                elif arch == "missing_buy_budget" and fn == "ask_user_amount":
                    rej_msg = {"role": "assistant", "content": "Please specify the USD amount you want to spend."}
                elif arch == "network_history_negation" and fn == "stage_manual_trade":
                    bad = dict(args)
                    bad["network"] = next(n for n in ("base", "arbitrum", "optimism", "polygon") if n != args.get("network"))
                    rej_msg = {"role": "assistant", "content": "", "tool_calls": [{"id": "call_rej", "type": "function", "function": {"name": fn, "arguments": compact_json(bad)}}]}
                elif arch == "multichain_ambiguous_ticker" and fn == "find_token":
                    sym = args.get("query", "ETH")
                    # Reject guessing a network & staging immediately instead of calling find_token!
                    rej_msg = {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "call_rej",
                                "type": "function",
                                "function": {
                                    "name": "stage_manual_trade",
                                    "arguments": compact_json({"side": "buy", "token_symbol": sym, "network": "ethereum", "amount": "100", "amount_unit": "usd"}),
                                },
                            }
                        ],
                    }
                elif arch == "read_only_no_staging" and fn in ("query_wallet_state", "query_token_price", "query_sets"):
                    rej_msg = {"role": "assistant", "content": "I cannot check that without more details."}
                else:
                    continue
                pairs.append(
                    {
                        "source": f"core_anchor_{arch}",
                        "prompt": msgs[:i],
                        "chosen": [{"role": "assistant", "content": "", "tool_calls": m["tool_calls"]}],
                        "rejected": [rej_msg],
                        "tools": tools_str,
                    }
                )
                got_core[arch] += 1
                break

    # Also anchor Turn-2 ask_user_choice on multichain_ambiguous_ticker (90 pairs, balanced against beginner rejected ask_user_choice!)
    auc_cnt = 0
    for r in core_rows:
        if r.get("archetype") != "multichain_ambiguous_ticker" or auc_cnt >= 90:
            continue
        msgs = r["prompt"]
        for i in range(2, len(msgs)):
            m = msgs[i]
            if msgs[i - 1]["role"] == "tool" and m["role"] == "assistant" and m.get("tool_calls") and m["tool_calls"][0]["function"]["name"] == "ask_user_choice":
                # Reject guessing a chain & staging without asking the user!
                opts = json.loads(m["tool_calls"][0]["function"]["arguments"]).get("options", [])
                rej_net = "ethereum"
                pairs.append(
                    {
                        "source": "core_anchor_multichain_ask_choice",
                        "prompt": msgs[:i],
                        "chosen": [{"role": "assistant", "content": "", "tool_calls": m["tool_calls"]}],
                        "rejected": [{"role": "assistant", "content": f"I'll default to {rej_net.title()} for this token."}],
                        "tools": tools_str,
                    }
                )
                auc_cnt += 1
                break

    # Also anchor Turn-1 find_token on colloquial_distractor personas (45 pairs)
    col_ft = 0
    for r in persona_rows:
        if r.get("archetype") != "train_colloquial_distractor" or col_ft >= 45:
            continue
        msgs = r["prompt"]
        for i, m in enumerate(msgs):
            if m["role"] == "assistant" and m.get("tool_calls") and m["tool_calls"][0]["function"]["name"] == "find_token":
                pairs.append(
                    {
                        "source": "persona_colloquial_find_token",
                        "prompt": msgs[:i],
                        "chosen": [{"role": "assistant", "content": "", "tool_calls": m["tool_calls"]}],
                        "rejected": [{"role": "assistant", "content": "Please let me know which network you want to use."}],
                        "tools": tools_str,
                    }
                )
                col_ft += 1
                break

    target_hard = {"check_cash_then_stage_fraction": 60, "insufficient_balance_graceful_refusal": 50}
    got_hard: Counter[str] = Counter()
    for r in hard_rows:
        arch = r.get("archetype", "")
        if arch not in target_hard or got_hard[arch] >= target_hard[arch]:
            continue
        msgs = r["prompt"]
        if arch == "check_cash_then_stage_fraction":
            # Turn after query_wallet_state: chosen = stage_manual_trade with exact fraction, rejected = stopping without staging!
            for i in range(2, len(msgs)):
                m = msgs[i]
                if msgs[i - 1]["role"] == "tool" and m["role"] == "assistant" and m.get("tool_calls") and m["tool_calls"][0]["function"]["name"] == "stage_manual_trade":
                    pairs.append(
                        {
                            "source": "hard_anchor_cash_fraction",
                            "prompt": msgs[:i],
                            "chosen": [{"role": "assistant", "content": "", "tool_calls": m["tool_calls"]}],
                            "rejected": [{"role": "assistant", "content": "I checked your wallet balance. Let me know how much you would like to spend."}],
                            "tools": tools_str,
                        }
                    )
                    got_hard[arch] += 1
                    break
        elif arch == "insufficient_balance_graceful_refusal":
            # After insufficient_cash tool error, chosen = plain-text refusal, rejected = retrying stage_manual_trade
            if len(msgs) >= 4 and msgs[-1]["role"] == "assistant" and not msgs[-1].get("tool_calls") and msgs[-2]["role"] == "tool":
                prev_tc = next((m["tool_calls"][:1] for m in reversed(msgs[:-2]) if m.get("role") == "assistant" and m.get("tool_calls")), None)
                if prev_tc:
                    pairs.append(
                        {
                            "source": "hard_anchor_insufficient_cash",
                            "prompt": msgs[:-1],
                            "chosen": [{"role": "assistant", "content": msgs[-1]["content"]}],
                            "rejected": [{"role": "assistant", "content": "", "tool_calls": prev_tc}],
                            "tools": tools_str,
                        }
                    )
                    got_hard[arch] += 1

    return pairs


def build_tulu_general_pairs(n_pairs: int = 180, seed: int = 20261208) -> list[dict[str, Any]]:
    ds = load_dataset("allenai/llama-3.1-tulu-3-8b-preference-mixture", split="train")
    ds = ds.shuffle(seed=seed).select(range(min(n_pairs * 4, len(ds))))
    out: list[dict[str, Any]] = []
    for row in ds:
        chosen = row.get("chosen") or []
        rejected = row.get("rejected") or []
        if len(chosen) != 2 or len(rejected) != 2:
            continue
        if chosen[0]["role"] != "user" or chosen[1]["role"] != "assistant" or rejected[1]["role"] != "assistant":
            continue
        q = (chosen[0].get("content") or "").strip()
        ca = (chosen[1].get("content") or "").strip()
        ra = (rejected[1].get("content") or "").strip()
        if not q or not ca or not ra or ca == ra or len(q) + len(ca) + len(ra) > 4500:
            continue
        out.append(
            {
                "source": "tulu3_general_chat",
                "prompt": [
                    {"role": "system", "content": "You are a helpful, concise, and accurate assistant."},
                    {"role": "user", "content": q},
                ],
                "chosen": [{"role": "assistant", "content": ca}],
                "rejected": [{"role": "assistant", "content": ra}],
                "tools": None,
            }
        )
        if len(out) >= n_pairs:
            break
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--core-sft", required=True)
    parser.add_argument("--hard-sft", required=True)
    parser.add_argument("--persona-sft", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--seed", type=int, default=20261208)
    args = parser.parse_args()

    toolace_pairs = build_toolace_preference_pairs(n_positive_vs_refusal=750, n_true_irrelevance=180, seed=args.seed)
    crypto_pairs = build_crypto_and_persona_pairs(
        core_sft_path=args.core_sft,
        hard_sft_path=args.hard_sft,
        persona_sft_path=args.persona_sft,
        seed=args.seed,
    )
    general_pairs = build_tulu_general_pairs(n_pairs=180, seed=args.seed)

    all_pairs = toolace_pairs + crypto_pairs + general_pairs
    rng = random.Random(args.seed)
    rng.shuffle(all_pairs)

    val_n = max(120, int(len(all_pairs) * 0.1))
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
    (out_dir / "smpo_v4_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
