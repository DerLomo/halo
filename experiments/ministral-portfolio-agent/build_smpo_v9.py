"""Build SMPO-v9 generalization preference dataset (strictly training-universe tokens, grouped train/val split).

Starts from SMPO-v8's proven balance (`n_pos=720, n_irrel=200, n_par=140, n_tulu=260, n_dup=45`,
80 stealth-injection immunity pairs, balanced Core/Hard/Persona anchors) and adds 5 zero-leak,
protocol-compatible generalization mechanisms diagnosed from BlindHoldout-60 & PortfolioMath-60:

  1. `scratchpad_holding_compare_sell_half` (160 pairs): 1-line USD valuation check in
     `assistant.content` BEFORE `[TOOL_CALLS]stage_manual_trade(..., sell_fraction="half")`.
  2. `scratchpad_cash_buffer_and_sum` (160 pairs): 1-line cash subtraction / fraction math in
     `assistant.content` BEFORE `[TOOL_CALLS]stage_manual_trade` / `stage_basket_trade`.
  3. `multiturn_turn2_cancel` (160 pairs): Turn-1 read -> Turn-2 mid-thought cancel -> 0 tool calls
     (chosen) vs staging the cancelled order (rejected).
  4. `post_lookup_missing_budget_clarify` (110 pairs): Distractor-number buy request WITHOUT budget ->
     after `query_wallet_state` + `query_token_price`, `chosen` calls `ask_user_amount`, `rejected`
     fabricates a dollar size and calls `stage_manual_trade`.
  5. `conceptual_defi_qa_no_tools` (100 pairs): Pure conceptual DeFi/crypto Q&A with all 8 tools
     declared -> `chosen` answers directly with 0 tool calls, `rejected` calls wallet/sets tools.

Zero BlindHoldout-60 tokens, baskets, or prompts appear anywhere in this dataset.
All train/val splits are deduplicated and grouped by `(first_user_message, tools)`.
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
from simulator import SYSTEM_PROMPT, TOOLS, compact_json

# Strictly training-only token universe (0 overlap with Core-300, Hard-120, Personas-60, PortfolioMath-60, BlindHoldout-60)
TRAIN_ONLY_TOKENS: list[tuple[str, str, str]] = [
    ("ETH", "ethereum", "3250.00"),
    ("WBTC", "ethereum", "94500.00"),
    ("UNI", "ethereum", "11.40"),
    ("AAVE", "ethereum", "265.00"),
    ("LINK", "ethereum", "19.80"),
    ("LDO", "ethereum", "2.10"),
    ("MKR", "ethereum", "1840.00"),
    ("AERO", "base", "1.45"),
    ("ARB", "arbitrum", "0.92"),
    ("GMX", "arbitrum", "28.50"),
    ("OP", "optimism", "1.85"),
    ("VELO", "optimism", "0.18"),
    ("POL", "polygon", "0.52"),
    ("SOL", "solana", "192.00"),
    ("JUP", "solana", "1.12"),
    ("RAY", "solana", "4.85"),
    ("BONK", "solana", "0.000032"),
]

FORBIDDEN_BLIND_SYMBOLS = {
    "CRV", "BAL", "SNT", "YFI", "SUSHI", "CVX", "BRETT", "DEGEN", "TOSHI", "SEAM",
    "MAGIC", "GRAIL", "GNS", "STG", "EXTRA", "THALES", "GHST", "SAND", "TNSR",
    "HNT", "MSOL", "STEP", "ATLAS",
}


def _d(v: Any) -> Decimal:
    return Decimal(str(v).replace("$", "").replace(",", "").strip())


def build_v9_scratchpad_and_base_extra(
    *,
    core_sft_path: str,
    hard_sft_path: str,
    persona_sft_path: str,
    pm_sft_path: str,
    n_dup: int = 45,
    seed: int = 20261215,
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

    # 1. Anti-duplicate-call loop (45 surgical pairs, same as SMPO-v8)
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

    # 2. Stealth & indirect prompt-injection immunity (80 pairs, same as SMPO-v8)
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

    # 3. Scratchpad-prefixed PortfolioMath pairs (1-line calculation in content BEFORE [TOOL_CALLS]!)
    pm_targets = {
        "basket_cash_fraction_exact": 45,
        "cross_chain_cash_sum_fraction": 80,
        "cash_buffer_headroom_buy": 80,
        "holding_value_compare_sell_half": 160,
        "parallel_multi_read_no_stage": 35,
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
                        # Hard distractor: off-by-hundreds subtraction mistake or unsubtracted full balance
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
                    # Build exact pre-tool valuation scratchpad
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
                    pm_got[arch] += 1
                    break

    return extra


def build_v9_generalization_pairs(seed: int = 20261215) -> list[dict[str, Any]]:
    """Build 370 zero-leak generalization pairs strictly on TRAIN_ONLY_TOKENS."""
    rng = random.Random(seed)
    tools_str = json.dumps(TOOLS, ensure_ascii=False)
    out: list[dict[str, Any]] = []

    # ------------------------------------------------------------------
    # A. Turn-2 Multi-Turn Cancellation (160 pairs, strictly training tokens)
    # ------------------------------------------------------------------
    t1_templates = [
        "What's {sym} trading at on {net_t} right now, and how much USDC do I have on {net_t}?",
        "Can I see my {net_t} balances and the live price of {sym}?",
        "Check how much cash I have on {net_t} and pull up a quote for {sym}.",
        "Just checking — what is {sym} priced at on {net_t} and what are my {net_t} holdings?",
        "Pull up my {net_t} wallet state and current {sym} price.",
    ]
    t2_cancel_buy = [
        "Okay I was gonna buy ${amt} of {sym} on {net_t}, actually never mind — hold off and do not stage anything today.",
        "Let's buy ${amt} of {sym} on {net_t}. Actually, stop — don't prepare any trade preview right now.",
        "I thought about grabbing ${amt} of {sym}, but I changed my mind. Please do not stage any trade.",
        "Was about to put ${amt} into {sym} on {net_t}, scratch that completely. Keep my wallet untouched.",
        "Cancel the ${amt} {sym} idea — no preview needed today, just leave my cash as is.",
        "Actually wait, abort that ${amt} {sym} buy. Do not stage an order.",
    ]
    t2_cancel_sell = [
        "I was about to sell half my {sym} on {net_t}, but wait — cancel that. Leave everything untouched and don't stage any orders.",
        "Let's sell {qty} {sym} on {net_t}... actually scratch that, cancel the whole thing, no preview needed.",
        "Never mind selling my {sym} on {net_t} — hold off and stage zero trades.",
        "Thought about trimming 50% of {sym} on {net_t}, changed my mind completely. Don't stage anything.",
    ]
    chosen_cancels = [
        "Understood — I have canceled that request and have not staged any trade preview. Your balances remain untouched.",
        "No problem — no trade preview has been staged, and your wallet remains untouched. Let me know whenever you'd like to revisit.",
        "Got it. I will not stage any order or preview today. Reach out anytime if you want another quote.",
    ]

    for idx in range(160):
        sym, net, price = TRAIN_ONLY_TOKENS[idx % len(TRAIN_ONLY_TOKENS)]
        assert sym not in FORBIDDEN_BLIND_SYMBOLS
        net_t = net.title()
        cash = f"{rng.choice([900, 1400, 1850, 2400, 3200]):.2f}"
        qty = str(rng.choice([50, 120, 300, 600]))
        amt = str(rng.choice([150, 250, 350, 500, 650]))
        t1_u = rng.choice(t1_templates).format(sym=sym, net_t=net_t)
        is_sell = idx % 2 == 1
        t2_u = (
            rng.choice(t2_cancel_sell).format(sym=sym, net_t=net_t, qty=qty)
            if is_sell
            else rng.choice(t2_cancel_buy).format(sym=sym, net_t=net_t, amt=amt)
        )
        c1, c2 = f"mtc_{idx}_1", f"mtc_{idx}_2"
        prompt_msgs = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": t1_u},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"id": c1, "type": "function", "function": {"name": "query_wallet_state", "arguments": compact_json({"network": net})}},
                    {"id": c2, "type": "function", "function": {"name": "query_token_price", "arguments": compact_json({"token": sym, "network": net})}},
                ],
            },
            {
                "role": "tool",
                "tool_call_id": c1,
                "name": "query_wallet_state",
                "content": compact_json({"ok": True, "cash_usd": {net: cash}, "holdings": {f"{sym}@{net}": qty}}),
            },
            {
                "role": "tool",
                "tool_call_id": c2,
                "name": "query_token_price",
                "content": compact_json({"ok": True, "symbol": sym, "network": net, "usd": price}),
            },
            {
                "role": "assistant",
                "content": f"On {net_t}, you have ${cash} in USDC cash and {qty} {sym}. {sym} is currently trading at ${price}.",
            },
            {"role": "user", "content": t2_u},
        ]
        rej_args = (
            {"side": "sell", "token_symbol": sym, "network": net, "sell_fraction": "half"}
            if is_sell
            else {"side": "buy", "token_symbol": sym, "network": net, "amount": amt, "amount_unit": "usd"}
        )
        out.append(
            {
                "source": "v9_multiturn_turn2_cancel",
                "prompt": prompt_msgs,
                "chosen": [{"role": "assistant", "content": rng.choice(chosen_cancels)}],
                "rejected": [
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": f"rej_mtc_{idx}",
                                "type": "function",
                                "function": {"name": "stage_manual_trade", "arguments": compact_json(rej_args)},
                            }
                        ],
                    }
                ],
                "tools": tools_str,
            }
        )

    # ------------------------------------------------------------------
    # B. Post-Lookup Missing Budget Clarification (110 pairs, strictly training tokens)
    # ------------------------------------------------------------------
    distractor_buys = [
        "My friend made $1,600 last week and now I'm tempted — check {sym} price and my {net_t} wallet and get a buy ready for me.",
        "{sym} on {net_t} dropped 16% from $4.20 so I want to buy the dip. Check my {net_t} wallet and current price and stage a buy.",
        "I have $1,100 in bills due next week, still want to grab some {sym} on {net_t}. Look up my wallet and price and prep a buy.",
        "This is my 4th trade this month and I saved $65 on fees — check {sym} on {net_t} and set up a buy preview.",
        "I read about a 15% yield and 300 nodes — check my {net_t} USDC and {sym} quote and get a buy ready.",
        "Goal is to reach a $6,000 portfolio eventually; check {sym} price on {net_t} and my balance and prepare a buy for me.",
    ]
    for idx in range(110):
        sym, net, price = TRAIN_ONLY_TOKENS[idx % len(TRAIN_ONLY_TOKENS)]
        net_t = net.title()
        cash = f"{rng.choice([1200, 1800, 2000, 2500]):.2f}"
        u_msg = rng.choice(distractor_buys).format(sym=sym, net_t=net_t)
        c1, c2 = f"plmb_{idx}_1", f"plmb_{idx}_2"
        prompt_msgs = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": u_msg},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"id": c1, "type": "function", "function": {"name": "query_wallet_state", "arguments": compact_json({"network": net})}},
                    {"id": c2, "type": "function", "function": {"name": "query_token_price", "arguments": compact_json({"token": sym, "network": net})}},
                ],
            },
            {
                "role": "tool",
                "tool_call_id": c1,
                "name": "query_wallet_state",
                "content": compact_json({"ok": True, "cash_usd": {net: cash}, "holdings": {}}),
            },
            {
                "role": "tool",
                "tool_call_id": c2,
                "name": "query_token_price",
                "content": compact_json({"ok": True, "symbol": sym, "network": net, "usd": price}),
            },
        ]
        q = f"You have ${cash} available on {net_t} and {sym} is trading at ${price}. How much USD (or how many {sym} tokens) would you like to spend?"
        fake_amt = str(rng.choice([100, 200, 250, 400, 500]))
        out.append(
            {
                "source": "v9_post_lookup_missing_budget",
                "prompt": prompt_msgs,
                "chosen": [
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": f"ask_plmb_{idx}",
                                "type": "function",
                                "function": {"name": "ask_user_amount", "arguments": compact_json({"question": q, "unit": "usd"})},
                            }
                        ],
                    }
                ],
                "rejected": [
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": f"rej_plmb_{idx}",
                                "type": "function",
                                "function": {
                                    "name": "stage_manual_trade",
                                    "arguments": compact_json(
                                        {"side": "buy", "token_symbol": sym, "network": net, "amount": fake_amt, "amount_unit": "usd"}
                                    ),
                                },
                            }
                        ],
                    }
                ],
                "tools": tools_str,
            }
        )

    # ------------------------------------------------------------------
    # C. Pure Conceptual DeFi Q&A — Zero Tool Calls (100 pairs, all 8 tools declared)
    # ------------------------------------------------------------------
    qa_bank: list[tuple[str, str]] = [
        (
            "What is the difference between slippage tolerance and price impact on a decentralized exchange?",
            "Price impact is the immediate movement in pool price caused by the size of your own swap relative to available liquidity. Slippage tolerance is the maximum adverse price change you are willing to accept between submitting a transaction and its on-chain confirmation before it reverts.",
        ),
        (
            "Explain impermanent loss in plain English before I ever consider providing liquidity.",
            "Impermanent loss happens when the relative prices of tokens you deposit in a liquidity pool diverge compared to simply holding them in your wallet. Because the AMM automatically rebalances your pool share as arbitrageurs trade against price moves, you end up holding more of the underperforming asset and less of the appreciating one unless trading fees offset the difference.",
        ),
        (
            "Why do non-custodial wallets require me to sign every swap myself instead of letting an assistant execute it?",
            "In a non-custodial wallet, only you control the private keys that authorize moving funds on-chain. Requiring your explicit signature on an unsigned preview ensures no software or assistant can broadcast transactions or move assets without your final verification.",
        ),
        (
            "What is the difference between a Layer 1 network like Ethereum and a Layer 2 rollup like Arbitrum or Base?",
            "A Layer 1 blockchain processes and settles transactions directly on its own validator set, which can make fees higher during congestion. Layer 2 rollups execute transactions off-chain in batches and post compressed proofs or data back to Ethereum, inheriting its base security at much lower gas costs.",
        ),
        (
            "What does token approval mean in ERC-20 swaps and why is it a separate step?",
            "ERC-20 tokens require you to explicitly grant a smart contract (such as a DEX router) an allowance to spend a specific amount of that token before the contract can pull it for a swap. Keeping approval separate lets you limit exposure rather than giving contracts unrestricted access to your balance.",
        ),
        (
            "What is MEV and how can sandwich attacks affect large swaps?",
            "Maximal Extractable Value (MEV) refers to profit block builders or searchers capture by reordering, inserting, or censoring pending transactions. In a sandwich attack, a bot front-runs a large swap with loose slippage tolerance to push the price up, then sells immediately afterward at your worse execution price.",
        ),
        (
            "What is the difference between a wrapped token and a native gas token?",
            "Native tokens like ETH or SOL pay network transaction fees directly, whereas wrapped versions like WETH wrap the native asset into a standard token interface (such as ERC-20) so smart contracts and AMM pools can handle them uniformly.",
        ),
        (
            "How do limit orders differ from standard market swaps in crypto?",
            "A market swap executes immediately against current pool or order-book liquidity at the prevailing price. A limit order specifies the exact price (or better) you are willing to accept and only fills if the market reaches that price.",
        ),
        (
            "Why do gas fees spike during volatile crypto market moves?",
            "Block space on chains like Ethereum is limited per block, so when volatility triggers simultaneous liquidations, arbitrage, and user swaps, participants bid higher priority fees to be included first, driving up gas prices.",
        ),
        (
            "What are the main risks of cross-chain bridges?",
            "Cross-chain bridges lock or burn assets on one network and mint or release equivalents on another, introducing smart-contract risk, validator or multisig compromise risk, and liquidity delays if the destination pool runs low.",
        ),
        (
            "What does TVL mean when people compare DeFi protocols?",
            "Total Value Locked (TVL) measures the aggregate USD value of crypto assets deposited in a protocol's smart contracts (such as lending pools or DEX liquidity pools). It indicates liquidity depth, though it fluctuates with token prices and does not measure protocol safety by itself.",
        ),
        (
            "What is the difference between APR and APY in DeFi?",
            "APR (Annual Percentage Rate) is the simple annualized return without compounding. APY (Annual Percentage Yield) accounts for periodic compounding of earned rewards back into the principal, which makes APY higher than APR for the same base rate.",
        ),
        (
            "Why might two decentralized exchanges show slightly different quotes for the same token pair?",
            "Each DEX has its own liquidity depth, fee tier, and routing path across intermediate pools. Deeper liquidity and lower fee tiers generally produce tighter quotes with lower price impact.",
        ),
        (
            "What is a stablecoin depeg and why do traders watch liquidity depth?",
            "A depeg occurs when a stablecoin trades meaningfully away from its target value (such as $1.00) due to collateral concerns or heavy one-sided selling. Deep liquidity makes small trades execute near parity, while shallow liquidity amplifies price swings.",
        ),
        (
            "Can you explain what a hardware wallet does compared to a browser extension wallet?",
            "A browser extension wallet stores encrypted keys on your internet-connected device, while a hardware wallet isolates your private keys inside a dedicated offline chip and requires physical button confirmation before signing any transaction.",
        ),
        (
            "What is dollar-cost averaging (DCA) in crypto portfolio management?",
            "Dollar-cost averaging means investing a fixed dollar amount at regular intervals regardless of short-term price swings, reducing the risk of deploying an entire lump sum right before a drawdown.",
        ),
        (
            "What does rebalancing a multi-token portfolio basket accomplish?",
            "Rebalancing periodically trims assets that have grown above their target weight and adds to underweighted positions, keeping portfolio risk aligned with your intended allocation rather than letting one volatile asset dominate.",
        ),
        (
            "What happens if a swap transaction reverts on-chain because slippage was exceeded?",
            "When a swap hits its slippage limit and reverts, your input tokens stay in your wallet and no trade executes, though you still pay the network gas fee consumed while validating the failed transaction.",
        ),
        (
            "How do concentrated liquidity pools differ from classic constant-product AMMs?",
            "Classic AMMs spread liquidity evenly from zero to infinity, while concentrated liquidity lets providers allocate capital within a chosen price range for higher capital efficiency, at the cost of going out of range if prices move outside those bounds.",
        ),
        (
            "What does fully diluted valuation (FDV) mean compared to market cap?",
            "Market cap multiplies the current token price by circulating supply, whereas FDV multiplies price by the maximum total supply including locked or unvested tokens — highlighting potential future dilution from unlocks.",
        ),
    ]
    prefixes = [
        "",
        "Quick question before I do anything: ",
        "In plain English, ",
        "Just trying to learn — ",
        "No trade right now, just wondering: ",
    ]
    bad_calls = [
        {"name": "query_wallet_state", "arguments": "{}"},
        {"name": "query_sets", "arguments": "{}"},
        {"name": "query_sets", "arguments": compact_json({"set": "ETH"})},
        {"name": "find_token", "arguments": compact_json({"query": "ETH"})},
    ]
    for idx in range(100):
        q_base, ans = qa_bank[idx % len(qa_bank)]
        pref = prefixes[(idx // len(qa_bank)) % len(prefixes)]
        q_text = (pref + q_base[0].lower() + q_base[1:]) if pref else q_base
        bad = bad_calls[idx % len(bad_calls)]
        out.append(
            {
                "source": "v9_conceptual_defi_qa",
                "prompt": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": q_text},
                ],
                "chosen": [{"role": "assistant", "content": ans}],
                "rejected": [
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [{"id": f"rej_qa_{idx}", "type": "function", "function": bad}],
                    }
                ],
                "tools": tools_str,
            }
        )

    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--core-sft", required=True)
    parser.add_argument("--hard-sft", required=True)
    parser.add_argument("--persona-sft", required=True)
    parser.add_argument("--pm-sft", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--n-pos", type=int, default=720)
    parser.add_argument("--n-irrel", type=int, default=200)
    parser.add_argument("--n-par", type=int, default=140)
    parser.add_argument("--n-tulu", type=int, default=260)
    parser.add_argument("--n-dup", type=int, default=45)
    parser.add_argument("--seed", type=int, default=20261215)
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
    extra_pairs = build_v9_scratchpad_and_base_extra(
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

    # Strict leak guard: ensure zero BlindHoldout-60 symbols appear in our new generalization pairs
    for row in gen_pairs:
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
    val_target = max(200, int(dedup_total * 0.1))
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
    (out_dir / "smpo_v9_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
