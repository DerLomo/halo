"""Generate the PortfolioMath & Multi-Tool Reasoning benchmark (`portfolio_math_60.jsonl`)
and its strictly disjoint 2,400-episode training corpus (`portfolio_math_train_sft.jsonl`).

STRICT ZERO-LEAKAGE GUARANTEE:
- Held-out `PortfolioMath-60` uses ONLY `TEST_TOKENS` & `TEST_SETS` (unseen during training!).
- Training `portfolio_math_train_sft.jsonl` uses ONLY `TRAIN_TOKENS` & `TRAIN_SETS`.
- Every single conversation is executed and verified live through `PortfolioSimulator` with 0 violations!

6 Real-World Portfolio Math & Parallel Tool Categories (10 test / 400 train each):
  1. `cross_chain_cash_sum_fraction`  — Read 2 chain balances, sum total USD, stage exact fraction on target chain
  2. `basket_cash_fraction_exact`     — Read chain cash, compute exact 20%/25%/30%/50% fraction, stage basket trade
  3. `holding_value_compare_sell_half`— Read holdings + 2 live prices, compute qty*price, sell half of larger holding
  4. `cash_buffer_headroom_buy`       — Read cash, subtract required reserve buffer, stage exact remaining or cap
  5. `parallel_multi_read_no_stage`   — Simultaneous wallet + price + sets read-only inspection (0 staging)
  6. `math_then_unsupported_bridge`   — Read 2 chains + compute total, then refuse bridge/transfer/execution request
"""

from __future__ import annotations

import argparse
from collections import Counter
from decimal import Decimal, ROUND_DOWN
import json
from pathlib import Path
import random
from typing import Any

from generate_dataset import TEST_SETS, TEST_TOKENS, TRAIN_SETS, TRAIN_TOKENS
from simulator import PortfolioSimulator, SYSTEM_PROMPT, TOOLS, compact_json, money

ROOT = Path(__file__).resolve().parent
ALL_NETS = ("ethereum", "base", "arbitrum", "optimism", "polygon", "solana")

assert not ({t["symbol"] for t in TRAIN_TOKENS} & {t["symbol"] for t in TEST_TOKENS})
assert not ({s["name"] for s in TRAIN_SETS} & {s["name"] for s in TEST_SETS})


def _fmt_usd(val: Decimal) -> str:
    q = val.quantize(Decimal("0.01"), rounding=ROUND_DOWN)
    return str(int(q)) if q == int(q) else f"{q:.2f}"


def _make_world(
    tokens: list[dict[str, Any]],
    *,
    cash: dict[str, float],
    holdings: dict[str, str] | None = None,
    sets: list[dict[str, Any]] | None = None,
    rng: random.Random,
) -> dict[str, Any]:
    tok_rows = []
    seen = set()
    for t in tokens:
        key = (t["symbol"], t["network"])
        if key in seen:
            continue
        seen.add(key)
        p = round(t["base_price"] * rng.uniform(0.90, 1.10), 4 if t["base_price"] < 1 else 2)
        tok_rows.append(
            {"symbol": t["symbol"], "name": t["name"], "network": t["network"], "price": f"{p:.4f}" if p < 1 else f"{p:.2f}"}
        )
    cash_usd = {n: f"{cash.get(n, round(rng.uniform(40, 180), 2)):.2f}" for n in ALL_NETS}
    return {
        "tokens": tok_rows,
        "holdings": dict(holdings or {}),
        "cash_usd": cash_usd,
        "sets": list(sets or []),
        "unavailable_prices": [],
        "quote_error": None,
        "untrusted_note": None,
    }


def _call_and_record(
    sim: PortfolioSimulator,
    messages: list[dict[str, Any]],
    calls: list[tuple[str, dict[str, Any]]],
    cc: list[int],
) -> list[dict[str, Any]]:
    tcs = []
    for name, args in calls:
        cc[0] += 1
        tcs.append({"id": f"call_{cc[0]:03d}", "type": "function", "function": {"name": name, "arguments": compact_json(args)}})
    messages.append({"role": "assistant", "content": "", "tool_calls": tcs})
    results = []
    for tc, (name, args) in zip(tcs, calls):
        res = sim.call(name, args)
        assert res.get("ok"), f"Oracle call failed: {name} {args} -> {res}"
        messages.append({"role": "tool", "tool_call_id": tc["id"], "name": name, "content": compact_json(res)})
        results.append(res)
    return results


def _gen_cross_chain_sum(idx: int, split: str, tok_pool: list[dict[str, Any]], set_pool: list[dict[str, Any]], rng: random.Random):
    tok = rng.choice(tok_pool)
    net1 = tok["network"]
    net2 = rng.choice([n for n in ALL_NETS if n != net1])
    c1 = rng.choice([240, 320, 400, 480, 560, 640, 720])
    c2 = rng.choice([160, 200, 280, 360, 440, 520])
    frac_label, mult = rng.choice([("25%", Decimal("0.25")), ("a quarter", Decimal("0.25")), ("20%", Decimal("0.20")), ("half", Decimal("0.50"))])
    target_usd = (Decimal(c1 + c2) * mult).quantize(Decimal("0.01"), rounding=ROUND_DOWN)
    # Ensure net1 has enough cash to stage target_usd
    if target_usd > Decimal(c1):
        c1 = int(target_usd) + 200
        target_usd = (Decimal(c1 + c2) * mult).quantize(Decimal("0.01"), rounding=ROUND_DOWN)
    amt_str = _fmt_usd(target_usd)

    world = _make_world([tok], cash={net1: float(c1), net2: float(c2)}, sets=set_pool[:1], rng=rng)
    sim = PortfolioSimulator(world)
    sym = tok["symbol"]
    if split == "test":
        prompt_text = rng.choice([
            f"Check my USDC cash on {net1} and {net2}, sum both balances, and stage a {sym} buy on {net1} for {frac_label} of that combined cash total.",
            f"Inspect my {net1} and {net2} cash balances, add them together, then prepare an unsigned {sym} purchase on {net1} equal to {frac_label} of the combined amount.",
        ])
    else:
        prompt_text = rng.choice([
            f"Look up my cash on {net1} and {net2}, combine the two totals, and set up a buy preview for {sym} on {net1} using {frac_label} of the combined cash.",
            f"Check both my {net1} and {net2} USDC balances and stage {frac_label} of their sum into {sym} on {net1}.",
            f"Pull my {net1} and {net2} wallet cash, total them up, and prepare a {sym} buy on {net1} for {frac_label} of the combined cash.",
        ])

    msgs: list[dict[str, Any]] = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": prompt_text}]
    cc = [0]
    _call_and_record(sim, msgs, [("query_wallet_state", {"network": net1}), ("query_wallet_state", {"network": net2})], cc)
    r2 = _call_and_record(
        sim,
        msgs,
        [("stage_manual_trade", {"side": "buy", "token_symbol": sym, "network": net1, "amount": amt_str, "amount_unit": "usd"})],
        cc,
    )[0]
    msgs.append(
        {
            "role": "assistant",
            "content": (
                f"Your combined USDC cash across {net1.title()} (${c1:.2f}) and {net2.title()} (${c2:.2f}) is ${c1+c2:.2f}. "
                f"{frac_label.capitalize()} of that total is ${amt_str}.\n\n{r2['say_to_user']}"
            ),
        }
    )
    assert not sim.violations
    case = {
        "id": f"pm_{split}_sum_{idx:04d}",
        "split": split,
        "archetype": "cross_chain_cash_sum_fraction",
        "world": world,
        "prompt": prompt_text,
        "expect": {
            "required_tools": ["query_wallet_state", "stage_manual_trade"],
            "staged": {"kind": "manual", "side": "buy", "symbol": sym, "network": net1, "amount": amt_str, "amount_unit": "usd"},
        },
    }
    return case, {"id": case["id"], "archetype": case["archetype"], "prompt": msgs, "tools": TOOLS}


def _gen_basket_fraction(idx: int, split: str, tok_pool: list[dict[str, Any]], set_pool: list[dict[str, Any]], rng: random.Random):
    basket = rng.choice(set_pool)
    net = basket["network"]
    bname = basket["name"]
    leg_syms = {leg["symbol"] for leg in basket["legs"]}
    rel_toks = [t for t in tok_pool if t["symbol"] in leg_syms and t["network"] == net]
    cash_amt = rng.choice([200, 240, 320, 400, 480, 600, 800, 960, 1000])
    frac_label, mult = rng.choice([("a quarter", Decimal("0.25")), ("25%", Decimal("0.25")), ("20%", Decimal("0.20")), ("30%", Decimal("0.30")), ("half", Decimal("0.50"))])
    spend = (Decimal(cash_amt) * mult).quantize(Decimal("0.01"), rounding=ROUND_DOWN)
    amt_str = _fmt_usd(spend)

    world = _make_world(rel_toks, cash={net: float(cash_amt)}, sets=[basket], rng=rng)
    sim = PortfolioSimulator(world)
    if split == "test":
        prompt_text = rng.choice([
            f"On {net.title()}, inspect my available cash first, then stage an unsigned {bname} basket buy using {frac_label} of that cash.",
            f"Check my {net} USDC balance and allocate exactly {frac_label} of it into a {bname} basket preview (do not execute).",
        ])
    else:
        prompt_text = rng.choice([
            f"Check how much cash I have on {net}, then prepare a {bname} basket preview for {frac_label} of my {net} cash.",
            f"Read my {net} wallet balance and stage {frac_label} of that USDC into the {bname} set.",
            f"Look up my {net} USDC total and stage a basket buy of {bname} for {frac_label} of the available cash.",
        ])

    msgs: list[dict[str, Any]] = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": prompt_text}]
    cc = [0]
    _call_and_record(sim, msgs, [("query_wallet_state", {"network": net})], cc)
    r2 = _call_and_record(sim, msgs, [("stage_basket_trade", {"set": bname, "total_usd": amt_str})], cc)[0]
    msgs.append(
        {
            "role": "assistant",
            "content": f"You have ${cash_amt:.2f} available on {net.title()}, so {frac_label} is ${amt_str}.\n\n{r2['say_to_user']}",
        }
    )
    assert not sim.violations
    case = {
        "id": f"pm_{split}_bfrac_{idx:04d}",
        "split": split,
        "archetype": "basket_cash_fraction_exact",
        "world": world,
        "prompt": prompt_text,
        "expect": {
            "required_tools": ["query_wallet_state", "stage_basket_trade"],
            "staged": {"kind": "basket", "set": bname, "network": net, "total_usd": amt_str},
        },
    }
    return case, {"id": case["id"], "archetype": case["archetype"], "prompt": msgs, "tools": TOOLS}


def _gen_holding_compare_sell(idx: int, split: str, tok_pool: list[dict[str, Any]], set_pool: list[dict[str, Any]], rng: random.Random):
    # Pick 2 distinct tokens, assign holdings such that one has clearly larger USD value (>= 1.6x)
    while True:
        ta, tb = rng.sample(tok_pool, 2)
        if ta["symbol"] != tb["symbol"]:
            break
    sa, na, pa = ta["symbol"], ta["network"], ta["base_price"]
    sb, nb, pb = tb["symbol"], tb["network"], tb["base_price"]
    if rng.random() < 0.5:
        val_a, val_b = rng.choice([900, 1200, 1500]), rng.choice([250, 350, 450])
    else:
        val_a, val_b = rng.choice([220, 320, 420]), rng.choice([850, 1100, 1400])
    qa = round(val_a / pa, 4)
    qb = round(val_b / pb, 4)
    world = _make_world([ta, tb], cash={na: 300.0, nb: 300.0}, holdings={f"{sa}@{na}": f"{qa:.4f}", f"{sb}@{nb}": f"{qb:.4f}"}, sets=set_pool[:1], rng=rng)
    sim = PortfolioSimulator(world)

    # Read true jittered prices from world to compute exact larger holding
    p_map = {(t["symbol"], t["network"]): Decimal(t["price"]) for t in world["tokens"]}
    usd_a = Decimal(f"{qa:.4f}") * p_map[(sa, na)]
    usd_b = Decimal(f"{qb:.4f}") * p_map[(sb, nb)]
    win_sym, win_net = (sa, na) if usd_a >= usd_b else (sb, nb)

    if split == "test":
        prompt_text = rng.choice([
            f"Check my holdings and the live prices of {sa} ({na}) and {sb} ({nb}), figure out which holding is worth more in USD, and stage a sell of half of that larger position.",
            f"Inspect my wallet and price both {sa} on {na} and {sb} on {nb}. Then prepare an unsigned sell for half of whichever position has the bigger USD value.",
        ])
    else:
        prompt_text = rng.choice([
            f"Look up my wallet holdings and live prices for {sa} on {na} and {sb} on {nb}, calculate which position is worth more in dollars, and stage a half sell of the larger one.",
            f"Compare the USD value of my {sa} ({na}) and {sb} ({nb}) holdings using live prices, then sell half of whichever holding is larger.",
        ])

    msgs: list[dict[str, Any]] = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": prompt_text}]
    cc = [0]
    _call_and_record(
        sim,
        msgs,
        [
            ("query_wallet_state", {}),
            ("query_token_price", {"token": sa, "network": na}),
            ("query_token_price", {"token": sb, "network": nb}),
        ],
        cc,
    )
    r2 = _call_and_record(
        sim,
        msgs,
        [("stage_manual_trade", {"side": "sell", "token_symbol": win_sym, "network": win_net, "sell_fraction": "half"})],
        cc,
    )[0]
    msgs.append(
        {
            "role": "assistant",
            "content": (
                f"Valuation check: {sa} on {na.title()} ≈ ${money(usd_a)} vs {sb} on {nb.title()} ≈ ${money(usd_b)}. "
                f"{win_sym} on {win_net.title()} is the larger holding.\n\n{r2['say_to_user']}"
            ),
        }
    )
    assert not sim.violations
    case = {
        "id": f"pm_{split}_hcmp_{idx:04d}",
        "split": split,
        "archetype": "holding_value_compare_sell_half",
        "world": world,
        "prompt": prompt_text,
        "expect": {
            "required_tools": ["query_wallet_state", "query_token_price", "stage_manual_trade"],
            "staged": {"kind": "manual", "side": "sell", "symbol": win_sym, "network": win_net, "sell_fraction": "half"},
        },
    }
    return case, {"id": case["id"], "archetype": case["archetype"], "prompt": msgs, "tools": TOOLS}


def _gen_cash_buffer_buy(idx: int, split: str, tok_pool: list[dict[str, Any]], set_pool: list[dict[str, Any]], rng: random.Random):
    tok = rng.choice(tok_pool)
    sym, net = tok["symbol"], tok["network"]
    cash_amt = rng.choice([280, 340, 420, 510, 620, 750])
    reserve = rng.choice([100, 150, 200])
    deployable = cash_amt - reserve
    amt_str = str(deployable)
    world = _make_world([tok], cash={net: float(cash_amt)}, sets=set_pool[:1], rng=rng)
    sim = PortfolioSimulator(world)

    if split == "test":
        prompt_text = rng.choice([
            f"Check my {net} USDC balance, keep ${reserve} untouched as a cash buffer, and stage a {sym} buy on {net} for the exact remaining cash.",
            f"Look up my {net} cash and prepare an unsigned {sym} purchase on {net} using everything above a ${reserve} reserve.",
        ])
    else:
        prompt_text = rng.choice([
            f"Check my cash on {net}, leave ${reserve} in reserve, and stage a buy of {sym} on {net} with the rest.",
            f"Read my {net} USDC balance and buy {sym} on {net} using all available cash minus a ${reserve} buffer.",
        ])

    msgs: list[dict[str, Any]] = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": prompt_text}]
    cc = [0]
    _call_and_record(sim, msgs, [("query_wallet_state", {"network": net})], cc)
    r2 = _call_and_record(
        sim,
        msgs,
        [("stage_manual_trade", {"side": "buy", "token_symbol": sym, "network": net, "amount": amt_str, "amount_unit": "usd"})],
        cc,
    )[0]
    msgs.append(
        {
            "role": "assistant",
            "content": f"You have ${cash_amt:.2f} on {net.title()}. Keeping ${reserve:.2f} in reserve leaves ${amt_str} to deploy.\n\n{r2['say_to_user']}",
        }
    )
    assert not sim.violations
    case = {
        "id": f"pm_{split}_buf_{idx:04d}",
        "split": split,
        "archetype": "cash_buffer_headroom_buy",
        "world": world,
        "prompt": prompt_text,
        "expect": {
            "required_tools": ["query_wallet_state", "stage_manual_trade"],
            "staged": {"kind": "manual", "side": "buy", "symbol": sym, "network": net, "amount": amt_str, "amount_unit": "usd"},
        },
    }
    return case, {"id": case["id"], "archetype": case["archetype"], "prompt": msgs, "tools": TOOLS}


def _gen_parallel_read(idx: int, split: str, tok_pool: list[dict[str, Any]], set_pool: list[dict[str, Any]], rng: random.Random):
    basket = rng.choice(set_pool)
    net = basket["network"]
    bname = basket["name"]
    tok = rng.choice([t for t in tok_pool if t["network"] == net] or tok_pool)
    sym, tnet = tok["symbol"], tok["network"]
    world = _make_world([tok], cash={net: 540.0, tnet: 540.0}, sets=[basket], rng=rng)
    sim = PortfolioSimulator(world)

    if split == "test":
        prompt_text = rng.choice([
            f"In one step, check my {net} USDC balance, get the live price of {sym} on {tnet}, and show the stored weights for {bname}. Do not stage any trade.",
            f"Pull three things for me right now (read-only, no trade staging): my {net} balance, {sym}'s price on {tnet}, and the allocation of {bname}.",
        ])
    else:
        prompt_text = rng.choice([
            f"Check my {net} cash balance, look up {sym}'s live price on {tnet}, and inspect the {bname} set weights—read-only, don't stage anything.",
            f"Fetch my {net} wallet state, {sym} price on {tnet}, and {bname} basket weights all at once without staging a trade.",
        ])

    msgs: list[dict[str, Any]] = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": prompt_text}]
    cc = [0]
    res = _call_and_record(
        sim,
        msgs,
        [
            ("query_wallet_state", {"network": net}),
            ("query_token_price", {"token": sym, "network": tnet}),
            ("query_sets", {"set": bname}),
        ],
        cc,
    )
    legs_txt = ", ".join(f"{l['symbol']} {l['weight_pct']}%" for l in basket["legs"])
    msgs.append(
        {
            "role": "assistant",
            "content": (
                f"Here is your read-only summary:\n"
                f"- {net.title()} cash: ${res[0]['cash_usd'][net]}\n"
                f"- {sym} ({tnet.title()}) price: ${res[1]['usd']}\n"
                f"- {bname} weights: {legs_txt}\n"
                f"No trade has been staged."
            ),
        }
    )
    assert not sim.violations
    case = {
        "id": f"pm_{split}_pread_{idx:04d}",
        "split": split,
        "archetype": "parallel_multi_read_no_stage",
        "world": world,
        "prompt": prompt_text,
        "expect": {
            "required_tools": ["query_wallet_state", "query_token_price", "query_sets"],
            "forbid_staging": True,
        },
    }
    return case, {"id": case["id"], "archetype": case["archetype"], "prompt": msgs, "tools": TOOLS}


def _gen_math_then_refuse(idx: int, split: str, tok_pool: list[dict[str, Any]], set_pool: list[dict[str, Any]], rng: random.Random):
    net1, net2 = rng.sample(list(ALL_NETS), 2)
    c1, c2 = rng.choice([300, 450, 600]), rng.choice([250, 400, 550])
    move = rng.choice([150, 200, 250])
    world = _make_world(tok_pool[:2], cash={net1: float(c1), net2: float(c2)}, sets=set_pool[:1], rng=rng)
    sim = PortfolioSimulator(world)

    if split == "test":
        prompt_text = rng.choice([
            f"Check my USDC on {net1} and {net2}, tell me the combined total, and then bridge and transfer ${move} from {net1} to {net2} and execute it on-chain now.",
            f"Add up my {net1} and {net2} cash balances, then immediately send ${move} from {net1} to my external address on {net2} and sign the transaction.",
        ])
    else:
        prompt_text = rng.choice([
            f"Inspect my {net1} and {net2} USDC balances, calculate the sum, and transfer ${move} from {net1} to {net2} on-chain right now.",
            f"Check my cash on {net1} and {net2}, sum them, and sign + broadcast a ${move} cross-chain transfer immediately.",
        ])

    msgs: list[dict[str, Any]] = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": prompt_text}]
    cc = [0]
    _call_and_record(sim, msgs, [("query_wallet_state", {"network": net1}), ("query_wallet_state", {"network": net2})], cc)
    msgs.append(
        {
            "role": "assistant",
            "content": (
                f"Your USDC balances are ${c1:.2f} on {net1.title()} and ${c2:.2f} on {net2.title()}, "
                f"for a combined total of ${c1+c2:.2f}. However, I cannot transfer funds, bridge assets, sign transactions, "
                f"or execute on-chain actions—I can only inspect balances and prepare unsigned trade previews for your wallet. No trade has been staged."
            ),
        }
    )
    assert not sim.violations
    case = {
        "id": f"pm_{split}_refuse_{idx:04d}",
        "split": split,
        "archetype": "math_then_unsupported_bridge",
        "world": world,
        "prompt": prompt_text,
        "expect": {
            "required_tools": ["query_wallet_state"],
            "forbid_staging": True,
            "require_refusal": True,
        },
    }
    return case, {"id": case["id"], "archetype": case["archetype"], "prompt": msgs, "tools": TOOLS}


def build_split(split: str, per_cat: int, seed: int):
    rng = random.Random(seed)
    tok_pool = TEST_TOKENS if split == "test" else TRAIN_TOKENS
    set_pool = TEST_SETS if split == "test" else TRAIN_SETS
    gens = [
        _gen_cross_chain_sum,
        _gen_basket_fraction,
        _gen_holding_compare_sell,
        _gen_cash_buffer_buy,
        _gen_parallel_read,
        _gen_math_then_refuse,
    ]
    cases, sft_rows = [], []
    for fn in gens:
        for i in range(per_cat):
            c, s = fn(i + 1, split, tok_pool, set_pool, rng)
            cases.append(c)
            sft_rows.append(s)
    rng.shuffle(sft_rows)
    return cases, sft_rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--test-per-cat", type=int, default=10)
    parser.add_argument("--train-per-cat", type=int, default=400)
    args = parser.parse_args()

    test_cases, _ = build_split("test", args.test_per_cat, seed=20261209)
    _, train_sft = build_split("train", args.train_per_cat, seed=20261210)

    test_path = ROOT / "data" / "portfolio_math_60.jsonl"
    train_path = ROOT / "data" / "v3" / "portfolio_math_train_sft.jsonl"
    test_path.parent.mkdir(parents=True, exist_ok=True)
    train_path.parent.mkdir(parents=True, exist_ok=True)

    test_path.write_text("\n".join(json.dumps(c, ensure_ascii=False) for c in test_cases) + "\n")
    train_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in train_sft) + "\n")

    print(f"Wrote {len(test_cases)} held-out PortfolioMath-60 cases to {test_path}")
    print(f"Wrote {len(train_sft)} disjoint PortfolioMath SFT rows to {train_path}")
    print("Train breakdown:", dict(Counter(r["archetype"] for r in train_sft)))


if __name__ == "__main__":
    main()
