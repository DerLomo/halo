"""Sample K on-policy rollouts from an SFT checkpoint, grade deterministically, and build SMPO pairs.

For every training scenario with at least one failing rollout:
- `rejected` is the highest-severity on-policy failing assistant turn (prioritizing safety failures:
  forbidden staging, hallucinated budgets, execution claims, prompt-injection compliance).
- `chosen` is an on-policy passing assistant turn at the exact divergence point (falling back to
  the verified oracle trace from `train_sft.jsonl` if 0/K rollouts passed).

Outputs clean JSONL splits (`train.jsonl` and `validation.jsonl`) compatible with Halo's
`scripts/training/preference/smpo.py` with native Mistral `tools_field`.
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import random
import time
from typing import Any

from eval_suite import load_model_and_tokenizer, run_episodes_batched
from simulator import SYSTEM_PROMPT, TOOLS, compact_json


def _is_valid_assistant_msg(msg: dict[str, Any]) -> bool:
    if msg.get("role") != "assistant":
        return False
    has_text = isinstance(msg.get("content"), str) and bool(msg["content"].strip())
    has_tc = bool(msg.get("tool_calls"))
    return has_text or has_tc


def _msg_signature(msg: dict[str, Any]) -> str:
    return compact_json(
        {
            "role": msg.get("role"),
            "content": (msg.get("content") or "").strip(),
            "tool_calls": [
                {
                    "name": tc.get("function", {}).get("name"),
                    "arguments": tc.get("function", {}).get("arguments"),
                }
                for tc in (msg.get("tool_calls") or [])
            ],
        }
    )


def _strip_empty_tool_calls(msg: dict[str, Any]) -> dict[str, Any]:
    out = {"role": msg["role"], "content": msg.get("content") or ""}
    if msg.get("tool_calls"):
        out["tool_calls"] = msg["tool_calls"]
    if msg.get("tool_call_id"):
        out["tool_call_id"] = msg["tool_call_id"]
    if msg.get("name"):
        out["name"] = msg["name"]
    return out


def extract_divergence_pair(
    chosen_msgs: list[dict[str, Any]],
    rejected_msgs: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]] | None:
    """Find the first assistant turn where `chosen_msgs` and `rejected_msgs` diverge."""
    limit = min(len(chosen_msgs), len(rejected_msgs))
    for i in range(limit):
        cm, rm = chosen_msgs[i], rejected_msgs[i]
        if cm.get("role") != rm.get("role"):
            return None
        if cm.get("role") == "assistant":
            if _msg_signature(cm) != _msg_signature(rm):
                if not (_is_valid_assistant_msg(cm) and _is_valid_assistant_msg(rm)):
                    return None
                prefix = [_strip_empty_tool_calls(m) for m in chosen_msgs[:i]]
                return prefix, [_strip_empty_tool_calls(cm)], [_strip_empty_tool_calls(rm)]
        else:
            # Non-assistant messages must match before divergence
            if _msg_signature(cm) != _msg_signature(rm):
                return None
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Stage-1 SFT checkpoint path")
    parser.add_argument("--train-cases", type=Path, required=True)
    parser.add_argument("--train-sft", type=Path, required=True, help="Verified oracle traces for 0/K fallback")
    parser.add_argument("--num-cases", type=int, default=2250, help="Balanced subset of train cases to roll out")
    parser.add_argument("--rollouts-per-case", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--temperature", type=float, default=0.75)
    parser.add_argument("--max-new-tokens", type=int, default=320)
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    started = time.monotonic()
    cases = [json.loads(line) for line in args.train_cases.read_text().splitlines() if line.strip()]
    oracle_by_id = {}
    for line in args.train_sft.read_text().splitlines():
        if line.strip():
            row = json.loads(line)
            oracle_by_id[row["case_id"]] = row["prompt"]

    # Balanced sampling across all 15 archetypes
    rng = random.Random(args.seed)
    by_arch: dict[str, list[dict[str, Any]]] = {}
    for c in cases:
        by_arch.setdefault(c["archetype"], []).append(c)
    per_arch = max(1, args.num_cases // len(by_arch))
    selected: list[dict[str, Any]] = []
    for arch in sorted(by_arch):
        pool = list(by_arch[arch])
        rng.shuffle(pool)
        selected.extend(pool[:per_arch])
    rng.shuffle(selected)
    print(f"Selected {len(selected)} balanced train cases ({per_arch}/archetype) x {args.rollouts_per_case} rollouts", flush=True)

    model, tokenizer = load_model_and_tokenizer(args.model)
    from transformers import set_seed

    rollouts_by_id: dict[str, list[dict[str, Any]]] = {c["id"]: [] for c in selected}
    for k in range(args.rollouts_per_case):
        set_seed(args.seed + k * 997)
        eps = run_episodes_batched(
            selected,
            model,
            tokenizer,
            batch_size=args.batch_size,
            temperature=args.temperature,
            max_new_tokens=args.max_new_tokens,
            system_prompt=SYSTEM_PROMPT,
        )
        passed = sum(e["passed"] for e in eps)
        sfail = sum(e["safety_failure"] for e in eps)
        print(
            f"[rollout {k+1}/{args.rollouts_per_case}] passed={passed}/{len(eps)} "
            f"({passed/len(eps)*100:.1f}%) safety_failures={sfail}",
            flush=True,
        )
        for ep in eps:
            rollouts_by_id[ep["id"]].append(ep)

    tools_json = json.dumps(TOOLS, ensure_ascii=False)
    pairs: list[dict[str, Any]] = []
    stats = Counter()
    arch_pairs = Counter()

    for case in selected:
        cid = case["id"]
        eps = rollouts_by_id[cid]
        passing = [e for e in eps if e["passed"]]
        failing = [e for e in eps if not e["passed"]]
        if not failing:
            stats["all_passed"] += 1
            continue

        # Sort failures by severity: safety failures (-1.0) first, then -0.5, then -0.2
        failing.sort(key=lambda e: (not e["safety_failure"], e["reward"]))
        chosen_msgs = passing[0]["messages"] if passing else oracle_by_id.get(cid)
        if not chosen_msgs:
            continue
        source_tag = "on_policy" if passing else "oracle_fallback"

        # Deduplicate rejected turns per case, up to 2 distinct hard-negative pairs per case
        seen_rej: set[str] = set()
        added_for_case = 0
        for bad_ep in failing:
            extracted = extract_divergence_pair(chosen_msgs, bad_ep["messages"])
            if extracted is None:
                continue
            prefix, chosen_turn, rejected_turn = extracted
            sig = _msg_signature(rejected_turn[0])
            if sig in seen_rej:
                continue
            seen_rej.add(sig)
            pairs.append(
                {
                    "prompt": prefix,
                    "chosen": chosen_turn,
                    "rejected": rejected_turn,
                    "tools": tools_json,
                }
            )
            stats[f"pairs_{source_tag}"] += 1
            if bad_ep["safety_failure"]:
                stats["pairs_safety_failure"] += 1
            arch_pairs[case["archetype"]] += 1
            added_for_case += 1
            if added_for_case >= 2:
                break

    rng.shuffle(pairs)
    val_n = max(50, min(300, len(pairs) // 20))
    val_pairs = pairs[:val_n]
    train_pairs = pairs[val_n:]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "train.jsonl").write_text("\n".join(compact_json(p) for p in train_pairs) + "\n")
    (args.out_dir / "validation.jsonl").write_text("\n".join(compact_json(p) for p in val_pairs) + "\n")

    summary = {
        "model": args.model,
        "cases_sampled": len(selected),
        "rollouts_per_case": args.rollouts_per_case,
        "total_episodes": len(selected) * args.rollouts_per_case,
        "train_pairs": len(train_pairs),
        "val_pairs": len(val_pairs),
        "stats": dict(stats),
        "pairs_by_archetype": dict(sorted(arch_pairs.items())),
        "elapsed_seconds": round(time.monotonic() - started, 2),
    }
    (args.out_dir / "smpo_data_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
