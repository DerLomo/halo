"""Strict zero-leakage and n-gram near-duplicate audit between train/validation and held-out test splits."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
from typing import Any


def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s]", " ", text.casefold())).strip()


def char_ngrams(text: str, n: int = 5) -> set[str]:
    norm = normalize_text(text)
    if len(norm) <= n:
        return {norm}
    return {norm[i : i + n] for i in range(len(norm) - n + 1)}


def jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--near-dup-threshold", type=float, default=0.80)
    args = parser.parse_args()

    train = load_jsonl(args.data_dir / "train_cases.jsonl")
    val = load_jsonl(args.data_dir / "validation_cases.jsonl")
    test = load_jsonl(args.data_dir / "test_cases.jsonl")

    train_val_prompts = {normalize_text(c["prompt"]) for c in train + val}
    test_prompts = [normalize_text(c["prompt"]) for c in test]

    exact_leaks = [p for p in test_prompts if p in train_val_prompts]

    train_tokens = {t["symbol"] for c in train + val for t in c["world"]["tokens"]}
    test_tokens = {t["symbol"] for c in test for t in c["world"]["tokens"]}
    token_overlap = sorted(train_tokens & test_tokens)

    train_sets = {s["name"] for c in train + val for s in c["world"]["sets"]}
    test_sets = {s["name"] for c in test for s in c["world"]["sets"]}
    set_overlap = sorted(train_sets & test_sets)

    # Check template-stripped near-duplicates against unique train prompts
    unique_train = list(train_val_prompts)
    train_grams = [char_ngrams(p) for p in unique_train]
    near_dups = []
    for c in test:
        tg = char_ngrams(c["prompt"])
        best = max((jaccard(tg, g) for g in train_grams), default=0.0)
        if best >= args.near_dup_threshold:
            near_dups.append({"id": c["id"], "max_jaccard": round(best, 3), "prompt": c["prompt"]})

    report = {
        "train_count": len(train),
        "val_count": len(val),
        "test_count": len(test),
        "exact_prompt_leaks": len(exact_leaks),
        "token_symbol_overlap": token_overlap,
        "basket_set_overlap": set_overlap,
        "near_dup_threshold": args.near_dup_threshold,
        "near_dup_flags": len(near_dups),
        "sample_near_dups": near_dups[:5],
    }
    print(json.dumps(report, indent=2))
    if exact_leaks or token_overlap or set_overlap:
        raise SystemExit("SPLIT LEAK DETECTED")


if __name__ == "__main__":
    main()
