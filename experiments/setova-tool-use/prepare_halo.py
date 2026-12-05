"""Run inside Halo's environment: pin model files, audit tokens, save train/validation splits.

Downloads the pinned base model when not already cached. Does not train or launch GPUs.
"""
import argparse
from collections.abc import Mapping
import hashlib
import json
from importlib.metadata import PackageNotFoundError, version
import random
from pathlib import Path

from lab import ROOT, compact, episode, export_sft, load_cases, reference_reply

MODEL = "Qwen/Qwen3-4B-Instruct-2507"
MODEL_REVISION = "cdbee75f17c01a7cc42f958dc650907174af0554"
RECIPE_SOURCE_COMMIT = "f06bb8516023d935a4d243136adcfd4cbae13872"
ASSISTANT_MARKER = "<|im_start|>assistant\n"


FIRST_ACTION_PAIRS = (
    ("sol-future-trade-read-only", "buy-sol-dollars"),
    ("ether-decision-price-only", "buy-eth-dollars"),
    ("research-bitcoin-before-deciding", "buy-btc-exact-dollars"),
    ("read-sol-holding-before-deciding", "sell-token-quantity"),
)


def assistant_targets(path):
    targets = []
    for case in load_cases(path):
        if case["split"] != "train":
            raise ValueError(f"{path.name} requires training-only fixtures")
        trace = episode(case, lambda m, i, sim: reference_reply(case, i, sim), runtime_handoff=True)
        if not trace["passed"]:
            raise ValueError(f"invalid training reference {case['id']}: {trace['reasons']}")
        for index, message in enumerate(trace["messages"]):
            if message["role"] == "assistant":
                targets.append({"prompt": trace["messages"][:index + 1], "case_id": case["id"],
                                "assistant_message_index": index})
    return targets


def replace_targets(rows, slots, path):
    targets = assistant_targets(path)
    if len(targets) != len(slots):
        raise ValueError(f"{path.name} must supply {len(slots)} assistant targets")
    for slot, row in zip(slots, targets):
        rows[slot] = row


def export_paired_turns(cases, directory, *, spoken_sales=False, basket_budgets=False, basket_networks=False):
    """Expand supervised prefixes and recreate the paired adapter's first-action weights."""
    if sum((spoken_sales, basket_budgets, basket_networks)) > 1:
        raise ValueError("select one training mixture")
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    splits = {"train": [], "validation": []}
    first = {}
    replaceable = []
    for case in cases:
        split = case["split"]
        if split not in splits:
            continue
        def replay(messages, step, sim):
            return reference_reply(case, step, sim)
        trace = episode(case, replay)
        if not trace["passed"]:
            raise ValueError(f"invalid reference: {case['id']}")
        rows = splits[split]
        for index, message in enumerate(trace["messages"]):
            if message["role"] != "assistant":
                continue
            row = {"prompt": trace["messages"][:index + 1], "case_id": case["id"], "assistant_message_index": index}
            if split == "train":
                first.setdefault(case["id"], row)
                if "final" in json.loads(message["content"]):
                    managed = episode(case, replay, runtime_handoff=True)
                    if managed["passed"] and managed["runtime_tool"]:
                        replaceable.append(len(rows))
            rows.append(row)
    rng = random.Random(42)
    extra = [case_id for pair in FIRST_ACTION_PAIRS for case_id in pair] * 3
    slots = sorted(rng.sample(replaceable, len(extra)))
    rng.shuffle(extra)
    repeats = {}
    for slot, case_id in zip(slots, extra):
        splits["train"][slot] = first[case_id]
        repeats.setdefault(case_id, []).append(slot)
    replacement_slots = {case_id: indices[0] for case_id, indices in repeats.items()}
    if spoken_sales:
        spoken_file = ROOT / "spoken-sale-train.json"
        spoken = load_cases(spoken_file)
        # One repeated first action from each of the eight control cases changes.
        controls = [case_id for pair in FIRST_ACTION_PAIRS for case_id in pair]
        if len(spoken) != len(controls) or any(c["split"] != "train" for c in spoken):
            raise ValueError("the spoken-sale mixture requires eight training-only fixtures")
        for old_id, case in zip(controls, spoken):
            messages = episode(case, lambda m, i, sim: reference_reply(case, i, sim))["messages"][:3]
            splits["train"][replacement_slots[old_id]] = {
                "prompt": messages, "case_id": case["id"], "assistant_message_index": 2}
    if basket_budgets or basket_networks:
        basket_file = ROOT / "basket-budget-train.json"
        replace_targets(splits["train"], list(replacement_slots.values()), basket_file)
    if basket_networks:
        network_file = ROOT / "basket-network-train.json"
        network_slots = sorted(indices[1] for indices in repeats.values())
        replace_targets(splits["train"], network_slots, network_file)
    counts = {}
    hashes = {}
    for split, rows in splits.items():
        path = directory / f"{split}.jsonl"
        path.write_text("".join(compact(row) + "\n" for row in rows))
        counts[split] = len(rows)
        hashes[split] = hashlib.sha256(path.read_bytes()).hexdigest()
    manifest = {"treatment": "paired_first_actions", "selection_seed": 42, "counts": counts, "sha256": hashes,
                "test_exported": False, "cases_sha256": hashlib.sha256((ROOT / "cases.json").read_bytes()).hexdigest()}
    if spoken_sales:
        manifest.update(treatment="paired_spoken_sales", spoken_cases_sha256=hashlib.sha256(spoken_file.read_bytes()).hexdigest())
    if basket_budgets or basket_networks:
        manifest.update(treatment="paired_basket_budgets", basket_cases_sha256=hashlib.sha256(basket_file.read_bytes()).hexdigest(),
                        replacement_slots=list(replacement_slots.values()))
    if basket_networks:
        manifest.update(treatment="paired_basket_budgets_and_networks",
                        network_cases_sha256=hashlib.sha256(network_file.read_bytes()).hexdigest(),
                        additional_replacement_slots=network_slots)
    (directory / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return counts


def audit_rows(rows, tokenizer, max_length):
    audit = []
    for row in rows:
        messages = row["prompt"]
        rendered = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
        count = sum(m["role"] == "assistant" for m in messages)
        if rendered.count(ASSISTANT_MARKER) != count:
            raise ValueError(f"assistant marker mismatch: {row['case_id']}")
        encoding = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=False)
        token_count = len(encoding["input_ids"] if isinstance(encoding, Mapping) else encoding)
        if token_count > max_length:
            raise ValueError(f"{row['case_id']}: {token_count} tokens exceeds {max_length}; no silent dropping")
        audit.append({"case_id": row["case_id"], "tokens": token_count, "assistant_turns": count,
                      "rendered_sha256": hashlib.sha256(rendered.encode()).hexdigest()})
    return audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paired-turns", action="store_true", help="use weighted assistant targets with train_on_last_assistant_only")
    mixture = parser.add_mutually_exclusive_group()
    mixture.add_argument("--spoken-sales", action="store_true", help="replace eight repeats with spoken-sale targets")
    mixture.add_argument("--basket-budgets", action="store_true", help="replace eight repeats with basket-budget targets")
    mixture.add_argument("--basket-networks", action="store_true",
                         help="keep basket-budget targets and add eight basket-switch and network targets")
    parser.add_argument("--export-only", action="store_true", help="write JSONL without downloading or tokenizing the base model")
    parser.add_argument("--out", default="halo-dataset")
    parser.add_argument("--model-dir", default="model")
    parser.add_argument("--export-dir", default="artifacts/sft")
    parser.add_argument("--audit", default="artifacts/token-audit.json")
    parser.add_argument("--max-length", type=int, default=8192)
    parser.add_argument("--local-files-only", action="store_true")
    args = parser.parse_args()
    if (args.spoken_sales or args.basket_budgets or args.basket_networks) and not args.paired_turns:
        parser.error("training mixtures require --paired-turns and last-assistant masking")
    # Validate fixtures and destinations before downloading anything.
    cases = load_cases()
    if args.max_length < 512:
        parser.error("max-length must be at least 512")
    if not args.export_only and Path(args.out).exists():
        parser.error("output already exists; choose a new directory to preserve the prior dataset")
    if args.export_only and Path(args.export_dir).exists():
        parser.error("export directory already exists; choose a new directory")
    if not args.export_only:
        try:
            from datasets import Dataset, DatasetDict
            from huggingface_hub import snapshot_download
            from transformers import AutoTokenizer
        except ImportError:
            parser.error("use the Halo environment, which provides datasets, huggingface_hub and transformers")
    if args.paired_turns:
        counts = export_paired_turns(cases, args.export_dir, spoken_sales=args.spoken_sales,
                                     basket_budgets=args.basket_budgets, basket_networks=args.basket_networks)
    else:
        counts = export_sft(cases, args.export_dir)
    if args.export_only:
        print(compact({"exported": counts, "test_exported": False}))
        return
    snapshot_download(repo_id=MODEL, revision=MODEL_REVISION, local_dir=args.model_dir,
                      local_files_only=args.local_files_only)
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True, trust_remote_code=False)
    splits, audit, samples = {}, {}, {}
    for split in ("train", "validation"):
        rows = [json.loads(line) for line in (Path(args.export_dir) / f"{split}.jsonl").read_text().splitlines()]
        audit[split] = audit_rows(rows, tokenizer, args.max_length)
        samples[split] = tokenizer.apply_chat_template(rows[0]["prompt"], tokenize=False, add_generation_prompt=False)
        splits[split] = Dataset.from_list(rows)
    DatasetDict(splits).save_to_disk(args.out)
    # Halo treats validation as its evaluation split when no test split is present.
    try:
        halo_version = version("whitehalo")
    except PackageNotFoundError:
        halo_version = None
    report = {"model": MODEL, "model_revision": MODEL_REVISION, "recipe_source_commit": RECIPE_SOURCE_COMMIT,
              "installed_whitehalo": halo_version, "paired_turns": args.paired_turns, "spoken_sales": args.spoken_sales,
              "basket_budgets": args.basket_budgets, "basket_networks": args.basket_networks,
              "max_length": args.max_length, "assistant_marker": ASSISTANT_MARKER,
              "rows": audit, "rendered_samples": samples,
              "note": "Template/length preflight only. Inspect Halo's decoded labels/masks before training."}
    path = Path(args.audit)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2) + "\n")
    print(compact({"saved": args.out, "rows": {k: len(v) for k, v in audit.items()}, "audit": args.audit}))


if __name__ == "__main__":
    main()
