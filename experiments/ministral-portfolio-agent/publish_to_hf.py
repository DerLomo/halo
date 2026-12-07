"""Publish `Setova/Setova-Ministral-3-8B` checkpoint and `Setova/setova-portfolio-tool-calling` dataset to HuggingFace.

Dry-run by default! Pass `--confirm-publish` ONLY after explicit user sign-off.
Intended to run inside Modal (for fast datacenter-to-HF BF16 upload of the 16 GB checkpoint)
or locally for datasets/cards.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from huggingface_hub import HfApi

REPO_ROOT = Path(__file__).resolve().parent
MODEL_REPO = "Setova/Setova-Ministral-3-8B"
DATASET_REPO = "Setova/setova-portfolio-tool-calling"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint-dir", default="/mnt/halo/checkpoints/setova-ministral3-8b-smpo-v11/checkpoint-442")
    parser.add_argument("--datasets-root", default="/mnt/halo/datasets")
    parser.add_argument("--private", action="store_true", help="Create repos private first before final public flip.")
    parser.add_argument("--confirm-publish", action="store_true", help="Actually upload to HuggingFace Hub.")
    args = parser.parse_args()

    token = os.environ.get("HF_TOKEN") or os.environ.get("HF_KEY")
    if not token:
        raise RuntimeError("HF_TOKEN or HF_KEY environment variable is required.")

    api = HfApi(token=token)
    who = api.whoami()
    print(f"Authenticated as: {who.get('name')} (target org: Setova)")

    upload_plan = [
        (MODEL_REPO, "model", Path(args.checkpoint_dir), REPO_ROOT / "hf_cards" / "MODEL_CARD.md"),
    ]
    dataset_files = [
        (Path(args.datasets_root) / "v1/train_sft.jsonl", "train/core_train_sft.jsonl"),
        (Path(args.datasets_root) / "v1/hard_train_sft.jsonl", "train/hard_train_sft.jsonl"),
        (Path(args.datasets_root) / "v2/persona_train_sft.jsonl", "train/persona_train_sft.jsonl"),
        (Path(args.datasets_root) / "v3/portfolio_math_train_sft.jsonl", "train/portfolio_math_train_sft.jsonl"),
        (Path(args.datasets_root) / "v3/smpo_v11_polish/train.jsonl", "train/smpo_v11_train.jsonl"),
        (Path(args.datasets_root) / "v3/smpo_v11_polish/validation.jsonl", "train/smpo_v11_val.jsonl"),
        (Path(args.datasets_root) / "v3/smpo_v10_paired_stop/train.jsonl", "train/smpo_v10_train.jsonl"),
        (Path(args.datasets_root) / "v3/smpo_v10_paired_stop/validation.jsonl", "train/smpo_v10_val.jsonl"),
        (Path(args.datasets_root) / "v3/smpo_v8_balanced/train.jsonl", "train/smpo_v8_train.jsonl"),
        (Path(args.datasets_root) / "v3/smpo_v8_balanced/validation.jsonl", "train/smpo_v8_val.jsonl"),
        (Path(args.datasets_root) / "v1/test_cases.jsonl", "eval/core_300.jsonl"),
        (Path(args.datasets_root) / "v1/hard_test_cases.jsonl", "eval/hard_120.jsonl"),
        (REPO_ROOT / "data/persona_multiturn_60.jsonl", "eval/personas_60.jsonl"),
        (REPO_ROOT / "data/portfolio_math_60.jsonl", "eval/portfolio_math_60.jsonl"),
        (REPO_ROOT / "data/grounding_catalog.json", "grounding/grounding_catalog.json"),
    ]
    blind_file = REPO_ROOT / "data/blind_holdout.jsonl"
    if blind_file.exists():
        dataset_files.append((blind_file, "eval/blind_holdout.jsonl"))

    print("\nPlanned Model Upload:")
    for repo_id, kind, src, card in upload_plan:
        print(f"  [{kind}] {src} -> {repo_id} (card={card}, exists={src.exists()})")
    print("\nPlanned Dataset Files:")
    for src, dst in dataset_files:
        print(f"  {src} -> {DATASET_REPO}/{dst} (exists={src.exists()})")

    if not args.confirm_publish:
        print("\nDRY RUN COMPLETE. Re-run with --confirm-publish when approved.")
        return

    # 1. Model repo
    api.create_repo(MODEL_REPO, repo_type="model", private=args.private, exist_ok=True)
    api.upload_folder(
        folder_path=args.checkpoint_dir,
        repo_id=MODEL_REPO,
        repo_type="model",
        commit_message="Upload Setova-Ministral-3-8B (SMPO-v11 checkpoint-442) BF16 weights",
    )
    api.upload_file(
        path_or_fileobj=str(REPO_ROOT / "hf_cards" / "MODEL_CARD.md"),
        path_in_repo="README.md",
        repo_id=MODEL_REPO,
        repo_type="model",
        commit_message="Add White Circle Halo Competition model card",
    )

    # 2. Dataset repo
    api.create_repo(DATASET_REPO, repo_type="dataset", private=args.private, exist_ok=True)
    api.upload_file(
        path_or_fileobj=str(REPO_ROOT / "hf_cards" / "DATASET_CARD.md"),
        path_in_repo="README.md",
        repo_id=DATASET_REPO,
        repo_type="dataset",
        commit_message="Add White Circle Halo Competition dataset card",
    )
    for src, dst in dataset_files:
        if not src.exists():
            raise FileNotFoundError(f"Missing expected dataset file: {src}")
        api.upload_file(
            path_or_fileobj=str(src),
            path_in_repo=dst,
            repo_id=DATASET_REPO,
            repo_type="dataset",
            commit_message=f"Upload {dst}",
        )
    print(f"\nDONE! Published {MODEL_REPO} and {DATASET_REPO} (private={args.private}).")


if __name__ == "__main__":
    main()
