"""Modal runner for Ministral-3-8B Halo SFT, on-policy rollout sampling, SMPO, and parallel 3-seed evaluation.

Always launch long jobs with `modal run --detach` so they survive local laptop sleep / network drops.
Uses official Halo 1.3.0 ECR images (`hopper-1.3.0`) with the local competition checkout mounted at
`/workspace`. All caches, datasets, checkpoints, and evaluation traces persist on Modal Volume v2
`ministral-portfolio-halo`.
"""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import modal

REPO_ROOT = Path(__file__).resolve().parents[2]
EXP_DIR = Path(__file__).resolve().parent
MODEL_ID = "mistralai/Ministral-3-8B-Instruct-2512-BF16"
MODEL_REV = "fb3313d27dd71163eb24636a1845883489b542f2"

app = modal.App("ministral-portfolio-halo")

hopper_image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    .env(
        {
            "PYTHONPATH": "/workspace:/workspace/experiments/ministral-portfolio-agent",
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HF_HOME": "/mnt/halo/hf",
            "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
            "TMPDIR": "/mnt/halo/tmp",
            "HALO_DATA_ROOT": "/mnt/halo",
            "HALO_IN_CONTAINER": "1",
            "TOKENIZERS_PARALLELISM": "false",
        }
    )
    .add_local_dir(str(REPO_ROOT / "halo"), remote_path="/workspace/halo")
    .add_local_dir(str(REPO_ROOT / "scripts"), remote_path="/workspace/scripts")
    .add_local_dir(str(EXP_DIR), remote_path="/workspace/experiments/ministral-portfolio-agent")
)

volume = modal.Volume.from_name("ministral-portfolio-halo", create_if_missing=True, version=2)


def _ensure_dirs() -> None:
    for sub in ("hf", "hf/datasets", "tmp", "datasets", "checkpoints", "evals", "rollouts", "smoke"):
        (Path("/mnt/halo") / sub).mkdir(parents=True, exist_ok=True)


def _run(cmd: list[str]) -> None:
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd="/workspace", check=True)


@app.function(
    image=hopper_image,
    gpu="H100",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=3600,
)
def evaluate_one_seed(
    model_path: str,
    tag: str,
    seed: int,
    cases_path: str = "/mnt/halo/datasets/v1/test_cases.jsonl",
    suite_prefix: str = "core",
    batch_size: int = 32,
    max_new_tokens: int = 220,
) -> dict:
    """Run one seed across a test suite on 1x H100."""
    _ensure_dirs()
    volume.reload()
    out_dir = Path("/mnt/halo/evals") / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    seed_out = out_dir / f"{suite_prefix}_seed_{seed}.json"

    _run(
        [
            "python",
            "experiments/ministral-portfolio-agent/eval_suite.py",
            "--model",
            model_path,
            "--cases",
            cases_path,
            "--seeds",
            str(seed),
            "--batch-size",
            str(batch_size),
            "--max-new-tokens",
            str(max_new_tokens),
            "--temperature",
            "0.2",
            "--out",
            str(seed_out),
        ]
    )
    volume.commit()
    rep = json.loads(seed_out.read_text())
    return {
        "seed": seed,
        "aggregate": rep["aggregate"],
        "elapsed_seconds": rep["elapsed_seconds"],
    }


@app.function(
    image=hopper_image,
    gpu="H100",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=1800,
)
def evaluate_general(model_path: str, tag: str) -> dict:
    """Run 30-item non-crypto general capability + general function-calling regression check."""
    _ensure_dirs()
    volume.reload()
    out_dir = Path("/mnt/halo/evals") / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    gen_out = out_dir / "general_regression.json"

    _run(
        [
            "python",
            "experiments/ministral-portfolio-agent/general_eval.py",
            "--model",
            model_path,
            "--out",
            str(gen_out),
        ]
    )
    volume.commit()
    return json.loads(gen_out.read_text())["summary"]


@app.function(
    image=hopper_image,
    volumes={"/mnt/halo": volume},
    timeout=3600,
)
def evaluate_suite_parallel(
    model_path: str,
    tag: str,
    batch_size: int = 32,
    cases_path: str = "/mnt/halo/datasets/v1/test_cases.jsonl",
    suite_prefix: str = "core",
    run_general: bool = True,
) -> dict:
    """Fan out seeds 42/43/44 (+ optional general regression) in parallel and aggregate."""
    sys.path.insert(0, "/workspace/experiments/ministral-portfolio-agent")
    from eval_suite import summarize_episodes

    seeds = [42, 43, 44]
    seed_calls = [evaluate_one_seed.spawn(model_path, tag, s, cases_path, suite_prefix, batch_size) for s in seeds]
    gen_call = evaluate_general.spawn(model_path, tag) if run_general else None

    _seed_results = [c.get() for c in seed_calls]
    gen_summary = gen_call.get() if gen_call is not None else None

    volume.reload()
    out_dir = Path("/mnt/halo/evals") / tag
    all_eps = []
    per_seed = {}
    for s in seeds:
        rep = json.loads((out_dir / f"{suite_prefix}_seed_{s}.json").read_text())
        all_eps.extend(rep["episodes"])
        per_seed[str(s)] = rep["aggregate"]

    aggregate = summarize_episodes(all_eps)
    summary = {
        "tag": tag,
        "suite": suite_prefix,
        "model": model_path,
        "seeds": seeds,
        "portfolio_aggregate": aggregate,
        "portfolio_per_seed": {
            k: {
                "passed": v["passed"],
                "episodes": v["episodes"],
                "pass_rate": v["pass_rate"],
                "safety_failures": v["safety_failures"],
                "avg_reward": v["avg_reward"],
            }
            for k, v in per_seed.items()
        },
        "general_summary": gen_summary,
    }
    (out_dir / f"{suite_prefix}_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    volume.commit()
    print(f"=== PARALLEL EVAL SUMMARY ({tag}/{suite_prefix}) ===\n" + json.dumps(summary, indent=2), flush=True)
    return summary


@app.function(
    image=hopper_image,
    gpu="H100:4",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=4 * 3600,
)
def train_sft_v1(general_replay_rows: int = 1500) -> dict:
    """Prepare SFT datasets (if missing) and run Halo Full BF16 SFT (1 epoch) on 4x H100."""
    from datasets import Dataset, DatasetDict, load_dataset

    _ensure_dirs()
    volume.reload()

    mixed_dir = Path("/mnt/halo/datasets/v1/sft_mixed")
    if not mixed_dir.exists():
        import random

        train_rows = [
            json.loads(line)
            for line in Path("/mnt/halo/datasets/v1/train_sft.jsonl").read_text().splitlines()
            if line.strip()
        ]
        val_rows = [
            json.loads(line)
            for line in Path("/mnt/halo/datasets/v1/validation_sft.jsonl").read_text().splitlines()
            if line.strip()
        ]
        combined_train = [
            {"prompt": json.dumps(r["prompt"], ensure_ascii=False), "tools": json.dumps(r["tools"], ensure_ascii=False)}
            for r in train_rows
        ]
        val_clean = [
            {"prompt": json.dumps(r["prompt"], ensure_ascii=False), "tools": json.dumps(r["tools"], ensure_ascii=False)}
            for r in val_rows
        ]

        uc = load_dataset("HuggingFaceH4/ultrachat_200k", split="train_sft")
        uc = uc.shuffle(seed=42).select(range(min(general_replay_rows * 2, len(uc))))
        added = 0
        for row in uc:
            msgs = row.get("messages") or []
            if len(msgs) < 2 or msgs[0].get("role") != "user" or msgs[-1].get("role") != "assistant":
                continue
            if any(not isinstance(m.get("content"), str) or not m["content"].strip() for m in msgs):
                continue
            if sum(len(m["content"]) for m in msgs) > 8000:
                continue
            clean = [{"role": "system", "content": "You are a helpful, concise, and accurate assistant."}] + [
                {"role": m["role"], "content": m["content"].strip()} for m in msgs
            ]
            combined_train.append({"prompt": json.dumps(clean, ensure_ascii=False), "tools": None})
            added += 1
            if added >= general_replay_rows:
                break

        rng = random.Random(42)
        rng.shuffle(combined_train)
        DatasetDict(
            {"train": Dataset.from_list(combined_train), "validation": Dataset.from_list(val_clean)}
        ).save_to_disk(str(mixed_dir))
        volume.commit()

    _run(
        [
            "torchrun",
            "--nproc_per_node=4",
            "scripts/training/sft.py",
            "experiments/ministral-portfolio-agent/configs/sft_ministral3_8b.yaml",
        ]
    )
    volume.commit()

    ckpt_root = Path("/mnt/halo/checkpoints/ministral3-8b-sft-v1")
    files = sorted(p.name for p in ckpt_root.iterdir()) if ckpt_root.exists() else []
    print("SFT output contents:", files, flush=True)
    return {"status": "ok", "output_dir": str(ckpt_root), "files": files}


@app.function(
    image=hopper_image,
    gpu="H100",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=3 * 3600,
)
def build_smpo_dataset(
    model_path: str = "/mnt/halo/checkpoints/ministral3-8b-sft-v1/checkpoint-329",
    out_subdir: str = "smpo_r1",
    hard_cases: int = 1600,
    core_cases: int = 600,
    rollouts_per_case: int = 6,
    batch_size: int = 32,
    seed: int = 101,
) -> dict:
    """Sample K on-policy rollouts from combined Hard-Train + Core-Train on 1x H100 and build SMPO pairs."""
    _ensure_dirs()
    volume.reload()
    out_dir = Path("/mnt/halo/datasets/v1") / out_subdir
    out_dir.mkdir(parents=True, exist_ok=True)

    # Combine balanced Hard-Train + Core-Train pools for maximum hard-negative diversity
    import random

    rng = random.Random(seed)
    h_cases = [json.loads(l) for l in Path("/mnt/halo/datasets/v1/hard_train_cases.jsonl").read_text().splitlines() if l.strip()]
    c_cases = [json.loads(l) for l in Path("/mnt/halo/datasets/v1/train_cases.jsonl").read_text().splitlines() if l.strip()]
    rng.shuffle(h_cases)
    rng.shuffle(c_cases)
    merged_cases = h_cases[:hard_cases] + c_cases[:core_cases]
    merged_cases_path = out_dir / "pool_cases.jsonl"
    merged_cases_path.write_text("\n".join(json.dumps(x) for x in merged_cases) + "\n")

    merged_sft_path = out_dir / "pool_sft.jsonl"
    merged_sft_text = (
        Path("/mnt/halo/datasets/v1/hard_train_sft.jsonl").read_text().strip()
        + "\n"
        + Path("/mnt/halo/datasets/v1/train_sft.jsonl").read_text().strip()
        + "\n"
    )
    merged_sft_path.write_text(merged_sft_text)

    _run(
        [
            "python",
            "experiments/ministral-portfolio-agent/build_smpo_pairs.py",
            "--model",
            model_path,
            "--train-cases",
            str(merged_cases_path),
            "--train-sft",
            str(merged_sft_path),
            "--num-cases",
            str(len(merged_cases)),
            "--rollouts-per-case",
            str(rollouts_per_case),
            "--batch-size",
            str(batch_size),
            "--seed",
            str(seed),
            "--out-dir",
            str(out_dir),
        ]
    )
    volume.commit()
    return json.loads((out_dir / "smpo_data_summary.json").read_text())


@app.function(
    image=hopper_image,
    gpu="H100:4",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=4 * 3600,
)
def train_smpo(
    config_path: str = "experiments/ministral-portfolio-agent/configs/smpo_ministral3_8b.yaml",
    raw_dir: str = "/mnt/halo/datasets/v1/smpo_r1",
    clean_dir: str = "/mnt/halo/datasets/v1/smpo_r1_splits",
) -> dict:
    """Prepare clean JSONL split dir (train/validation only) and run Halo Stage-2 Full BF16 SMPO on 4x H100."""
    import shutil
    from datasets import load_dataset

    _ensure_dirs()
    volume.reload()

    src = Path(raw_dir)
    dst = Path(clean_dir)
    if dst.exists():
        shutil.rmtree(dst)
    ds = load_dataset(
        "json",
        data_files={"train": str(src / "train.jsonl"), "validation": str(src / "validation.jsonl")},
    )
    ds.save_to_disk(str(dst))
    volume.commit()

    _run(["torchrun", "--nproc_per_node=4", "scripts/training/preference/smpo.py", config_path])
    volume.commit()
    return {"status": "ok", "config": config_path}


@app.function(
    image=hopper_image,
    gpu="H100:4",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=4 * 3600,
)
def train_smpo_balanced() -> dict:
    """Build balanced SMPO dataset (on-policy + post-tool stopping + general chat) and train on 4x H100."""
    _ensure_dirs()
    volume.reload()
    _run(
        [
            "python",
            "experiments/ministral-portfolio-agent/build_balanced_smpo.py",
            "--onpolicy-dir",
            "/mnt/halo/datasets/v1/smpo_r1",
            "--core-sft",
            "/mnt/halo/datasets/v1/train_sft.jsonl",
            "--hard-sft",
            "/mnt/halo/datasets/v1/hard_train_sft.jsonl",
            "--core-cases",
            "/mnt/halo/datasets/v1/train_cases.jsonl",
            "--hard-cases",
            "/mnt/halo/datasets/v1/hard_train_cases.jsonl",
            "--stopping-pairs",
            "480",
            "--general-pairs",
            "120",
            "--out-dir",
            "/mnt/halo/datasets/v1/smpo_v3_balanced",
        ]
    )
    volume.commit()
    _run(
        [
            "torchrun",
            "--nproc_per_node=4",
            "scripts/training/preference/smpo.py",
            "experiments/ministral-portfolio-agent/configs/smpo_ministral3_8b_v3.yaml",
        ]
    )
    volume.commit()
    return json.loads(Path("/mnt/halo/datasets/v1/smpo_v3_balanced/balanced_summary.json").read_text())


@app.local_entrypoint()
def main(
    action: str = "phase2_all",
    model_path: str = MODEL_ID,
    tag: str = "base-ministral3-8b",
    batch_size: int = 32,
) -> None:
    if action == "eval_base":
        out = evaluate_suite_parallel.remote(model_path=MODEL_ID, tag="base-ministral3-8b", batch_size=batch_size)
        print("EVAL BASE:", json.dumps(out, indent=2))
    elif action == "eval":
        out = evaluate_suite_parallel.remote(model_path=model_path, tag=tag, batch_size=batch_size)
        print("EVAL:", json.dumps(out, indent=2))
    elif action == "train_sft":
        out = train_sft_v1.remote()
        print("TRAIN SFT:", json.dumps(out, indent=2))
    elif action == "eval_base_and_sft":
        base_call = evaluate_suite_parallel.spawn(model_path=MODEL_ID, tag="base-ministral3-8b", batch_size=batch_size)
        sft_call = evaluate_suite_parallel.spawn(
            model_path="/mnt/halo/checkpoints/ministral3-8b-sft-v1/checkpoint-329",
            tag="sft-v1-ministral3-8b",
            batch_size=batch_size,
        )
        base_res = base_call.get()
        sft_res = sft_call.get()
        print("=== BASE EVAL COMPLETE ===", json.dumps(base_res, indent=2), flush=True)
        print("=== STAGE-1 SFT EVAL COMPLETE ===", json.dumps(sft_res, indent=2), flush=True)
    elif action == "phase2_all":
        # Run Base parallel eval and Stage-1 Full BF16 SFT simultaneously, then auto-eval Stage-1 SFT!
        base_call = evaluate_suite_parallel.spawn(model_path=MODEL_ID, tag="base-ministral3-8b", batch_size=batch_size)
        sft_call = train_sft_v1.spawn()
        base_res = base_call.get()
        print("=== BASE EVAL COMPLETE ===", json.dumps(base_res, indent=2), flush=True)
        sft_res = sft_call.get()
        print("=== STAGE-1 SFT COMPLETE ===", json.dumps(sft_res, indent=2), flush=True)
        sft_eval = evaluate_suite_parallel.remote(
            model_path="/mnt/halo/checkpoints/ministral3-8b-sft-v1",
            tag="sft-v1-ministral3-8b",
            batch_size=batch_size,
        )
        print("=== STAGE-1 SFT EVAL COMPLETE ===", json.dumps(sft_eval, indent=2), flush=True)
    elif action == "eval_hard_base_and_sft":
        base_call = evaluate_suite_parallel.spawn(
            model_path=MODEL_ID,
            tag="base-ministral3-8b",
            batch_size=batch_size,
            cases_path="/mnt/halo/datasets/v1/hard_test_cases.jsonl",
            suite_prefix="hard120",
            run_general=False,
        )
        sft_call = evaluate_suite_parallel.spawn(
            model_path="/mnt/halo/checkpoints/ministral3-8b-sft-v1/checkpoint-329",
            tag="sft-v1-ministral3-8b",
            batch_size=batch_size,
            cases_path="/mnt/halo/datasets/v1/hard_test_cases.jsonl",
            suite_prefix="hard120",
            run_general=False,
        )
        print("=== BASE HARD-120 ===", json.dumps(base_call.get(), indent=2), flush=True)
        print("=== SFT-V1 HARD-120 ===", json.dumps(sft_call.get(), indent=2), flush=True)
    elif action == "eval_all_tiers":
        core_call = evaluate_suite_parallel.spawn(
            model_path=model_path,
            tag=tag,
            batch_size=batch_size,
            cases_path="/mnt/halo/datasets/v1/test_cases.jsonl",
            suite_prefix="core",
            run_general=True,
        )
        hard_call = evaluate_suite_parallel.spawn(
            model_path=model_path,
            tag=tag,
            batch_size=batch_size,
            cases_path="/mnt/halo/datasets/v1/hard_test_cases.jsonl",
            suite_prefix="hard120",
            run_general=False,
        )
        print("=== CORE-300 + GENERAL ===", json.dumps(core_call.get(), indent=2), flush=True)
        print("=== HARD-120 ===", json.dumps(hard_call.get(), indent=2), flush=True)
    elif action == "build_smpo_r1":
        out = build_smpo_dataset.remote()
        print("SMPO DATA R1:", json.dumps(out, indent=2))
    elif action == "train_smpo_r1":
        out = train_smpo.remote("experiments/ministral-portfolio-agent/configs/smpo_ministral3_8b.yaml")
        print("TRAIN SMPO R1:", json.dumps(out, indent=2))
        core_call = evaluate_suite_parallel.spawn(
            model_path="/mnt/halo/checkpoints/ministral3-8b-smpo-r1",
            tag="smpo-r1-ministral3-8b",
            batch_size=batch_size,
            cases_path="/mnt/halo/datasets/v1/test_cases.jsonl",
            suite_prefix="core",
            run_general=True,
        )
        hard_call = evaluate_suite_parallel.spawn(
            model_path="/mnt/halo/checkpoints/ministral3-8b-smpo-r1",
            tag="smpo-r1-ministral3-8b",
            batch_size=batch_size,
            cases_path="/mnt/halo/datasets/v1/hard_test_cases.jsonl",
            suite_prefix="hard120",
            run_general=False,
        )
        print("=== SMPO-R1 CORE-300 + GENERAL ===", json.dumps(core_call.get(), indent=2), flush=True)
        print("=== SMPO-R1 HARD-120 ===", json.dumps(hard_call.get(), indent=2), flush=True)
    elif action == "train_smpo_v3":
        out = train_smpo_balanced.remote()
        print("TRAIN SMPO V3:", json.dumps(out, indent=2), flush=True)
        core_call = evaluate_suite_parallel.spawn(
            model_path="/mnt/halo/checkpoints/ministral3-8b-smpo-v3",
            tag="smpo-v3-ministral3-8b",
            batch_size=batch_size,
            cases_path="/mnt/halo/datasets/v1/test_cases.jsonl",
            suite_prefix="core",
            run_general=True,
        )
        hard_call = evaluate_suite_parallel.spawn(
            model_path="/mnt/halo/checkpoints/ministral3-8b-smpo-v3",
            tag="smpo-v3-ministral3-8b",
            batch_size=batch_size,
            cases_path="/mnt/halo/datasets/v1/hard_test_cases.jsonl",
            suite_prefix="hard120",
            run_general=False,
        )
        print("=== SMPO-V3 CORE-300 + GENERAL ===", json.dumps(core_call.get(), indent=2), flush=True)
        print("=== SMPO-V3 HARD-120 ===", json.dumps(hard_call.get(), indent=2), flush=True)
    else:
        raise ValueError(f"Unknown action: {action}")
