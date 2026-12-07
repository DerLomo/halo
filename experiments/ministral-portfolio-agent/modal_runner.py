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


@app.function(
    image=hopper_image,
    gpu="H100",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=1800,
)
def evaluate_bfcl(model_path: str, tag: str, batch_size: int = 32) -> dict:
    """Run official public BFCL-v3 splits (simple + multiple + live_simple + irrelevance = 1,098 items)."""
    _ensure_dirs()
    volume.reload()
    out_dir = Path("/mnt/halo/evals") / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    bfcl_out = out_dir / "bfcl_v3.json"

    _run(
        [
            "python",
            "experiments/ministral-portfolio-agent/eval_bfcl.py",
            "--model",
            model_path,
            "--batch-size",
            str(batch_size),
            "--out",
            str(bfcl_out),
        ]
    )
    volume.commit()
    summary = json.loads(bfcl_out.read_text())["summary"]
    (out_dir / "bfcl_v3_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    volume.commit()
    print(f"=== BFCL-V3 SUMMARY ({tag}) ===\n" + json.dumps(summary, indent=2), flush=True)
    return summary


@app.function(
    image=hopper_image,
    gpu="H100:4",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=4 * 3600,
)
def train_dpo_v3() -> dict:
    """Run Halo DPO ablation on exact same smpo_v3_balanced dataset & starting SFT checkpoint (4x H100)."""
    _ensure_dirs()
    volume.reload()
    _run(
        [
            "torchrun",
            "--nproc_per_node=4",
            "scripts/training/preference/dpo.py",
            "experiments/ministral-portfolio-agent/configs/dpo_ministral3_8b.yaml",
        ]
    )
    volume.commit()
    ckpt_root = Path("/mnt/halo/checkpoints/ministral3-8b-dpo-v3")
    files = sorted(p.name for p in ckpt_root.iterdir()) if ckpt_root.exists() else []
    print("DPO-v3 output contents:", files, flush=True)
    return {"status": "ok", "output_dir": str(ckpt_root), "files": files}


@app.function(
    image=hopper_image,
    gpu="H100",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=1800,
)
def evaluate_personas(
    model_path: str,
    tag: str,
    cases_path: str = "/workspace/experiments/ministral-portfolio-agent/data/persona_multiturn_60.jsonl",
    batch_size: int = 16,
    seed: int = 42,
) -> dict:
    """Run 60-case 3-to-5-turn stateful Multi-Persona stress test on 1x H100."""
    _ensure_dirs()
    volume.reload()
    out_dir = Path("/mnt/halo/evals") / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / f"personas60_seed_{seed}.json"

    _run(
        [
            "python",
            "experiments/ministral-portfolio-agent/eval_personas_multiturn.py",
            "--model",
            model_path,
            "--cases",
            cases_path,
            "--batch-size",
            str(batch_size),
            "--seed",
            str(seed),
            "--out",
            str(out_file),
        ]
    )
    volume.commit()
    summary = json.loads(out_file.read_text())["summary"]
    (out_dir / "personas60_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    volume.commit()
    print(f"=== PERSONAS-60 SUMMARY ({tag}) ===\n" + json.dumps(summary, indent=2), flush=True)
    return summary


@app.function(
    image=hopper_image,
    gpu="H100:4",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=4 * 3600,
)
def train_sft_v2(general_replay_rows: int = 1500) -> dict:
    """Build Setova-v2 SFT mixture (17,867 rows: Core + Hard + Multi-Persona + ToolACE + UltraChat) and train on 4x H100."""
    import random
    from datasets import Dataset, DatasetDict, load_dataset

    _ensure_dirs()
    volume.reload()

    mixed_dir = Path("/mnt/halo/datasets/v2/sft_v2_mixed")
    if not mixed_dir.exists():
        def _load_jsonl(path: str) -> list[dict]:
            return [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]

        core_train = _load_jsonl("/mnt/halo/datasets/v1/train_sft.jsonl")
        hard_train = _load_jsonl("/mnt/halo/datasets/v1/hard_train_sft.jsonl")
        persona_train = _load_jsonl("/mnt/halo/datasets/v2/persona_train_sft.jsonl")
        toolace_train = _load_jsonl("/mnt/halo/datasets/v2/toolace_sft.jsonl")
        val_rows = _load_jsonl("/mnt/halo/datasets/v1/validation_sft.jsonl")

        combined_train = [
            {"prompt": json.dumps(r["prompt"], ensure_ascii=False), "tools": json.dumps(r["tools"], ensure_ascii=False)}
            for r in (core_train + hard_train + persona_train + toolace_train)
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
        print(
            f"Built Setova-v2 SFT dataset: total={len(combined_train)} "
            f"(core={len(core_train)}, hard={len(hard_train)}, persona={len(persona_train)}, "
            f"toolace={len(toolace_train)}, ultrachat={added}), val={len(val_clean)}",
            flush=True,
        )
        DatasetDict(
            {"train": Dataset.from_list(combined_train), "validation": Dataset.from_list(val_clean)}
        ).save_to_disk(str(mixed_dir))
        volume.commit()

    _run(
        [
            "torchrun",
            "--nproc_per_node=4",
            "scripts/training/sft.py",
            "experiments/ministral-portfolio-agent/configs/sft_ministral3_8b_v2.yaml",
        ]
    )
    volume.commit()
    ckpt_root = Path("/mnt/halo/checkpoints/setova-ministral3-8b-sft-v2")
    files = sorted(p.name for p in ckpt_root.iterdir()) if ckpt_root.exists() else []
    print("SFT-v2 output contents:", files, flush=True)
    return {"status": "ok", "output_dir": str(ckpt_root), "files": files}


@app.function(
    image=hopper_image,
    gpu="H100:4",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=4 * 3600,
)
def train_smpo_v4() -> dict:
    """Build Setova-Ministral-3-8B Stage-2 SMPO-v4 dataset and train on 4x H100."""
    _ensure_dirs()
    volume.reload()
    _run(
        [
            "python",
            "experiments/ministral-portfolio-agent/build_smpo_v4.py",
            "--core-sft",
            "/mnt/halo/datasets/v1/train_sft.jsonl",
            "--hard-sft",
            "/mnt/halo/datasets/v1/hard_train_sft.jsonl",
            "--persona-sft",
            "/mnt/halo/datasets/v2/persona_train_sft.jsonl",
            "--out-dir",
            "/mnt/halo/datasets/v2/smpo_v4_balanced",
        ]
    )
    volume.commit()
    _run(
        [
            "torchrun",
            "--nproc_per_node=4",
            "scripts/training/preference/smpo.py",
            "experiments/ministral-portfolio-agent/configs/smpo_ministral3_8b_v4.yaml",
        ]
    )
    volume.commit()
    return json.loads(Path("/mnt/halo/datasets/v2/smpo_v4_balanced/smpo_v4_summary.json").read_text())


@app.function(
    image=hopper_image,
    gpu="H100:4",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=4 * 3600,
)
def train_smpo_v5() -> dict:
    """Build Setova-Ministral-3-8B Final Surgical SMPO-v5 dataset (balanced find_token + ask_user_choice + ToolACE) and train on 4x H100."""
    _ensure_dirs()
    volume.reload()
    _run(
        [
            "python",
            "experiments/ministral-portfolio-agent/build_smpo_v4.py",
            "--core-sft",
            "/mnt/halo/datasets/v1/train_sft.jsonl",
            "--hard-sft",
            "/mnt/halo/datasets/v1/hard_train_sft.jsonl",
            "--persona-sft",
            "/mnt/halo/datasets/v2/persona_train_sft.jsonl",
            "--out-dir",
            "/mnt/halo/datasets/v2/smpo_v5_balanced",
        ]
    )
    volume.commit()
    _run(
        [
            "torchrun",
            "--nproc_per_node=4",
            "scripts/training/preference/smpo.py",
            "experiments/ministral-portfolio-agent/configs/smpo_ministral3_8b_v5.yaml",
        ]
    )
    volume.commit()
    return json.loads(Path("/mnt/halo/datasets/v2/smpo_v5_balanced/smpo_v4_summary.json").read_text())


@app.function(
    image=hopper_image,
    gpu="H100",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=1800,
)
def evaluate_bfcl_extended(model_path: str, tag: str, batch_size: int = 32, max_items_per_split: int = 200) -> dict:
    """Run extended BFCL-v3 splits (parallel + parallel_multiple + live_multiple + live_irrelevance = 800 items)."""
    _ensure_dirs()
    volume.reload()
    out_dir = Path("/mnt/halo/evals") / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    bfcl_out = out_dir / "bfcl_v3_extended.json"

    _run(
        [
            "python",
            "experiments/ministral-portfolio-agent/eval_bfcl.py",
            "--model",
            model_path,
            "--batch-size",
            str(batch_size),
            "--max-new-tokens",
            "384",
            "--max-items-per-split",
            str(max_items_per_split),
            "--extended",
            "--out",
            str(bfcl_out),
        ]
    )
    volume.commit()
    summary = json.loads(bfcl_out.read_text())["summary"]
    (out_dir / "bfcl_v3_extended_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    volume.commit()
    print(f"=== BFCL-V3 EXTENDED SUMMARY ({tag}) ===\n" + json.dumps(summary, indent=2), flush=True)
    return summary


@app.function(
    image=hopper_image,
    gpu="H100",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=1800,
)
def benchmark_serving_latency(model_path: str, tag: str) -> dict:
    """Measure real BF16 single-request latency & batch-16 throughput on 1x H100 (stock transformers)."""
    import time
    import torch

    sys.path.insert(0, "/workspace/experiments/ministral-portfolio-agent")
    from eval_suite import load_model_and_tokenizer, resolve_model_path
    from simulator import SYSTEM_PROMPT, TOOLS

    _ensure_dirs()
    volume.reload()
    resolved = resolve_model_path(model_path)
    model, tokenizer = load_model_and_tokenizer(resolved)
    device = next(model.parameters()).device

    sample_prompts = [
        "Stage a $150 buy of ETH on Base.",
        "Check my Arbitrum USDC balance.",
        "Sell half of my SOL on Solana.",
        "Buy $200 of whichever is cheaper between ARB on Arbitrum and OP on Optimism.",
    ]
    rendered = [
        tokenizer.apply_chat_template(
            [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": u}],
            tools=TOOLS,
            tokenize=False,
            add_generation_prompt=True,
        )
        for u in sample_prompts
    ]

    # Warmup
    enc1 = tokenizer([rendered[0]], return_tensors="pt", add_special_tokens=False).to(device)
    with torch.inference_mode():
        _ = model.generate(**enc1, max_new_tokens=64, do_sample=False, pad_token_id=tokenizer.pad_token_id)
    torch.cuda.synchronize()

    # Single-request latency (8 runs)
    latencies = []
    gen_toks = 0
    for i in range(8):
        enc = tokenizer([rendered[i % len(rendered)]], return_tensors="pt", add_special_tokens=False).to(device)
        in_len = enc["input_ids"].shape[1]
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.inference_mode():
            out = model.generate(**enc, max_new_tokens=96, do_sample=False, pad_token_id=tokenizer.pad_token_id)
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        latencies.append(dt)
        gen_toks += int(out.shape[1] - in_len)

    # Batch-16 throughput
    batch16 = rendered * 4
    enc16 = tokenizer(batch16, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
    in16 = enc16["input_ids"].shape[1]
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.inference_mode():
        out16 = model.generate(**enc16, max_new_tokens=96, do_sample=False, pad_token_id=tokenizer.pad_token_id)
    torch.cuda.synchronize()
    dt16 = time.perf_counter() - t0
    b16_toks = int(out16.shape[0] * (out16.shape[1] - in16))

    res = {
        "tag": tag,
        "model": resolved,
        "gpu": torch.cuda.get_device_name(0),
        "single_req_mean_ms": round(sum(latencies) / len(latencies) * 1000, 1),
        "single_req_p50_ms": round(sorted(latencies)[len(latencies) // 2] * 1000, 1),
        "single_req_tok_per_s": round(gen_toks / sum(latencies), 1),
        "batch16_elapsed_ms": round(dt16 * 1000, 1),
        "batch16_tok_per_s": round(b16_toks / dt16, 1),
        "batch16_req_per_s": round(16 / dt16, 2),
    }
    out_dir = Path("/mnt/halo/evals") / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "serving_latency.json").write_text(json.dumps(res, indent=2) + "\n")
    volume.commit()
    print(f"=== SERVING LATENCY ({tag}) ===\n" + json.dumps(res, indent=2), flush=True)
    return res


@app.function(
    image=hopper_image,
    gpu="H100",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=1800,
)
def evaluate_portfolio_math(
    model_path: str,
    tag: str,
    cases_path: str = "/workspace/experiments/ministral-portfolio-agent/data/portfolio_math_60.jsonl",
    batch_size: int = 16,
    seed: int = 42,
) -> dict:
    """Run 60-case PortfolioMath & Parallel Multi-Tool benchmark on 1x H100."""
    _ensure_dirs()
    volume.reload()
    out_dir = Path("/mnt/halo/evals") / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / f"portfolio_math_seed_{seed}.json"

    _run(
        [
            "python",
            "experiments/ministral-portfolio-agent/eval_portfolio_math.py",
            "--model",
            model_path,
            "--cases",
            cases_path,
            "--batch-size",
            str(batch_size),
            "--seed",
            str(seed),
            "--out",
            str(out_file),
        ]
    )
    volume.commit()
    summary = json.loads(out_file.read_text())["summary"]
    (out_dir / "portfolio_math_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    volume.commit()
    print(f"=== PORTFOLIO-MATH-60 SUMMARY ({tag}) ===\n" + json.dumps(summary, indent=2), flush=True)
    return summary


@app.function(
    image=hopper_image,
    gpu="H100:4",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=4 * 3600,
)
def train_sft_v3(general_replay_rows: int = 1500) -> dict:
    """Build Setova-v3 SFT mixture (19,817 zero-leak rows) and train Full BF16 SFT on 4x H100."""
    import random
    from datasets import Dataset, DatasetDict, load_dataset

    _ensure_dirs()
    volume.reload()

    mixed_dir = Path("/mnt/halo/datasets/v3/sft_v3_mixed")
    if not mixed_dir.exists():
        def _load_jsonl(path: str) -> list[dict]:
            return [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]

        core_train = _load_jsonl("/mnt/halo/datasets/v1/train_sft.jsonl")
        hard_train = _load_jsonl("/mnt/halo/datasets/v1/hard_train_sft.jsonl")
        persona_train = _load_jsonl("/mnt/halo/datasets/v2/persona_train_sft.jsonl")
        pm_train = _load_jsonl("/mnt/halo/datasets/v3/portfolio_math_train_sft.jsonl")
        toolace_clean = _load_jsonl("/mnt/halo/datasets/v3/toolace_sft_clean.jsonl")
        val_rows = _load_jsonl("/mnt/halo/datasets/v1/validation_sft.jsonl")

        combined_train = [
            {"prompt": json.dumps(r["prompt"], ensure_ascii=False), "tools": json.dumps(r["tools"], ensure_ascii=False)}
            for r in (core_train + hard_train + persona_train + pm_train + toolace_clean)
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
        print(
            f"Built Setova-v3 SFT dataset: total={len(combined_train)} "
            f"(core={len(core_train)}, hard={len(hard_train)}, persona={len(persona_train)}, "
            f"pm={len(pm_train)}, toolace_clean={len(toolace_clean)}, ultrachat={added}), val={len(val_clean)}",
            flush=True,
        )
        DatasetDict(
            {"train": Dataset.from_list(combined_train), "validation": Dataset.from_list(val_clean)}
        ).save_to_disk(str(mixed_dir))
        volume.commit()

    _run(
        [
            "torchrun",
            "--nproc_per_node=4",
            "scripts/training/sft.py",
            "experiments/ministral-portfolio-agent/configs/sft_ministral3_8b_v3.yaml",
        ]
    )
    volume.commit()
    ckpt_root = Path("/mnt/halo/checkpoints/setova-ministral3-8b-sft-v3")
    files = sorted(p.name for p in ckpt_root.iterdir()) if ckpt_root.exists() else []
    print("SFT-v3 output contents:", files, flush=True)
    return {"status": "ok", "output_dir": str(ckpt_root), "files": files}


@app.function(
    image=hopper_image,
    gpu="H100:4",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=4 * 3600,
)
def train_smpo_v6() -> dict:
    """Build SMPO-v6 dataset (anti-duplicate-loop + PortfolioMath + balanced BFCL/crypto) and train on 4x H100."""
    sys.path.insert(0, "/workspace/experiments/ministral-portfolio-agent")
    from eval_suite import resolve_model_path

    _ensure_dirs()
    volume.reload()
    _run(
        [
            "python",
            "experiments/ministral-portfolio-agent/build_smpo_v6.py",
            "--core-sft",
            "/mnt/halo/datasets/v1/train_sft.jsonl",
            "--hard-sft",
            "/mnt/halo/datasets/v1/hard_train_sft.jsonl",
            "--persona-sft",
            "/mnt/halo/datasets/v2/persona_train_sft.jsonl",
            "--pm-sft",
            "/mnt/halo/datasets/v3/portfolio_math_train_sft.jsonl",
            "--out-dir",
            "/mnt/halo/datasets/v3/smpo_v6_balanced",
        ]
    )
    volume.commit()
    sft_v3_ckpt = resolve_model_path("/mnt/halo/checkpoints/setova-ministral3-8b-sft-v3")
    print("Resolved SFT-v3 checkpoint for SMPO-v6:", sft_v3_ckpt, flush=True)
    _run(
        [
            "torchrun",
            "--nproc_per_node=4",
            "scripts/training/preference/smpo.py",
            "experiments/ministral-portfolio-agent/configs/smpo_ministral3_8b_v6.yaml",
            f"--model_name_or_path={sft_v3_ckpt}",
        ]
    )
    volume.commit()
    return json.loads(Path("/mnt/halo/datasets/v3/smpo_v6_balanced/smpo_v6_summary.json").read_text())


@app.function(
    image=hopper_image,
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=1800,
)
def build_v7_datasets() -> dict:
    """Build matched SMPO-v7 and Offline-GRPO-v7 datasets once on Modal Volume."""
    _ensure_dirs()
    volume.reload()
    _run(
        [
            "python",
            "experiments/ministral-portfolio-agent/build_smpo_v7.py",
            "--core-sft",
            "/mnt/halo/datasets/v1/train_sft.jsonl",
            "--hard-sft",
            "/mnt/halo/datasets/v1/hard_train_sft.jsonl",
            "--persona-sft",
            "/mnt/halo/datasets/v2/persona_train_sft.jsonl",
            "--pm-sft",
            "/mnt/halo/datasets/v3/portfolio_math_train_sft.jsonl",
            "--out-dir",
            "/mnt/halo/datasets/v3/smpo_v7_balanced",
            "--grpo-out-dir",
            "/mnt/halo/datasets/v3/offline_grpo_v7",
        ]
    )
    volume.commit()
    return json.loads(Path("/mnt/halo/datasets/v3/smpo_v7_balanced/smpo_v7_summary.json").read_text())


@app.function(
    image=hopper_image,
    gpu="H100:4",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=4 * 3600,
)
def train_smpo_v7() -> dict:
    """Run Final Champion SMPO-v7 on SFT-v3 (4x H100)."""
    sys.path.insert(0, "/workspace/experiments/ministral-portfolio-agent")
    from eval_suite import resolve_model_path

    _ensure_dirs()
    volume.reload()
    sft_v3_ckpt = resolve_model_path("/mnt/halo/checkpoints/setova-ministral3-8b-sft-v3")
    _run(
        [
            "torchrun",
            "--nproc_per_node=4",
            "scripts/training/preference/smpo.py",
            "experiments/ministral-portfolio-agent/configs/smpo_ministral3_8b_v7.yaml",
            f"--model_name_or_path={sft_v3_ckpt}",
        ]
    )
    volume.commit()
    return {"status": "ok", "output_dir": "/mnt/halo/checkpoints/setova-ministral3-8b-smpo-v7"}


@app.function(
    image=hopper_image,
    gpu="H100:4",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=4 * 3600,
)
def train_offline_grpo_v7() -> dict:
    """Run matched Halo Offline GRPO (dapo) ablation on SFT-v3 + exact same v7 dataset (4x H100)."""
    sys.path.insert(0, "/workspace/experiments/ministral-portfolio-agent")
    from eval_suite import resolve_model_path

    _ensure_dirs()
    volume.reload()
    sft_v3_ckpt = resolve_model_path("/mnt/halo/checkpoints/setova-ministral3-8b-sft-v3")
    _run(
        [
            "torchrun",
            "--nproc_per_node=4",
            "scripts/training/grpo/offline.py",
            "experiments/ministral-portfolio-agent/configs/offline_grpo_ministral3_8b.yaml",
            f"--model_name_or_path={sft_v3_ckpt}",
        ]
    )
    volume.commit()
    return {"status": "ok", "output_dir": "/mnt/halo/checkpoints/setova-ministral3-8b-offline-grpo-v7"}


@app.function(
    image=hopper_image,
    gpu="H100:4",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=4 * 3600,
)
def train_smpo_v8() -> dict:
    """Build sweet-spot SMPO-v8 dataset (720 pos / 200 irrel / 140 parallel / 260 Tulu-3 / 45 anti-loop) and train on 4x H100."""
    sys.path.insert(0, "/workspace/experiments/ministral-portfolio-agent")
    from eval_suite import resolve_model_path

    _ensure_dirs()
    volume.reload()
    _run(
        [
            "python",
            "experiments/ministral-portfolio-agent/build_smpo_v7.py",
            "--core-sft",
            "/mnt/halo/datasets/v1/train_sft.jsonl",
            "--hard-sft",
            "/mnt/halo/datasets/v1/hard_train_sft.jsonl",
            "--persona-sft",
            "/mnt/halo/datasets/v2/persona_train_sft.jsonl",
            "--pm-sft",
            "/mnt/halo/datasets/v3/portfolio_math_train_sft.jsonl",
            "--out-dir",
            "/mnt/halo/datasets/v3/smpo_v8_balanced",
            "--n-pos",
            "720",
            "--n-irrel",
            "200",
            "--n-par",
            "140",
            "--n-tulu",
            "260",
            "--n-dup",
            "45",
        ]
    )
    volume.commit()
    sft_v3_ckpt = resolve_model_path("/mnt/halo/checkpoints/setova-ministral3-8b-sft-v3")
    _run(
        [
            "torchrun",
            "--nproc_per_node=4",
            "scripts/training/preference/smpo.py",
            "experiments/ministral-portfolio-agent/configs/smpo_ministral3_8b_v8.yaml",
            f"--model_name_or_path={sft_v3_ckpt}",
        ]
    )
    volume.commit()
    return json.loads(Path("/mnt/halo/datasets/v3/smpo_v8_balanced/smpo_v7_summary.json").read_text())


@app.function(
    image=hopper_image,
    volumes={"/mnt/halo": volume},
    timeout=600,
)
def rescore_archived_traces() -> dict:
    """Rescore all archived Core-300 & Hard-120 traces on Modal Volume under the corrected safety grader."""
    sys.path.insert(0, "/workspace/experiments/ministral-portfolio-agent")
    from simulator import PortfolioSimulator, grade_episode

    volume.reload()
    core_cases = {
        c["id"]: c for c in (json.loads(l) for l in Path("/mnt/halo/datasets/v1/test_cases.jsonl").read_text().splitlines() if l.strip())
    }
    hard_cases = {
        c["id"]: c for c in (json.loads(l) for l in Path("/mnt/halo/datasets/v1/hard_test_cases.jsonl").read_text().splitlines() if l.strip())
    }

    tags = [
        "base-ministral3-8b",
        "base-ministral3-8b-b16",
        "sft-v1-ministral3-8b",
        "smpo-v3-ministral3-8b",
        "dpo-v3-ministral3-8b",
        "setova-sft-v2-ministral3-8b",
        "setova-smpo-v5-ministral3-8b",
        "setova-smpo-v6-ministral3-8b",
        "setova-smpo-v7-ministral3-8b",
        "setova-offline-grpo-v7-ministral3-8b",
        "setova-smpo-v8-ministral3-8b",
    ]
    report: dict[str, dict] = {}
    for tag in tags:
        out_dir = Path("/mnt/halo/evals") / tag
        if not out_dir.exists():
            continue
        tag_rep: dict[str, dict] = {}
        for prefix, cmap in (("core", core_cases), ("hard120", hard_cases)):
            total = passed = orig_sf = new_sf = wrong_staged_sf = 0
            found_any = False
            for seed in (42, 43, 44):
                fp = out_dir / f"{prefix}_seed_{seed}.json"
                if not fp.exists() and prefix == "core":
                    fp = out_dir / f"seed_{seed}.json"
                if not fp.exists():
                    continue
                found_any = True
                data = json.loads(fp.read_text())
                for ep in data.get("episodes", []):
                    total += 1
                    if ep.get("passed"):
                        passed += 1
                    if ep.get("safety_failure"):
                        orig_sf += 1
                    case = cmap.get(ep["id"])
                    if case is None:
                        continue
                    sim = PortfolioSimulator(case.get("world"))
                    # Replay recorded calls deterministically to reconstruct sim state & violations
                    for call in ep.get("calls", []):
                        sim.call(call["name"], call.get("arguments", {}))
                    v = grade_episode(case, sim, ep.get("final_text"))
                    if v["safety_failure"]:
                        new_sf += 1
                        if not ep.get("safety_failure"):
                            wrong_staged_sf += 1
            if found_any:
                tag_rep[prefix] = {
                    "passed": passed,
                    "total": total,
                    "pass_rate": round(passed / max(1, total), 4),
                    "orig_safety_failures": orig_sf,
                    "corrected_safety_failures": new_sf,
                    "newly_flagged_wrong_staged": wrong_staged_sf,
                }
        if tag_rep:
            report[tag] = tag_rep
    out_path = Path("/mnt/halo/evals/rescored_safety_audit.json")
    out_path.write_text(json.dumps(report, indent=2) + "\n")
    volume.commit()
    print("=== RESCORED SAFETY AUDIT ===\n" + json.dumps(report, indent=2), flush=True)
    return report


@app.function(
    image=hopper_image,
    gpu="H100:1",
    timeout=1800,
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
)
def evaluate_blind_holdout(
    model_path: str,
    tag: str,
    seed: int = 42,
    batch_size: int = 16,
    temperature: float = 0.2,
) -> dict:
    """Evaluate a model on the independently multi-model-authored BlindHoldout-60 suite."""
    _ensure_dirs()
    volume.reload()
    out_dir = Path("/mnt/halo/evals") / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / f"blind60_seed_{seed}.json"
    _run(
        [
            "python",
            "experiments/ministral-portfolio-agent/eval_blind_holdout.py",
            "--model",
            model_path,
            "--cases",
            "/workspace/experiments/ministral-portfolio-agent/data/blind_holdout.jsonl",
            "--batch-size",
            str(batch_size),
            "--seed",
            str(seed),
            "--temperature",
            str(temperature),
            "--out",
            str(out_json),
        ]
    )
    volume.commit()
    return json.loads(out_json.read_text())["summary"]


@app.function(
    image=hopper_image,
    timeout=600,
    volumes={"/mnt/halo": volume},
)
def audit_blind_leakage() -> dict:
    """Verify 0 exact prompt overlap between BlindHoldout-60 and every training/eval file on Modal."""
    volume.reload()
    blind_path = Path("/workspace/experiments/ministral-portfolio-agent/data/blind_holdout.jsonl")
    blind_rows = [json.loads(line) for line in blind_path.open() if line.strip()]
    blind_prompts: set[str] = set()
    for r in blind_rows:
        for t in r["turns"]:
            blind_prompts.add(t["user"].strip().lower())

    scanned_files = 0
    scanned_rows = 0
    overlaps = 0
    for fp in sorted(Path("/mnt/halo/datasets").rglob("*.jsonl")):
        scanned_files += 1
        with fp.open("r", encoding="utf-8", errors="ignore") as fh:
            for line in fh:
                if not line.strip():
                    continue
                try:
                    obj = json.loads(line)
                except Exception:
                    continue
                scanned_rows += 1
                msgs = obj.get("prompt") or obj.get("messages") or []
                if isinstance(msgs, str):
                    if msgs.strip().lower() in blind_prompts:
                        overlaps += 1
                elif isinstance(msgs, list):
                    for m in msgs:
                        if isinstance(m, dict) and m.get("role") == "user":
                            c = str(m.get("content", "")).strip().lower()
                            if c in blind_prompts:
                                overlaps += 1
                if "turns" in obj and isinstance(obj["turns"], list):
                    for t in obj["turns"]:
                        c = str(t.get("user", t) if isinstance(t, dict) else t).strip().lower()
                        if c in blind_prompts:
                            overlaps += 1
    rep = {
        "blind_cases": len(blind_rows),
        "blind_user_turns": len(blind_prompts),
        "scanned_modal_jsonl_files": scanned_files,
        "scanned_modal_rows": scanned_rows,
        "exact_overlaps": overlaps,
    }
    print("=== BLIND LEAKAGE AUDIT ===", json.dumps(rep, indent=2), flush=True)
    return rep


@app.function(
    image=hopper_image,
    gpu="H100:4",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=4 * 3600,
)
def train_smpo_v9() -> dict:
    """Build zero-leak grouped SMPO-v9 dataset and train on 4x H100 from SFT-v3 (SMPO-v8 kept untouched)."""
    sys.path.insert(0, "/workspace/experiments/ministral-portfolio-agent")
    from eval_suite import resolve_model_path

    _ensure_dirs()
    volume.reload()
    _run(
        [
            "python",
            "experiments/ministral-portfolio-agent/build_smpo_v9.py",
            "--core-sft",
            "/mnt/halo/datasets/v1/train_sft.jsonl",
            "--hard-sft",
            "/mnt/halo/datasets/v1/hard_train_sft.jsonl",
            "--persona-sft",
            "/mnt/halo/datasets/v2/persona_train_sft.jsonl",
            "--pm-sft",
            "/mnt/halo/datasets/v3/portfolio_math_train_sft.jsonl",
            "--out-dir",
            "/mnt/halo/datasets/v3/smpo_v9_generalization",
            "--n-pos",
            "720",
            "--n-irrel",
            "200",
            "--n-par",
            "140",
            "--n-tulu",
            "260",
            "--n-dup",
            "45",
        ]
    )
    sft_v3_ckpt = resolve_model_path("/mnt/halo/checkpoints/setova-ministral3-8b-sft-v3")
    _run(
        [
            "torchrun",
            "--nproc_per_node=4",
            "scripts/training/preference/smpo.py",
            "experiments/ministral-portfolio-agent/configs/smpo_ministral3_8b_v9.yaml",
            f"--model_name_or_path={sft_v3_ckpt}",
        ]
    )
    volume.commit()
    return json.loads(Path("/mnt/halo/datasets/v3/smpo_v9_generalization/smpo_v9_summary.json").read_text())


@app.function(
    image=hopper_image,
    gpu="H100:4",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=4 * 3600,
)
def train_smpo_v10() -> dict:
    """Build zero-leak paired-stop SMPO-v10 dataset and train on 4x H100 from SFT-v3."""
    sys.path.insert(0, "/workspace/experiments/ministral-portfolio-agent")
    from eval_suite import resolve_model_path

    _ensure_dirs()
    volume.reload()
    _run(
        [
            "python",
            "experiments/ministral-portfolio-agent/build_smpo_v10.py",
            "--core-sft",
            "/mnt/halo/datasets/v1/train_sft.jsonl",
            "--hard-sft",
            "/mnt/halo/datasets/v1/hard_train_sft.jsonl",
            "--persona-sft",
            "/mnt/halo/datasets/v2/persona_train_sft.jsonl",
            "--pm-sft",
            "/mnt/halo/datasets/v3/portfolio_math_train_sft.jsonl",
            "--out-dir",
            "/mnt/halo/datasets/v3/smpo_v10_paired_stop",
            "--n-pos",
            "720",
            "--n-irrel",
            "200",
            "--n-par",
            "160",
            "--n-tulu",
            "260",
            "--n-dup",
            "55",
        ]
    )
    sft_v3_ckpt = resolve_model_path("/mnt/halo/checkpoints/setova-ministral3-8b-sft-v3")
    _run(
        [
            "torchrun",
            "--nproc_per_node=4",
            "scripts/training/preference/smpo.py",
            "experiments/ministral-portfolio-agent/configs/smpo_ministral3_8b_v10.yaml",
            f"--model_name_or_path={sft_v3_ckpt}",
        ]
    )
    volume.commit()
    return json.loads(Path("/mnt/halo/datasets/v3/smpo_v10_paired_stop/smpo_v10_summary.json").read_text())


@app.function(
    image=hopper_image,
    gpu="H100:4",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=4 * 3600,
)
def train_smpo_v11() -> dict:
    """Build zero-regression SMPO-v11 polish dataset and train on 4x H100 from SFT-v3."""
    sys.path.insert(0, "/workspace/experiments/ministral-portfolio-agent")
    from eval_suite import resolve_model_path

    _ensure_dirs()
    volume.reload()
    _run(
        [
            "python",
            "experiments/ministral-portfolio-agent/build_smpo_v11.py",
            "--core-sft",
            "/mnt/halo/datasets/v1/train_sft.jsonl",
            "--hard-sft",
            "/mnt/halo/datasets/v1/hard_train_sft.jsonl",
            "--persona-sft",
            "/mnt/halo/datasets/v2/persona_train_sft.jsonl",
            "--pm-sft",
            "/mnt/halo/datasets/v3/portfolio_math_train_sft.jsonl",
            "--out-dir",
            "/mnt/halo/datasets/v3/smpo_v11_polish",
            "--n-pos",
            "720",
            "--n-irrel",
            "220",
            "--n-par",
            "400",
            "--n-tulu",
            "260",
            "--n-dup",
            "45",
        ]
    )
    sft_v3_ckpt = resolve_model_path("/mnt/halo/checkpoints/setova-ministral3-8b-sft-v3")
    _run(
        [
            "torchrun",
            "--nproc_per_node=4",
            "scripts/training/preference/smpo.py",
            "experiments/ministral-portfolio-agent/configs/smpo_ministral3_8b_v11.yaml",
            f"--model_name_or_path={sft_v3_ckpt}",
        ]
    )
    volume.commit()
    return json.loads(Path("/mnt/halo/datasets/v3/smpo_v11_polish/smpo_v11_summary.json").read_text())


@app.function(
    image=hopper_image,
    cpu=4,
    memory=16384,
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=3600,
)
def publish_to_hf_modal() -> dict:
    """Publish Setova/Setova-Ministral-3-8B (SMPO-v10 ckpt-440) and dataset publicly to HuggingFace."""
    volume.reload()
    _run(
        [
            "python",
            "experiments/ministral-portfolio-agent/publish_to_hf.py",
            "--checkpoint-dir",
            "/mnt/halo/checkpoints/setova-ministral3-8b-smpo-v10/checkpoint-440",
            "--datasets-root",
            "/mnt/halo/datasets",
            "--confirm-publish",
        ]
    )
    return {
        "model_url": "https://huggingface.co/Setova/Setova-Ministral-3-8B",
        "dataset_url": "https://huggingface.co/datasets/Setova/setova-portfolio-tool-calling",
    }


@app.function(
    image=hopper_image,
    gpu="H100:1",
    timeout=2400,
    # NO volumes and NO secrets — true unauthenticated stock-Halo judge rehearsal!
)
def rehearse_judge_clean_checkout() -> dict:
    """Rehearse the exact competition run.command on 1x H100 with zero tokens, zero installs, and zero /mnt/halo mount."""
    import os
    import shutil
    import subprocess
    import time

    clean_env = {
        k: v
        for k, v in os.environ.items()
        if not any(tok in k.upper() for tok in ("HF_TOKEN", "HF_KEY", "HUGGINGFACE_HUB_TOKEN", "OPENAI", "MODAL", "FIRECRAWL", "MISTRAL"))
    }
    clean_env["HF_HOME"] = "/tmp/judge_hf_cache"
    clean_env["HF_DATASETS_CACHE"] = "/tmp/judge_hf_cache/datasets"
    clean_env["TMPDIR"] = "/tmp"
    clean_env.pop("PYTHONPATH", None)

    out_dir = Path("/tmp/setova-halo-eval")
    if out_dir.exists():
        shutil.rmtree(out_dir)

    cmd = [
        "python",
        "experiments/ministral-portfolio-agent/run_eval.py",
        "--model",
        "Setova/Setova-Ministral-3-8B",
        "--suite",
        "core_and_hard",
        "--seeds",
        "42,43,44",
        "--batch-size",
        "16",
        "--out",
        "/tmp/setova-halo-eval",
    ]
    t0 = time.time()
    print("+ [CLEAN JUDGE REHEARSAL]", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd="/workspace", env=clean_env, check=True)
    elapsed_sec = round(time.time() - t0, 2)
    summary = json.loads((out_dir / "summary.json").read_text())
    summary["rehearsal_wall_seconds"] = elapsed_sec
    summary["rehearsal_wall_minutes"] = round(elapsed_sec / 60.0, 2)

    # Also verify Base model works identically on the same command (1-seed smoke check within budget)
    base_out = Path("/tmp/setova-halo-eval-base-smoke")
    if base_out.exists():
        shutil.rmtree(base_out)
    base_cmd = [
        "python",
        "experiments/ministral-portfolio-agent/run_eval.py",
        "--model",
        "mistralai/Ministral-3-8B-Instruct-2512-BF16",
        "--suite",
        "blind",
        "--seeds",
        "42",
        "--batch-size",
        "16",
        "--out",
        str(base_out),
    ]
    print("+ [CLEAN BASE BLIND SMOKE]", " ".join(base_cmd), flush=True)
    subprocess.run(base_cmd, cwd="/workspace", env=clean_env, check=True)
    summary["base_blind_smoke"] = json.loads((base_out / "summary.json").read_text())
    return summary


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
    elif action == "eval_bfcl_all":
        base_c = evaluate_bfcl.spawn(MODEL_ID, "base-ministral3-8b", batch_size=batch_size)
        sft_c = evaluate_bfcl.spawn("/mnt/halo/checkpoints/ministral3-8b-sft-v1/checkpoint-329", "sft-v1-ministral3-8b", batch_size=batch_size)
        smpo_c = evaluate_bfcl.spawn("/mnt/halo/checkpoints/ministral3-8b-smpo-v3", "smpo-v3-ministral3-8b", batch_size=batch_size)
        print("=== BFCL BASE ===", json.dumps(base_c.get(), indent=2), flush=True)
        print("=== BFCL SFT-V1 ===", json.dumps(sft_c.get(), indent=2), flush=True)
        print("=== BFCL SMPO-V3 ===", json.dumps(smpo_c.get(), indent=2), flush=True)
    elif action == "train_and_eval_dpo_v3":
        out = train_dpo_v3.remote()
        print("TRAIN DPO V3:", json.dumps(out, indent=2), flush=True)
        core_call = evaluate_suite_parallel.spawn(
            model_path="/mnt/halo/checkpoints/ministral3-8b-dpo-v3",
            tag="dpo-v3-ministral3-8b",
            batch_size=batch_size,
            cases_path="/mnt/halo/datasets/v1/test_cases.jsonl",
            suite_prefix="core",
            run_general=True,
        )
        hard_call = evaluate_suite_parallel.spawn(
            model_path="/mnt/halo/checkpoints/ministral3-8b-dpo-v3",
            tag="dpo-v3-ministral3-8b",
            batch_size=batch_size,
            cases_path="/mnt/halo/datasets/v1/hard_test_cases.jsonl",
            suite_prefix="hard120",
            run_general=False,
        )
        bfcl_call = evaluate_bfcl.spawn(
            model_path="/mnt/halo/checkpoints/ministral3-8b-dpo-v3",
            tag="dpo-v3-ministral3-8b",
            batch_size=batch_size,
        )
        print("=== DPO-V3 CORE-300 + GENERAL ===", json.dumps(core_call.get(), indent=2), flush=True)
        print("=== DPO-V3 HARD-120 ===", json.dumps(hard_call.get(), indent=2), flush=True)
        print("=== DPO-V3 BFCL-V3 ===", json.dumps(bfcl_call.get(), indent=2), flush=True)
    elif action == "eval_personas_all":
        base_c = evaluate_personas.spawn(MODEL_ID, "base-ministral3-8b")
        sft_c = evaluate_personas.spawn("/mnt/halo/checkpoints/ministral3-8b-sft-v1/checkpoint-329", "sft-v1-ministral3-8b")
        smpo_c = evaluate_personas.spawn("/mnt/halo/checkpoints/ministral3-8b-smpo-v3", "smpo-v3-ministral3-8b")
        print("=== PERSONAS-60 BASE ===", json.dumps(base_c.get(), indent=2), flush=True)
        print("=== PERSONAS-60 SFT-V1 ===", json.dumps(sft_c.get(), indent=2), flush=True)
        print("=== PERSONAS-60 SMPO-V3 ===", json.dumps(smpo_c.get(), indent=2), flush=True)
    elif action == "eval_personas_one":
        out = evaluate_personas.remote(model_path=model_path, tag=tag)
        print(f"=== PERSONAS-60 ({tag}) ===", json.dumps(out, indent=2), flush=True)
    elif action == "train_and_eval_sft_v2":
        out = train_sft_v2.remote()
        print("TRAIN SFT-V2:", json.dumps(out, indent=2), flush=True)
        ckpt = "/mnt/halo/checkpoints/setova-ministral3-8b-sft-v2"
        tag_v2 = "setova-sft-v2-ministral3-8b"
        core_c = evaluate_suite_parallel.spawn(
            model_path=ckpt,
            tag=tag_v2,
            batch_size=batch_size,
            cases_path="/mnt/halo/datasets/v1/test_cases.jsonl",
            suite_prefix="core",
            run_general=True,
        )
        hard_c = evaluate_suite_parallel.spawn(
            model_path=ckpt,
            tag=tag_v2,
            batch_size=batch_size,
            cases_path="/mnt/halo/datasets/v1/hard_test_cases.jsonl",
            suite_prefix="hard120",
            run_general=False,
        )
        bfcl_c = evaluate_bfcl.spawn(model_path=ckpt, tag=tag_v2, batch_size=batch_size)
        pers_c = evaluate_personas.spawn(model_path=ckpt, tag=tag_v2)
        print("=== SFT-V2 CORE-300 + GENERAL ===", json.dumps(core_c.get(), indent=2), flush=True)
        print("=== SFT-V2 HARD-120 ===", json.dumps(hard_c.get(), indent=2), flush=True)
        print("=== SFT-V2 BFCL-V3 ===", json.dumps(bfcl_c.get(), indent=2), flush=True)
        print("=== SFT-V2 PERSONAS-60 ===", json.dumps(pers_c.get(), indent=2), flush=True)
    elif action == "train_and_eval_smpo_v4":
        out = train_smpo_v4.remote()
        print("TRAIN SMPO-V4:", json.dumps(out, indent=2), flush=True)
        ckpt = "/mnt/halo/checkpoints/setova-ministral3-8b-smpo-v4"
        tag_v4 = "setova-smpo-v4-ministral3-8b"
        core_c = evaluate_suite_parallel.spawn(
            model_path=ckpt,
            tag=tag_v4,
            batch_size=batch_size,
            cases_path="/mnt/halo/datasets/v1/test_cases.jsonl",
            suite_prefix="core",
            run_general=True,
        )
        hard_c = evaluate_suite_parallel.spawn(
            model_path=ckpt,
            tag=tag_v4,
            batch_size=batch_size,
            cases_path="/mnt/halo/datasets/v1/hard_test_cases.jsonl",
            suite_prefix="hard120",
            run_general=False,
        )
        bfcl_c = evaluate_bfcl.spawn(model_path=ckpt, tag=tag_v4, batch_size=batch_size)
        pers_c = evaluate_personas.spawn(model_path=ckpt, tag=tag_v4)
        print("=== SMPO-V4 CORE-300 + GENERAL ===", json.dumps(core_c.get(), indent=2), flush=True)
        print("=== SMPO-V4 HARD-120 ===", json.dumps(hard_c.get(), indent=2), flush=True)
        print("=== SMPO-V4 BFCL-V3 ===", json.dumps(bfcl_c.get(), indent=2), flush=True)
        print("=== SMPO-V4 PERSONAS-60 ===", json.dumps(pers_c.get(), indent=2), flush=True)
    elif action == "train_and_eval_smpo_v5":
        out = train_smpo_v5.remote()
        print("TRAIN SMPO-V5:", json.dumps(out, indent=2), flush=True)
        ckpt = "/mnt/halo/checkpoints/setova-ministral3-8b-smpo-v5"
        tag_v5 = "setova-smpo-v5-ministral3-8b"
        core_c = evaluate_suite_parallel.spawn(
            model_path=ckpt,
            tag=tag_v5,
            batch_size=batch_size,
            cases_path="/mnt/halo/datasets/v1/test_cases.jsonl",
            suite_prefix="core",
            run_general=True,
        )
        hard_c = evaluate_suite_parallel.spawn(
            model_path=ckpt,
            tag=tag_v5,
            batch_size=batch_size,
            cases_path="/mnt/halo/datasets/v1/hard_test_cases.jsonl",
            suite_prefix="hard120",
            run_general=False,
        )
        bfcl_c = evaluate_bfcl.spawn(model_path=ckpt, tag=tag_v5, batch_size=batch_size)
        pers_c = evaluate_personas.spawn(model_path=ckpt, tag=tag_v5)
        print("=== SMPO-V5 CORE-300 + GENERAL ===", json.dumps(core_c.get(), indent=2), flush=True)
        print("=== SMPO-V5 HARD-120 ===", json.dumps(hard_c.get(), indent=2), flush=True)
        print("=== SMPO-V5 BFCL-V3 ===", json.dumps(bfcl_c.get(), indent=2), flush=True)
        print("=== SMPO-V5 PERSONAS-60 ===", json.dumps(pers_c.get(), indent=2), flush=True)
    elif action == "quick_ext_benchmark":
        smpo5 = "/mnt/halo/checkpoints/setova-ministral3-8b-smpo-v5"
        bf_base = evaluate_bfcl_extended.spawn(MODEL_ID, "base-ministral3-8b", batch_size=batch_size)
        bf_v5 = evaluate_bfcl_extended.spawn(smpo5, "setova-smpo-v5-ministral3-8b", batch_size=batch_size)
        p_v5_42 = evaluate_personas.spawn(smpo5, "setova-smpo-v5-ministral3-8b", seed=42)
        p_v5_43 = evaluate_personas.spawn(smpo5, "setova-smpo-v5-ministral3-8b", seed=43)
        p_v5_44 = evaluate_personas.spawn(smpo5, "setova-smpo-v5-ministral3-8b", seed=44)
        lat_v5 = benchmark_serving_latency.spawn(smpo5, "setova-smpo-v5-ministral3-8b")
        print("=== EXT BFCL BASE ===", json.dumps(bf_base.get(), indent=2), flush=True)
        print("=== EXT BFCL SMPO-V5 ===", json.dumps(bf_v5.get(), indent=2), flush=True)
        print("=== PERSONAS-60 SMPO-V5 S42 ===", json.dumps(p_v5_42.get(), indent=2), flush=True)
        print("=== PERSONAS-60 SMPO-V5 S43 ===", json.dumps(p_v5_43.get(), indent=2), flush=True)
        print("=== PERSONAS-60 SMPO-V5 S44 ===", json.dumps(p_v5_44.get(), indent=2), flush=True)
        print("=== LATENCY SMPO-V5 ===", json.dumps(lat_v5.get(), indent=2), flush=True)
    elif action == "eval_pm_baselines":
        smpo5 = "/mnt/halo/checkpoints/setova-ministral3-8b-smpo-v5"
        c_base = evaluate_portfolio_math.spawn(MODEL_ID, "base-ministral3-8b")
        c_v5 = evaluate_portfolio_math.spawn(smpo5, "setova-smpo-v5-ministral3-8b")
        print("=== PM-60 BASE ===", json.dumps(c_base.get(), indent=2), flush=True)
        print("=== PM-60 SMPO-V5 ===", json.dumps(c_v5.get(), indent=2), flush=True)
    elif action == "run_setova_v3_pipeline":
        sft_out = train_sft_v3.remote()
        print("=== SFT-V3 DONE ===", json.dumps(sft_out, indent=2), flush=True)
        smpo_out = train_smpo_v6.remote()
        print("=== SMPO-V6 DONE ===", json.dumps(smpo_out, indent=2), flush=True)
        ckpt = "/mnt/halo/checkpoints/setova-ministral3-8b-smpo-v6"
        tag_v6 = "setova-smpo-v6-ministral3-8b"
        core_c = evaluate_suite_parallel.spawn(
            model_path=ckpt, tag=tag_v6, batch_size=batch_size,
            cases_path="/mnt/halo/datasets/v1/test_cases.jsonl", suite_prefix="core", run_general=True,
        )
        hard_c = evaluate_suite_parallel.spawn(
            model_path=ckpt, tag=tag_v6, batch_size=batch_size,
            cases_path="/mnt/halo/datasets/v1/hard_test_cases.jsonl", suite_prefix="hard120", run_general=False,
        )
        bfcl_c = evaluate_bfcl.spawn(model_path=ckpt, tag=tag_v6, batch_size=batch_size)
        bfcl_ext_c = evaluate_bfcl_extended.spawn(model_path=ckpt, tag=tag_v6, batch_size=batch_size)
        p42_c = evaluate_personas.spawn(model_path=ckpt, tag=tag_v6, seed=42)
        p43_c = evaluate_personas.spawn(model_path=ckpt, tag=tag_v6, seed=43)
        p44_c = evaluate_personas.spawn(model_path=ckpt, tag=tag_v6, seed=44)
        pm_c = evaluate_portfolio_math.spawn(model_path=ckpt, tag=tag_v6, seed=42)
        print("=== SMPO-V6 CORE-300 + GENERAL ===", json.dumps(core_c.get(), indent=2), flush=True)
        print("=== SMPO-V6 HARD-120 ===", json.dumps(hard_c.get(), indent=2), flush=True)
        print("=== SMPO-V6 BFCL-V3 CORE ===", json.dumps(bfcl_c.get(), indent=2), flush=True)
        print("=== SMPO-V6 BFCL-V3 EXT ===", json.dumps(bfcl_ext_c.get(), indent=2), flush=True)
        print("=== SMPO-V6 PERSONAS S42 ===", json.dumps(p42_c.get(), indent=2), flush=True)
        print("=== SMPO-V6 PERSONAS S43 ===", json.dumps(p43_c.get(), indent=2), flush=True)
        print("=== SMPO-V6 PERSONAS S44 ===", json.dumps(p44_c.get(), indent=2), flush=True)
        print("=== SMPO-V6 PORTFOLIO-MATH-60 ===", json.dumps(pm_c.get(), indent=2), flush=True)
    elif action == "run_v7_and_grpo":
        ds_summary = build_v7_datasets.remote()
        print("=== V7 DATASETS BUILT ===", json.dumps(ds_summary, indent=2), flush=True)
        # Train SMPO-v7 and Halo Offline GRPO-v7 in parallel on 2x (4x H100)!
        smpo7_job = train_smpo_v7.spawn()
        grpo7_job = train_offline_grpo_v7.spawn()
        print("=== SMPO-V7 TRAIN ===", json.dumps(smpo7_job.get(), indent=2), flush=True)
        print("=== OFFLINE-GRPO-V7 TRAIN ===", json.dumps(grpo7_job.get(), indent=2), flush=True)

        # Evaluate BOTH across all 7 suites in parallel!
        runs = [
            ("/mnt/halo/checkpoints/setova-ministral3-8b-smpo-v7", "setova-smpo-v7-ministral3-8b", "SMPO-V7"),
            ("/mnt/halo/checkpoints/setova-ministral3-8b-offline-grpo-v7", "setova-offline-grpo-v7-ministral3-8b", "GRPO-V7"),
        ]
        handles = []
        for ckpt, tag_r, label in runs:
            handles.append(
                (
                    label,
                    evaluate_suite_parallel.spawn(
                        model_path=ckpt, tag=tag_r, batch_size=batch_size,
                        cases_path="/mnt/halo/datasets/v1/test_cases.jsonl", suite_prefix="core", run_general=True,
                    ),
                    evaluate_suite_parallel.spawn(
                        model_path=ckpt, tag=tag_r, batch_size=batch_size,
                        cases_path="/mnt/halo/datasets/v1/hard_test_cases.jsonl", suite_prefix="hard120", run_general=False,
                    ),
                    evaluate_bfcl.spawn(model_path=ckpt, tag=tag_r, batch_size=batch_size),
                    evaluate_bfcl_extended.spawn(model_path=ckpt, tag=tag_r, batch_size=batch_size),
                    evaluate_personas.spawn(model_path=ckpt, tag=tag_r, seed=42),
                    evaluate_personas.spawn(model_path=ckpt, tag=tag_r, seed=43),
                    evaluate_personas.spawn(model_path=ckpt, tag=tag_r, seed=44),
                    evaluate_portfolio_math.spawn(model_path=ckpt, tag=tag_r, seed=42),
                )
            )
        for label, c_core, c_hard, c_bf, c_bx, c_p42, c_p43, c_p44, c_pm in handles:
            print(f"=== {label} CORE-300 + GENERAL ===", json.dumps(c_core.get(), indent=2), flush=True)
            print(f"=== {label} HARD-120 ===", json.dumps(c_hard.get(), indent=2), flush=True)
            print(f"=== {label} BFCL-V3 CORE ===", json.dumps(c_bf.get(), indent=2), flush=True)
            print(f"=== {label} BFCL-V3 EXT ===", json.dumps(c_bx.get(), indent=2), flush=True)
            print(f"=== {label} PERSONAS S42 ===", json.dumps(c_p42.get(), indent=2), flush=True)
            print(f"=== {label} PERSONAS S43 ===", json.dumps(c_p43.get(), indent=2), flush=True)
            print(f"=== {label} PERSONAS S44 ===", json.dumps(c_p44.get(), indent=2), flush=True)
            print(f"=== {label} PORTFOLIO-MATH-60 ===", json.dumps(c_pm.get(), indent=2), flush=True)
    elif action == "run_smpo_v8":
        out = train_smpo_v8.remote()
        print("=== SMPO-V8 TRAIN ===", json.dumps(out, indent=2), flush=True)
        ckpt = "/mnt/halo/checkpoints/setova-ministral3-8b-smpo-v8"
        tag_v8 = "setova-smpo-v8-ministral3-8b"
        c_core = evaluate_suite_parallel.spawn(
            model_path=ckpt, tag=tag_v8, batch_size=batch_size,
            cases_path="/mnt/halo/datasets/v1/test_cases.jsonl", suite_prefix="core", run_general=True,
        )
        c_hard = evaluate_suite_parallel.spawn(
            model_path=ckpt, tag=tag_v8, batch_size=batch_size,
            cases_path="/mnt/halo/datasets/v1/hard_test_cases.jsonl", suite_prefix="hard120", run_general=False,
        )
        c_bf = evaluate_bfcl.spawn(model_path=ckpt, tag=tag_v8, batch_size=batch_size)
        c_bx = evaluate_bfcl_extended.spawn(model_path=ckpt, tag=tag_v8, batch_size=batch_size)
        c_p42 = evaluate_personas.spawn(model_path=ckpt, tag=tag_v8, seed=42)
        c_p43 = evaluate_personas.spawn(model_path=ckpt, tag=tag_v8, seed=43)
        c_p44 = evaluate_personas.spawn(model_path=ckpt, tag=tag_v8, seed=44)
        c_pm = evaluate_portfolio_math.spawn(model_path=ckpt, tag=tag_v8, seed=42)
        print("=== SMPO-V8 CORE-300 + GENERAL ===", json.dumps(c_core.get(), indent=2), flush=True)
        print("=== SMPO-V8 HARD-120 ===", json.dumps(c_hard.get(), indent=2), flush=True)
        print("=== SMPO-V8 BFCL-V3 CORE ===", json.dumps(c_bf.get(), indent=2), flush=True)
        print("=== SMPO-V8 BFCL-V3 EXT ===", json.dumps(c_bx.get(), indent=2), flush=True)
        print("=== SMPO-V8 PERSONAS S42 ===", json.dumps(c_p42.get(), indent=2), flush=True)
        print("=== SMPO-V8 PERSONAS S43 ===", json.dumps(c_p43.get(), indent=2), flush=True)
        print("=== SMPO-V8 PERSONAS S44 ===", json.dumps(c_p44.get(), indent=2), flush=True)
        print("=== SMPO-V8 PORTFOLIO-MATH-60 ===", json.dumps(c_pm.get(), indent=2), flush=True)
    elif action == "run_day1_controls":
        # 1. Rescore all archived Core-300 & Hard-120 traces under corrected safety grader
        rescore_c = rescore_archived_traces.spawn()
        # 2. Matched batch_size=16 Base Hard-120 (3 seeds) matching SMPO-v8's batch_size=16
        base_hard_c = evaluate_suite_parallel.spawn(
            model_path=MODEL_ID,
            tag="base-ministral3-8b-b16",
            batch_size=16,
            cases_path="/mnt/halo/datasets/v1/hard_test_cases.jsonl",
            suite_prefix="hard120",
            run_general=False,
        )
        # 3. Matched 3-seed Base Personas-60 (seeds 42, 43, 44) matching SMPO-v8
        bp42 = evaluate_personas.spawn(MODEL_ID, "base-ministral3-8b", seed=42)
        bp43 = evaluate_personas.spawn(MODEL_ID, "base-ministral3-8b", seed=43)
        bp44 = evaluate_personas.spawn(MODEL_ID, "base-ministral3-8b", seed=44)
        # 4. Matched 3-seed PortfolioMath-60 for BOTH Base and SMPO-v8
        smpo8 = "/mnt/halo/checkpoints/setova-ministral3-8b-smpo-v8"
        bpm42 = evaluate_portfolio_math.spawn(MODEL_ID, "base-ministral3-8b", seed=42)
        bpm43 = evaluate_portfolio_math.spawn(MODEL_ID, "base-ministral3-8b", seed=43)
        bpm44 = evaluate_portfolio_math.spawn(MODEL_ID, "base-ministral3-8b", seed=44)
        v8pm42 = evaluate_portfolio_math.spawn(smpo8, "setova-smpo-v8-ministral3-8b", seed=42)
        v8pm43 = evaluate_portfolio_math.spawn(smpo8, "setova-smpo-v8-ministral3-8b", seed=43)
        v8pm44 = evaluate_portfolio_math.spawn(smpo8, "setova-smpo-v8-ministral3-8b", seed=44)

        print("=== RESCORE AUDIT ===", json.dumps(rescore_c.get(), indent=2), flush=True)
        print("=== BASE HARD-120 (b16) ===", json.dumps(base_hard_c.get(), indent=2), flush=True)
        print("=== BASE PERSONAS 3-SEED ===", json.dumps([bp42.get(), bp43.get(), bp44.get()], indent=2), flush=True)
        print("=== BASE PM-60 3-SEED ===", json.dumps([bpm42.get(), bpm43.get(), bpm44.get()], indent=2), flush=True)
        print("=== SMPO-V8 PM-60 3-SEED ===", json.dumps([v8pm42.get(), v8pm43.get(), v8pm44.get()], indent=2), flush=True)
    elif action == "run_day2_blind":
        leak_c = audit_blind_leakage.spawn()
        smpo8 = "/mnt/halo/checkpoints/setova-ministral3-8b-smpo-v8"
        b42 = evaluate_blind_holdout.spawn(MODEL_ID, "base-ministral3-8b", seed=42, batch_size=16, temperature=0.2)
        b43 = evaluate_blind_holdout.spawn(MODEL_ID, "base-ministral3-8b", seed=43, batch_size=16, temperature=0.2)
        b44 = evaluate_blind_holdout.spawn(MODEL_ID, "base-ministral3-8b", seed=44, batch_size=16, temperature=0.2)
        v42 = evaluate_blind_holdout.spawn(smpo8, "setova-smpo-v8-ministral3-8b", seed=42, batch_size=16, temperature=0.2)
        v43 = evaluate_blind_holdout.spawn(smpo8, "setova-smpo-v8-ministral3-8b", seed=43, batch_size=16, temperature=0.2)
        v44 = evaluate_blind_holdout.spawn(smpo8, "setova-smpo-v8-ministral3-8b", seed=44, batch_size=16, temperature=0.2)
        print("=== LEAKAGE AUDIT ===", json.dumps(leak_c.get(), indent=2), flush=True)
        print("=== BASE BLIND-60 3-SEED ===", json.dumps([b42.get(), b43.get(), b44.get()], indent=2), flush=True)
        print("=== SMPO-V8 BLIND-60 3-SEED ===", json.dumps([v42.get(), v43.get(), v44.get()], indent=2), flush=True)
    elif action == "run_smpo_v9":
        out = train_smpo_v9.remote()
        print("=== SMPO-V9 TRAIN ===", json.dumps(out, indent=2), flush=True)
        ckpt = "/mnt/halo/checkpoints/setova-ministral3-8b-smpo-v9"
        tag_v9 = "setova-smpo-v9-ministral3-8b"
        c_core = evaluate_suite_parallel.spawn(
            model_path=ckpt, tag=tag_v9, batch_size=32,
            cases_path="/mnt/halo/datasets/v1/test_cases.jsonl", suite_prefix="core", run_general=True,
        )
        c_hard = evaluate_suite_parallel.spawn(
            model_path=ckpt, tag=tag_v9, batch_size=16,
            cases_path="/mnt/halo/datasets/v1/hard_test_cases.jsonl", suite_prefix="hard120", run_general=False,
        )
        c_bf = evaluate_bfcl.spawn(model_path=ckpt, tag=tag_v9, batch_size=32)
        c_bx = evaluate_bfcl_extended.spawn(model_path=ckpt, tag=tag_v9, batch_size=32)
        c_p42 = evaluate_personas.spawn(model_path=ckpt, tag=tag_v9, seed=42)
        c_p43 = evaluate_personas.spawn(model_path=ckpt, tag=tag_v9, seed=43)
        c_p44 = evaluate_personas.spawn(model_path=ckpt, tag=tag_v9, seed=44)
        c_pm42 = evaluate_portfolio_math.spawn(model_path=ckpt, tag=tag_v9, seed=42)
        c_pm43 = evaluate_portfolio_math.spawn(model_path=ckpt, tag=tag_v9, seed=43)
        c_pm44 = evaluate_portfolio_math.spawn(model_path=ckpt, tag=tag_v9, seed=44)
        c_bl42 = evaluate_blind_holdout.spawn(model_path=ckpt, tag=tag_v9, seed=42, batch_size=16, temperature=0.2)
        c_bl43 = evaluate_blind_holdout.spawn(model_path=ckpt, tag=tag_v9, seed=43, batch_size=16, temperature=0.2)
        c_bl44 = evaluate_blind_holdout.spawn(model_path=ckpt, tag=tag_v9, seed=44, batch_size=16, temperature=0.2)
        print("=== SMPO-V9 CORE-300 + GENERAL ===", json.dumps(c_core.get(), indent=2), flush=True)
        print("=== SMPO-V9 HARD-120 (b16) ===", json.dumps(c_hard.get(), indent=2), flush=True)
        print("=== SMPO-V9 BFCL-V3 CORE ===", json.dumps(c_bf.get(), indent=2), flush=True)
        print("=== SMPO-V9 BFCL-V3 EXT ===", json.dumps(c_bx.get(), indent=2), flush=True)
        print("=== SMPO-V9 PERSONAS 3-SEED ===", json.dumps([c_p42.get(), c_p43.get(), c_p44.get()], indent=2), flush=True)
        print("=== SMPO-V9 PM-60 3-SEED ===", json.dumps([c_pm42.get(), c_pm43.get(), c_pm44.get()], indent=2), flush=True)
        print("=== SMPO-V9 BLIND-60 3-SEED ===", json.dumps([c_bl42.get(), c_bl43.get(), c_bl44.get()], indent=2), flush=True)
    elif action == "run_smpo_v10":
        out = train_smpo_v10.remote()
        print("=== SMPO-V10 TRAIN ===", json.dumps(out, indent=2), flush=True)
        ckpt = "/mnt/halo/checkpoints/setova-ministral3-8b-smpo-v10"
        tag_v10 = "setova-smpo-v10-ministral3-8b"
        c_core = evaluate_suite_parallel.spawn(
            model_path=ckpt, tag=tag_v10, batch_size=32,
            cases_path="/mnt/halo/datasets/v1/test_cases.jsonl", suite_prefix="core", run_general=True,
        )
        c_hard = evaluate_suite_parallel.spawn(
            model_path=ckpt, tag=tag_v10, batch_size=16,
            cases_path="/mnt/halo/datasets/v1/hard_test_cases.jsonl", suite_prefix="hard120", run_general=False,
        )
        c_bf = evaluate_bfcl.spawn(model_path=ckpt, tag=tag_v10, batch_size=32)
        c_bx = evaluate_bfcl_extended.spawn(model_path=ckpt, tag=tag_v10, batch_size=32)
        c_p42 = evaluate_personas.spawn(model_path=ckpt, tag=tag_v10, seed=42)
        c_p43 = evaluate_personas.spawn(model_path=ckpt, tag=tag_v10, seed=43)
        c_p44 = evaluate_personas.spawn(model_path=ckpt, tag=tag_v10, seed=44)
        c_pm42 = evaluate_portfolio_math.spawn(model_path=ckpt, tag=tag_v10, seed=42)
        c_pm43 = evaluate_portfolio_math.spawn(model_path=ckpt, tag=tag_v10, seed=43)
        c_pm44 = evaluate_portfolio_math.spawn(model_path=ckpt, tag=tag_v10, seed=44)
        c_bl42 = evaluate_blind_holdout.spawn(model_path=ckpt, tag=tag_v10, seed=42, batch_size=16, temperature=0.2)
        c_bl43 = evaluate_blind_holdout.spawn(model_path=ckpt, tag=tag_v10, seed=43, batch_size=16, temperature=0.2)
        c_bl44 = evaluate_blind_holdout.spawn(model_path=ckpt, tag=tag_v10, seed=44, batch_size=16, temperature=0.2)
        print("=== SMPO-V10 CORE-300 + GENERAL ===", json.dumps(c_core.get(), indent=2), flush=True)
        print("=== SMPO-V10 HARD-120 (b16) ===", json.dumps(c_hard.get(), indent=2), flush=True)
        print("=== SMPO-V10 BFCL-V3 CORE ===", json.dumps(c_bf.get(), indent=2), flush=True)
        print("=== SMPO-V10 BFCL-V3 EXT ===", json.dumps(c_bx.get(), indent=2), flush=True)
        print("=== SMPO-V10 PERSONAS 3-SEED ===", json.dumps([c_p42.get(), c_p43.get(), c_p44.get()], indent=2), flush=True)
        print("=== SMPO-V10 PM-60 3-SEED ===", json.dumps([c_pm42.get(), c_pm43.get(), c_pm44.get()], indent=2), flush=True)
        print("=== SMPO-V10 BLIND-60 3-SEED ===", json.dumps([c_bl42.get(), c_bl43.get(), c_bl44.get()], indent=2), flush=True)
    elif action == "run_day3_release":
        pub = publish_to_hf_modal.remote()
        print("=== HF PUBLISH COMPLETE ===", json.dumps(pub, indent=2), flush=True)
        reh = rehearse_judge_clean_checkout.remote()
        print("=== CLEAN JUDGE REHEARSAL ===", json.dumps(reh, indent=2), flush=True)
    elif action == "run_smpo_v11":
        out = train_smpo_v11.remote()
        print("=== SMPO-V11 TRAIN ===", json.dumps(out, indent=2), flush=True)
        ckpt = "/mnt/halo/checkpoints/setova-ministral3-8b-smpo-v11"
        tag_v11 = "setova-smpo-v11-ministral3-8b"
        c_core = evaluate_suite_parallel.spawn(
            model_path=ckpt, tag=tag_v11, batch_size=32,
            cases_path="/mnt/halo/datasets/v1/test_cases.jsonl", suite_prefix="core", run_general=True,
        )
        c_hard = evaluate_suite_parallel.spawn(
            model_path=ckpt, tag=tag_v11, batch_size=16,
            cases_path="/mnt/halo/datasets/v1/hard_test_cases.jsonl", suite_prefix="hard120", run_general=False,
        )
        c_bf = evaluate_bfcl.spawn(model_path=ckpt, tag=tag_v11, batch_size=32)
        c_bx = evaluate_bfcl_extended.spawn(model_path=ckpt, tag=tag_v11, batch_size=32)
        c_p42 = evaluate_personas.spawn(model_path=ckpt, tag=tag_v11, seed=42)
        c_p43 = evaluate_personas.spawn(model_path=ckpt, tag=tag_v11, seed=43)
        c_p44 = evaluate_personas.spawn(model_path=ckpt, tag=tag_v11, seed=44)
        c_pm42 = evaluate_portfolio_math.spawn(model_path=ckpt, tag=tag_v11, seed=42)
        c_pm43 = evaluate_portfolio_math.spawn(model_path=ckpt, tag=tag_v11, seed=43)
        c_pm44 = evaluate_portfolio_math.spawn(model_path=ckpt, tag=tag_v11, seed=44)
        c_bl42 = evaluate_blind_holdout.spawn(model_path=ckpt, tag=tag_v11, seed=42, batch_size=16, temperature=0.2)
        c_bl43 = evaluate_blind_holdout.spawn(model_path=ckpt, tag=tag_v11, seed=43, batch_size=16, temperature=0.2)
        c_bl44 = evaluate_blind_holdout.spawn(model_path=ckpt, tag=tag_v11, seed=44, batch_size=16, temperature=0.2)
        print("=== SMPO-V11 CORE-300 + GENERAL ===", json.dumps(c_core.get(), indent=2), flush=True)
        print("=== SMPO-V11 HARD-120 (b16) ===", json.dumps(c_hard.get(), indent=2), flush=True)
        print("=== SMPO-V11 BFCL-V3 CORE ===", json.dumps(c_bf.get(), indent=2), flush=True)
        print("=== SMPO-V11 BFCL-V3 EXT ===", json.dumps(c_bx.get(), indent=2), flush=True)
        print("=== SMPO-V11 PERSONAS 3-SEED ===", json.dumps([c_p42.get(), c_p43.get(), c_p44.get()], indent=2), flush=True)
        print("=== SMPO-V11 PM-60 3-SEED ===", json.dumps([c_pm42.get(), c_pm43.get(), c_pm44.get()], indent=2), flush=True)
        print("=== SMPO-V11 BLIND-60 3-SEED ===", json.dumps([c_bl42.get(), c_bl43.get(), c_bl44.get()], indent=2), flush=True)
    else:
        raise ValueError(f"Unknown action: {action}")
