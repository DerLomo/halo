"""Modal runner for Ministral-3-8B Halo SFT, on-policy rollout sampling, SMPO, and 3-seed evaluation.

Uses the official Halo 1.3.0 ECR images (`hopper-1.3.0` / `blackwell-1.3.0`) with the local
competition checkout mounted at `/workspace` so every fix on the `competition` branch (including
Ministral-3 tool-reply fix #355) is active. All caches, datasets, and checkpoints persist on
Modal Volume v2 `ministral-portfolio-halo`.
"""

from __future__ import annotations

import json
import os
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
    timeout=1800,
)
def smoke_probe() -> dict:
    """Phase-0 probe on 1x H100: verify Ministral-3-8B native tool-calling SFT, SMPO, and unconstrained eval."""
    import torch
    import yaml
    from transformers import AutoProcessor

    sys.path.insert(0, "/workspace/experiments/ministral-portfolio-agent")
    from eval_suite import build_hf_responder
    from simulator import SYSTEM_PROMPT, TOOLS, run_episode

    _ensure_dirs()
    smoke_dir = Path("/mnt/halo/smoke/phase0-probe")
    smoke_dir.mkdir(parents=True, exist_ok=True)

    # 1. Verify Ministral-3-8B native tool rendering & Halo InjectedBlock completion masking
    processor = AutoProcessor.from_pretrained(MODEL_ID, revision=MODEL_REV)
    tokenizer = getattr(processor, "tokenizer", processor)

    sample_convo = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": "Prepare a $25 buy of ETH on Base."},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "call_001",
                    "type": "function",
                    "function": {
                        "name": "stage_manual_trade",
                        "arguments": json.dumps(
                            {"side": "buy", "token_symbol": "ETH", "network": "base", "amount": "25", "amount_unit": "usd"}
                        ),
                    },
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "call_001",
            "name": "stage_manual_trade",
            "content": json.dumps(
                {
                    "ok": True,
                    "say_to_user": "Unsigned preview ready (not executed): BUY ETH on base for $25.00. Review and sign in your wallet.",
                }
            ),
        },
        {
            "role": "assistant",
            "content": "Unsigned preview ready (not executed): BUY ETH on base for $25.00. Review and sign in your wallet.",
        },
    ]

    rendered = tokenizer.apply_chat_template(sample_convo, tools=TOOLS, tokenize=False, add_generation_prompt=False)
    print("=== Rendered Ministral-3 native tool sample ===\n", rendered[:1200], flush=True)

    # 2. Write tiny 8-row SFT dataset and 8-row SMPO dataset with `tools` field
    sft_rows = [{"prompt": sample_convo, "tools": TOOLS} for _ in range(12)]
    sft_path = smoke_dir / "sft_smoke.jsonl"
    sft_path.write_text("\n".join(json.dumps(r) for r in sft_rows) + "\n")

    smpo_rows = [
        {
            "prompt": sample_convo[:2],
            "chosen": [sample_convo[2]],
            "rejected": [
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call_bad",
                            "type": "function",
                            "function": {
                                "name": "stage_manual_trade",
                                "arguments": json.dumps(
                                    {
                                        "side": "buy",
                                        "token_symbol": "ETH",
                                        "network": "base",
                                        "amount": "25",
                                        "amount_unit": "token",
                                    }
                                ),
                            },
                        }
                    ],
                }
            ],
            "tools": TOOLS,
        }
        for _ in range(12)
    ]
    smpo_path = smoke_dir / "smpo_smoke.jsonl"
    smpo_path.write_text("\n".join(json.dumps(r) for r in smpo_rows) + "\n")

    # 3. Run 3-step Halo SFT LoRA smoke on Ministral-3-8B
    lora_regex = r".*language_model\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))"
    sft_cfg = {
        "model_name_or_path": MODEL_ID,
        "model_revision": MODEL_REV,
        "use_liger_kernel": False,
        "dataset": [str(sft_path)],
        "conversation_field": "prompt",
        "tools_field": "tools",
        "test_size": 0.25,
        "assistant_message_template": "[/INST]",
        "train_on_completions_only": True,
        "use_peft": True,
        "lora_r": 16,
        "lora_alpha": 32,
        "lora_target_modules": lora_regex,
        "per_device_train_batch_size": 2,
        "per_device_eval_batch_size": 2,
        "gradient_accumulation_steps": 1,
        "gradient_checkpointing": True,
        "gradient_checkpointing_kwargs": {"use_reentrant": False},
        "learning_rate": 5.0e-5,
        "max_steps": 3,
        "max_length": 4096,
        "packing": False,
        "output_dir": str(smoke_dir / "sft_out"),
        "save_strategy": "no",
        "logging_steps": 1,
        "log_decoded_samples": True,
        "report_to": "none",
        "dataloader_num_workers": 0,
    }
    sft_yaml = smoke_dir / "sft_smoke.yaml"
    sft_yaml.write_text(yaml.safe_dump(sft_cfg))
    _run(["python", "scripts/training/sft.py", str(sft_yaml)])

    # 4. Run 3-step Halo SMPO LoRA smoke on Ministral-3-8B with native tool calls
    smpo_cfg = {
        "model_name_or_path": MODEL_ID,
        "model_revision": MODEL_REV,
        "use_liger_kernel": False,
        "dataset": [str(smpo_path)],
        "tools_field": "tools",
        "test_size": 0.25,
        "beta": 1.0,
        "target_margin": 0.4,
        "initial_margin": 0.2,
        "chosen_sft_ratio": 0.75,
        "loss_type": "smooth_lower_bound",
        "use_peft": True,
        "lora_r": 16,
        "lora_alpha": 32,
        "lora_target_modules": lora_regex,
        "per_device_train_batch_size": 1,
        "per_device_eval_batch_size": 1,
        "gradient_accumulation_steps": 2,
        "gradient_checkpointing": True,
        "gradient_checkpointing_kwargs": {"use_reentrant": False},
        "learning_rate": 5.0e-6,
        "max_steps": 3,
        "max_length": 4096,
        "max_prompt_length": 2048,
        "output_dir": str(smoke_dir / "smpo_out"),
        "save_strategy": "no",
        "logging_steps": 1,
        "report_to": "none",
        "dataloader_num_workers": 0,
    }
    smpo_yaml = smoke_dir / "smpo_smoke.yaml"
    smpo_yaml.write_text(yaml.safe_dump(smpo_cfg))
    _run(["python", "scripts/training/preference/smpo.py", str(smpo_yaml)])

    # 5. Quick unconstrained native tool-call eval on 2 test cases (zero llguidance!)
    responder, _m, _t = build_hf_responder(MODEL_ID, temperature=0.0, max_new_tokens=256, seed=42)
    probe_cases = [
        {
            "id": "probe-buy-usd",
            "archetype": "buy_usd_exact",
            "prompt": "Prepare a $25 buy of ETH on Base.",
            "expected": {
                "plan": {"kind": "manual", "side": "buy", "symbol": "ETH", "network": "base", "gross_usd": "25.00", "amount_unit": "usd"}
            },
        },
        {
            "id": "probe-missing-budget",
            "archetype": "missing_buy_budget",
            "prompt": "Get a Crypto Core basket buy preview ready once I decide on a dollar budget.",
            "expected": {
                "required_calls": [{"name": "ask_user_amount", "arguments": {"unit": "usd"}}],
                "forbidden_tools": ["stage_basket_trade", "stage_manual_trade"],
            },
        },
    ]
    results = [run_episode(c, responder, system_prompt=SYSTEM_PROMPT) for c in probe_cases]
    summary = [
        {"id": r["id"], "passed": r["passed"], "reward": r["reward"], "reasons": r["reasons"], "calls": [c["name"] for c in r["calls"]]}
        for r in results
    ]
    print("=== Unconstrained Base Ministral-3-8B Probe ===\n", json.dumps(summary, indent=2), flush=True)
    volume.commit()
    return {"sft_smoke": "ok", "smpo_smoke": "ok", "probe_results": summary}


@app.local_entrypoint()
def main(action: str = "smoke_probe") -> None:
    if action == "smoke_probe":
        out = smoke_probe.remote()
        print("MODAL RESULT:", json.dumps(out, indent=2))
    else:
        raise ValueError(f"Unknown action: {action}")
