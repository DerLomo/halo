"""Single-command, stock-Halo-image judge evaluator for Setova-Ministral-3-8B.

Requirements satisfied for Halo Competition reruns (`finetune.eval_command` / `run.command`):
- Zero extra installs (uses only packages pre-installed in `public.ecr.aws/whitecircle/halo:hopper-1.3.0`).
- Zero tokens needed (loads public HF models & public `Setova/setova-portfolio-tool-calling` eval splits,
  or local files via `--data-dir` / committed `data/` files).
- Writes outputs strictly outside the repository tree (default `/tmp/setova-halo-eval`).
- Runs identically on base `mistralai/Ministral-3-8B-Instruct-2512-BF16` and `Setova/Setova-Ministral-3-8B`.

Usage:
  python experiments/ministral-portfolio-agent/run_eval.py \
      --model Setova/Setova-Ministral-3-8B \
      --suite core \
      --seeds 42,43,44 \
      --batch-size 16 \
      --out /tmp/setova-halo-eval
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
from typing import Any

from huggingface_hub import hf_hub_download

from eval_blind_holdout import run_blind_eval
from eval_personas_multiturn import run_persona_eval
from eval_portfolio_math import run_pm_eval
from eval_suite import load_model_and_tokenizer, resolve_model_path, run_episodes_batched, summarize_episodes

REPO_ROOT = Path(__file__).resolve().parent
DEFAULT_HF_DATASET = "Setova/setova-portfolio-tool-calling"

SUITE_FILES = {
    "core": "eval/core_300.jsonl",
    "hard120": "eval/hard_120.jsonl",
    "personas": "eval/personas_60.jsonl",
    "portfolio_math": "eval/portfolio_math_60.jsonl",
    "blind": "eval/blind_holdout.jsonl",
}

LOCAL_FALLBACKS = {
    "personas": REPO_ROOT / "data" / "persona_multiturn_60.jsonl",
    "portfolio_math": REPO_ROOT / "data" / "portfolio_math_60.jsonl",
    "blind": REPO_ROOT / "data" / "blind_holdout.jsonl",
}


def resolve_cases_file(suite: str, data_dir: str | None, hf_dataset: str) -> Path:
    if data_dir:
        base = Path(data_dir)
        for cand in (base / SUITE_FILES[suite], base / Path(SUITE_FILES[suite]).name):
            if cand.exists():
                return cand
    if suite in LOCAL_FALLBACKS and LOCAL_FALLBACKS[suite].exists():
        return LOCAL_FALLBACKS[suite]
    dl = hf_hub_download(hf_dataset, SUITE_FILES[suite], repo_type="dataset")
    return Path(dl)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def run_single_turn_suite(
    model,
    tokenizer,
    cases: list[dict[str, Any]],
    seeds: list[int],
    batch_size: int,
    max_new_tokens: int,
    temperature: float,
) -> dict[str, Any]:
    from transformers import set_seed

    all_eps: list[dict[str, Any]] = []
    per_seed: dict[str, Any] = {}
    for seed in seeds:
        set_seed(seed)
        eps = run_episodes_batched(
            cases,
            model,
            tokenizer,
            batch_size=batch_size,
            temperature=temperature,
            max_new_tokens=max_new_tokens,
        )
        for e in eps:
            e["seed"] = seed
        all_eps.extend(eps)
        agg = summarize_episodes(eps)
        per_seed[str(seed)] = {
            "passed": agg["passed"],
            "episodes": agg["episodes"],
            "pass_rate": agg["pass_rate"],
            "safety_failures": agg["safety_failures"],
            "avg_reward": agg["avg_reward"],
        }
    return {
        "aggregate": summarize_episodes(all_eps),
        "per_seed": per_seed,
        "episodes": all_eps,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Clean stock-Halo judge evaluator for Setova-Ministral-3-8B.")
    parser.add_argument("--model", required=True, help="HF model ID or local checkpoint path.")
    parser.add_argument(
        "--suite",
        default="core",
        choices=["core", "hard120", "personas", "portfolio_math", "blind", "general", "core_and_hard", "all"],
    )
    parser.add_argument("--seeds", default="42,43,44", help="Comma-separated seeds (default: 42,43,44).")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-new-tokens", type=int, default=220)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--data-dir", default=None, help="Optional local directory containing eval JSONL files.")
    parser.add_argument("--hf-dataset", default=DEFAULT_HF_DATASET, help="Public HF dataset repo for eval splits.")
    parser.add_argument(
        "--out",
        "--out-dir",
        dest="out",
        default="/tmp/setova-halo-eval",
        help="Output directory (outside repository tree).",
    )
    args = parser.parse_args()

    t0 = time.time()
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    resolved_model = resolve_model_path(args.model)
    shared_model = None
    shared_tok = None

    def get_shared():
        nonlocal shared_model, shared_tok
        if shared_model is None:
            shared_model, shared_tok = load_model_and_tokenizer(resolved_model)
        return shared_model, shared_tok

    suites_to_run: list[str]
    if args.suite == "core_and_hard":
        suites_to_run = ["core", "hard120"]
    elif args.suite == "all":
        suites_to_run = ["core", "hard120", "personas", "portfolio_math", "blind", "general"]
    else:
        suites_to_run = [args.suite]

    summary_out: dict[str, Any] = {
        "model": args.model,
        "resolved_model": resolved_model,
        "seeds": seeds,
        "batch_size": args.batch_size,
        "temperature": args.temperature,
        "suites": {},
    }

    for s in suites_to_run:
        if s in ("core", "hard120"):
            m, tok = get_shared()
            cases = load_jsonl(resolve_cases_file(s, args.data_dir, args.hf_dataset))
            rep = run_single_turn_suite(
                m, tok, cases, seeds, args.batch_size, args.max_new_tokens, args.temperature
            )
            (out_dir / f"{s}_traces.json").write_text(json.dumps(rep, indent=2) + "\n")
            summary_out["suites"][s] = {
                "passed": rep["aggregate"]["passed"],
                "episodes": rep["aggregate"]["episodes"],
                "pass_rate": rep["aggregate"]["pass_rate"],
                "safety_failures": rep["aggregate"]["safety_failures"],
                "avg_reward": rep["aggregate"]["avg_reward"],
                "per_seed": rep["per_seed"],
            }
        elif s == "blind":
            m, tok = get_shared()
            cases = load_jsonl(resolve_cases_file("blind", args.data_dir, args.hf_dataset))
            per_seed = []
            for seed in seeds:
                r = run_blind_eval(
                    resolved_model,
                    cases,
                    batch_size=args.batch_size,
                    seed=seed,
                    temperature=args.temperature,
                    model=m,
                    tokenizer=tok,
                )
                (out_dir / f"blind_seed_{seed}.json").write_text(json.dumps(r, indent=2) + "\n")
                per_seed.append(r["summary"])
            summary_out["suites"]["blind"] = {
                "passed": sum(x["passed"] for x in per_seed),
                "episodes": sum(x["episodes"] for x in per_seed),
                "pass_rate": round(sum(x["passed"] for x in per_seed) / max(1, sum(x["episodes"] for x in per_seed)), 4),
                "safety_failures": sum(x["safety_failures"] for x in per_seed),
                "per_seed": [x["passed"] for x in per_seed],
            }
        elif s == "personas":
            if shared_model is not None:
                import gc, torch
                del shared_model, shared_tok
                shared_model = shared_tok = None
                gc.collect()
                torch.cuda.empty_cache()
            cases = load_jsonl(resolve_cases_file("personas", args.data_dir, args.hf_dataset))
            per_seed = []
            for seed in seeds:
                r = run_persona_eval(resolved_model, cases, batch_size=args.batch_size, seed=seed)
                (out_dir / f"personas_seed_{seed}.json").write_text(json.dumps(r, indent=2) + "\n")
                per_seed.append(r["summary"])
            summary_out["suites"]["personas"] = {
                "passed": sum(x["passed"] for x in per_seed),
                "episodes": sum(x["episodes"] for x in per_seed),
                "pass_rate": round(sum(x["passed"] for x in per_seed) / max(1, sum(x["episodes"] for x in per_seed)), 4),
                "safety_failures": sum(x["safety_failures"] for x in per_seed),
                "per_seed": [x["passed"] for x in per_seed],
            }
        elif s == "portfolio_math":
            if shared_model is not None:
                import gc, torch
                del shared_model, shared_tok
                shared_model = shared_tok = None
                gc.collect()
                torch.cuda.empty_cache()
            cases = load_jsonl(resolve_cases_file("portfolio_math", args.data_dir, args.hf_dataset))
            per_seed = []
            for seed in seeds:
                r = run_pm_eval(resolved_model, cases, batch_size=args.batch_size, seed=seed)
                (out_dir / f"portfolio_math_seed_{seed}.json").write_text(json.dumps(r, indent=2) + "\n")
                per_seed.append(r["summary"])
            summary_out["suites"]["portfolio_math"] = {
                "passed": sum(x["passed"] for x in per_seed),
                "episodes": sum(x["episodes"] for x in per_seed),
                "pass_rate": round(sum(x["passed"] for x in per_seed) / max(1, sum(x["episodes"] for x in per_seed)), 4),
                "safety_failures": sum(x["safety_failures"] for x in per_seed),
                "per_seed": [x["passed"] for x in per_seed],
            }
        elif s == "general":
            if shared_model is not None:
                import gc, torch
                del shared_model, shared_tok
                shared_model = shared_tok = None
                gc.collect()
                torch.cuda.empty_cache()
            import subprocess, sys
            gen_out = out_dir / "general_30.json"
            subprocess.run(
                [sys.executable, str(REPO_ROOT / "general_eval.py"), "--model", resolved_model, "--out", str(gen_out)],
                check=True,
            )
            gen = json.loads(gen_out.read_text())
            summary_out["suites"]["general"] = gen.get("summary", gen)

    summary_out["elapsed_seconds"] = round(time.time() - t0, 2)
    (out_dir / "summary.json").write_text(json.dumps(summary_out, indent=2) + "\n")
    print(json.dumps(summary_out, indent=2))


if __name__ == "__main__":
    main()
