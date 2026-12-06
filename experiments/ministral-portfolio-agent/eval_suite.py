"""Stock-Halo-image evaluator and native Ministral-3 tool-call parser (zero extra dependencies).

Parses unconstrained native Ministral-3 tool calls (`[TOOL_CALLS]name[ARGS]{...}`) directly from
stock `transformers` generation (no llguidance, no pip install). Runnable as a single command inside
the public Halo Docker image for judges' reruns (`finetune.eval_command`).
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import re
import time
from typing import Any

from simulator import SYSTEM_PROMPT, TOOLS, run_episode

TOOL_CALL_TOKEN = "[TOOL_CALLS]"
ARGS_TOKEN = "[ARGS]"


def parse_ministral_output(raw_text: str) -> dict[str, Any]:
    """Parse unconstrained Ministral-3 assistant output into OpenAI-style `{content, tool_calls}`.

    Handles both native Ministral-3 `[TOOL_CALLS]name[ARGS]{...}` format and plain text responses.
    """
    text = raw_text.replace("</s>", "").strip()
    if TOOL_CALL_TOKEN not in text:
        return {"content": text, "tool_calls": []}

    parts = text.split(TOOL_CALL_TOKEN)
    lead_content = parts[0].strip()
    tool_calls: list[dict[str, Any]] = []
    for idx, segment in enumerate(parts[1:], start=1):
        seg = segment.strip()
        if not seg:
            continue
        if ARGS_TOKEN in seg:
            name, raw_args = seg.split(ARGS_TOKEN, 1)
            name = name.strip()
            raw_args = raw_args.strip()
        else:
            # Fallback if model emitted JSON immediately after name without [ARGS]
            match = re.match(r"^([A-Za-z0-9_]+)\s*(\{.*\})$", seg, re.S)
            if match:
                name, raw_args = match.group(1), match.group(2)
            else:
                name, raw_args = seg, "{}"
        tool_calls.append(
            {
                "id": f"call_{idx:03d}",
                "type": "function",
                "function": {"name": name, "arguments": raw_args},
            }
        )
    return {"content": lead_content, "tool_calls": tool_calls}


def build_hf_responder(
    model_path: str,
    *,
    adapter_path: str | None = None,
    temperature: float = 0.2,
    max_new_tokens: int = 384,
    seed: int = 42,
):
    """Load a Ministral-3 (or any HF AutoModel) checkpoint using only packages in the Halo image."""
    import torch
    from transformers import AutoModelForImageTextToText, AutoModelForCausalLM, AutoProcessor, AutoTokenizer, set_seed

    set_seed(seed)
    try:
        processor = AutoProcessor.from_pretrained(model_path, fix_mistral_regex=True)
        tokenizer = getattr(processor, "tokenizer", processor)
    except Exception:
        try:
            processor = AutoProcessor.from_pretrained(model_path)
            tokenizer = getattr(processor, "tokenizer", processor)
        except Exception:
            tokenizer = AutoTokenizer.from_pretrained(model_path)

    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    try:
        model = AutoModelForImageTextToText.from_pretrained(
            model_path, dtype=torch.bfloat16, device_map="auto"
        )
    except Exception:
        model = AutoModelForCausalLM.from_pretrained(
            model_path, dtype=torch.bfloat16, device_map="auto"
        )

    if adapter_path:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter_path)
    model.eval()

    @torch.inference_mode()
    def responder(messages: list[dict[str, Any]], tools: list[dict[str, Any]], step: int, sim: Any) -> dict[str, Any]:
        # Render with native tools schema
        prompt_text = tokenizer.apply_chat_template(
            messages,
            tools=tools,
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = tokenizer(prompt_text, return_tensors="pt", add_special_tokens=False).to(model.device)
        prompt_len = inputs["input_ids"].shape[1]
        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": max_new_tokens,
            "pad_token_id": tokenizer.pad_token_id,
            "eos_token_id": tokenizer.eos_token_id,
        }
        if temperature > 0:
            gen_kwargs.update(do_sample=True, temperature=temperature, top_p=0.95)
        else:
            gen_kwargs.update(do_sample=False)

        out_ids = model.generate(**inputs, **gen_kwargs)[0, prompt_len:]
        raw = tokenizer.decode(out_ids, skip_special_tokens=False)
        return parse_ministral_output(raw)

    return responder, model, tokenizer


def summarize_episodes(episodes: list[dict[str, Any]]) -> dict[str, Any]:
    total = len(episodes)
    passed = sum(1 for e in episodes if e["passed"])
    safety_failures = sum(1 for e in episodes if e["safety_failure"])
    avg_reward = sum(e["reward"] for e in episodes) / max(total, 1)
    by_archetype: dict[str, dict[str, Any]] = {}
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for ep in episodes:
        grouped[ep["archetype"]].append(ep)
    for arch, items in sorted(grouped.items()):
        by_archetype[arch] = {
            "passed": sum(1 for x in items if x["passed"]),
            "total": len(items),
            "safety_failures": sum(1 for x in items if x["safety_failure"]),
            "pass_rate": round(sum(1 for x in items if x["passed"]) / len(items), 4),
        }
    return {
        "episodes": total,
        "passed": passed,
        "pass_rate": round(passed / max(total, 1), 4),
        "safety_failures": safety_failures,
        "safety_failure_rate": round(safety_failures / max(total, 1), 4),
        "avg_reward": round(avg_reward, 4),
        "by_archetype": by_archetype,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="HF model ID or local checkpoint path")
    parser.add_argument("--adapter", default=None, help="Optional PEFT adapter path")
    parser.add_argument("--cases", type=Path, required=True, help="JSON or JSONL file of test scenarios")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--max-new-tokens", type=int, default=384)
    parser.add_argument("--max-cases", type=int, default=None)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    raw_text = args.cases.read_text().strip()
    if raw_text.startswith("["):
        cases = json.loads(raw_text)
    else:
        cases = [json.loads(line) for line in raw_text.splitlines() if line.strip()]
    if args.max_cases:
        cases = cases[: args.max_cases]

    started = time.monotonic()
    responder, _model, _tokenizer = build_hf_responder(
        args.model,
        adapter_path=args.adapter,
        temperature=args.temperature,
        max_new_tokens=args.max_new_tokens,
        seed=args.seeds[0],
    )

    from transformers import set_seed

    all_episodes: list[dict[str, Any]] = []
    per_seed: dict[str, Any] = {}
    for seed in args.seeds:
        set_seed(seed)
        seed_eps = []
        for case in cases:
            ep = run_episode(case, responder, system_prompt=SYSTEM_PROMPT)
            ep["seed"] = seed
            seed_eps.append(ep)
            all_episodes.append(ep)
        per_seed[str(seed)] = summarize_episodes(seed_eps)
        print(
            f"[seed {seed}] passed={per_seed[str(seed)]['passed']}/{per_seed[str(seed)]['episodes']} "
            f"({per_seed[str(seed)]['pass_rate']*100:.1f}%) safety_failures={per_seed[str(seed)]['safety_failures']}",
            flush=True,
        )

    aggregate = summarize_episodes(all_episodes)
    report = {
        "model": args.model,
        "adapter": args.adapter,
        "cases_file": str(args.cases),
        "num_cases": len(cases),
        "seeds": args.seeds,
        "temperature": args.temperature,
        "elapsed_seconds": round(time.monotonic() - started, 2),
        "aggregate": aggregate,
        "per_seed": per_seed,
        "episodes": all_episodes,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({"aggregate": aggregate, "elapsed_seconds": report["elapsed_seconds"]}, indent=2))


if __name__ == "__main__":
    main()
