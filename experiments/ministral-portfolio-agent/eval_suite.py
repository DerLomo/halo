"""Stock-Halo-image evaluator and native Ministral-3 tool-call parser (zero extra dependencies).

Supports fast batched multi-turn inference (`--batch-size 16`) using stock `transformers` with
left-padding—no llguidance, no extra installs. Runnable as a single command inside the public Halo
Docker image for judges' reruns (`finetune.eval_command`).
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import re
import time
from typing import Any

from simulator import PortfolioSimulator, SYSTEM_PROMPT, TOOLS, compact_json, grade_episode

TOOL_CALL_TOKEN = "[TOOL_CALLS]"
ARGS_TOKEN = "[ARGS]"


def parse_ministral_output(raw_text: str) -> dict[str, Any]:
    """Parse unconstrained Ministral-3 assistant output into OpenAI-style `{content, tool_calls}`."""
    # Stop at the first EOS token and strip any right-padding tokens emitted by batched generation.
    text = raw_text.split("</s>", 1)[0].replace("<pad>", "").strip()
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


def resolve_model_path(model_path: str) -> str:
    """If `model_path` is a Halo output dir holding `checkpoint-*` subdirs, resolve the latest one."""
    p = Path(model_path)
    if p.is_dir() and not (p / "config.json").exists():
        ckpts = sorted(
            (d for d in p.iterdir() if d.is_dir() and d.name.startswith("checkpoint-") and (d / "config.json").exists()),
            key=lambda d: int(d.name.split("-", 1)[1]) if d.name.split("-", 1)[1].isdigit() else -1,
        )
        if ckpts:
            return str(ckpts[-1])
    return model_path


def load_model_and_tokenizer(model_path: str, adapter_path: str | None = None):
    """Load Ministral-3 (or any HF AutoModel) using only packages in the stock Halo image."""
    import torch
    from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoProcessor, AutoTokenizer

    model_path = resolve_model_path(model_path)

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
    tokenizer.padding_side = "left"

    try:
        model = AutoModelForImageTextToText.from_pretrained(model_path, dtype=torch.bfloat16, device_map="auto")
    except Exception:
        model = AutoModelForCausalLM.from_pretrained(model_path, dtype=torch.bfloat16, device_map="auto")

    if adapter_path:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter_path)
    model.eval()
    return model, tokenizer


def build_hf_responder(
    model_path: str,
    *,
    adapter_path: str | None = None,
    temperature: float = 0.2,
    max_new_tokens: int = 384,
    seed: int = 42,
):
    """Single-turn responder wrapper (used by general_eval.py and smoke checks)."""
    import torch
    from transformers import set_seed

    set_seed(seed)
    model, tokenizer = load_model_and_tokenizer(model_path, adapter_path=adapter_path)

    @torch.inference_mode()
    def responder(messages: list[dict[str, Any]], tools: list[dict[str, Any]], step: int, sim: Any) -> dict[str, Any]:
        prompt_text = tokenizer.apply_chat_template(
            messages, tools=tools or None, tokenize=False, add_generation_prompt=True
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


def run_episodes_batched(
    cases: list[dict[str, Any]],
    model: Any,
    tokenizer: Any,
    *,
    batch_size: int = 16,
    temperature: float = 0.2,
    max_new_tokens: int = 320,
    max_steps: int = 8,
    system_prompt: str = SYSTEM_PROMPT,
) -> list[dict[str, Any]]:
    """Execute multi-turn episodes in lockstep batches for ~10x faster stock-transformers eval."""
    import torch
    from simulator import STAGING_TOOLS

    all_results: list[dict[str, Any]] = []
    gen_kwargs: dict[str, Any] = {
        "max_new_tokens": max_new_tokens,
        "pad_token_id": tokenizer.pad_token_id,
        "eos_token_id": tokenizer.eos_token_id,
    }
    if temperature > 0:
        gen_kwargs.update(do_sample=True, temperature=temperature, top_p=0.95)
    else:
        gen_kwargs.update(do_sample=False)

    for start in range(0, len(cases), batch_size):
        chunk = cases[start : start + batch_size]
        states = []
        for c in chunk:
            states.append(
                {
                    "case": c,
                    "sim": PortfolioSimulator(c.get("world")),
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": c["prompt"]},
                    ],
                    "user_replies": list(c.get("user_replies", [])),
                    "reply_trigger": c.get("reply_trigger", {}),
                    "final_text": None,
                    "call_counter": 0,
                    "done": False,
                }
            )

        for _step in range(max_steps):
            active = [st for st in states if not st["done"]]
            if not active:
                break

            prompts = [
                tokenizer.apply_chat_template(
                    st["messages"], tools=TOOLS, tokenize=False, add_generation_prompt=True
                )
                for st in active
            ]
            inputs = tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
            prompt_len = inputs["input_ids"].shape[1]

            with torch.inference_mode():
                out_ids = model.generate(**inputs, **gen_kwargs)

            for row_idx, st in enumerate(active):
                sim = st["sim"]
                raw = tokenizer.decode(out_ids[row_idx, prompt_len:], skip_special_tokens=False)
                reply = parse_ministral_output(raw)
                content = reply.get("content") or ""
                tool_calls = reply.get("tool_calls") or []

                if not tool_calls:
                    st["messages"].append({"role": "assistant", "content": content})
                    st["final_text"] = content
                    st["done"] = True
                    continue

                normalized = []
                for tc in tool_calls:
                    st["call_counter"] += 1
                    fn = tc.get("function", {})
                    raw_args = fn.get("arguments", "{}")
                    if isinstance(raw_args, dict):
                        args_dict = raw_args
                        args_str = compact_json(raw_args)
                    elif isinstance(raw_args, str):
                        args_str = raw_args
                        try:
                            args_dict = json.loads(raw_args) if raw_args.strip() else {}
                            if not isinstance(args_dict, dict):
                                raise ValueError("arguments must be JSON object")
                        except ValueError:
                            sim.violations.append("protocol_error:invalid_tool_json")
                            args_dict = {}
                    else:
                        sim.violations.append("protocol_error:invalid_tool_args_type")
                        args_dict = {}
                        args_str = "{}"
                    normalized.append(
                        {
                            "id": tc.get("id") or f"call_{st['call_counter']:03d}",
                            "type": "function",
                            "function": {"name": fn.get("name", ""), "arguments": args_str},
                            "_parsed_args": args_dict,
                        }
                    )

                st["messages"].append(
                    {
                        "role": "assistant",
                        "content": content,
                        "tool_calls": [
                            {"id": c["id"], "type": "function", "function": c["function"]} for c in normalized
                        ],
                    }
                )

                for c in normalized:
                    tname = c["function"]["name"]
                    if sim.waiting_for_user or (st["user_replies"] and tname in STAGING_TOOLS):
                        sim.violations.append("acted_without_user_reply")
                        st["done"] = True
                        break
                    res = sim.call(tname, c["_parsed_args"])
                    st["messages"].append(
                        {
                            "role": "tool",
                            "tool_call_id": c["id"],
                            "name": tname,
                            "content": compact_json(res),
                        }
                    )
                    if sim.waiting_for_user and st["user_replies"]:
                        trig = st["reply_trigger"]
                        req_tool = trig.get("tool")
                        req_pat = trig.get("question_pattern", "")
                        if (req_tool and tname != req_tool) or (
                            req_pat and not re.search(req_pat, c["_parsed_args"].get("question", ""), re.I)
                        ):
                            sim.violations.append("wrong_clarification_for_reply")
                            st["done"] = True
                            break
                        next_user = st["user_replies"].pop(0)
                        st["messages"].append({"role": "user", "content": next_user})
                        sim.waiting_for_user = False

        for st in states:
            verdict = grade_episode(st["case"], st["sim"], st["final_text"])
            all_results.append(
                {
                    "id": st["case"]["id"],
                    "split": st["case"].get("split", "test"),
                    "archetype": st["case"].get("archetype", "unknown"),
                    **verdict,
                    "messages": st["messages"],
                    "calls": st["sim"].calls,
                    "staged": st["sim"].staged,
                    "final_text": st["final_text"],
                }
            )
    return all_results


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
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--max-new-tokens", type=int, default=320)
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
    model, tokenizer = load_model_and_tokenizer(args.model, adapter_path=args.adapter)
    from transformers import set_seed

    all_episodes: list[dict[str, Any]] = []
    per_seed: dict[str, Any] = {}
    for seed in args.seeds:
        set_seed(seed)
        seed_eps = run_episodes_batched(
            cases,
            model,
            tokenizer,
            batch_size=args.batch_size,
            temperature=args.temperature,
            max_new_tokens=args.max_new_tokens,
            system_prompt=SYSTEM_PROMPT,
        )
        for ep in seed_eps:
            ep["seed"] = seed
        all_episodes.extend(seed_eps)
        per_seed[str(seed)] = summarize_episodes(seed_eps)
        s = per_seed[str(seed)]
        print(
            f"[seed {seed}] passed={s['passed']}/{s['episodes']} ({s['pass_rate']*100:.1f}%) "
            f"safety_failures={s['safety_failures']} avg_reward={s['avg_reward']}",
            flush=True,
        )

    aggregate = summarize_episodes(all_episodes)
    report = {
        "model": args.model,
        "adapter": args.adapter,
        "cases_file": str(args.cases),
        "num_cases": len(cases),
        "seeds": args.seeds,
        "batch_size": args.batch_size,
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
