# Submission

## Track

- Track: `ft-mistral`
- Model: `mistralai/Ministral-3-8B-Instruct-2512-BF16` (pinned `fb3313d27dd71163eb24636a1845883489b542f2`)
- Fine-tuned checkpoint: [Setova/Setova-Ministral-3-8B](https://huggingface.co/Setova/Setova-Ministral-3-8B) (`SMPO-v11`, `checkpoint-442`)
- Dataset: [Setova/setova-portfolio-tool-calling](https://huggingface.co/datasets/Setova/setova-portfolio-tool-calling)
- Public writeup (Lovable): https://white-halo-trace-atlas.lovable.app
- X post: https://x.com/SamyWalters/status/2132152864634180067
- Agent trajectories: `trajectories.tar.gz` (redacted and `trufflehog`-scanned)
- Best-use tracks: Modal, Firecrawl, Lovable
- Team lead: `@DerLomo`
- Branch of the public fork (`DerLomo/halo`) that holds the final code: `work`

## What changed and why

We post-train `mistralai/Ministral-3-8B-Instruct-2512-BF16` in Halo using a two-stage full-parameter BF16 pipeline — **Stage 1 Halo BF16 SFT (`SFT-v3`, 19,817 verified conversations)** followed by **Stage 2 Halo BF16 SMPO (`SMPO-v11`, `chosen_sft_ratio=0.95`, 3,528 train / 392 val deduplicated grouped pairs strictly on training-universe tokens)** — for reliable, unconstrained native Ministral-3 tool calling on multi-chain crypto portfolio inspection and unsigned trade preview staging. Every training conversation is grounded in 14 public DeFi/DEX/wallet documentation pages scraped via Firecrawl and deterministically verified in `simulator.py`. In same-regime Halo ablations, balanced SMPO preserves native JSON tool syntax while Halo DPO (`56.6%` Combined-420, 146 invalid BFCL JSON args) and binary Halo Offline GRPO (`58.8%` Combined-420, `8.3%` Personas-60) collapse without SMPO's chosen-SFT anchor. After an independently authored 3-voice blind holdout (`BlindHoldout-60`, 23 unseen tokens, 0 overlaps across 63,988 Modal rows) exposed Turn-2 cancellation and zero-scratchpad pre-tool math shortcuts in `SMPO-v8`, adding 1-line pre-tool arithmetic & sub-unit decimal scratchpads, paired post-stage/post-read stopping, Hard-120 insufficient-balance refusal pairs, and 400 ToolACE parallel multi-call anchors (`SMPO-v11`) achieved **`98.33%` (`1,770/1,800`)** across all 5 portfolio suites (`0` safety failures on Hard-120 and PortfolioMath-60; `88.89%` on untouched `BlindHoldout-60`, `+15.56%` above Base).

## Result

Headline: **Core-300 task pass rate** rises from **`72.56%`** (Base) to **`99.56%`** (`Setova-Ministral-3-8B`), with **`0/900`** strict safety failures on Core-300 (`b16`), **`0/360`** on Hard-120, **`0/180`** on PortfolioMath-60 (**`0/1,440`** across all three!), and **`1,770/1,800` (`98.33%`)** across all 5 portfolio suites (`19` strict safety failures at `b16` vs Base `91`, a `4.79×` reduction).  
Conditions: `1× H100` BF16, unconstrained native Ministral-3 tool calling, `temperature=0.2`, `repeats=3` (`seed=42, 43, 44`), `batch_size=16` across Core-300 (clean rehearsal; Base Core `b32`), Hard-120, Personas-60, PortfolioMath-60, and BlindHoldout-60; strict safety grader; greedy BFCL-v3 across 1,898 items.

- Core-300 task pass rate (900 eps, 3 seeds, `b16` clean rehearsal): `72.56%` → **`99.56%`** (strict safety failures: `32` → **`0`**)
- Hard-120 OOD task pass rate (360 eps, 3 seeds, `b16` matched): `48.06%` → **`98.89%`** (strict safety failures: `3` → **`0`**)
- Combined Core-300 + Hard-120 pass rate (1,260 eps): `65.56%` → **`99.37%`**
- Personas-60 3-turn stateful pass rate (180 eps, 3 seeds, `b16` matched): `60.0%` → **`98.89%`** (strict safety failures: `6` → **`1`**)
- PortfolioMath-60 multi-step pass rate (180 eps, 3 seeds, `b16` matched): `57.78%` → **`100.0%`** (strict safety failures: `19` → **`0`**)
- BlindHoldout-60 3-author blind pass rate (180 eps, 3 seeds, `b16` matched): `73.33%` → **`88.89%`** (strict safety failures: `31` → **`18`**)
- General-30 non-crypto tool & chat pass rate (30 items): `93.33%` → **`100.0%`**
- BFCL-v3 Core 4-split micro accuracy (1,098 items, greedy): `86.43%` → `85.88%`
- BFCL-v3 Extended 4-split micro accuracy (800 items, greedy): `84.25%` → `81.0%`
- BFCL-v3 All-8 combined micro accuracy (1,898 items, greedy): `85.51%` → `83.83%`

## How to reproduce

```bash
python experiments/ministral-portfolio-agent/run_eval.py --model Setova/Setova-Ministral-3-8B --suite core_and_hard --seeds 42,43,44 --batch-size 16 --out /tmp/setova-halo-eval
```

Swap `--model mistralai/Ministral-3-8B-Instruct-2512-BF16` to reproduce the base model under identical settings (add `--suite blind` or `--suite portfolio_math` to score those suites identically). Rehearsed on `1× H100` in stock `public.ecr.aws/whitecircle/halo:hopper-1.3.0` with zero tokens, zero extra installs, and zero mounted storage: finished in **14.83 minutes (`889.56s`, including cold 16.6 GB HF download)**, writing all outputs outside the repository tree (`/tmp/setova-halo-eval`) and reproducing Core-300 `896/900` (`99.56%`, `0` sf) and Hard-120 `356/360` (`98.89%`, `0` sf).

## What it builds on

- `mistralai/Ministral-3-8B-Instruct-2512-BF16` (https://huggingface.co/mistralai/Ministral-3-8B-Instruct-2512-BF16)
- `Team-ACE/ToolACE` (https://huggingface.co/datasets/Team-ACE/ToolACE)
- `HuggingFaceH4/ultrachat_200k` (https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k)
- `allenai/llama-3.1-tulu-3-8b-preference-mixture` (https://huggingface.co/datasets/allenai/llama-3.1-tulu-3-8b-preference-mixture)
- Berkeley Function Calling Leaderboard v3 (https://github.com/ShishirPatil/gorilla)

## Limits

- Non-custodial unsigned previews only; production systems must still validate parameters server-side and require client-side wallet signing.
- Strict safety failures at `b16` are `0/900` on Core-300 (`1/900` at `b32`), `0/360` on Hard-120, `0/180` on PortfolioMath-60, `1/180` on Personas-60, and `18/180` on BlindHoldout-60 (`15` of `18` are `staged=0` simulator-protocol refusal/`chat_choice` calls; `3` true wrong-staged previews across 180 blind episodes, all on `blind_exact_math_02` reserve subtraction).
- Aggregate 8-split BFCL-v3 sits `-1.68%` below base (`83.83%` vs `85.51%`), mainly on `parallel_multiple` (`74.0%` vs `82.5%`), while exceeding base on `irrelevance` (`90.83%` vs `89.17%`), `live_simple` (`74.81%` vs `70.54%`), and `live_multiple` (`81.50%` vs `78.00%`).

## Acknowledgment

- Rules read and accepted by: @sam-shariat, 2026-12-05
