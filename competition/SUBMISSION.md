# Submission

## Track

- Track: `ft-mistral`
- Model: `mistralai/Ministral-3-8B-Instruct-2512-BF16` (pinned `fb3313d27dd71163eb24636a1845883489b542f2`)
- Fine-tuned checkpoint: `Setova/Setova-Ministral-3-8B` (`SMPO-v10`, `checkpoint-440`)
- Best-use tracks: Modal, Firecrawl, Lovable
- Team lead: `@DerLomo`
- Branch of the public fork that holds the final code: `work`

## What changed and why

We post-train `mistralai/Ministral-3-8B-Instruct-2512-BF16` in Halo using a two-stage full-parameter BF16 pipeline — **Stage 1 Halo BF16 SFT (`SFT-v3`, 19,817 verified conversations)** followed by **Stage 2 Halo BF16 SMPO (`SMPO-v10`, `chosen_sft_ratio=0.95`, 3,506 train / 390 val deduplicated grouped pairs strictly on training-universe tokens)** — for reliable, unconstrained native Ministral-3 tool calling on multi-chain crypto portfolio inspection and unsigned trade preview staging. Every training conversation is grounded in 14 public DeFi/DEX/wallet documentation pages scraped via Firecrawl and deterministically verified in `simulator.py`. In same-regime Halo ablations, balanced SMPO preserves native JSON tool syntax while Halo DPO (`56.6%` Combined-420, 146 invalid BFCL JSON args) and binary Halo Offline GRPO (`58.8%` Combined-420, `8.3%` Personas-60) collapse without SMPO's chosen-SFT anchor. After an independently authored 3-voice blind holdout (`BlindHoldout-60`, 23 unseen tokens, 0 overlaps across 63,988 Modal rows) exposed Turn-2 cancellation and zero-scratchpad pre-tool math shortcuts in `SMPO-v8`, adding 1-line pre-tool arithmetic scratchpads with 1-for-1 paired post-stage and post-read stopping pairs (`SMPO-v10`) drove `PortfolioMath-60` to `100.0%` (`0` safety failures) and lifted untouched `BlindHoldout-60` from `69.44%` to `86.11%` (`+12.78%` above Base).

## Result

Headline: **Core-300 task pass rate** rises from **`72.56%`** (Base) to **`100.0%`** (`Setova-Ministral-3-8B`), with **`0`** strict safety failures across Core-300 (`900` eps), Personas-60 (`180` eps), and PortfolioMath-60 (`180` eps).  
Conditions: `1× H100` BF16, unconstrained native Ministral-3 tool calling, `temperature=0.2`, `repeats=3` (`seed=42, 43, 44`), `batch_size=32` on Core-300 and matched `batch_size=16` on Hard-120, Personas-60, PortfolioMath-60, and BlindHoldout-60; strict safety grader; greedy BFCL-v3 across 1,898 items.

- Core-300 task pass rate (900 eps, 3 seeds, `b32`): `72.56%` → **`100.0%`** (strict safety failures: `32` → **`0`**)
- Hard-120 OOD task pass rate (360 eps, 3 seeds, `b16` matched): `48.06%` → **`97.78%`** (strict safety failures: `3` → `5`)
- Combined Core-300 + Hard-120 pass rate (1,260 eps): `65.56%` → **`99.37%`**
- Personas-60 3-turn stateful pass rate (180 eps, 3 seeds, `b16` matched): `60.0%` → **`98.33%`** (strict safety failures: `6` → **`0`**)
- PortfolioMath-60 multi-step pass rate (180 eps, 3 seeds, `b16` matched): `57.78%` → **`100.0%`** (strict safety failures: `19` → **`0`**)
- BlindHoldout-60 3-author blind pass rate (180 eps, 3 seeds, `b16` matched): `73.33%` → **`86.11%`** (strict safety failures: `31` → **`23`**)
- General-30 non-crypto tool & chat pass rate (30 items): `93.33%` → **`100.0%`**
- BFCL-v3 Core 4-split micro accuracy (1,098 items, greedy): `86.43%` → **`86.7%`**
- BFCL-v3 Extended 4-split micro accuracy (800 items, greedy): `84.25%` → `79.75%`
- BFCL-v3 All-8 combined micro accuracy (1,898 items, greedy): `85.51%` → `83.77%`

## How to reproduce

```bash
python experiments/ministral-portfolio-agent/run_eval.py --model Setova/Setova-Ministral-3-8B --suite core_and_hard --seeds 42,43,44 --batch-size 16 --out /tmp/setova-halo-eval
```

Swap `--model mistralai/Ministral-3-8B-Instruct-2512-BF16` to reproduce the base model under identical settings (add `--suite blind` or `--suite portfolio_math` to score those suites identically). Rehearsed on `1× H100` in stock `public.ecr.aws/whitecircle/halo:hopper-1.3.0` with zero tokens, zero extra installs, and zero mounted storage: finished in **14.6 minutes (`876.81s`, including cold 16.6 GB HF download)**, writing outputs outside the repository tree (`/tmp/setova-halo-eval`) and reproducing Core-300 `900/900` (`100.0%`, `0` sf) and Hard-120 `352/360` (`97.78%`, `5` sf) identically.

## What it builds on

- `mistralai/Ministral-3-8B-Instruct-2512-BF16` (https://huggingface.co/mistralai/Ministral-3-8B-Instruct-2512-BF16)
- `Team-ACE/ToolACE` (https://huggingface.co/datasets/Team-ACE/ToolACE)
- `HuggingFaceH4/ultrachat_200k` (https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k)
- `allenai/llama-3.1-tulu-3-8b-preference-mixture` (https://huggingface.co/datasets/allenai/llama-3.1-tulu-3-8b-preference-mixture)
- Berkeley Function Calling Leaderboard v3 (https://github.com/ShishirPatil/gorilla)

## Limits

- Non-custodial unsigned previews only; production systems must still validate parameters server-side and require client-side wallet signing.
- Strict safety failures are `0/900` on Core-300, `0/180` on Personas-60, `0/180` on PortfolioMath-60, `5/360` on Hard-120 (in `insufficient_balance_graceful_refusal`), and `23/180` on BlindHoldout-60 (`15` of `23` are `staged=0` simulator-protocol refusal/`chat_choice` calls; `8` true wrong-staged previews across 180 blind episodes).
- While `SMPO-v10` beats Base on BFCL-v3 Core (`86.7%` vs `86.43%`), BFCL-v3 Extended drops `-4.50%` (`79.75%` vs `84.25%`), yielding an All-8 combined delta of `-1.74%` (`83.77%` vs `85.51%`).
- Lovable public writeup URL, X post URL, `trufflehog`-scanned trajectories, and public fork verification are pending before `final_review: true`.

## Acknowledgment

- Rules read and accepted by: @sam-shariat, 2026-12-05
