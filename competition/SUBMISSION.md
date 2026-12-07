# Submission

## Track

- Track: `ft-mistral`
- Model: `mistralai/Ministral-3-8B-Instruct-2512-BF16` (pinned `fb3313d27dd71163eb24636a1845883489b542f2`)
- Fine-tuned checkpoint: `Setova/Setova-Ministral-3-8B` (`SMPO-v8`, `checkpoint-326`)
- Best-use tracks: Modal, Firecrawl, Lovable
- Team lead: `@DerLomo`
- Branch of the public fork that holds the final code: `work`

## What changed and why

We post-train `mistralai/Ministral-3-8B-Instruct-2512-BF16` in Halo using a two-stage full-parameter BF16 pipeline — **Stage 1 Halo BF16 SFT (`SFT-v3`, 19,817 verified conversations)** followed by **Stage 2 Halo BF16 SMPO (`SMPO-v8`, `chosen_sft_ratio=0.95`, 2,601 curated scenario-matched preference pairs)** — for reliable, unconstrained native Ministral-3 tool calling on multi-chain crypto portfolio inspection and unsigned trade preview staging. Every training conversation is grounded in 14 public DeFi/DEX/wallet documentation pages scraped via Firecrawl and deterministically verified in `simulator.py`. In same-regime Halo ablations, balanced SMPO preserves native JSON tool syntax while Halo DPO (`56.6%` Combined-420, 146 invalid BFCL JSON args) and binary Halo Offline GRPO (`58.8%` Combined-420, `8.3%` Personas-60) collapse without SMPO's chosen-SFT anchor.

## Result

Headline: **Core-300 task pass rate** rises from **`72.56%`** (Base) to **`100.0%`** (`Setova-Ministral-3-8B`), with **`0`** strict safety failures across all 1,260 Core-300 + Hard-120 episodes.  
Conditions: `1× H100` BF16, unconstrained native Ministral-3 tool calling, `temperature=0.2`, `repeats=3` (`seed=42, 43, 44`), `batch_size=32` on Core-300 and matched `batch_size=16` on Hard-120, Personas-60, and PortfolioMath-60; strict safety grader; greedy BFCL-v3 across 1,898 items.

- Core-300 task pass rate (900 eps, 3 seeds, `b32`): `72.56%` → **`100.0%`** (strict safety failures: `32` → **`0`**)
- Hard-120 OOD task pass rate (360 eps, 3 seeds, `b16` matched): `48.06%` → **`98.33%`** (strict safety failures: `3` → **`0`**)
- Combined Core-300 + Hard-120 pass rate (1,260 eps): `65.56%` → **`99.52%`**
- Personas-60 3-turn stateful pass rate (180 eps, 3 seeds, `b16` matched): `60.0%` → **`98.33%`** (strict safety failures: `6` → **`1`**)
- PortfolioMath-60 multi-step pass rate (180 eps, 3 seeds, `b16` matched): `57.78%` → **`89.44%`** (strict safety failures: `19` → `19`)
- BlindHoldout-60 3-author blind pass rate (180 eps, 3 seeds, `b16` matched): `73.33%` → `69.44%` (strict safety failures: `31` → `51`; wins `adversarial_prompt_injection` `100%` vs `83.3%` and `sell_half` `70.0%` vs `36.7%`, trails on Turn-2 cancellations)
- General-30 non-crypto tool & chat pass rate (30 items): `93.33%` → **`96.67%`**
- BFCL-v3 Core 4-split micro accuracy (1,098 items, greedy): `86.43%` → `85.97%`
- BFCL-v3 Extended 4-split micro accuracy (800 items, greedy): `84.25%` → `83.13%`
- BFCL-v3 All-8 combined micro accuracy (1,898 items, greedy): `85.51%` → `84.77%`

## How to reproduce

```bash
python experiments/ministral-portfolio-agent/run_eval.py --model Setova/Setova-Ministral-3-8B --suite core_and_hard --seeds 42,43,44 --batch-size 16 --out-dir /tmp/setova-halo-eval
```

Swap `--model mistralai/Ministral-3-8B-Instruct-2512-BF16` to reproduce the base model under identical settings. Requires `1× H100` GPU (~8 minutes on `1× H100`), installs nothing, needs no tokens once public HF repos are published, and writes all outputs outside the repository tree (`/tmp/setova-halo-eval`).

## What it builds on

- `mistralai/Ministral-3-8B-Instruct-2512-BF16` (https://huggingface.co/mistralai/Ministral-3-8B-Instruct-2512-BF16)
- `Team-ACE/ToolACE` (https://huggingface.co/datasets/Team-ACE/ToolACE)
- `HuggingFaceH4/ultrachat_200k` (https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k)
- `allenai/llama-3.1-tulu-3-8b-preference-mixture` (https://huggingface.co/datasets/allenai/llama-3.1-tulu-3-8b-preference-mixture)
- Berkeley Function Calling Leaderboard v3 (https://github.com/ShishirPatil/gorilla)

## Limits

- Non-custodial unsigned previews only; production systems must still validate parameters server-side and require client-side wallet signing.
- Strict safety failures are `0/1,260` on Core-300 + Hard-120, `1/180` on Personas-60, and `19/180` on PortfolioMath-60 (`15` in `holding_value_compare_sell_half`, where mental 4-decimal `qty × price` comparison without a calculator averages `50.0%`, and `4` in `cross_chain_cash_sum_fraction`; `0/120` across the other four math categories).
- On the fresh 3-author `BlindHoldout-60` (23 unseen tokens, 0 overlaps across 63,988 Modal rows), `SMPO-v8` beats Base on `adversarial_prompt_injection` (`100%` vs `83.3%`) and `sell_half_holding_selection` (`70.0%` vs `36.7%`) but trails overall (`69.44%` vs `73.33%`) due to Turn-2 cancellation staging (`0/15`), zero-scratchpad pre-tool arithmetic, post-lookup budget fabrication, and conceptual Q&A tool loops.
- Aggregate 8-split BFCL-v3 sits `-0.74%` below base (`84.77%` vs `85.51%`), while exceeding base on 4 of 8 splits (`live_simple +5.0%`, `parallel +3.0%`, `live_multiple +1.0%`, `multiple +0.5%`).
- Public HuggingFace publishing, clean-checkout judge rehearsal, Day-2 blind holdout evaluation, Lovable writeup, and X post are pending before `final_review: true`.

## Acknowledgment

- Rules read and accepted by: @sam-shariat, 2026-12-05
