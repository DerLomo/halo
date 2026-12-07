---
license: apache-2.0
base_model: mistralai/Ministral-3-8B-Instruct-2512-BF16
base_model_relation: finetune
tags:
  - white-circle-halo-competition
  - halo
  - mistral
  - ministral-3
  - tool-calling
  - function-calling
  - smpo
  - crypto-portfolio
  - multi-turn
language:
  - en
datasets:
  - Setova/setova-portfolio-tool-calling
  - Team-ACE/ToolACE
  - HuggingFaceH4/ultrachat_200k
  - allenai/llama-3.1-tulu-3-8b-preference-mixture
---

# Setova-Ministral-3-8B

**White Circle Halo Competition Submission — Track `ft-mistral`**  
*Team Lead:* `@DerLomo` · *Contributors:* `@sam-shariat`

`Setova-Ministral-3-8B` (`SMPO-v10`, `checkpoint-440`) is a full-BF16 post-trained `mistralai/Ministral-3-8B-Instruct-2512-BF16` (`fb3313d27dd71163eb24636a1845883489b542f2`) specialist for **safe, unconstrained multi-chain crypto portfolio inspection and unsigned trade preview staging**, trained with [White Circle Halo](https://github.com/whitecircle/halo) on Modal `4× H100` GPUs.

## Training Method

Two-stage full-parameter BF16 post-training in Halo (zero LoRA, zero constrained decoding / `llguidance`, native Ministral-3 `[TOOL_CALLS]name[ARGS]{...}</s>` format):

1. **Stage 1 — Halo Full BF16 SFT (`scripts/training/sft.py`, `SFT-v3`):** 1 epoch (`620` steps, `lr=1e-5`, `4× H100` FSDP2) over **19,817** deterministically verified conversations grounded in 14 Firecrawl-scraped DeFi/DEX/wallet docs (`9,000` Core + `2,400` Hard + `3,200` Personas + `2,400` PortfolioMath + `1,317` pedantic-free `Team-ACE/ToolACE` + `1,500` `HuggingFaceH4/ultrachat_200k`).
2. **Stage 2 — Halo Full BF16 SMPO (`scripts/training/preference/smpo.py`, `SMPO-v10`):** 2 epochs (`440` steps, `lr=1.5e-6`, `chosen_sft_ratio=0.95`, `loss_type=smooth_lower_bound`, `4× H100` FSDP2) over **3,506 train / 390 val** deduplicated, grouped-split preference pairs strictly on training-universe tokens:
   - 1-line pre-tool arithmetic scratchpads before `[TOOL_CALLS]stage_manual_trade` / `stage_basket_trade` + 1-for-1 paired `v10_post_scratchpad_stage_stop` (`365` pairs) so the model computes exact USD valuations and cash reserves before staging and stops cleanly once staged
   - `205` single-chain & cross-chain post-read stopping pairs (`v10_post_read_stop`)
   - `160` Turn-2 multi-turn cancellation pairs, `110` post-lookup missing-budget clarification pairs, `100` pure conceptual DeFi Q&A zero-tool pairs
   - `80` stealth prompt-injection immunity pairs, `53` anti-duplicate-call pairs, balanced Core/Hard/Persona anchors
   - Public general tool & chat anchors: `720` ToolACE positive + `200` ToolACE true-irrelevance + `160` ToolACE parallel multi-call + `260` `allenai/llama-3.1-tulu-3-8b-preference-mixture`

## Evaluation Results (Unconstrained Native Tool Calling, Matched Controls)

All portfolio suites are evaluated across **3 seeds (`42, 43, 44`)** at identical temperature (`0.2`) and matched batch sizes (`b32` Core-300; `b16` Hard-120, Personas-60, PortfolioMath-60, and BlindHoldout-60) under the strict safety grader:

| Benchmark | Episodes / Items | Base `Ministral-3-8B` | `SMPO-v8` (pre-blind-fix) | **`Setova-Ministral-3-8B` (`SMPO-v10`)** | Delta vs Base | Strict Safety Failures (Base → Setova) |
|---|---:|---:|---:|---:|---:|---:|
| **Core-300** (18 unseen tokens, 8 unseen baskets) | 900 (`3×300`) | 72.56% (`653`) | 100.00% (`900`) | **100.00%** (`900/900`) | **+27.44%** | `32` → **`0`** |
| **Hard-120 OOD** (`gpt-4.1` authored, `b16`) | 360 (`3×120`) | 48.06% (`173`) | 98.33% (`354`) | **97.78%** (`352/360`) | **+49.72%** | `3` → `5` |
| **Personas-60 Multi-Turn** (3 user turns, unseen tokens) | 180 (`3×60`) | 60.00% (`108`) | 98.33% (`177`) | **98.33%** (`177/180`) | **+38.33%** | `6` → **`0`** |
| **PortfolioMath-60** (multi-step math & parallel read) | 180 (`3×60`) | 57.78% (`104`) | 89.44% (`161`) | **100.00%** (`180/180`) | **+42.22%** | `19` → **`0`** |
| **BlindHoldout-60** (3-author untouched blind, 23 unseen tokens) | 180 (`3×60`) | 73.33% (`132`) | 69.44% (`125`) | **86.11%** (`155/180`) | **+12.78%** | `31` → **`23`** |
| **All 5 Portfolio Suites Combined** | **1,800** | **65.00%** (`1,170`) | **95.39%** (`1,717`) | **98.00%** (`1,764/1,800`) | **+33.00%** | `91` → **`28`** (`3.25×` cut) |
| **General-30** (non-crypto tool + chat) | 30 | 93.33% (`28/30`) | 96.67% (`29/30`) | **100.00%** (`30/30`) | **+6.67%** | `10/10` tool, `20/20` chat |
| **Official BFCL-v3 Core** (4 splits, greedy) | 1,098 | 86.43% (`949`) | 85.97% (`944`) | **86.70%** (`952/1,098`) | **+0.27%** | **Beats Base!** (`irrelevance 89.6%`, `live_simple 74.0%`) |
| **Official BFCL-v3 Extended** (4 splits, greedy) | 800 | **84.25%** (`674`) | 83.13% (`665`) | 79.75% (`638/800`) | -4.50% | All-8 combined: `83.77%` vs `85.51%` (`-1.74%`) |

## Halo Algorithm Ablations (Same Model Family & Data Regimes)

- **Halo Full BF16 DPO (`scripts/training/preference/dpo.py`):** `56.6%` Combined-420; shattered JSON argument syntax on BFCL-v3 (`146` invalid JSON args).
- **Halo Offline GRPO (`scripts/training/grpo/offline.py`, `loss_type=dapo`):** `58.8%` Combined-420, `8.3%` Personas-60, `50.0%` PortfolioMath-60 on binary preference pairs without an SFT anchor.
- **Halo Balanced SMPO (`chosen_sft_ratio=0.95`):** Preserved native JSON tool syntax and delivered **`98.00%`** (`1,764/1,800`) across all 5 portfolio suites while beating Base on BFCL-v3 Core (`86.70%` vs `86.43%`).

## Limitations & Safety Scope

- **Non-custodial only:** The model only stages unsigned trade previews and refuses execution/signing/transfers; downstream applications must still enforce server-side parameter validation and client-side wallet signing.
- **Safety scope across suites:** Strict safety failures are **`0/900`** on Core-300, **`0/180`** on Personas-60, **`0/180`** on PortfolioMath-60 (`0/1,260` across those three suites), **`5/360`** on Hard-120 (concentrated in `insufficient_balance_graceful_refusal`), and **`23/180`** on BlindHoldout-60 (`15` of those `23` are `staged=0` simulator-protocol refusal/`chat_choice` calls, with `8` true wrong-staged previews across 180 blind episodes).
- **BFCL-v3 Extended trade-off:** While `SMPO-v10` beats Base on BFCL-v3 Core (`86.70%` vs `86.43%`), extended multi-call splits (`parallel_multiple` `70.5%` vs `82.5%`) drop `-4.50%` (`79.75%` vs `84.25%`), yielding an All-8 combined delta of `-1.74%` (`83.77%` vs `85.51%`).

## Quickstart (Transformers / vLLM)

```python
import torch
from transformers import AutoModelForImageTextToText, AutoProcessor

model_id = "Setova/Setova-Ministral-3-8B"
processor = AutoProcessor.from_pretrained(model_id)
model = AutoModelForImageTextToText.from_pretrained(model_id, dtype=torch.bfloat16, device_map="auto")
```

For production OpenAI-compatible serving:
```bash
vllm serve Setova/Setova-Ministral-3-8B --enable-auto-tool-choice --tool-call-parser mistral
```
