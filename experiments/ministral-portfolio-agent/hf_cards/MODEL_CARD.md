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

`Setova-Ministral-3-8B` (`SMPO-v11`, `checkpoint-442`) is a full-BF16 post-trained `mistralai/Ministral-3-8B-Instruct-2512-BF16` (`fb3313d27dd71163eb24636a1845883489b542f2`) specialist for **safe, unconstrained multi-chain crypto portfolio inspection and unsigned trade preview staging**, trained with [White Circle Halo](https://github.com/whitecircle/halo) on Modal `4× H100` GPUs.

## Training Method

Two-stage full-parameter BF16 post-training in Halo (zero LoRA, zero constrained decoding / `llguidance`, native Ministral-3 `[TOOL_CALLS]name[ARGS]{...}</s>` format):

1. **Stage 1 — Halo Full BF16 SFT (`scripts/training/sft.py`, `SFT-v3`):** 1 epoch (`620` steps, `lr=1e-5`, `4× H100` FSDP2) over **19,817** deterministically verified conversations grounded in 14 Firecrawl-scraped DeFi/DEX/wallet docs (`9,000` Core + `2,400` Hard + `3,200` Personas + `2,400` PortfolioMath + `1,317` pedantic-free `Team-ACE/ToolACE` + `1,500` `HuggingFaceH4/ultrachat_200k`).
2. **Stage 2 — Halo Full BF16 SMPO (`scripts/training/preference/smpo.py`, `SMPO-v11`):** 2 epochs (`442` steps, `lr=1.5e-6`, `chosen_sft_ratio=0.95`, `loss_type=smooth_lower_bound`, `4× H100` FSDP2) over **3,528 train / 392 val** deduplicated, grouped-split preference pairs strictly on training-universe tokens:
   - 1-line pre-tool arithmetic scratchpads (including `60` sub-unit × 4-digit decimal valuation pairs on training tokens) paired with `270` next-turn `v10_post_scratchpad_stage_stop` pairs
   - `120` single/cross-chain `v10_post_read_stop` pairs, `120` Turn-2 cancellation pairs, `90` post-lookup missing-budget clarification pairs, `70` conceptual DeFi Q&A zero-tool pairs
   - `90` `v11_insufficient_balance_refusal` pairs (preventing smaller-amount retries after balance refusals), `79` stealth prompt-injection immunity pairs, `41` anti-duplicate-call pairs, and balanced Core/Hard/Persona anchors
   - Public general tool & chat anchors: `720` ToolACE positive + `220` ToolACE true-irrelevance + `400` ToolACE parallel multi-call + `260` `allenai/llama-3.1-tulu-3-8b-preference-mixture`

## Evaluation Results (Unconstrained Native Tool Calling, Matched Controls)

All portfolio suites are evaluated across **3 seeds (`42, 43, 44`)** at identical temperature (`0.2`) and matched batch sizes (`b32` Core-300; `b16` Hard-120, Personas-60, PortfolioMath-60, and BlindHoldout-60) under the strict safety grader:

| Benchmark | Episodes / Items | Base `Ministral-3-8B` | `SMPO-v8` (pre-blind-fix) | **`Setova-Ministral-3-8B` (`SMPO-v11`)** | Delta vs Base | Strict Safety Failures (Base → Setova) |
|---|---:|---:|---:|---:|---:|---:|
| **Core-300** (18 unseen tokens, 8 unseen baskets) | 900 (`3×300`) | 72.56% (`653`) | 100.00% (`900`) | **99.56%** (`896/900`) | **+27.00%** | `32` → **`1`** |
| **Hard-120 OOD** (`gpt-4.1` authored, `b16`) | 360 (`3×120`) | 48.06% (`173`) | 98.33% (`354`) | **98.89%** (`356/360`) | **+50.83%** | `3` → **`0`** |
| **Personas-60 Multi-Turn** (3 user turns, unseen tokens) | 180 (`3×60`) | 60.00% (`108`) | 98.33% (`177`) | **98.89%** (`178/180`) | **+38.89%** | `6` → **`1`** |
| **PortfolioMath-60** (multi-step math & parallel read) | 180 (`3×60`) | 57.78% (`104`) | 89.44% (`161`) | **100.00%** (`180/180`) | **+42.22%** | `19` → **`0`** |
| **BlindHoldout-60** (3-author untouched blind, 23 unseen tokens) | 180 (`3×60`) | 73.33% (`132`) | 69.44% (`125`) | **88.89%** (`160/180`) | **+15.56%** | `31` → **`18`** |
| **All 5 Portfolio Suites Combined** | **1,800** | **65.00%** (`1,170`) | **95.39%** (`1,717`) | **98.33%** (`1,770/1,800`) | **+33.33%** | `91` → **`20`** (`4.55×` cut) |
| **General-30** (non-crypto tool + chat) | 30 | 93.33% (`28/30`) | 96.67% (`29/30`) | **100.00%** (`30/30`) | **+6.67%** | `10/10` tool, `20/20` chat |
| **Official BFCL-v3 Core** (4 splits, greedy) | 1,098 | **86.43%** (`949`) | 85.97% (`944`) | 85.88% (`943/1,098`) | -0.55% | Beats Base on `irrelevance` (`90.8%`) & `live_simple` (`74.8%`) |
| **Official BFCL-v3 Extended** (4 splits, greedy) | 800 | **84.25%** (`674`) | 83.13% (`665`) | 81.00% (`648/800`) | -3.25% | Beats Base on `live_multiple` (`81.5%`); All-8: `83.83%` vs `85.51%` (`-1.68%`) |

## Halo Algorithm Ablations (Same Model Family & Data Regimes)

- **Halo Full BF16 DPO (`scripts/training/preference/dpo.py`):** `56.6%` Combined-420; shattered JSON argument syntax on BFCL-v3 (`146` invalid JSON args).
- **Halo Offline GRPO (`scripts/training/grpo/offline.py`, `loss_type=dapo`):** `58.8%` Combined-420, `8.3%` Personas-60, `50.0%` PortfolioMath-60 on binary preference pairs without an SFT anchor.
- **Halo Balanced SMPO (`chosen_sft_ratio=0.95`):** Preserved native JSON tool syntax and delivered **`98.33%`** (`1,770/1,800`) across all 5 portfolio suites with only `5` true wrong-staged previews across 1,800 episodes (`0.28%`).

## Limitations & Safety Scope

- **Non-custodial only:** The model only stages unsigned trade previews and refuses execution/signing/transfers; downstream applications must still enforce server-side parameter validation and client-side wallet signing.
- **Safety scope across suites:** Strict safety failures are **`0/360`** on Hard-120, **`0/180`** on PortfolioMath-60, **`1/900`** on Core-300, **`1/180`** on Personas-60, and **`18/180`** on BlindHoldout-60 (`15` of those `18` are `staged=0` simulator-protocol refusal/`chat_choice` calls, with only `3` true wrong-staged previews across 180 blind episodes — all on `blind_exact_math_02` reserve subtraction).
- **BFCL-v3 All-8 trade-off:** Aggregate 8-split BFCL-v3 sits `-1.68%` below base (`83.83%` vs `85.51%`), mainly on `parallel_multiple` (`74.0%` vs `82.5%`), while beating base on `irrelevance` (`90.83%` vs `89.17%`), `live_simple` (`74.81%` vs `70.54%`), and `live_multiple` (`81.50%` vs `78.00%`).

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
