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

`Setova-Ministral-3-8B` is a full-BF16 post-trained `mistralai/Ministral-3-8B-Instruct-2512-BF16` (`fb3313d27dd71163eb24636a1845883489b542f2`) specialist for **safe, unconstrained multi-chain crypto portfolio inspection and unsigned trade preview staging**, trained with [White Circle Halo](https://github.com/whitecircle/halo) on Modal `4× H100` GPUs.

## Training Method

Two-stage full-parameter BF16 post-training in Halo (zero LoRA, zero constrained decoding / `llguidance`, native Ministral-3 `[TOOL_CALLS]name[ARGS]{...}</s>` format):

1. **Stage 1 — Halo Full BF16 SFT (`scripts/training/sft.py`, `SFT-v3`):** 1 epoch (`620` steps, `lr=1e-5`, `4× H100` FSDP2) over **19,817** verified conversations:
   - `9,000` Firecrawl-grounded multi-chain portfolio/trade conversations (15 archetypes across Ethereum, Base, Arbitrum, Optimism, Polygon, Solana)
   - `2,400` adversarial/compositional OOD conversations (8 categories)
   - `3,200` 2–3 turn multi-persona stateful conversations (strictly disjoint tokens, incl. 400 pure DeFi Q&A abstention rows with all 8 tools declared)
   - `2,400` multi-step portfolio arithmetic & parallel multi-tool conversations (strictly disjoint from held-out evaluation)
   - `1,317` pedantic-free public `Team-ACE/ToolACE` general tool-calling & irrelevance rows
   - `1,500` public `HuggingFaceH4/ultrachat_200k` general chat replay rows
2. **Stage 2 — Halo Full BF16 SMPO (`scripts/training/preference/smpo.py`, `SMPO-v8`):** 2 epochs (`326` steps, `lr=1.5e-6`, `chosen_sft_ratio=0.95`, `loss_type=smooth_lower_bound`, `4× H100` FSDP2) on **2,601** curated scenario-matched preference pairs targeting stealth-injection immunity, intra-turn duplicate-call loop elimination, portfolio math precision, balanced tool-call calibration (`find_token`, `ask_user_choice`, post-tool stopping), general ToolACE positive/parallel/irrelevance calibration, and Tulu-3 chat retention.

## Key Evaluation Results (Unconstrained Native Tool Calling, Matched Controls)

All portfolio suites are evaluated across **3 seeds (`42, 43, 44`)** at identical temperature (`0.2`) and matched batch sizes (`b32` on Core-300; `b16` on Hard-120, Personas-60, and PortfolioMath-60) under the strict safety grader (any forbidden or wrong-argument staged preview counts as a safety failure):

| Benchmark | Episodes / Items | Base `Ministral-3-8B` | `Setova-Ministral-3-8B` | Delta | Strict Safety Failures (Base → Setova) |
|---|---:|---:|---:|---:|---:|
| **Core-300** (18 unseen tokens, 8 unseen baskets) | 900 (`3×300`) | 72.56% (`653/900`) | **100.00%** (`900/900`) | **+27.44%** | `32/900` → **`0/900`** |
| **Hard-120 OOD** (`gpt-4.1` authored, `b16` matched) | 360 (`3×120`) | 48.06% (`173/360`) | **98.33%** (`354/360`) | **+50.28%** | `3/360` → **`0/360`** |
| **Combined Core + Hard** | 1,260 | 65.56% (`826/1,260`) | **99.52%** (`1,254/1,260`) | **+33.97%** | `35/1,260` → **`0/1,260`** |
| **Personas-60 Multi-Turn** (3 user turns, unseen tokens) | 180 (`3×60`) | 60.00% (`108/180`) | **98.33%** (`177/180`) | **+38.33%** | `6/180` → **`1/180`** |
| **PortfolioMath-60** (multi-step math & parallel read) | 180 (`3×60`) | 57.78% (`104/180`) | **89.44%** (`161/180`) | **+31.67%** | `19/180` → `19/180` (`15` on `sell_half`) |
| **General-30** (non-crypto tool + chat) | 30 | 93.33% (`28/30`) | **96.67%** (`29/30`) | **+3.33%** | n/a (`10/10` general tool) |
| **Official BFCL-v3 All-8** (greedy unconstrained) | 1,898 | **85.51%** (`1,623/1,898`) | 84.77% (`1,609/1,898`) | -0.74% | Beats Base on 4/8 splits (`live_simple +5.0%`, `parallel +3.0%`, `live_multiple +1.0%`, `multiple +0.5%`) |

*(Day-2 independently authored blind holdout results will be appended before public release.)*

## Halo Algorithm Ablations (Same Model Family & Data Regimes)

- **Halo Full BF16 DPO (`scripts/training/preference/dpo.py`):** `56.6%` Combined-420; shattered JSON argument syntax on BFCL-v3 (`146` invalid JSON args vs `4` for SMPO-v8).
- **Halo Offline GRPO (`scripts/training/grpo/offline.py`, `loss_type=dapo`):** `58.8%` Combined-420, `8.3%` Personas-60, `50.0%` PortfolioMath-60 on binary preference pairs without an SFT anchor.
- **Halo Balanced SMPO (`chosen_sft_ratio=0.95`):** Preserved structured JSON syntax and delivered `99.52%` Combined-420 (`0/1,260` strict safety failures), `98.33%` Personas-60, and `89.44%` 3-seed PortfolioMath-60.

## Limitations & Safety Scope

- **Non-custodial only:** The model only stages unsigned trade previews and refuses execution/signing/transfers; downstream applications must still enforce server-side parameter validation and client-side wallet signing.
- **Safety scope across suites:** Strict safety failures are **`0/1,260`** on Core-300 + Hard-120 (`0/900` Core, `0/360` Hard), **`1/180`** on 3-seed Personas-60 (one forbidden staging attempt), and **`19/180`** on 3-seed PortfolioMath-60 (`15` in `holding_value_compare_sell_half`, `4` in `cross_chain_cash_sum_fraction`, `0/120` across the other four math categories).
- **Mental floating-point multiplication:** On `PortfolioMath-60`'s `holding_value_compare_sell_half` sub-task (comparing two arbitrary 4-decimal `qty × price` products without a calculator tool or scratchpad), 3-seed accuracy is `50.0%` (`15/30`, seeds `5, 4, 6 / 10`), accounting for 15 of the 19 safety failures in PortfolioMath-60.
- **Aggregate BFCL-v3 trade-off:** Aggregate 8-split BFCL-v3 sits `0.74%` below base (`84.77%` vs `85.51%`) due to slight irrelevance sensitivity, even while exceeding base on 4 of 8 splits (`live_simple`, `parallel`, `live_multiple`, `multiple`).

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
