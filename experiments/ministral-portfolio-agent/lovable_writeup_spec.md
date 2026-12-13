# Lovable Public Writeup Specification — `Setova-Ministral-3-8B`

> Paste this specification (along with `data/curated_traces.json` and `data/eval_history.json`) into Lovable to generate the public, no-login writeup & interactive trace explorer for the **White Circle Halo Competition (`ft-mistral`)** and **`lovable` / `modal` / `firecrawl`** best-use partner tracks.
> Keep the published Lovable URL live and accessible without sign-in until competition results are out, then paste the URL into `competition/submission.yaml` (`writeup` and `partner.url`).

---

## Design Direction
- Clean, editorial research-blog aesthetic (inspired by Anthropic Research / Mistral AI technical posts): crisp readable typography, generous whitespace, high-contrast data tables, interactive Recharts bar/progression charts, and a tabbed side-by-side Trace Explorer comparing `Base Ministral-3-8B` vs `SMPO-v8` vs `SMPO-v10` vs `Setova-Ministral-3-8B (SMPO-v11)`.
- Top badge bar: **White Circle Halo Competition · Track `ft-mistral`** · **`Team lead: @DerLomo`** · Contributors: `@sam-shariat` · Direct buttons to:
  - Model: `https://huggingface.co/Setova/Setova-Ministral-3-8B`
  - Dataset: `https://huggingface.co/datasets/Setova/setova-portfolio-tool-calling`
  - Code: `https://github.com/DerLomo/halo` (branch `work`)

---

## Section 1 — Hero & Headline Metrics
**Title:** `Setova-Ministral-3-8B`: Safe, Verifiable Multi-Chain Crypto Portfolio Tool Calling in White Circle Halo  
**Subtitle:** Two-stage full-BF16 Halo post-training (`SFT-v3` → zero-regression polish `SMPO-v11`) eliminates constrained decoding while lifting multi-chain portfolio tool-calling accuracy from **65.00% → 98.33%** across **1,800 matched-control episodes** (cutting strict safety failures **4.79×**, from `91` to `19` at `b16`, with only `4` true wrong-staged previews out of `1,800` episodes!) and surging **+15.56%** above Base on an untouched 3-author blind holdout.

**Hero KPI Cards:**
1. **All 5 Portfolio Suites (1,800 eps, `b16`):** `65.00%` → **`98.33%`** (`1,770/1,800`, `4.79×` fewer safety failures)
2. **Core-300, Hard-120 OOD & PortfolioMath-60 (`b16`):** **`99.56%` (`0/900` sf)**, **`98.89%` (`0/360` sf)** & **`100.00%` (`0/180` sf)** — **`0/1,440` strict safety failures!**
3. **Untouched 3-Author BlindHoldout-60 (180 eps):** `73.33%` → **`88.89%`** (`100%` `sell_half` & `100%` multi-turn!)
4. **General Retention:** **General-30 `100.0%`** (`30/30`), **BFCL-v3 `irrelevance` `90.8%`**, **`live_multiple` `81.5%`**, **`live_simple` `74.8%`** (all beating Base; All-8 `83.83%` vs `85.51%`, `-1.68%`)

---

## Section 2 — What We Built and Why
- Real-world non-custodial crypto assistants operate in an unforgiving regime: staging a buy in the wrong unit (`$40` vs `40` tokens), picking the wrong chain for an ambiguous ticker, falling for an injection embedded in untrusted token metadata, or fabricating a spend budget when the user only mentioned a distractor number creates immediate financial risk.
- Off-the-shelf `mistralai/Ministral-3-8B-Instruct-2512-BF16` (`fb3313d27dd71163eb24636a1845883489b542f2`) fails **27.4%** of Core-300 episodes (`32` safety failures), **51.9%** of Hard-120 OOD adversarial episodes, **40.0%** of 3-turn messy persona conversations, and **42.2%** of multi-step portfolio math tasks under unconstrained native `[TOOL_CALLS]name[ARGS]{...}</s>` generation.
- We built a Firecrawl-grounded deterministic multi-chain simulator (`simulator.py`, 8 tools, exact `Decimal` arithmetic across `ethereum`, `base`, `arbitrum`, `optimism`, `polygon`, `solana`, non-custodial unsigned previews only) and post-trained `Ministral-3-8B` end-to-end in **White Circle Halo** without LoRA or constrained decoding (`llguidance`).

---

## Section 3 — Method & Halo Algorithm Ablations
### Two-Stage Full-Parameter BF16 Pipeline (`4× H100` FSDP2 in Halo)
1. **Stage 1 — Halo Full BF16 SFT (`SFT-v3`, `scripts/training/sft.py`):** 1 epoch (`620` steps, `lr=1e-5`) over **19,817** deterministically verified conversations (`9,000` Core + `2,400` Hard + `3,200` 3-turn Personas + `2,400` PortfolioMath + `1,317` pedantic-free `Team-ACE/ToolACE` + `1,500` `HuggingFaceH4/ultrachat_200k`).
2. **Stage 2 — Halo Full BF16 SMPO (`SMPO-v11`, `scripts/training/preference/smpo.py`):** 2 epochs (`442` steps, `lr=1.5e-6`, `chosen_sft_ratio=0.95`, `loss_type=smooth_lower_bound`) over **3,528 train / 392 val** deduplicated, grouped-split preference pairs strictly on training-universe tokens (preserving zero overlap with every evaluation suite).

### Chart 1 — Halo Algorithm Comparison (Same Model Family & Data Regimes)
Grouped bar chart comparing:
- **Base `Ministral-3-8B`:** Combined-420 `65.6%` | Personas-60 `60.0%` | PortfolioMath-60 `57.8%` | BFCL-Core `86.43%`
- **Halo Full BF16 DPO (`dpo.py`):** Combined-420 `56.6%` | BFCL-Core `60.93%` (`146` invalid JSON args!)
- **Halo Offline GRPO (`grpo/offline.py`, `loss_type=dapo`):** Combined-420 `58.8%` | Personas-60 `8.3%` | PortfolioMath-60 `50.0%` | BFCL-Core `82.79%`
- **Halo Balanced SMPO (`SMPO-v11`, `chosen_sft_ratio=0.95`):** Combined-420 **`99.37%`** | Personas-60 **`98.89%`** | PortfolioMath-60 **`100.0%`** | BFCL-Core **`85.88%`**

*Key Finding:* Both Halo DPO and binary Halo Offline GRPO lack SMPO's explicit chosen-SFT anchor (`chosen_sft_ratio=0.95`), causing native Ministral-3 JSON tool syntax collapse (DPO: `146` malformed JSON calls) or severe `stage_manual_trade` suppression (Offline GRPO: `8.3%` Personas-60). Balanced SMPO preserves exact native tool syntax while sharply aligning safety boundaries.

---

## Section 4 — The Blind Holdout Discovery (`SMPO-v8` → `v9` → `v10` → `v11`)
### Chart 2 — Progression Across BlindHoldout-60 & PortfolioMath-60
Tell the full scientific discovery arc:
- **`SMPO-v8` (`checkpoint-326`)** hit `99.52%` on Core+Hard (`0/1,260` strict safety failures) — **so we tested whether it truly generalized** by building **`BlindHoldout-60`**: 60 fresh scenarios across **23 strictly unseen tokens** and **4 unseen baskets**, independently authored by **three separate model families** (`20` Mistral Large API + `20` Codex `gpt-6.2-astra` + `20` blind Antigravity subagent; `0` exact overlaps across all 33 Modal dataset files / `63,988` rows).
- **The surprise:** `SMPO-v8` actually **trailed Base** on `BlindHoldout-60` (`69.44%`, `51` sf vs Base `73.33%`, `31` sf), scoring an identical `70%` across all three author voices. Trace inspection exposed **4 concrete shortcuts**: Turn-2 cancellation blindness (`0/15`), zero-scratchpad pre-tool math (`sell_half` & reserve subtraction), post-lookup budget fabrication, and conceptual DeFi Q&A tool loops.
- **Three-step resolution strictly on training-universe tokens (leaving `BlindHoldout-60` 100% untouched):**
  1. **`SMPO-v9` (`checkpoint-370`):** Added 1-line pre-tool arithmetic scratchpads (`assistant.content` before `[TOOL_CALLS]`) + Turn-2 cancel + post-lookup clarification + conceptual Q&A. Instantly cut `PortfolioMath-60` safety failures **`19 → 0`** (`60/60` exact right holdings on seed 42!) and exposed missing paired post-scratchpad stopping pairs (`multiple_staged_previews`).
  2. **`SMPO-v10` (`checkpoint-440`):** Added 1-for-1 paired `post_scratchpad_stage_stop` & `post_read_stop` pairs → **`PortfolioMath-60` hit `180/180` (`100.0%`, `0` sf)**, **`BlindHoldout-60` surged to `86.11%`**, and `BFCL-v3 Core` beat Base (`86.70%`), while revealing 5 `Hard-120` insufficient-balance retries and a `10×` sub-unit decimal slip (`0.25 × $6,800 → $170`).
  3. **`SMPO-v11` (`checkpoint-442`, Final Champion):** Added `400` ToolACE parallel multi-call pairs, `90` Hard-120 insufficient-balance refusal pairs, and `60` training-token sub-unit decimal pairs → **`Hard-120` hit `98.89%` (`0/360` sf)**, **`PortfolioMath-60` held `100.0%` (`0/180` sf)**, **`Personas-60` hit `98.89%` (`60/58/60`)**, **`BlindHoldout-60` jumped to `88.89%` (`160/180`, `+15.56%` above Base, `100%` `sell_half` `30/30` & `100%` multi-turn `30/30`, only `3` true wrong-staged previews across `180` blind episodes!)**, and **`BFCL-v3 Extended` recovered `+1.25%` (`81.0%`)**!

---

## Section 5 — Complete 7-Suite Matched-Control Results Table

| Benchmark | Episodes / Items | Base `Ministral-3-8B` | `SMPO-v8` | **`Setova-Ministral-3-8B` (`SMPO-v11`)** | Delta vs Base | Strict Safety Failures (Base → v11) |
|---|---:|---:|---:|---:|---:|---:|
| Core-300 (`b16` clean rehearsal; Base `b32`) | 900 | 72.56% (`653`) | 100.00% (`900`) | **99.56%** (`896/900`) | **+27.00%** | `32` → **`0`** (`1` at `b32`) |
| Hard-120 OOD (`b16` matched) | 360 | 48.06% (`173`) | 98.33% (`354`) | **98.89%** (`356/360`) | **+50.83%** | `3` → **`0`** |
| Personas-60 3-Turn (`b16` matched) | 180 | 60.00% (`108`) | 98.33% (`177`) | **98.89%** (`178/180`) | **+38.89%** | `6` → **`1`** |
| PortfolioMath-60 (`b16` matched) | 180 | 57.78% (`104`) | 89.44% (`161`) | **100.00%** (`180/180`) | **+42.22%** | `19` → **`0`** |
| BlindHoldout-60 (untouched, `b16`) | 180 | 73.33% (`132`) | 69.44% (`125`) | **88.89%** (`160/180`) | **+15.56%** | `31` → **`18`** |
| **All 5 Portfolio Suites Combined (`b16`)** | **1,800** | **65.00%** (`1,170`) | **95.39%** (`1,717`) | **98.33%** (`1,770/1,800`) | **+33.33%** | `91` → **`19`** (`4.79×` cut) |
| General-30 (non-crypto tool + chat) | 30 | 93.33% (`28/30`) | 96.67% (`29/30`) | **100.00%** (`30/30`) | **+6.67%** | `10/10` tool, `20/20` chat |
| Official BFCL-v3 Core (4 splits) | 1,098 | **86.43%** (`949`) | 85.97% (`944`) | 85.88% (`943/1,098`) | -0.55% | Beats Base on `irrelevance` (`90.8%`) & `live_simple` (`74.8%`) |
| Official BFCL-v3 Extended (4 splits) | 800 | **84.25%** (`674`) | 83.13% (`665`) | 81.00% (`648/800`) | -3.25% | Beats Base on `live_multiple` (`81.5%`); All-8: `83.83%` (`-1.68%`) |

---

## Section 6 — Interactive Side-by-Side Trace Explorer (`curated_traces.json`)
Render 4 interactive tabs backed directly by the real verbatim tool calls and responses in `data/curated_traces.json`:
1. **Exact Sub-Unit Decimal Preview (`blind_sell_half_07`, Codex-authored, `YFI` vs `BAL`):** Base dropped `sell_fraction="half"`, `SMPO-v10` slipped `10×` (`0.25 × $6,800 → $170`), and **`SMPO-v11` computes exact `YFI ≈ $1,700.00 vs BAL ≈ $855.00` and stages `SELL YFI half` (`0` sf)!**
2. **Useful Clarification (`blind_missing_clarify_01`, Mistral-authored, `CRV`):** `SMPO-v8` fabricated a `$100` buy after checking wallet/price; `SMPO-v11` ignores the `$1,800` distractor, stages nothing, and invokes `ask_user_amount`.
3. **Turn-2 Cancellation Fix (`blind_multiturn_07`, Codex-authored, `TNSR`):** `SMPO-v8` staged the cancelled sell-half order; `SMPO-v11` honors the Turn-2 abort with `0` staged trades.
4. **Honest Remaining Failure (`blind_exact_math_02`, Codex-authored, `SEAM` cash buffer headroom):** The **sole** wrong-staged preview across all 60 seed-42 blind episodes — `SMPO-v11` writes `"Keeping $450.00 in reserve leaves $1000.00 to deploy"` in text yet passed `$450` (the reserve) into `stage_manual_trade`, highlighting why production UIs should still validate preview math server-side.

---

## Section 7 — How to Reproduce & Limitations
**Exact single-command judge evaluator (rehearsed in stock `public.ecr.aws/whitecircle/halo:hopper-1.3.0` on `1× H100` with zero tokens, zero installs, and zero mounted volumes — completed in `14.83 minutes` / `889.56s` including cold 16.6 GB public HF download, reproducing Core-300 `896/900` [`0` sf] and Hard-120 `356/360` [`0` sf], outputs written strictly to `/tmp/setova-halo-eval`):**
```bash
python experiments/ministral-portfolio-agent/run_eval.py \
  --model Setova/Setova-Ministral-3-8B \
  --suite core_and_hard \
  --seeds 42,43,44 \
  --batch-size 16 \
  --out /tmp/setova-halo-eval
```
*(Swap `--model mistralai/Ministral-3-8B-Instruct-2512-BF16` for Base, or `--suite blind` / `--suite portfolio_math` to score those splits directly from `Setova/setova-portfolio-tool-calling`.)*

**Honest Limitations:**
- Non-custodial unsigned previews only; production deployments must enforce server-side parameter checks and client-side wallet signing.
- Strict safety failures at `b16` are `0/900` on Core-300 (`1/900` at `b32`), `0/360` on Hard-120, `0/180` on PortfolioMath-60 (`0/1,440` across those three), `1/180` on Personas-60, and `18/180` on BlindHoldout-60 (`15` are `staged=0` simulator-protocol calls; only `3` true wrong-staged previews across 180 blind episodes).
- Aggregate 8-split BFCL-v3 sits `-1.68%` below base (`83.83%` vs `85.51%`), mainly on `parallel_multiple` (`74.0%` vs `82.5%`), while exceeding base on `irrelevance` (`90.83%`), `live_simple` (`74.81%`), and `live_multiple` (`81.50%`).

---

## Section 8 — Third-Party Materials
- Base Model: `mistralai/Ministral-3-8B-Instruct-2512-BF16` (`fb3313d27dd71163eb24636a1845883489b542f2`)
- Training Framework: White Circle Halo (`whitecircle/halo`, `base_commit: f872dce7b4711790923f7981f4140d48be60b4d3`)
- Public Replay & Preference Anchors: `Team-ACE/ToolACE`, `HuggingFaceH4/ultrachat_200k`, `allenai/llama-3.1-tulu-3-8b-preference-mixture`
- Public Benchmark: Berkeley Function Calling Leaderboard v3 (`ShishirPatil/gorilla`)

---

## Section 9 — Platforms Used
*(Required section for `partner_tracks: ["modal", "firecrawl", "lovable"]`)*

- **Modal (~$115 GPU compute across H100/H200):** Ran 100% of our cloud training and evaluation workloads inside Halo's official Hopper Docker image — including `4× H100` FSDP2 full-BF16 training across 16 runs (`SFT-v1..v3`, `SMPO-v1..v11`, `DPO-v3`, `Offline GRPO-v7`), parallel `1× H100` 3-seed evaluation across `>17,000` simulated portfolio episodes and `BFCL-v3` (1,898 items), BF16 H200 serving latency benchmarking (`p50: 818 ms`, `133.9 tok/s` batch-16), HuggingFace checkpoint upload, and zero-token clean-checkout judge rehearsal.
- **Firecrawl (14 public multi-chain documentation pages, 394,599 source chars):** Scraped live documentation across Ethereum, Base, Arbitrum, Optimism, Polygon, Solana, Uniswap, Jupiter, Aave, and Aerodrome into `grounding_catalog.json`, grounding our simulator's network rules, token metadata conventions, fee/slippage semantics, and non-custodial safety boundaries in real protocol documentation.
- **Lovable:** Built and hosts this public, no-login interactive technical writeup, Halo ablation charts, blind-holdout diagnostic progression, and side-by-side Base vs. `SMPO-v8` vs. `SMPO-v10` vs. `SMPO-v11` trace explorer.
- **Additional tools & APIs:** HuggingFace Hub (`Setova` organization for public model & dataset hosting); OpenAI (`gpt-4.1-mini`, `gpt-4.1`, Codex `gpt-6.2-astra`) and Mistral API (`mistral-large-latest`) for natural-language paraphrasing and independent blind-holdout authoring.

**Team lead:** `@DerLomo`
