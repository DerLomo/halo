---
license: apache-2.0
tags:
  - white-circle-halo-competition
  - halo
  - tool-calling
  - function-calling
  - crypto-portfolio
  - smpo
  - multi-turn
language:
  - en
---

# Setova Portfolio & Trade Tool-Calling Dataset

**White Circle Halo Competition Dataset — Track `ft-mistral`**  
*Model:* [`Setova/Setova-Ministral-3-8B`](https://huggingface.co/Setova/Setova-Ministral-3-8B)  
*Team Lead:* `@DerLomo` · *Contributors:* `@sam-shariat`

This dataset contains the Firecrawl-grounded multi-chain portfolio/trade training corpora, preference-tuning pairs, and strictly disjoint evaluation benchmarks built for the **White Circle Halo Competition**.

## Dataset Composition

### Training Splits (`train/`)
- `core_train_sft.jsonl` (`9,000` rows): 15 multi-chain portfolio & safety archetypes across 6 networks (`ethereum`, `base`, `arbitrum`, `optimism`, `polygon`, `solana`), 100% deterministically executed & verified in `simulator.py`.
- `hard_train_sft.jsonl` (`2,400` rows): 8 compositional/adversarial categories (distractor numbers, clause-flipped budgets, cash-fraction staging, mid-thought cancellations, compound edits, insufficient balance, unknown assets, stealth injections).
- `persona_train_sft.jsonl` (`3,200` rows): 8 multi-turn human personas & pure DeFi Q&A abstention (with all 8 tools declared), using a mathematically disjoint token universe from all evaluation splits.
- `portfolio_math_train_sft.jsonl` (`2,400` rows): 6 multi-step financial arithmetic & parallel multi-tool categories (strictly disjoint tokens & baskets from held-out evaluation).
- `smpo_v11_train.jsonl` (`3,528` pairs) & `smpo_v11_val.jsonl` (`392` pairs): Final deduplicated, grouped-split Stage-2 SMPO pairs used for `Setova-Ministral-3-8B` (`SMPO-v11`, `chosen_sft_ratio=0.95`), strictly on training-universe tokens with 400 ToolACE parallel multi-call anchors, 1-line pre-tool arithmetic & sub-unit decimal scratchpads, paired post-scratchpad stopping, post-read stopping, Hard-120 insufficient-balance refusal pairs, Turn-2 cancellation immunity, post-lookup missing-budget clarification, and conceptual DeFi Q&A abstention.
- `smpo_v10_train.jsonl` (`3,506` pairs) & `smpo_v10_val.jsonl` (`390` pairs): Archived SMPO-v10 paired-stop ablation pairs.
- `smpo_v8_train.jsonl` (`2,601` pairs) & `smpo_v8_val.jsonl` (`289` pairs): Archived pre-blind-holdout SMPO-v8 ablation pairs.

*(Note: Full `SFT-v3` also mixed `1,317` public `Team-ACE/ToolACE` rows and `1,500` public `HuggingFaceH4/ultrachat_200k` rows, and `SMPO-v8` mixed `260` public `allenai/llama-3.1-tulu-3-8b-preference-mixture` pairs — all fetched directly from their canonical public HuggingFace repositories.)*

### Held-Out Evaluation Splits (`eval/`)
- `core_300.jsonl` (`300` scenarios): Strictly disjoint 18 test-only tokens, 8 test-only baskets, and held-out prompt templates across 15 archetypes (`0` exact or near-duplicate overlap with training).
- `hard_120.jsonl` (`120` scenarios): Independently `gpt-4.1`-authored adversarial & compositional OOD scenarios across 8 categories (`0` overlap with training).
- `personas_60.jsonl` (`60` episodes, 3 conversational user turns each): 6 messy real-world human personas across unseen tokens.
- `portfolio_math_60.jsonl` (`60` episodes): 6 multi-step financial math & 3-way parallel read categories across unseen tokens/sets.
- `blind_holdout.jsonl` (`60` episodes across 6 categories): Fresh independently authored 3-voice blind evaluation suite (`20` `mistral-large-latest` + `20` Codex `gpt-6.2-astra` + `20` blind Antigravity subagent; `23` strictly unseen tokens, `4` unseen baskets, `0` exact overlaps across all `63,988` Modal dataset rows).

### Grounding Metadata (`grounding/`)
- `grounding_catalog.json`: Firecrawl-scraped documentation catalog across 14 public multi-chain DeFi, DEX, and wallet documentation pages (`394,599` source characters across Base, Arbitrum, Optimism, Polygon, Solana, Ethereum, Uniswap, Jupiter, Aave, and Aerodrome).

## Provenance & Leakage Controls

- **Grounding:** Firecrawl API (`firecrawl_grounding.py`) on 14 public documentation URLs.
- **Natural-language paraphrasing:** OpenAI `gpt-4.1-mini` (training phrasing bank), `gpt-4.1` (Hard-120 & Personas-60), and independent multi-model authoring for the Day-2 blind holdout.
- **Deterministic verification:** Every training episode was executed live in `simulator.py` (`passed == True`, `violations == []`).
- **Leakage & split controls:** Automated opening-prompt and token-universe audits confirmed `0` exact opening-prompt overlap and `0` token/basket overlap between all training splits and all held-out evaluation suites (`core_300`, `hard_120`, `personas_60`, `portfolio_math_60`). Note: the original `smpo_v8_val.jsonl` diagnostic split used random row splitting (39 rows shared prompt/tools with `smpo_v8_train.jsonl`, 0 overlap with any held-out benchmark); `build_smpo_v7.py` now deduplicates exact pairs and groups train/val splits by `(first_user_message, tools)` for all future splits.
