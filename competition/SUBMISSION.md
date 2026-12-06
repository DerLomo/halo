# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-mistral
- Model: mistralai/Ministral-3-8B-Instruct-2512-BF16
- Category (optimization tracks): <!-- data-processing | tokenization | sft-step-time | async-rl | weight-sync | other -->
- Reference row (optimization tracks): <!-- the row ID, the same value as extra.reference_row in submission.yaml -->
- Best-use tracks: Modal, Firecrawl, Lovable
- Team lead: @DerLomo
- Branch of the public fork that holds the final code: work

## What changed and why

We post-train `mistralai/Ministral-3-8B-Instruct-2512-BF16` with Halo using a two-stage verifiable alignment pipeline (Stage 1 full BF16 SFT + Stage 2 iterative on-policy SMPO) to make portfolio and trade tool calling reliable and safe without constrained decoding or brittle regex guards. A deterministic multi-chain simulator grounded in real protocol/token documentation (via Firecrawl) grades exact tool arguments, dollar-vs-token unit preservation, network disambiguation, missing-budget refusal, basket-weight delegation, and resistance to prompt injection in tool outputs.

## Result

<!-- The headline number without and with your change, the unit, and the conditions that fix it: GPU type and
count, model, sequence length, batch size, seed, repeats. Then one line per measured point, slowdowns included. -->

## How to reproduce

```bash
# the one command from run.command in submission.yaml
```

<!-- GPUs it needs, the GPU type you measured on, and how many minutes it takes. -->

## What it builds on

<!-- Anyone else's published work you reused, with links, or "nothing". The same entries as builds_on. -->

## Limits

Training, on-policy SMPO rounds, 3-seed held-out evaluation (300 disjoint-world scenarios), and general capability regression checks are in progress.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @sam-shariat, 2026-12-05
