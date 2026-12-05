# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-hf
- Model: Qwen/Qwen3-4B-Instruct-2507
- Category (optimization tracks): <!-- data-processing | tokenization | sft-step-time | async-rl | weight-sync | other -->
- Reference row (optimization tracks): <!-- the row ID, the same value as extra.reference_row in submission.yaml -->
- Best-use tracks: Modal
- Team lead: @DerLomo
- Branch of the public fork that holds the final code: <!-- for example work -->

## What changed and why

We train a small adapter on synthetic portfolio conversations. A simulator grades the actual tool arguments and unsigned previews. The first training and reload check is recorded in the [experiment report](../experiments/setova-tool-use/runs/halo-smoke-01/README.md). The [project handoff](../experiments/setova-tool-use/HANDOFF.md) records local checks and work in progress.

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

The smoke check exposed a missing-budget regression. The independent evaluation and final model selection are pending.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @sam-shariat, 2026-12-05
