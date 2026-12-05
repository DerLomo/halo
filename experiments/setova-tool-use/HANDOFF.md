# Portfolio tool-use experiment handoff

Updated December 5, 2026. Sam owns the experiment and Sergi (@DerLomo) leads the competition team. The active branch is `work` in the private team repository. The project uses Qwen3-4B-Instruct-2507 on the Hugging Face post-training track (`ft-hf`), with Modal listed as a partner platform. [Competition manifest](../../competition/submission.yaml) · [Submission status and acknowledgment](../../competition/SUBMISSION.md)

## What works

- The dependency-free lab replays authored portfolio episodes with fictional wallets. It records the original model proposal, simulator response, unsigned preview and grader verdict. [Lab](lab.py) · [Tool schemas](tools.json)
- Halo 1.3.0 completed five QLoRA updates on one Modal H100, saved the adapter, and reloaded it for matched BF16 inference. Base Qwen passed 2 of 4 development cases. The adapter passed 1 of 4 after inventing a $100 basket budget. The GPU is stopped and the billing report showed $0.55 before credits. The report includes artifact provenance and the private checkpoint location. [GPU run](runs/halo-smoke-01/README.md)
- The nine new budget development cases pass with authored actions. The local grader rejects seven deliberately wrong proposals, and the saved budget traces still reproduce both original outcomes. The earlier Apple Silicon adapter passed 7 of 9 versus 5 of 9 for base Qwen. It got each exact amount right and still tried to stage the old basket after a switch. The separate Halo smoke used the four-case suite above. [Cases](basket-budget-dev.json) · [Tests](test_basket_budget.py) · [Local model traces](https://github.com/sam-shariat/setova/tree/halo-handoff/experiments/setova-tool-use/artifacts/basket-budget-02)

## Run the local checks

From the repository root, use Python 3 without installing additional packages.

```sh
python3 -m unittest discover -s experiments/setova-tool-use -v
python3 experiments/setova-tool-use/lab.py run --backend reference \
  --cases-file experiments/setova-tool-use/basket-budget-dev.json \
  --runtime-handoff --guard-basket-budget --out /tmp/setova-basket-budget-oracle.json
```

## Current work

- [x] Measured the local iteration cost and replanned around replay, a focused live profile, and one measured Halo comparison after candidate selection. The latest local run used at least 17m41s for training and generation. The CPU comparator verified 256 saved traces in 0.077s median. [Timing, priority order and tooling](https://github.com/sam-shariat/setova/blob/halo-handoff/docs/planning/2026-12-05-halo-iteration-plan.md)
- [ ] Wire the replay command and six-case local profile. Then check asset choice and current network before selecting a Halo treatment.

- [x] Added the opt-in budget check at the named-set preview boundary. The check binds an exact amount in cents and set to an explicit request or named reply. It blocked the recorded $100 guess and stale Ether Tilt request, and preserved all nine authored outcomes in the focused suite. The broader authored development suite passed 14 of 15 with the check enabled, compared with 15 of 15 before. The narrow request parser cannot yet represent “check weights, then buy.” Keep the flag opt-in for local evaluation. [Simulator](lab.py) · [Regression checks](test_basket_budget.py)
- [x] Reran the local MLX models with the guard on. Base remained at 5/9 and the earlier MLX adapter remained at 7/9. The adapter repeated its stale proposal and the guard rejected it before staging. Its three correct previews still passed. The grader still marks the stale proposal as a failure. [Matched rollouts and development notes](https://github.com/sam-shariat/setova/blob/halo-handoff/docs/planning/2026-11-30-halo-training-project.md#basket-budget-guard-replay)
- [x] Prepared and checked the two 100-row training mixtures. Eight repeated rows were replaced with seven conversations about basket budgets. Validation rows are identical and the new prompts passed the split and local mask audits. [Export and audit report](runs/basket-budget-mixture-01/README.md)
- [x] Ran the 100-update local MLX comparison. Budget cases were 5/9 base, 7/9 paired control and 8/9 candidate. The broader scores were 40/55, 40/55 and 44/55. The candidate still proposed the old $25 basket and lost three routing cases. Keep this checkpoint experimental. [Local training, verdicts and reproduction](https://github.com/sam-shariat/setova/blob/halo-handoff/experiments/setova-tool-use/artifacts/basket-budget-epoch-01/README.md)
- [x] Prepared the basket-switch and network mixture. It retains the first budget treatment and changes eight additional training rows. The tests verified paired swaps, network omissions, and identical validation hashes. [Export and training instructions](runs/basket-network-mixture-01/README.md)
- [x] Ran 100 local updates for the basket-network mixture. It passed 7/9 on budget and 43/55 on broader tasks, versus 8/9 and 44/55 for the budget adapter. Explicit networks fell from 3/8 to 1/8. The stale preview persists and was blocked by the budget guard on replay. Retain the prior budget adapter for future comparisons. [Training log, scores and scripted replay](https://github.com/sam-shariat/setova/blob/halo-handoff/experiments/setova-tool-use/artifacts/basket-network-epoch-01/README.md)
- [x] Implemented the opt-in manual network check and passed 24 fresh scripted scenarios. Replay improved from 1/8 to 8/8. Live evaluation on the prior budget adapter improved from 17/27 to 22/27 with identical model proposals. One incorrect clarification concerned a guessed asset. Use the optional `--guard-trade-network` flag on a new evaluation. The original scores stay frozen. [Verification and traces](https://github.com/sam-shariat/setova/blob/halo-handoff/experiments/setova-tool-use/artifacts/manual-trade-network-check-01/README.md)
- [x] Ran a fresh 12-case development challenge with Inspect AI. Both arms passed 6/12. The preview checks prevented one unsolicited asset preview but also requested confirmation after a clear network correction. Inspect replayed all 24 traces with zero additional model calls. [Evaluation, framework and traces](https://github.com/sam-shariat/setova/blob/halo-handoff/experiments/setova-tool-use/artifacts/preview-challenge-01/README.md)
- [ ] Independently author final asset and network-choice cases. Address the observed missing-asset and historical-network failures before final model selection and the matched Halo run.
- [ ] Record the candidate decision and prepare the final evaluation and release artifacts. Fill the manifest with verified results after final evaluation. Keep the participant reference available for publication and trajectory requirements.

For Setova-specific integration plans, detailed run history, organizer requirements and credit redemption, use the private Setova branch. [Project plan](https://github.com/sam-shariat/setova/blob/halo-handoff/docs/planning/2026-11-30-halo-training-project.md) · [Participant reference](https://github.com/sam-shariat/setova/blob/halo-handoff/docs/planning/2026-12-02-halo-participant-reference.md) · [Credits tracker](https://github.com/sam-shariat/setova/blob/halo-handoff/docs/planning/2026-12-02-halo-credits.md)

Update this handoff as a checkpoint changes. Record the branch or commit, command, inputs, result and the next incomplete step. Save CPU checks and model measurements with distinct labels. Private storage holds the training checkpoint and the Setova repository holds internal integration and credit details.
