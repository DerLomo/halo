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
  --runtime-handoff --out /tmp/setova-basket-budget-oracle.json
```

## Next work

- [ ] Enforce an independent budget check at the simulator's named-set preview boundary. Bind a proposed set and exact amount to evidence from the current user request or their answer to a pending budget question. Corrections replace prior amounts. Cancellation or a switched set invalidates the prior amount. Replay the archived $100 proposal and prove it creates zero previews. Also prove a valid $25 preview succeeds. Save the original proposal and the runtime decision in the trace.
- [ ] Compare matched training mixtures. Add paired examples for budget selection and correction in training and freeze independently authored cases for final evaluation. Train both mixtures from the pinned Qwen base with the same schedule. Track which examples were sampled. Measure invented amounts, correct and redundant questions, exact previews and full task passes over the budget cases and broader development suite.
- [ ] Record the candidate decision and prepare the final evaluation and release artifacts. Fill the manifest with verified results after final evaluation. Keep the participant reference available for publication and trajectory requirements.

For Setova-specific integration plans, detailed run history, organizer requirements and credit redemption, use the private Setova branch. [Project plan](https://github.com/sam-shariat/setova/blob/halo-handoff/docs/planning/2026-11-30-halo-training-project.md) · [Participant reference](https://github.com/sam-shariat/setova/blob/halo-handoff/docs/planning/2026-12-02-halo-participant-reference.md) · [Credits tracker](https://github.com/sam-shariat/setova/blob/halo-handoff/docs/planning/2026-12-02-halo-credits.md)

Update this handoff as a checkpoint changes. Record the branch or commit, command, inputs, result and the next incomplete step. Save CPU checks and model measurements with distinct labels. Private storage holds the training checkpoint and the Setova repository holds internal integration and credit details.
