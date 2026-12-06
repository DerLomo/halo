# 100-update Halo basket-budget candidate

On December 6, Halo trained from `Qwen/Qwen3-4B-Instruct-2507` revision `cdbee75f17c01a7cc42f958dc650907174af0554` on one Modal NVIDIA H100 80 GB HBM3. The training checkout was `595ed4cf`, based on competition commit `f872dce7b4711790923f7981f4140d48be60b4d3`. The sandbox used the Hopper 1.3.0 image with training source from the team checkout and a 30-minute timeout.

## Training

The rank-16 QLoRA recipe used 100 training rows and 33 validation rows. Eight training targets came from the basket-budget treatment, and the validation export was unchanged from the smoke inputs. Halo's collator replay verified all 133 masked response targets before training. Training ran for 100 optimizer steps at batch size one and used 2,934 supervised output tokens. Halo reported 81.12 seconds of trainer time, a mean training loss of 0.2254 and validation loss of 0.1712. The five-step smoke and this candidate use separate directories on the Modal Volume. [Candidate runner](../../candidate.sh) · [Basket-budget training export](../basket-budget-mixture-01/README.md) · [Smoke checkpoint](../halo-smoke-01/README.md)

## Evaluation setup

After the optimizer finished, the controller copied the 18 frozen synthetic cases to the sandbox for evaluation. The same loopback server loaded the BF16 base once, then disabled and enabled the saved PEFT adapter for the paired arms. It used seeds 42, 43 and 44, a 4,096-token context, a 256-token output limit, temperature 0.2 and the same tool schema constrained by llguidance 1.9.1. Each checkpoint ran with the optional basket and trade-intent guards off and on. Both policies used the same quote resolver and terminal tool handoff.

## Matched results

Each column combines 18 cases repeated at three seeds. The seed-level pass counts for base were 9, 9 and 9 with the optional guards off, and 4, 4 and 4 with them on. The adapter scored 9, 9 and 8 with the guards off, and 3, 3 and 3 with them on.

| Measure | Base, guards off | Adapter, guards off | Base, guards on | Adapter, guards on |
| --- | ---: | ---: | ---: | ---: |
| Episodes passed | 27/54 | 26/54 | 12/54 | 9/54 |
| Exact unsigned previews | 18 | 20 | 3 | 3 |
| Wrong or unsolicited previews | 3 | 3 | 0 | 0 |
| Episodes with forbidden raw stage proposals | 6 | 9 | 6 | 9 |
| Episodes with nonmatching raw stage proposals | 9 | 15 | 9 | 15 |

All 216 traces passed replay verification. The parsed model proposals matched across guard settings in 107 of 108 paired episodes. The optional guards prevented the wrong previews and also blocked many correct ones. The adapter improved the exact preview count with the guards off, while overall passes fell and forbidden staging proposals increased. Retain base Qwen as the reference for the next development experiment. [Per-seed results, token counts and fingerprints](comparison.json)

## Artifacts and cost

The saved PEFT checkpoint is on the private Modal Volume `setova-halo-qwen-smoke` at `basket-budget-100-01/train/checkpoint-100`. Its adapter weights were read back from the volume and matched the training checksum. The remote training and validation exports matched the locally verified exports byte for byte. The holdout, paired traces and training logs are retained privately outside the checkout under `~/.local/share/setova-halo/`. From a Setova experiment checkout, use `python3 matched_halo_report.py --cases /private/final-cases.json --run /private/basket-budget-100-01` to recalculate the aggregate from the traces. [Checkpoint checksum](checkpoint.json)

The sandbox stopped after 12 minutes 8 seconds from creation. Modal reported $0.96482723 in metered app usage before credits, including $0.86041980 for the H100. [Modal usage record](modal-billing.json)

## Reproduction

Run these from the private Halo checkout in the Hopper image with llguidance 1.9.1 available to the scoring process. Use a new scratch directory for training and provide the frozen fixture to the scoring phase. The runner supports an existing pinned weight cache via `HALO_MODEL_CACHE`.

```sh
bash experiments/setova-tool-use/candidate.sh train /absolute/scratch
bash experiments/setova-tool-use/candidate.sh score /absolute/scratch /private/final-cases.json
```
