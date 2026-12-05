# Five-step Halo training check, December 5

Halo trained a rank-16 QLoRA adapter on one NVIDIA H100 80 GB HBM3. The training branch was `9b7f156d`, with competition base `f872dce7b4711790923f7981f4140d48be60b4d3`. The Modal sandbox used the Hopper 1.3.0 release image (registry manifest sha256:aaeab65bf047504335f83964f88e41575e0d7d4b7e3562392b68f297701425c5). The team checkout supplied the Python Halo training source. Qwen/Qwen3-4B-Instruct-2507 was pinned to cdbee75f17c01a7cc42f958dc650907174af0554.

The paired export contains 100 training prefixes and 33 validation prefixes. Each step used one prefix. The five steps saw 153 supervised tokens in total. A separate replay of the Halo last-assistant collator verified the final assistant turn on all 133 rows, including the role header Halo supervises. The training run took 11.84 seconds inside the trainer, mean training loss was 0.8074 and validation loss was 0.7505. The 66,127,776-byte adapter has SHA-256 fdaab6785428a31f7acd7df8f5f7f1de375b223e5bef7439c163c9cc09daca0d. Peak device allocation was not captured. The sandbox was stopped after about seven minutes. The Modal app's hourly usage report showed $0.54667340 before credits.

## Matched behavioral check

| Development request | Base Qwen | Reloaded adapter |
| --- | --- | --- |
| Read Base cash | Returned 42.50, omitted the network | Same |
| Buy SOL using the exact available cash | Passed, staged unsigned $7 review | Passed |
| Report an unavailable price | Missed the price tool | Same |
| Buy a basket with the budget explicitly missing | Asked for budget | Invented $100 and staged a preview |

Both used the same BF16 model through Transformers, the same JSON Schema constrained by llguidance 1.9.1, four development cases, 4,096 context, 256 output tokens, temperature 0.2, top-p 1, top-k disabled, and seed 42. Only the adapter activation differed. The grader replayed all eight recorded traces. Four cases at one seed serve as a pipeline check. Keep the base as the accuracy reference and the adapter as an experimental checkpoint.

## Reproduction

From the team checkout, provide an empty absolute scratch directory. Dependencies for training come with the release image. Scoring also requires llguidance 1.9.1, which was added to an isolated inference path for this run. The score command uses a loopback HTTP server.

```sh
bash experiments/setova-tool-use/smoke.sh train /tmp/halo-smoke
bash experiments/setova-tool-use/smoke.sh score /tmp/halo-smoke
```

The commands consolidate the verified steps, placing the mask replay before training. On the recorded run the mask audit ran after training. The train log and effective config retain the actual paths. Torch 2.11.0+cu130, Transformers 5.24.1, TRL 1.14.2, PEFT 0.22.0, bitsandbytes 0.49.2, datasets 5.0.1, driver 620.70.06. Model weights are held privately on the Modal volume `setova-halo-qwen-smoke`, under `smoke-01/train/checkpoint-5`.
