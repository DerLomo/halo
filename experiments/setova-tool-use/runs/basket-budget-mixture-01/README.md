# Matched basket-budget training exports

The original paired export is the control. The candidate replaces one repeated target from each of eight control cases. The other 92 training rows and all 33 validation rows are identical. The control export hashes match the first Halo run.

Seven new conversations contribute eight targets. Three ask for a budget, four prepare the exact basket and amount requested, and one acknowledges cancellation. The multi-turn example teaches Qwen first to ask for a dollar total and then to prepare the preview after the user replies. No preview target is shown before the reply. The question, corrected amount, changed basket and cancellation examples follow distinct scenarios from the existing validation files. [Training fixtures](../../basket-budget-train.json)

The seven authored conversations passed. All six swapped answers from the three contrasting pairs failed. The split audit compared the new prompts and family IDs against the existing train and evaluation files. It found zero duplicate or near-duplicate prompt templates and zero shared family IDs. An independently authored final set remains pending. [Split audit](split-audit.json)

The local Qwen tokenizer and MLX mask check verified all 266 rows across the two exports. Training target exposure was 2,725 supervised tokens in the control and 2,734 in the candidate under MLX masking. Both peaked at 1,319 template tokens. The preflight uses the pinned Qwen chat template. The Halo collator mask should be checked inside the training image before starting the comparison. [Token preflight](token-preflight.json)

## Reproduce on CPU

From the root of the competition checkout, export to new directories:

```sh
scratch=$(mktemp -d)
python3 experiments/setova-tool-use/prepare_halo.py --paired-turns --export-only \
  --export-dir "$scratch/control"
python3 experiments/setova-tool-use/prepare_halo.py --paired-turns --basket-budgets --export-only \
  --export-dir "$scratch/candidate"
python3 -m unittest discover -s experiments/setova-tool-use -v
```

The manifests have the expected file hashes and the candidate lists the eight exact row slots. Use the corresponding options in `prepare_halo.py` inside the pinned Halo environment to prepare the datasets and run the existing label audit before training. [Control manifest](control-manifest.json) · [Candidate manifest](candidate-manifest.json)

## Next measurement

Train both mixtures from base Qwen for 100 updates at batch size one with the same seed, optimizer, runtime and decoding. Capture actual sampled rows and verify that both basket preview and clarification targets were seen. Compare against untrained Qwen on the frozen development cases. Count unsupported proposals before the opt-in guard and preview outcomes after it. The training examples and slot hashes above are preparation evidence.
