# Basket-switch and network training mixture

The new mixture retains the previous budget treatment and replaces eight further repeated training rows. Both exports have 100 training rows and byte-identical 33-row validation files. These eight targets address carryover of an older amount and preserve an explicit network in a manual preview. The data includes both named sets and a fictional asset with two network listings. [Training cases](../../basket-network-train.json)

All eight reference scenarios passed. The grader rejected all eight swapped first actions and all four trade actions after removing the network. The existing development and reserved cases share no matching prompt templates or family IDs with the new training fixtures. Local tokenization and mask checks passed. The masked training totals are 2,734 MLX target tokens for the prior mixture and 2,789 for the candidate. [Prior manifest](prior-manifest.json) · [Candidate manifest](candidate-manifest.json) · [Split audit](split-audit.json) · [Mask preflight](token-preflight.json)

From the experiment directory, export the prior and the candidate and check the counterexamples:

```sh
scratch=$(mktemp -d)
python3 prepare_halo.py --paired-turns --basket-budgets --export-only --export-dir "$scratch/prior"
python3 prepare_halo.py --paired-turns --basket-networks --export-only --export-dir "$scratch/candidate"
python3 -m unittest test_basket_network_training -v
```

The next model measurement uses the same 100-update MLX recipe and frozen development cases as the budget run. The previous budget adapter is the direct comparison. The prepared candidate remains untrained. [Local commands and comparison criteria](https://github.com/sam-shariat/setova/blob/halo-handoff/experiments/setova-tool-use/artifacts/basket-network-mixture-01/README.md)
