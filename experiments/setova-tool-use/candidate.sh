#!/usr/bin/env bash
# Run from the team checkout in the Halo Hopper image.
set -euo pipefail
phase=${1:?provide train or score}
scratch=${2:?provide a run directory outside the checkout}
repo=$(pwd)
lab="$repo/experiments/setova-tool-use"
model=${HALO_MODEL_CACHE:-"$scratch/model"}
export PYTHONPATH="$repo:$lab${PYTHONPATH:+:$PYTHONPATH}"
export TOKENIZERS_PARALLELISM=false

case "$phase" in
  train)
    mkdir -p "$scratch"
    python "$lab/prepare_halo.py" --paired-turns --basket-budgets --model-dir "$model" \
      --out "$scratch/dataset" --export-dir "$scratch/export" --audit "$scratch/token-audit.json"
    python "$lab/audit_smoke_labels.py" --model "$model" --export "$scratch/export" \
      --out "$scratch/masked-targets.json"
    python - "$lab" "$scratch" "$model" <<'PY'
import sys
from pathlib import Path
import yaml

lab, scratch, model = map(Path, sys.argv[1:])
cfg = yaml.safe_load((lab / "halo-smoke.yaml").read_text())
cfg.update(model_name_or_path=str(model), dataset=[str(scratch / "dataset")],
           output_dir=str(scratch / "train"), train_on_last_assistant_only=True,
           max_steps=100, eval_steps=100, save_steps=100)
(scratch / "config.yaml").write_text(yaml.safe_dump(cfg))
PY
    python scripts/training/sft.py "$scratch/config.yaml" 2>&1 | tee "$scratch/train.log"
    checkpoint="$scratch/train/checkpoint-100"
    test -s "$checkpoint/adapter_model.safetensors"
    test -s "$checkpoint/adapter_config.json"
    python - "$checkpoint/trainer_state.json" <<'PY'
import json
import sys
from pathlib import Path

state = json.loads(Path(sys.argv[1]).read_text())
if state["global_step"] != 100:
    raise ValueError(f"expected 100 updates, got {state['global_step']}")
PY
    sha256sum "$checkpoint/adapter_model.safetensors" "$checkpoint/adapter_config.json" \
      > "$scratch/checkpoint-sha256.txt"
    ;;
  score)
    cases=${3:?provide the held-out case file}
    seeds=${HALO_EVAL_SEEDS:-"42 43 44"}
    test -s "$cases"
    test -s "$scratch/checkpoint-sha256.txt"
    python "$lab/smoke_server.py" --model "$model" --adapter "$scratch/train/checkpoint-100" \
      > "$scratch/server.log" 2>&1 &
    pid=$!
    trap 'kill "$pid" 2>/dev/null || true' EXIT
    until grep -q 'Serving base' "$scratch/server.log"; do
      kill -0 "$pid" || { cat "$scratch/server.log"; exit 2; }
      sleep 1
    done
    for policy in baseline guarded; do
      guards=()
      if [[ "$policy" == guarded ]]; then
        guards=(--guard-basket-budget --guard-trade-network --guard-trade-intent)
      fi
      for seed in $seeds; do
        for arm in base adapter; do
          out="$scratch/$policy-$seed-$arm.json"
          if [[ -s "$out" ]]; then
            continue
          fi
          echo "Scoring $policy seed $seed arm $arm"
          code=0
          python "$lab/lab.py" run --backend model --base-url http://127.0.0.1:8000/v1 \
            --model "$arm" --cases-file "$cases" --split test --out "$out" \
            --runtime-handoff --compact-quote-history --exclusive-sell-size --max-tokens 256 \
            --seed "$seed" --temperature 0.2 "${guards[@]}" || code=$?
          if [[ "$code" -gt 1 || ! -s "$out" ]]; then
            exit 2
          fi
        done
      done
    done
    ;;
  *) echo 'Expected train or score' >&2; exit 2 ;;
esac
