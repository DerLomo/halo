#!/usr/bin/env bash
# Run from the team checkout in the Halo Hopper 1.3.0 image.
# Usage: bash experiments/setova-tool-use/smoke.sh train|score /absolute/scratch
set -euo pipefail
phase=${1:?provide train or score}
scratch=${2:?provide an absolute scratch path outside the checkout}
repo=$(pwd)
lab="$repo/experiments/setova-tool-use"
export PYTHONPATH="$repo:$lab${PYTHONPATH:+:$PYTHONPATH}"
export TOKENIZERS_PARALLELISM=false
mkdir -p "$scratch"
case "$phase" in
  train)
    python "$lab/prepare_halo.py" --paired-turns --model-dir "$scratch/model" \
      --out "$scratch/dataset" --export-dir "$scratch/export" --audit "$scratch/token-audit.json"
    python "$lab/audit_smoke_labels.py" --model "$scratch/model" --export "$scratch/export" \
      --out "$scratch/masked-targets.json"
    python - "$lab" "$scratch" <<'PY'
import sys
from pathlib import Path
import yaml
lab, scratch = map(Path, sys.argv[1:])
cfg = yaml.safe_load((lab / "halo-smoke.yaml").read_text())
cfg.update(model_name_or_path=str(scratch / "model"), dataset=[str(scratch / "dataset")],
           output_dir=str(scratch / "train"), train_on_last_assistant_only=True)
(scratch / "config.yaml").write_text(yaml.safe_dump(cfg))
PY
    python scripts/training/sft.py "$scratch/config.yaml" 2>&1 | tee "$scratch/train.log"
    ;;
  score)
    # Uses a common BF16 model, with the checkpoint-5 adapter disabled/enabled.
    python "$lab/smoke_server.py" --model "$scratch/model" --adapter "$scratch/train/checkpoint-5" \
      > "$scratch/server.log" 2>&1 &
    pid=$!
    trap 'kill "$pid" 2>/dev/null || true' EXIT
    until grep -q 'Serving base' "$scratch/server.log"; do
      kill -0 "$pid" || { cat "$scratch/server.log"; exit 2; }
      sleep 1
    done
    for arm in base adapter; do
      out="$scratch/$arm.json"
      tmp=$(mktemp "$scratch/$arm.XXXXXX")
      python "$lab/lab.py" run --backend model --base-url http://127.0.0.1:8000/v1 --model "$arm" \
        --runtime-handoff --compact-quote-history --exclusive-sell-size --max-tokens 256 \
        --seed 42 --temperature 0.2 --case read-base-cash --case ask-set-budget \
        --case unavailable-price --case buy-at-exact-cash-balance --out "$tmp" || test -s "$tmp"
      mv "$tmp" "$out"
    done
    ;;
  *) echo 'Expected train or score' >&2; exit 2 ;;
esac
