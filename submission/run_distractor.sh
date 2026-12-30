#!/bin/sh
set -eu

package_dir="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
scratch="$(mktemp -d)"
trap 'rm -rf "$scratch"' EXIT

export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
input="${1:?Usage: sh run_distractor.sh INPUT_JSON [PRED_JSON]}"
output="${2:-pred.json}"
set -- --source-spans
if [ "${SPANBRIDGE_FP16_ENCODER:-1}" = "1" ]; then
    set -- "$@" --fp16-encoder
fi

python "$package_dir/scripts/predict_hotpotqa.py" \
    --checkpoint "$package_dir/model.pt" \
    --encoder-assets "$package_dir/encoder" \
    --distractor-input "$input" \
    --prediction-file "$output" \
    --output "$scratch" \
    --workers 0 \
    "$@"
