#!/usr/bin/env bash
set -o pipefail

# Train all backbone variants, bottom-to-top (largest first).
# Each run is isolated: if one OOMs or fails, the next one starts.

TRAIN_DATA="train.jsonl"
EVAL_DATA="eval.jsonl"

MODELS=(
    "classic|microsoft/mdeberta-v3-base"
    # "base|jhu-clsp/mmBERT-base"
    # "small|jhu-clsp/mmBERT-small"
)

FAILED=()

for entry in "${MODELS[@]}"; do
    IFS='|' read -r slot model_id <<< "$entry"
    output_dir="models/gliguard-${slot}"
    hub_repo="raft-security-lab/gliner-guard-${slot}"

    echo ""
    echo "=============================================="
    echo "  SLOT: ${slot}"
    echo "  MODEL: ${model_id}"
    echo "  OUTPUT: ${output_dir}"
    echo "  HUB: ${hub_repo}"
    echo "=============================================="
    echo ""

    uv run python -m train_guard \
        --train "$TRAIN_DATA" \
        --eval "$EVAL_DATA" \
        --base-model "$model_id" \
        --output "$output_dir" \
        --push-to-hub "$hub_repo" \
        2>&1 | tee "log_${slot}.txt"

    exit_code=${PIPESTATUS[0]}

    if [ $exit_code -ne 0 ]; then
        echo ""
        echo ">>> FAILED: ${slot} (exit code ${exit_code})"
        echo ""
        FAILED+=("$slot")
    else
        echo ""
        echo ">>> SUCCESS: ${slot}"
        echo ""
    fi
done

echo ""
echo "=============================================="
echo "  ALL DONE"
if [ ${#FAILED[@]} -eq 0 ]; then
    echo "  All models trained successfully."
else
    echo "  FAILED: ${FAILED[*]}"
fi
echo "=============================================="