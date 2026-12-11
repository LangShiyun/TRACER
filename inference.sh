#!/usr/bin/env bash
# Edit the configuration below, then run: bash inference.sh
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

# ==================== User configuration ====================

# Model path and device
MODEL_DIR="./tracer-4b"                  # Model weight.
DEVICE="cuda:0"                          # e.g. cuda:0 or cuda:1.
PYTHON_BIN="python"                      

# TRACER jointly outputs text and masks for each input image.
INPUT_PATH="./example"                   # An image file or directory.
OUTPUT_DIR="./result"                    # Text and masks.

# ============================================================

exec "${PYTHON_BIN}" inference.py \
    --model-dir "${MODEL_DIR}" \
    --device "${DEVICE}" \
    --input "${INPUT_PATH}" \
    --output-dir "${OUTPUT_DIR}" \
    "$@"
