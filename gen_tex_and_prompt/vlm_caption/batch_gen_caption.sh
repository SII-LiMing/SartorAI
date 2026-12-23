#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DATASET_ROOT="/inspire/hdd/global_user/liming-253108120187/SartorAI/GCD-Verse/GCD-Verse"
BATCH_LIST=({148..171})
LOG_PATH="$SCRIPT_DIR/log/batch_gen_caption.log"

cd "$SCRIPT_DIR"
mkdir -p "$SCRIPT_DIR/log"

for batch_id in "${BATCH_LIST[@]}"; do
  python "$SCRIPT_DIR/gen_caption.py" "$DATASET_ROOT/batch_$batch_id" --log_path "$LOG_PATH" "$@"
done
