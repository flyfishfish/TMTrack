#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")"
output_dir="${OUTPUT_DIR:-../outputs}"

bash -o pipefail run.sh MMLoRAT dinov2 \
  --mixin_config evaluation \
  --mixin_config test_full \
  --mixin_config tase_69_d16_frozen_nmtf_369_h64_head \
  --output_dir "$output_dir/tmtrack_eval" \
  --run_id tmtrack_full \
  --weight_path "${MODEL_PATH:-$output_dir/tmtrack_final/tmtrack_tase_mtf/checkpoint/epoch_05/model.bin}" \
  --device_ids "${DEVICE_IDS:-0}" \
  --disable_wandb "$@"
