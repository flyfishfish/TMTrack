#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")"
output_dir="${OUTPUT_DIR:-../outputs}"
common_args=(--device_ids "${DEVICE_IDS:-0}" --disable_wandb)

bash -o pipefail run.sh MMLoRAT dinov2 \
  --output_dir "$output_dir/tmtrack_baseline" \
  --run_id baseline \
  --weight_path "${INITIAL_MODEL:-pretrained_models/model.bin}" \
  "${common_args[@]}" "$@"

bash -o pipefail run.sh MMLoRAT dinov2 \
  --mixin_config tase_69_head \
  --mixin_config num_epochs_8 \
  --output_dir "$output_dir/tmtrack_tase" \
  --run_id tase_69_head \
  --weight_path "$output_dir/tmtrack_baseline/baseline/checkpoint/epoch_09/model.bin" \
  "${common_args[@]}" "$@"

bash -o pipefail run.sh MMLoRAT dinov2 \
  --mixin_config tase_69_d16_frozen_nmtf_369_h64_head \
  --mixin_config num_epochs_6 \
  --output_dir "$output_dir/tmtrack_final" \
  --run_id tmtrack_tase_mtf \
  --weight_path "$output_dir/tmtrack_tase/tase_69_head/checkpoint/epoch_07/model.bin" \
  "${common_args[@]}" "$@"
