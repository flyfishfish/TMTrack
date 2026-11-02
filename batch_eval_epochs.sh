#!/bin/bash

print_help() {
    echo "Usage: $0 --train_run_dir <dir> --epochs <e0,e1,...> [options]"
    echo
    echo "Required:"
    echo "  --train_run_dir <dir>   Training run directory that contains checkpoint/epoch_XX/model.bin"
    echo "  --epochs <list>         Comma-separated epoch list, e.g. 0,1,2 or 3,4,5"
    echo
    echo "Options:"
    echo "  --method <name>         Method name passed to run.sh (default: MMLoRAT)"
    echo "  --config <name>         Config name passed to run.sh (default: dinov2)"
    echo "  --model_mixin <name>    Model mixin required by evaluation (default: mtf_369_head)"
    echo "  --eval_mixin <name>     Evaluation mixin (default: evaluation)"
    echo "  --device_ids <ids>      GPU ids passed to run.sh (default: 0)"
    echo "  --output_dir <dir>      Evaluation output directory (default: ../mmlorat_eval)"
    echo "  --run_prefix <prefix>   Prefix for evaluation run_id (default: eval_batch)"
    echo "  --extra_mixin <name>    Additional mixin, can be repeated"
    echo "  --timm_offline          Use timm in offline mode"
    echo "  --disable_wandb         Disable wandb (default: on)"
    echo "  -h, --help              Show this help message"
}

if [[ $# -eq 0 ]]; then
    print_help
    exit 1
fi

method_name="MMLoRAT"
config_name="dinov2"
model_mixin="mtf_369_head"
eval_mixin="evaluation"
device_ids="0"
output_dir="../mmlorat_eval"
run_prefix="eval_batch"
disable_wandb=false
timm_offline=false

declare -a extra_mixins

while [[ "$#" -gt 0 ]]; do
    case $1 in
        --train_run_dir) train_run_dir="$2"; shift ;;
        --epochs) epochs_csv="$2"; shift ;;
        --method) method_name="$2"; shift ;;
        --config) config_name="$2"; shift ;;
        --model_mixin) model_mixin="$2"; shift ;;
        --eval_mixin) eval_mixin="$2"; shift ;;
        --device_ids) device_ids="$2"; shift ;;
        --output_dir) output_dir="$2"; shift ;;
        --run_prefix) run_prefix="$2"; shift ;;
        --extra_mixin) extra_mixins+=("$2"); shift ;;
        --timm_offline) timm_offline=true ;;
        --disable_wandb) disable_wandb=true ;;
        -h|--help) print_help; exit 0 ;;
        *) echo "Unknown parameter passed: $1"; exit 1 ;;
    esac
    shift
done

if [[ -z "$train_run_dir" || -z "$epochs_csv" ]]; then
    echo "Missing required arguments."
    print_help
    exit 1
fi

repo_path="$( cd "$( dirname "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )"
cd "$repo_path"

IFS=',' read -r -a epochs <<< "$epochs_csv"

for epoch in "${epochs[@]}"; do
    epoch=$(echo "$epoch" | xargs)
    if [[ -z "$epoch" ]]; then
        continue
    fi

    if [[ ! "$epoch" =~ ^[0-9]+$ ]]; then
        echo "Invalid epoch value: $epoch"
        exit 1
    fi

    epoch_dir=$(printf "epoch_%02d" "$epoch")
    weight_path="$train_run_dir/checkpoint/$epoch_dir/model.bin"

    if [[ ! -f "$weight_path" ]]; then
        echo "Missing checkpoint: $weight_path"
        exit 1
    fi

    run_id="${run_prefix}_e$(printf "%02d" "$epoch")"
    cmd=(
        bash run.sh "$method_name" "$config_name"
        --mixin_config "$eval_mixin"
        --mixin_config "$model_mixin"
        --device_ids "$device_ids"
        --output_dir "$output_dir"
        --run_id "$run_id"
        --weight_path "$weight_path"
    )

    if [[ "$disable_wandb" == true ]]; then
        cmd+=(--disable_wandb)
    fi
    if [[ "$timm_offline" == true ]]; then
        cmd+=(--timm_offline)
    fi

    for mixin in "${extra_mixins[@]}"; do
        cmd+=(--mixin_config "$mixin")
    done

    echo "============================================================"
    echo "Evaluating $epoch_dir"
    echo "weight: $weight_path"
    echo "run_id: $run_id"
    echo "============================================================"
    "${cmd[@]}"
done
