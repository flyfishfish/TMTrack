# TMTrack

This repository provides the code for reproducing **TMTrack**, an RGB-T tracker with Template-Guided Adaptive Subspace Enhancement (TASE) and Multimodal Tensor Fusion (MTF).

The implementation keeps the original framework launcher name `MMLoRAT`; TMTrack is enabled through the TASE/MTF configuration files.

## Environment

Create a Python environment:

```bash
conda create -n tmtrack python=3.10 -y
conda activate tmtrack
```

Install system dependencies:

```bash
sudo apt update
sudo apt install -y libturbojpeg
```

Install PyTorch:

```bash
pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu118
```

Install Python dependencies:

```bash
pip install -r requirements.txt
```

## Data Preparation

Copy the path template:

```bash
cp consts.yaml.template consts.yaml
```

Fill in the dataset paths in `consts.yaml`:

```yaml
LasHeR_PATH: '/path/to/LasHeR/'
RGBT234_PATH: '/path/to/RGBT234/'
RGBT210_PATH: '/path/to/RGBT210/'
GTOT_PATH: '/path/to/GTOT/'
```

The LasHeR directory should contain the official training and testing splits:

```text
LasHeR/
|-- trainingset/
`-- testingset/
```

## Checkpoint Preparation

Model weights are not included. Put the required initial checkpoint in `pretrained_models/` or pass its path with `--weight_path`.

Example:

```text
pretrained_models/model.bin
```

## Training

TMTrack is reproduced in three steps: train the MMLoRAT baseline, train TASE, and train MTF with TASE frozen.

### Step 1: Train the Baseline

Train the inherited MMLoRAT baseline for 10 epochs on LasHeR:

```bash
bash run.sh MMLoRAT dinov2 \
  --output_dir ../outputs/tmtrack_baseline \
  --run_id baseline \
  --weight_path pretrained_models/model.bin \
  --device_ids 0 \
  --disable_wandb
```

The baseline checkpoint used to initialize TMTrack is:

```text
../outputs/tmtrack_baseline/baseline/checkpoint/epoch_09/model.bin
```

### Step 2: Train TASE

Train TASE and the prediction head for 8 epochs from the baseline checkpoint:

```bash
bash run.sh MMLoRAT dinov2 \
  --mixin_config tase_69_head \
  --mixin_config num_epochs_8 \
  --output_dir ../outputs/tmtrack_tase \
  --run_id tase_69_head \
  --weight_path ../outputs/tmtrack_baseline/baseline/checkpoint/epoch_09/model.bin \
  --device_ids 0 \
  --disable_wandb
```

The TASE checkpoint used to initialize the final model is:

```text
../outputs/tmtrack_tase/tase_69_head/checkpoint/epoch_07/model.bin
```

### Step 3: Train MTF With Frozen TASE

Train MTF and the prediction head for 6 epochs from the final TASE checkpoint. TASE, the backbone, and inherited LoRA parameters are frozen by the configuration.

```bash
bash run.sh MMLoRAT dinov2 \
  --mixin_config tase_69_d16_frozen_nmtf_369_h64_head \
  --mixin_config num_epochs_6 \
  --output_dir ../outputs/tmtrack_final \
  --run_id tmtrack_tase_mtf \
  --weight_path ../outputs/tmtrack_tase/tase_69_head/checkpoint/epoch_07/model.bin \
  --device_ids 0 \
  --disable_wandb
```

The final TMTrack checkpoint is:

```text
../outputs/tmtrack_final/tmtrack_tase_mtf/checkpoint/epoch_05/model.bin
```

Training logs are saved to:

```text
<output_dir>/<run_id>/train_stdout.log
```

## Evaluation

Use the final TMTrack checkpoint for evaluation:

```text
../outputs/tmtrack_final/tmtrack_tase_mtf/checkpoint/epoch_05/model.bin
```

Evaluate on LasHeR:

```bash
bash run.sh MMLoRAT dinov2 \
  --mixin_config evaluation \
  --mixin_config tase_69_d16_frozen_nmtf_369_h64_head \
  --output_dir ../outputs/tmtrack_eval \
  --run_id tmtrack_lasher \
  --weight_path ../outputs/tmtrack_final/tmtrack_tase_mtf/checkpoint/epoch_05/model.bin \
  --device_ids 0 \
  --disable_wandb
```

Evaluate on RGBT234:

```bash
bash run.sh MMLoRAT dinov2 \
  --mixin_config evaluation \
  --mixin_config test_rgbt234 \
  --mixin_config tase_69_d16_frozen_nmtf_369_h64_head \
  --output_dir ../outputs/tmtrack_eval \
  --run_id tmtrack_rgbt234 \
  --weight_path ../outputs/tmtrack_final/tmtrack_tase_mtf/checkpoint/epoch_05/model.bin \
  --device_ids 0 \
  --disable_wandb
```

Evaluate on RGBT210:

```bash
bash run.sh MMLoRAT dinov2 \
  --mixin_config evaluation \
  --mixin_config test_rgbt210 \
  --mixin_config tase_69_d16_frozen_nmtf_369_h64_head \
  --output_dir ../outputs/tmtrack_eval \
  --run_id tmtrack_rgbt210 \
  --weight_path ../outputs/tmtrack_final/tmtrack_tase_mtf/checkpoint/epoch_05/model.bin \
  --device_ids 0 \
  --disable_wandb
```

Evaluate on GTOT:

```bash
bash run.sh MMLoRAT dinov2 \
  --mixin_config evaluation \
  --mixin_config test_gtot \
  --mixin_config tase_69_d16_frozen_nmtf_369_h64_head \
  --output_dir ../outputs/tmtrack_eval \
  --run_id tmtrack_gtot \
  --weight_path ../outputs/tmtrack_final/tmtrack_tase_mtf/checkpoint/epoch_05/model.bin \
  --device_ids 0 \
  --disable_wandb
```

Evaluate on all configured RGB-T test sets:

```bash
bash run.sh MMLoRAT dinov2 \
  --mixin_config evaluation \
  --mixin_config test_full \
  --mixin_config tase_69_d16_frozen_nmtf_369_h64_head \
  --output_dir ../outputs/tmtrack_eval \
  --run_id tmtrack_full \
  --weight_path ../outputs/tmtrack_final/tmtrack_tase_mtf/checkpoint/epoch_05/model.bin \
  --device_ids 0 \
  --disable_wandb
```

Tracking results are saved under:

```text
<output_dir>/<run_id>/eval/epoch_0/
```

## Standalone Evaluation

After inference, the saved tracking results can be evaluated separately:

```bash
python evaluation.py lasher --tracker_names TMTrack --result_paths /path/to/tracking/results
python evaluation.py rgbt234 --tracker_names TMTrack --result_paths /path/to/tracking/results
python evaluation.py rgbt210 --tracker_names TMTrack --result_paths /path/to/tracking/results
python evaluation.py gtot --tracker_names TMTrack --result_paths /path/to/tracking/results
```
