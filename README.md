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

## Training

```bash
bash train.sh
```

## Evaluation

```bash
bash test.sh
```
