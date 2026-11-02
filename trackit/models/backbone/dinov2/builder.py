import torch
import copy
from pathlib import Path


_default_config = {
    'block_chunks': 0,
    'init_values': 1.0e-05,
    'drop_path_uniform': True,
    'img_size': 518
}

_pretrained_specs = {
    'ViT-S/14': (
        'dinov2_vits14_pretrain.pth',
        'https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_pretrain.pth',
    ),
    'ViT-B/14': (
        'dinov2_vitb14_pretrain.pth',
        'https://dl.fbaipublicfiles.com/dinov2/dinov2_vitb14/dinov2_vitb14_pretrain.pth',
    ),
    'ViT-L/14': (
        'dinov2_vitl14_pretrain.pth',
        'https://dl.fbaipublicfiles.com/dinov2/dinov2_vitl14/dinov2_vitl14_pretrain.pth',
    ),
    'ViT-g/14': (
        'dinov2_vitg14_pretrain.pth',
        'https://dl.fbaipublicfiles.com/dinov2/dinov2_vitg14/dinov2_vitg14_pretrain.pth',
    ),
}


def _load_dino_v2_pretrained(model, name: str):
    file_name, _ = _pretrained_specs[name]
    repo_root = Path(__file__).resolve().parents[4]
    local_path = repo_root / 'pretrained_models' / file_name
    if local_path.exists():
        print(f'loading DINOv2 pretrained weight from {local_path}', flush=True)
        state_dict = torch.load(local_path, map_location='cpu')
    else:
        raise FileNotFoundError(
            f'DINOv2 pretrained weight not found at {local_path}. '
            'Put the pretrained file under pretrained_models to avoid network download.'
        )
    model.load_state_dict(state_dict)


def build_dino_v2_backbone(name: str, load_pretrained: bool, **kwargs):
    config = copy.deepcopy(_default_config)
    config.update(kwargs)

    if name == 'ViT-S/14':
        from . import vit_small
        model = vit_small(patch_size=14, **config)
        if load_pretrained:
            _load_dino_v2_pretrained(model, name)
    elif name == 'ViT-B/14':
        from . import vit_base
        model = vit_base(patch_size=14, **config)
        if load_pretrained:
            _load_dino_v2_pretrained(model, name)
    elif name == 'ViT-L/14':
        from . import vit_large
        model = vit_large(patch_size=14, **config)
        if load_pretrained:
            _load_dino_v2_pretrained(model, name)
    elif name == 'ViT-g/14':
        from . import vit_giant2
        model = vit_giant2(patch_size=14, **config)
        if load_pretrained:
            _load_dino_v2_pretrained(model, name)
    else:
        raise NotImplementedError(f'Unknown DINO v2 model name: {name}')
    return model
