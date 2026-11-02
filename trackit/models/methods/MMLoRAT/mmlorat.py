# Add support for RGB-T dataset

from collections import OrderedDict
from typing import Any, Mapping, Tuple

import torch
import torch.nn as nn
from timm.models.layers import trunc_normal_

from trackit.models.backbone.dinov2 import DinoVisionTransformer, interpolate_pos_encoding

from .modules.head.mlp import MlpAnchorFreeHead
from .modules.lora.apply import apply_lora, find_all_frozen_nn_linear_names
from .modules.mtf import MultiModalTensorRingFusion
from .modules.patch_embed import PatchEmbedNoSizeCheck
from .modules.tase import TemplateGuidedAdaptiveSubspaceEnhancement


class MMLoRAT_DINOv2(nn.Module):
    def __init__(self, vit: DinoVisionTransformer,
                 template_feat_size: Tuple[int, int],
                 search_region_feat_size: Tuple[int, int],
                 lora_r: int, lora_alpha: float, lora_dropout: float, use_rslora: bool = False,
                 enable_online_template: bool = True,
                 mtf_config: dict = None,
                 tase_config: dict = None,
                 attention_visualization_config: dict = None,
                 feature_distribution_config: dict = None):
        super().__init__()
        assert template_feat_size[0] <= search_region_feat_size[0] and template_feat_size[1] <= search_region_feat_size[1]
        self.z_size = template_feat_size
        self.d_size = template_feat_size
        self.x_size = search_region_feat_size

        self.patch_embed = PatchEmbedNoSizeCheck.build(vit.patch_embed)
        self.blocks = vit.blocks
        self.norm = vit.norm
        self.embed_dim = vit.embed_dim

        self.pos_embed = nn.Parameter(torch.empty(1, self.x_size[0] * self.x_size[1], self.embed_dim))
        self.pos_embed.data.copy_(interpolate_pos_encoding(
            vit.pos_embed.data[:, 1:, :],
            self.x_size,
            vit.patch_embed.patches_resolution,
            num_prefix_tokens=0,
            interpolate_offset=0,
        ))

        self.lora_alpha = lora_alpha
        self.use_rslora = use_rslora

        self.enable_online_template = enable_online_template
        self.mtf_loc = set()
        self.mtf_layers = nn.ModuleDict()
        self.mtf_head = None
        self.mtf_train_only = False
        self.mtf_train_head = False
        self.mtf_trainable = True
        self.tase_loc = set()
        self.tase_layers = nn.ModuleDict()
        self.tase_train_only = False
        self.tase_train_head = False
        self.tase_trainable = True
        self.attention_visualization_config = attention_visualization_config or {}
        self.export_last_attention = self.attention_visualization_config.get('enable', False)
        self.last_attention_map = None
        self.feature_distribution_config = feature_distribution_config or {}
        self.export_feature_distribution = self.feature_distribution_config.get('enable', False)
        self.feature_distribution_template_features = None
        self.feature_distribution_search_features = None
        self.feature_distribution_template_mask = None

        for param in self.parameters():
            param.requires_grad = False

        self._init_token_type_embed()
        self._init_mtf(mtf_config)
        self._init_tase(tase_config)

        for _, block in enumerate(self.blocks):
            linear_names = find_all_frozen_nn_linear_names(block)
            apply_lora(block, linear_names, lora_r, lora_alpha, lora_dropout, use_rslora)

        self.head = MlpAnchorFreeHead(self.embed_dim, self.x_size)
        self._freeze_selected_trainables_if_needed()

    def forward(self, z: torch.Tensor, x: torch.Tensor, z_feat_mask: torch.Tensor,
                d: torch.Tensor = None, d_feat_mask: torch.Tensor = None):
        self.last_attention_map = None
        self.feature_distribution_template_features = None
        self.feature_distribution_search_features = None
        self.feature_distribution_template_mask = z_feat_mask.flatten(1) if self.export_feature_distribution else None
        z_feat_v, z_feat_i = self._z_feat(z, z_feat_mask)
        x_feat_v, x_feat_i = self._x_feat(x)

        if self.enable_online_template:
            d_feat_v, d_feat_i = self._d_feat(d, d_feat_mask)
            head_output = self._fusion(z_feat_v, x_feat_v, z_feat_i, x_feat_i, d_feat_v, d_feat_i)
        else:
            head_output = self._fusion(z_feat_v, x_feat_v, z_feat_i, x_feat_i)

        outputs = head_output if isinstance(head_output, dict) else self.head(head_output)
        outputs = self._attach_feature_distribution_debug(outputs)
        return self._attach_last_attention_debug(outputs)

    def _z_feat(self, z: torch.Tensor, z_feat_mask: torch.Tensor):
        z_v = self.patch_embed(z[:, :3])
        z_i = self.patch_embed(z[:, 3:])

        z_w, z_h = self.z_size
        z_pos = self.pos_embed.view(1, self.x_size[1], self.x_size[0], self.embed_dim)[:, :z_h, :z_w, :]
        z_pos = z_pos.reshape(1, z_h * z_w, self.embed_dim)
        z_v = z_v + z_pos
        z_i = z_i + z_pos

        z_v = z_v + self.token_type_embed_v[:2][z_feat_mask.flatten(1)]
        z_i = z_i + self.token_type_embed_i[:2][z_feat_mask.flatten(1)]
        return z_v, z_i

    def _d_feat(self, d: torch.Tensor, d_feat_mask: torch.Tensor):
        d_v = self.patch_embed(d[:, :3])
        d_i = self.patch_embed(d[:, 3:])

        d_w, d_h = self.d_size
        d_pos = self.pos_embed.view(1, self.x_size[1], self.x_size[0], self.embed_dim)[:, :d_h, :d_w, :]
        d_pos = d_pos.reshape(1, d_h * d_w, self.embed_dim)
        d_v = d_v + d_pos
        d_i = d_i + d_pos

        d_v = d_v + self.token_type_embed_v[2:4][d_feat_mask.flatten(1)]
        d_i = d_i + self.token_type_embed_i[2:4][d_feat_mask.flatten(1)]
        return d_v, d_i

    def _x_feat(self, x: torch.Tensor):
        x_v = self.patch_embed(x[:, :3])
        x_i = self.patch_embed(x[:, 3:])

        x_v = x_v + self.pos_embed
        x_i = x_i + self.pos_embed

        if self.enable_online_template:
            x_v = x_v + self.token_type_embed_v[4].view(1, 1, self.embed_dim)
            x_i = x_i + self.token_type_embed_i[4].view(1, 1, self.embed_dim)
        else:
            x_v = x_v + self.token_type_embed_v[2].view(1, 1, self.embed_dim)
            x_i = x_i + self.token_type_embed_i[2].view(1, 1, self.embed_dim)

        return x_v, x_i

    def _fusion(self, z_feat_v: torch.Tensor, x_feat_v: torch.Tensor, z_feat_i: torch.Tensor, x_feat_i: torch.Tensor,
                d_feat_v: torch.Tensor = None, d_feat_i: torch.Tensor = None):
        if self.enable_online_template:
            fusion_feat = torch.cat((z_feat_v, x_feat_v, z_feat_i, x_feat_i, d_feat_v, d_feat_i), dim=1)
        else:
            fusion_feat = torch.cat((z_feat_v, x_feat_v, z_feat_i, x_feat_i), dim=1)

        for i in range(len(self.blocks)):
            layer_id = i + 1
            if self.export_last_attention and i == len(self.blocks) - 1:
                self.last_attention_map = self._extract_last_search_attention_map(
                    self.blocks[i],
                    fusion_feat,
                    z_feat_v.shape[1],
                    x_feat_v.shape[1],
                )
            fusion_feat = self.blocks[i](fusion_feat)
            if layer_id in self.tase_loc:
                fusion_feat = self._apply_tase_layer(
                    fusion_feat,
                    z_feat_v.shape[1],
                    x_feat_v.shape[1],
                    d_feat_v.shape[1] if d_feat_v is not None else 0,
                    self.tase_layers[str(layer_id)],
                )
            if layer_id in self.mtf_loc:
                fusion_feat = self._apply_mtf_layer(
                    fusion_feat,
                    z_feat_v.shape[1],
                    x_feat_v.shape[1],
                    d_feat_v.shape[1] if d_feat_v is not None else 0,
                    self.mtf_layers[str(layer_id)],
                )

        fusion_feat = self.norm(fusion_feat)
        z_len = z_feat_v.shape[1]
        x_len = x_feat_v.shape[1]
        z_feat_v = fusion_feat[:, :z_len, :]
        z_feat_i = fusion_feat[:, z_len + x_len:2 * z_len + x_len, :]
        x_feat_v = fusion_feat[:, z_len:z_len + x_len, :]
        x_feat_i = fusion_feat[:, 2 * z_len + x_len:2 * (z_len + x_len), :]
        if self.export_feature_distribution:
            self.feature_distribution_template_features = self._select_feature_distribution_tokens(z_feat_v, z_feat_i)
            self.feature_distribution_search_features = self._select_feature_distribution_tokens(x_feat_v, x_feat_i)

        if self.mtf_head is not None:
            return self.mtf_head(x_feat_v, x_feat_i)
        return x_feat_i

    def _attach_last_attention_debug(self, outputs):
        if self.export_last_attention and self.last_attention_map is not None:
            outputs = dict(outputs)
            outputs['last_attention_map'] = self.last_attention_map
        return outputs

    def _attach_feature_distribution_debug(self, outputs):
        if self.export_feature_distribution and self.feature_distribution_search_features is not None:
            outputs = dict(outputs)
            outputs['feature_distribution_template_features'] = self.feature_distribution_template_features
            outputs['feature_distribution_search_features'] = self.feature_distribution_search_features
            outputs['feature_distribution_template_mask'] = self.feature_distribution_template_mask
        return outputs

    def _select_feature_distribution_tokens(self, x_feat_v: torch.Tensor, x_feat_i: torch.Tensor):
        modality = self.feature_distribution_config.get('modality', 'mean')
        if modality == 'visible':
            return x_feat_v
        if modality == 'infrared':
            return x_feat_i
        return 0.5 * (x_feat_v + x_feat_i)

    @torch.no_grad()
    def _extract_last_search_attention_map(self, block: nn.Module, fusion_feat: torch.Tensor,
                                           z_len: int, x_len: int):
        attn_module = getattr(block, 'attn', None)
        if attn_module is None or not hasattr(attn_module, 'qkv') or not hasattr(attn_module, 'num_heads'):
            return None

        tokens = block.norm1(fusion_feat)
        batch_size, token_count, channels = tokens.shape
        num_heads = attn_module.num_heads
        qkv = attn_module.qkv(tokens).reshape(
            batch_size, token_count, 3, num_heads, channels // num_heads)
        q = qkv[:, :, 0].permute(0, 2, 1, 3).float()
        k = qkv[:, :, 1].permute(0, 2, 1, 3).float()
        attn = (q * attn_module.scale) @ k.transpose(-2, -1)
        attn = attn.softmax(dim=-1)

        visible_start = z_len
        visible_end = visible_start + x_len
        infrared_start = 2 * z_len + x_len
        infrared_end = infrared_start + x_len
        if infrared_end > token_count:
            return None

        visible_map = attn[:, :, visible_start:visible_end, visible_start:visible_end].mean(dim=(1, 2))
        infrared_map = attn[:, :, infrared_start:infrared_end, infrared_start:infrared_end].mean(dim=(1, 2))
        modality = self.attention_visualization_config.get('modality', 'mean')
        if modality == 'visible':
            search_map = visible_map
        elif modality == 'infrared':
            search_map = infrared_map
        else:
            search_map = 0.5 * (visible_map + infrared_map)

        x_w, x_h = self.x_size
        if x_w * x_h != x_len:
            side = int(x_len ** 0.5)
            x_w = x_h = side
        return search_map.reshape(batch_size, x_h, x_w)

    def state_dict(self, **kwargs):
        state_dict = super().state_dict(**kwargs)
        prefix = kwargs.get('prefix', '')
        for key in list(state_dict.keys()):
            if not self._should_keep_state_dict_entry(key[len(prefix):]):
                state_dict.pop(key)
        if self.lora_alpha != 1.:
            state_dict[prefix + 'lora_alpha'] = torch.as_tensor(self.lora_alpha)
            state_dict[prefix + 'use_rslora'] = torch.as_tensor(self.use_rslora)
        return state_dict

    def load_state_dict(self, state_dict: Mapping[str, Any], **kwargs):
        if 'lora_alpha' in state_dict:
            state_dict = OrderedDict(**state_dict)
            self.lora_alpha = state_dict['lora_alpha'].item()
            self.use_rslora = state_dict['use_rslora'].item()
            del state_dict['lora_alpha']
            del state_dict['use_rslora']
        return super().load_state_dict(state_dict, **kwargs)

    def _init_token_type_embed(self):
        if self.enable_online_template:
            self.token_type_embed_v = nn.Parameter(torch.zeros(5, self.embed_dim))
            self.token_type_embed_i = nn.Parameter(torch.zeros(5, self.embed_dim))
            trunc_normal_(self.token_type_embed_v, std=.02)
            trunc_normal_(self.token_type_embed_i, std=.02)
        else:
            self.token_type_embed_v = nn.Parameter(torch.zeros(3, self.embed_dim))
            self.token_type_embed_i = nn.Parameter(torch.zeros(3, self.embed_dim))
            trunc_normal_(self.token_type_embed_v, std=.02)
            trunc_normal_(self.token_type_embed_i, std=.02)

    def _init_mtf(self, mtf_config: dict):
        if mtf_config is None or not mtf_config.get('enable', False):
            return
        self.mtf_train_only = mtf_config.get('train_only', False)
        self.mtf_train_head = mtf_config.get('train_head', False)
        self.mtf_trainable = mtf_config.get('trainable', True)
        loc = mtf_config.get('loc', [])
        self.mtf_loc = set(int(layer_id) for layer_id in loc)
        for layer_id in sorted(self.mtf_loc):
            self.mtf_layers[str(layer_id)] = self._build_mtf_module(mtf_config)
        if mtf_config.get('head_fusion', False):
            self.mtf_head = self._build_mtf_module(mtf_config)

    def _init_tase(self, tase_config: dict):
        if tase_config is None or not tase_config.get('enable', False):
            return
        self.tase_train_only = tase_config.get('train_only', False)
        self.tase_train_head = tase_config.get('train_head', False)
        self.tase_trainable = tase_config.get('trainable', True)
        loc = tase_config.get('loc', [])
        self.tase_loc = set(int(layer_id) for layer_id in loc)
        for layer_id in sorted(self.tase_loc):
            self.tase_layers[str(layer_id)] = self._build_tase_module(tase_config)

    def _build_mtf_module(self, mtf_config: dict):
        mtf_type = mtf_config.get('type', 'tensor_ring')
        if mtf_type not in ('tensor_ring', 'mtf', 'nmtf'):
            raise ValueError(f"Unknown MTF fusion type: {mtf_type}")
        return MultiModalTensorRingFusion(
            dim=self.embed_dim,
            rank=mtf_config.get('rank', 4),
            ranks=mtf_config.get('ranks'),
            inter_dim=mtf_config.get('inter_dim', 8),
            gate_init=mtf_config.get('gate_init', 0.05),
            dropout=mtf_config.get('dropout', 0.0),
            mode_gate=mtf_config.get('mode_gate', False),
            mode_gate_init=mtf_config.get('mode_gate_init', 0.0),
            mode_gate_max_delta=mtf_config.get('mode_gate_max_delta', 0.5),
            modality_scale=mtf_config.get('modality_scale', False),
            modality_scale_init=mtf_config.get('modality_scale_init', 0.0),
            modality_scale_max_delta=mtf_config.get('modality_scale_max_delta', 0.5),
            nonlinear=mtf_config.get('nonlinear', False),
            nonlinear_hidden_dim=mtf_config.get('nonlinear_hidden_dim', 64),
            nonlinear_dropout=mtf_config.get('nonlinear_dropout', 0.0),
            nonlinear_init_zero=mtf_config.get('nonlinear_init_zero', True),
        )

    def _build_tase_module(self, tase_config: dict):
        return TemplateGuidedAdaptiveSubspaceEnhancement(
            dim=self.embed_dim,
            subspace_dim=tase_config.get('subspace_dim', 8),
            gamma_init=tase_config.get('gamma_init', 0.0),
            lambda_pos_init=tase_config.get('lambda_pos_init', 0.0),
            lambda_neg_init=tase_config.get('lambda_neg_init', 0.0),
            base_pos=tase_config.get('base_pos', 1.0),
            eps=tase_config.get('eps', 1e-4),
            dropout=tase_config.get('dropout', 0.0),
            input_norm=tase_config.get('input_norm', False),
            nonlinear=tase_config.get('nonlinear', False),
            nonlinear_hidden_dim=tase_config.get('nonlinear_hidden_dim', 64),
            nonlinear_dropout=tase_config.get('nonlinear_dropout', 0.0),
            nonlinear_init_zero=tase_config.get('nonlinear_init_zero', True),
        )

    def _apply_tase_layer(self, fusion_feat: torch.Tensor, z_len: int, x_len: int, d_len: int,
                          tase_layer: TemplateGuidedAdaptiveSubspaceEnhancement):
        if d_len > 0:
            z_v = fusion_feat[:, :z_len, :]
            x_v = fusion_feat[:, z_len:z_len + x_len, :]
            z_i = fusion_feat[:, z_len + x_len:2 * z_len + x_len, :]
            x_i = fusion_feat[:, 2 * z_len + x_len:2 * (z_len + x_len), :]
            d_v = fusion_feat[:, 2 * (z_len + x_len):2 * (z_len + x_len) + d_len, :]
            d_i = fusion_feat[:, 2 * (z_len + x_len) + d_len:2 * (z_len + x_len) + 2 * d_len, :]

            x_v = tase_layer(x_v, torch.cat((z_v, d_v), dim=1))
            x_i = tase_layer(x_i, torch.cat((z_i, d_i), dim=1))

            return torch.cat((z_v, x_v, z_i, x_i, d_v, d_i), dim=1)

        z_v = fusion_feat[:, :z_len, :]
        x_v = fusion_feat[:, z_len:z_len + x_len, :]
        z_i = fusion_feat[:, z_len + x_len:2 * z_len + x_len, :]
        x_i = fusion_feat[:, 2 * z_len + x_len:2 * (z_len + x_len), :]

        x_v = tase_layer(x_v, z_v)
        x_i = tase_layer(x_i, z_i)

        return torch.cat((z_v, x_v, z_i, x_i), dim=1)

    def _apply_mtf_layer(self, fusion_feat: torch.Tensor, z_len: int, x_len: int, d_len: int,
                         mtf_layer: MultiModalTensorRingFusion):
        if d_len > 0:
            z_v = fusion_feat[:, :z_len, :]
            x_v = fusion_feat[:, z_len:z_len + x_len, :]
            z_i = fusion_feat[:, z_len + x_len:2 * z_len + x_len, :]
            x_i = fusion_feat[:, 2 * z_len + x_len:2 * (z_len + x_len), :]
            d_v = fusion_feat[:, 2 * (z_len + x_len):2 * (z_len + x_len) + d_len, :]
            d_i = fusion_feat[:, 2 * (z_len + x_len) + d_len:2 * (z_len + x_len) + 2 * d_len, :]

            visible_tokens = torch.cat((z_v, x_v, d_v), dim=1)
            infrared_tokens = torch.cat((z_i, x_i, d_i), dim=1)
            visible_update, infrared_update = mtf_layer.residual_pair(visible_tokens, infrared_tokens)

            visible_tokens = visible_tokens + visible_update
            infrared_tokens = infrared_tokens + infrared_update

            fusion_feat = torch.cat((
                visible_tokens[:, :z_len, :],
                visible_tokens[:, z_len:z_len + x_len, :],
                infrared_tokens[:, :z_len, :],
                infrared_tokens[:, z_len:z_len + x_len, :],
                visible_tokens[:, z_len + x_len:, :],
                infrared_tokens[:, z_len + x_len:, :],
            ), dim=1)
        else:
            z_v = fusion_feat[:, :z_len, :]
            x_v = fusion_feat[:, z_len:z_len + x_len, :]
            z_i = fusion_feat[:, z_len + x_len:2 * z_len + x_len, :]
            x_i = fusion_feat[:, 2 * z_len + x_len:2 * (z_len + x_len), :]

            visible_tokens = torch.cat((z_v, x_v), dim=1)
            infrared_tokens = torch.cat((z_i, x_i), dim=1)
            visible_update, infrared_update = mtf_layer.residual_pair(visible_tokens, infrared_tokens)

            visible_tokens = visible_tokens + visible_update
            infrared_tokens = infrared_tokens + infrared_update

            fusion_feat = torch.cat((
                visible_tokens[:, :z_len, :],
                visible_tokens[:, z_len:, :],
                infrared_tokens[:, :z_len, :],
                infrared_tokens[:, z_len:, :],
            ), dim=1)
        return fusion_feat

    def _freeze_selected_trainables_if_needed(self):
        if not (self.mtf_train_only or self.tase_train_only):
            return
        for name, param in self.named_parameters():
            param.requires_grad = (
                (self.mtf_trainable and name.startswith('mtf_layers.')) or
                (self.mtf_trainable and name.startswith('mtf_head.')) or
                (self.tase_trainable and name.startswith('tase_layers.')) or
                ((self.mtf_train_head or self.tase_train_head) and name.startswith('head.'))
            )

    def _should_keep_state_dict_entry(self, key: str) -> bool:
        parameter = self.get_parameter(key)
        if parameter.requires_grad:
            return True
        return (
            '.lora.' in key or
            key.startswith('token_type_embed_') or
            key.startswith('head.') or
            key.startswith('mtf_layers.') or
            key.startswith('mtf_head.') or
            key.startswith('tase_layers.')
        )
