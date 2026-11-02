import torch
from torch import nn
from torch.cuda.amp import autocast


class MultiModalTensorRingFusion(nn.Module):
    """Token-wise RGB-T fusion using a compact tensor-ring contraction."""

    def __init__(self, dim, rank=4, ranks=None, inter_dim=8, gate_init=0.05, dropout=0.0,
                 mode_gate=False, mode_gate_init=0.0, mode_gate_max_delta=0.5,
                 modality_scale=False, modality_scale_init=0.0, modality_scale_max_delta=0.5,
                 nonlinear=False, nonlinear_hidden_dim=64, nonlinear_dropout=0.0,
                 nonlinear_init_zero=True):
        super().__init__()
        self.dim = dim
        self.inter_dim = int(inter_dim)
        self.fused_dim = self.inter_dim * self.inter_dim
        if ranks:
            if len(ranks) != 4:
                raise ValueError(f"MTF ranks must contain four values [r0, r1, r2, r3], got {ranks}")
            self.ranks = tuple(int(r) for r in ranks)
        else:
            self.ranks = (int(rank), int(rank), int(rank), int(rank))
        r0, r1, r2, r3 = self.ranks

        self.rgb_norm = nn.LayerNorm(dim)
        self.tir_norm = nn.LayerNorm(dim)
        self.g1 = nn.Parameter(torch.empty(r0, dim, r1))
        self.g2 = nn.Parameter(torch.empty(r1, dim, r2))
        self.g3 = nn.Parameter(torch.empty(r2, inter_dim, r3))
        self.g4 = nn.Parameter(torch.empty(r3, inter_dim, r0))
        self.out_proj = nn.Linear(self.fused_dim, dim)
        self.out_norm = nn.LayerNorm(dim)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.gamma = nn.Parameter(torch.tensor(float(gate_init)))
        self.nonlinear = bool(nonlinear)
        self.nonlinear_init_zero = bool(nonlinear_init_zero)
        if self.nonlinear:
            hidden_dim = int(nonlinear_hidden_dim)
            self.nonlinear_mlp = nn.Sequential(
                nn.Linear(self.fused_dim, hidden_dim),
                nn.GELU(),
                nn.Dropout(float(nonlinear_dropout)) if nonlinear_dropout > 0 else nn.Identity(),
                nn.Linear(hidden_dim, self.fused_dim),
            )
        else:
            self.nonlinear_mlp = None
        self.mode_gate = bool(mode_gate)
        self.mode_gate_max_delta = float(mode_gate_max_delta)
        if self.mode_gate:
            self.mode_gate_logit = nn.Parameter(torch.full((inter_dim, inter_dim), float(mode_gate_init)))
        else:
            self.register_buffer('mode_gate_logit', torch.empty(0), persistent=False)
        self.modality_scale = bool(modality_scale)
        self.modality_scale_max_delta = float(modality_scale_max_delta)
        if self.modality_scale:
            self.rgb_scale_logit = nn.Parameter(torch.tensor(float(modality_scale_init)))
            self.tir_scale_logit = nn.Parameter(torch.tensor(float(modality_scale_init)))
        else:
            self.register_buffer('rgb_scale_logit', torch.tensor(float(modality_scale_init)), persistent=False)
            self.register_buffer('tir_scale_logit', torch.tensor(float(modality_scale_init)), persistent=False)

        self.last_mode_gate_mean = None
        self.last_mode_gate_std = None
        self.last_rgb_scale = None
        self.last_tir_scale = None
        self.last_nonlinear_ratio = None

        self.reset_parameters()

    def reset_parameters(self):
        nn.init.normal_(self.g1, std=0.02)
        nn.init.normal_(self.g2, std=0.02)
        nn.init.normal_(self.g3, std=0.02)
        nn.init.normal_(self.g4, std=0.02)
        nn.init.xavier_uniform_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)
        if self.nonlinear_mlp is not None:
            nn.init.xavier_uniform_(self.nonlinear_mlp[0].weight)
            nn.init.zeros_(self.nonlinear_mlp[0].bias)
            if self.nonlinear_init_zero:
                nn.init.zeros_(self.nonlinear_mlp[-1].weight)
            else:
                nn.init.xavier_uniform_(self.nonlinear_mlp[-1].weight)
            nn.init.zeros_(self.nonlinear_mlp[-1].bias)

    def _clear_metrics(self):
        self.last_mode_gate_mean = None
        self.last_mode_gate_std = None
        self.last_rgb_scale = None
        self.last_tir_scale = None
        self.last_nonlinear_ratio = None

    def _interaction_mode_gate(self):
        gate = 1.0 + self.mode_gate_max_delta * torch.tanh(self.mode_gate_logit.float())
        self.last_mode_gate_mean = gate.detach().mean()
        self.last_mode_gate_std = gate.detach().std(unbiased=False)
        return gate

    def _branch_scales(self):
        if self.modality_scale:
            rgb_scale = 1.0 + self.modality_scale_max_delta * torch.tanh(self.rgb_scale_logit.float())
            tir_scale = 1.0 + self.modality_scale_max_delta * torch.tanh(self.tir_scale_logit.float())
        else:
            rgb_scale = self.rgb_scale_logit.new_tensor(1.0)
            tir_scale = self.tir_scale_logit.new_tensor(1.0)
        self.last_rgb_scale = rgb_scale.detach()
        self.last_tir_scale = tir_scale.detach()
        return rgb_scale, tir_scale

    def residual(self, rgb_tokens, tir_tokens):
        if rgb_tokens.shape != tir_tokens.shape:
            raise ValueError(f"RGB/TIR token shapes must match, got {rgb_tokens.shape} and {tir_tokens.shape}")

        self._clear_metrics()
        output_dtype = rgb_tokens.dtype
        with autocast(enabled=False):
            rgb = self.rgb_norm(rgb_tokens.float())
            tir = self.tir_norm(tir_tokens.float())

            rgb_ring = torch.einsum("bnd,adi->bnai", rgb, self.g1)
            tir_ring = torch.einsum("bnd,idj->bnij", tir, self.g2)
            joint = torch.einsum("bnai,bnij->bnaj", rgb_ring, tir_ring)

            inter = torch.einsum("bnaj,jmk->bnamk", joint, self.g3)
            fused_ring = torch.einsum("bnamk,kpa->bnmp", inter, self.g4)
            if self.mode_gate:
                fused_ring = fused_ring * self._interaction_mode_gate().view(1, 1, self.inter_dim, self.inter_dim)

            mtf_out = fused_ring.flatten(-2)
            if self.nonlinear_mlp is not None:
                nonlinear_delta = self.nonlinear_mlp(mtf_out)
                delta_norm = nonlinear_delta.detach().float().norm(dim=-1).mean()
                base_norm = mtf_out.detach().float().norm(dim=-1).mean().clamp_min(1e-6)
                self.last_nonlinear_ratio = delta_norm / base_norm
                mtf_out = mtf_out + nonlinear_delta
            mtf_out = self.out_proj(mtf_out)
            mtf_out = self.out_norm(mtf_out)
            mtf_out = self.dropout(mtf_out)
            mtf_out = self.gamma.float() * mtf_out

        return mtf_out.to(dtype=output_dtype)

    def residual_pair(self, rgb_tokens, tir_tokens):
        interaction = self.residual(rgb_tokens, tir_tokens)
        rgb_scale, tir_scale = self._branch_scales()
        return (
            (rgb_scale.to(dtype=interaction.dtype, device=interaction.device) * interaction),
            (tir_scale.to(dtype=interaction.dtype, device=interaction.device) * interaction),
        )

    def forward(self, rgb_tokens, tir_tokens):
        return rgb_tokens + tir_tokens + self.residual(rgb_tokens, tir_tokens)
