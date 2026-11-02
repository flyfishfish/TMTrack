import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.amp import autocast


class TemplateGuidedAdaptiveSubspaceEnhancement(nn.Module):
    def __init__(self, dim: int, subspace_dim: int = 8, gamma_init: float = 0.0,
                 lambda_pos_init: float = 0.0, lambda_neg_init: float = 0.0,
                 base_pos: float = 1.0, eps: float = 1e-4, dropout: float = 0.0,
                 input_norm: bool = False, nonlinear: bool = False,
                 nonlinear_hidden_dim: int = 64, nonlinear_dropout: float = 0.0,
                 nonlinear_init_zero: bool = True):
        super().__init__()
        self.subspace_dim = subspace_dim
        self.base_pos = base_pos
        self.eps = eps
        self.input_norm = bool(input_norm)
        self.nonlinear = bool(nonlinear)
        self.nonlinear_init_zero = bool(nonlinear_init_zero)

        if self.input_norm:
            self.search_norm = nn.LayerNorm(dim)
            self.template_norm = nn.LayerNorm(dim)
        else:
            self.search_norm = None
            self.template_norm = None
        self.proto_proj = nn.Linear(dim, subspace_dim, bias=False)
        self.base_basis = nn.Parameter(torch.empty(subspace_dim, dim))
        self.adaptive_basis = nn.Parameter(torch.empty(subspace_dim, dim))
        self.lambda_pos = nn.Parameter(torch.tensor(float(lambda_pos_init)))
        self.lambda_neg = nn.Parameter(torch.tensor(float(lambda_neg_init)))
        self.gamma = nn.Parameter(torch.tensor(float(gamma_init)))
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        if self.nonlinear:
            hidden_dim = int(nonlinear_hidden_dim)
            self.nonlinear_mlp = nn.Sequential(
                nn.Linear(dim, hidden_dim),
                nn.GELU(),
                nn.Dropout(float(nonlinear_dropout)) if nonlinear_dropout > 0 else nn.Identity(),
                nn.Linear(hidden_dim, dim),
            )
        else:
            self.nonlinear_mlp = None
        self.last_nonlinear_ratio = None

        nn.init.trunc_normal_(self.proto_proj.weight, std=0.02)
        nn.init.trunc_normal_(self.base_basis, std=0.02)
        nn.init.trunc_normal_(self.adaptive_basis, std=0.002)
        if self.nonlinear_mlp is not None:
            nn.init.xavier_uniform_(self.nonlinear_mlp[0].weight)
            nn.init.zeros_(self.nonlinear_mlp[0].bias)
            if self.nonlinear_init_zero:
                nn.init.zeros_(self.nonlinear_mlp[-1].weight)
            else:
                nn.init.xavier_uniform_(self.nonlinear_mlp[-1].weight)
            nn.init.zeros_(self.nonlinear_mlp[-1].bias)

    def forward(self, search_tokens: torch.Tensor, template_tokens: torch.Tensor) -> torch.Tensor:
        residual = self.residual(search_tokens, template_tokens)
        return search_tokens + residual

    def residual(self, search_tokens: torch.Tensor, template_tokens: torch.Tensor) -> torch.Tensor:
        self.last_nonlinear_ratio = None
        output_dtype = search_tokens.dtype
        with autocast(device_type=search_tokens.device.type, enabled=False):
            search = search_tokens.float()
            template = template_tokens.float()
            if self.input_norm:
                search = self.search_norm(search)
                template = self.template_norm(template)

            projection = self._project_to_template_subspace_prepared(search, template)
            residual = search - projection
            positive_scale = self.base_pos + self.lambda_pos.float()
            delta = positive_scale * projection - self.lambda_neg.float() * residual
            if self.nonlinear_mlp is not None:
                nonlinear_delta = self.nonlinear_mlp(delta)
                delta_norm = nonlinear_delta.detach().float().norm(dim=-1).mean()
                base_norm = delta.detach().float().norm(dim=-1).mean().clamp_min(1e-6)
                self.last_nonlinear_ratio = delta_norm / base_norm
                delta = delta + nonlinear_delta
            delta = self.dropout(delta)
            delta = self.gamma.float() * delta
        return delta.to(dtype=output_dtype)

    def _project_to_template_subspace(self, search_tokens: torch.Tensor,
                                      template_tokens: torch.Tensor) -> torch.Tensor:
        with autocast(device_type=search_tokens.device.type, enabled=False):
            search = search_tokens.float()
            template = template_tokens.float()
            if self.input_norm:
                search = self.search_norm(search)
                template = self.template_norm(template)
            return self._project_to_template_subspace_prepared(search, template)

    def _project_to_template_subspace_prepared(self, search: torch.Tensor,
                                               template: torch.Tensor) -> torch.Tensor:
        proto = template.mean(dim=1)
        weight = self.proto_proj.weight.float()
        gate = torch.tanh(F.linear(proto, weight))
        basis = self.base_basis.float().unsqueeze(0) + gate.unsqueeze(-1) * self.adaptive_basis.float().unsqueeze(0)
        basis = F.normalize(basis, dim=-1, eps=self.eps)

        gram = torch.matmul(basis, basis.transpose(-1, -2))
        eye = torch.eye(self.subspace_dim, device=gram.device, dtype=gram.dtype).unsqueeze(0)
        gram = gram + self.eps * eye

        rhs = torch.matmul(search, basis.transpose(-1, -2))
        coeff = torch.linalg.solve(gram, rhs.transpose(1, 2)).transpose(1, 2)
        return torch.matmul(coeff, basis)
