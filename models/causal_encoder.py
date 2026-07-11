""""""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple

class GradientReversalFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, alpha):
        ctx.alpha = alpha
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        output = grad_output.neg() * ctx.alpha
        return output, None

class GradientReversalLayer(nn.Module):
    def __init__(self, alpha=1.0):
        super().__init__()
        self.alpha = alpha

    def forward(self, x):
        return GradientReversalFunction.apply(x, self.alpha)

class StructureBranch(nn.Module):
    """"""
    def __init__(self, in_channels: int = 256, hidden_channels: int = 128):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(in_channels, hidden_channels, 3, padding=1, bias=False),
            nn.GroupNorm(8, hidden_channels),
            nn.GELU(),
            nn.Conv2d(hidden_channels, hidden_channels, 3, padding=1, bias=False),
            nn.GroupNorm(8, hidden_channels),
            nn.GELU(),
            nn.Conv2d(hidden_channels, in_channels, 1, bias=False),
        )
        self.gate = nn.Conv2d(in_channels, in_channels, 1)
        nn.init.constant_(self.gate.weight, 0.01)
        nn.init.constant_(self.gate.bias, 0.0)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """"""
        s = self.encoder(x)
        return x + self.gate(s)

class EnvironmentBranch(nn.Module):
    """"""
    def __init__(self, in_channels: int = 256, hidden_channels: int = 64):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.AdaptiveAvgPool2d(8),
            nn.Conv2d(in_channels, hidden_channels, 1, bias=False),
            nn.GroupNorm(4, hidden_channels),
            nn.GELU(),
            nn.Conv2d(hidden_channels, hidden_channels, 3, padding=1, bias=False),
            nn.GroupNorm(4, hidden_channels),
            nn.GELU(),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(hidden_channels, hidden_channels)
        # Domain Classifier (4 domains: CHASE, DRIVE, RECOVERY, STARE)
        self.domain_classifier = nn.Linear(hidden_channels, 4)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """"""
        e = self.encoder(x)
        e = self.pool(e).flatten(1)
        e = self.fc(e)
        domain_logits = self.domain_classifier(e)
        return e, domain_logits

class CausalSpectralEncoder(nn.Module):
    """"""
    def __init__(self, in_channels: int = 256,
                 structure_hidden: int = 128,
                 environment_hidden: int = 64):
        super().__init__()
        self.structure_branch = StructureBranch(in_channels, structure_hidden)
        self.environment_branch = EnvironmentBranch(in_channels, environment_hidden)
        self.env_dim = environment_hidden
    
    def forward(self, x: torch.Tensor):
        """"""
        s = self.structure_branch(x)
        
        e, domain_logits = self.environment_branch(x.detach())
        
        return s, e, domain_logits
    
    def get_structure_for_prompt(self, x: torch.Tensor) -> torch.Tensor:
        """"""
        return self.structure_branch(x)

class MINEEstimator(nn.Module):
    """"""
    def __init__(self, s_dim: int = 256, e_dim: int = 64, hidden_dim: int = 128):
        super().__init__()
        self.statistics_net = nn.Sequential(
            nn.Linear(s_dim + e_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, 1),
        )
        self.grl = GradientReversalLayer(alpha=1.0)
        self.register_buffer('running_mean', torch.zeros(1))
        self.ema_decay = 0.99
    
    def forward(self, s: torch.Tensor, e: torch.Tensor) -> torch.Tensor:
        """"""
        if s.dim() == 4:
            s_vec = F.adaptive_avg_pool2d(s, 1).flatten(1)  # [B, C]
        else:
            s_vec = s
        
        B = s_vec.shape[0]
        
        joint = torch.cat([s_vec, e], dim=1)  # [B, s_dim + e_dim]
        t_joint = self.statistics_net(joint)   # [B, 1]
        
        perm = torch.randperm(B, device=s_vec.device)
        s_shuffled = s_vec[perm]
        marginal = torch.cat([s_shuffled, e], dim=1)
        
        joint = self.grl(joint)
        marginal = self.grl(marginal)
        
        t_joint = self.statistics_net(joint)   # [B, 1]
        t_marginal = self.statistics_net(marginal)
        
        # I(S;E) ≥ E[T(s,e)] - log(E[exp(T(s',e))])
        mean_joint = t_joint.mean()
        
        log_mean_exp_marginal = torch.logsumexp(t_marginal, dim=0) - torch.log(
            torch.tensor(B, dtype=torch.float32, device=s_vec.device)
        )
        
        if self.training:
            with torch.no_grad():
                self.running_mean = (
                    self.ema_decay * self.running_mean +
                    (1 - self.ema_decay) * log_mean_exp_marginal
                )
        
        mi_estimate = mean_joint - log_mean_exp_marginal.squeeze()
        
        return mi_estimate

# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
if __name__ == '__main__':
    print("=" * 60)
    print("Causal-Spectral Encoder + MINE ")
    print("=" * 60)

    B, C, H, W = 4, 256, 64, 64
    x = torch.randn(B, C, H, W)

    encoder = CausalSpectralEncoder(in_channels=C)
    s, e = encoder(x)
    print(f"  ✓ Structure: {s.shape}")
    print(f"  ✓ Environment: {e.shape}")
    assert s.shape == x.shape
    assert e.shape[0] == B

    mine = MINEEstimator(s_dim=C, e_dim=encoder.env_dim)
    mi = mine(s, e)
    print(f"  ✓ MI estimate: {mi.item():.4f}")

    mi.backward()
    has_grad_s = encoder.structure_branch.encoder[0].weight.grad is not None
    has_grad_e = encoder.environment_branch.encoder[1].weight.grad is not None
    print(f"  ✓ Structure branch has grad: {has_grad_s}")
    print(f"  ✓ Environment branch has grad: {has_grad_e}")

    total_params = sum(p.numel() for p in encoder.parameters()) + \
                   sum(p.numel() for p in mine.parameters())
    print(f"  ✓ Total new params: {total_params:,} "
          f"({total_params/1e6:.2f}M)")

    print("\n✅ ！")
    print("=" * 60)
