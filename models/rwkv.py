""""""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional

class RWKVChannelMix(nn.Module):
    """"""
    def __init__(self, dim: int, hidden_dim: Optional[int] = None):
        super().__init__()
        hidden_dim = hidden_dim or dim * 4
        
        self.key = nn.Linear(dim, hidden_dim, bias=False)
        self.value = nn.Linear(hidden_dim, dim, bias=False)
        self.receptance = nn.Linear(dim, dim, bias=False)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [B, N, C] - batch, sequence length, channels
        Returns:
            out: [B, N, C]
        """
        k = self.key(x)
        k = torch.square(torch.relu(k))
        v = self.value(k)
        r = torch.sigmoid(self.receptance(x))
        
        return r * v

class RWKVTimeMix(nn.Module):
    """"""
    def __init__(self, dim: int, num_heads: int = 8):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        
        self.key = nn.Linear(dim, dim, bias=False)
        self.value = nn.Linear(dim, dim, bias=False)
        self.receptance = nn.Linear(dim, dim, bias=False)
        self.output = nn.Linear(dim, dim, bias=False)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """"""
        B, N, C = x.shape
        
        k = self.key(x)      # [B, N, C]
        v = self.value(x)    # [B, N, C]
        r = self.receptance(x)  # [B, N, C]
        
        k_weights = F.softmax(k, dim=1)
        
        context = torch.sum(k_weights * v, dim=1, keepdim=True)  # [B, 1, C]
        
        context = context.expand(-1, N, -1)  # [B, N, C]
        
        r_gate = torch.sigmoid(r)  # [B, N, C]
        out = r_gate * context  # [B, N, C]
        
        out = self.output(out)
        
        return out

class RWKVLayer(nn.Module):
    """"""
    def __init__(
        self,
        dim: int,
        num_heads: int = 8,
        mlp_ratio: float = 4.0,
        drop_path: float = 0.0
    ):
        super().__init__()
        
        self.ln1 = nn.LayerNorm(dim)
        self.time_mix = RWKVTimeMix(dim, num_heads)
        
        self.ln2 = nn.LayerNorm(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.channel_mix = RWKVChannelMix(dim, mlp_hidden_dim)
        
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [B, N, C]
        Returns:
            out: [B, N, C]
        """
        # TimeMix with residual
        x = x + self.drop_path(self.time_mix(self.ln1(x)))
        
        # ChannelMix with residual
        x = x + self.drop_path(self.channel_mix(self.ln2(x)))
        
        return x

class RWKVBlock(nn.Module):
    """"""
    def __init__(
        self,
        dim: int,
        num_layers: int = 2,
        num_heads: int = 8,
        mlp_ratio: float = 4.0,
        drop_path: float = 0.0
    ):
        super().__init__()
        
        self.layers = nn.ModuleList([
            RWKVLayer(
                dim=dim,
                num_heads=num_heads,
                mlp_ratio=mlp_ratio,
                drop_path=drop_path
            )
            for _ in range(num_layers)
        ])
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """"""
        if x.dim() == 4:
            B, C, H, W = x.shape
            x = x.flatten(2).transpose(1, 2)  # [B, H*W, C]
            is_spatial = True
        else:
            is_spatial = False
            B, N, C = x.shape
        
        for layer in self.layers:
            x = layer(x)
        
        if is_spatial:
            x = x.transpose(1, 2).view(B, C, H, W)
        
        return x

class DropPath(nn.Module):
    """Drop paths (Stochastic Depth)"""
    def __init__(self, drop_prob: float = 0.):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        if self.drop_prob == 0. or not self.training:
            return x
        keep_prob = 1 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
        random_tensor.floor_()
        output = x.div(keep_prob) * random_tensor
        return output

if __name__ == '__main__':
    print("=" * 80)
    print("RWKV Module ")
    print("=" * 80)
    
    print("\n【1】RWKVLayer - ")
    B, N, C = 2, 1024, 256
    x_seq = torch.randn(B, N, C)
    rwkv_layer = RWKVLayer(dim=256, num_heads=8)
    out = rwkv_layer(x_seq)
    print(f"✓ Input: {x_seq.shape} → Output: {out.shape}")
    assert out.shape == x_seq.shape
    
    print("\n【2】RWKVBlock - ")
    B, C, H, W = 2, 256, 64, 64
    x_spatial = torch.randn(B, C, H, W)
    rwkv_block = RWKVBlock(dim=256, num_layers=2, num_heads=8)
    out = rwkv_block(x_spatial)
    print(f"✓ Input: {x_spatial.shape} → Output: {out.shape}")
    assert out.shape == x_spatial.shape
    
    print("\n【3】")
    total_params = sum(p.numel() for p in rwkv_block.parameters())
    trainable_params = sum(p.numel() for p in rwkv_block.parameters() if p.requires_grad)
    print(f"  Total params: {total_params:,}")
    print(f"  Trainable params: {trainable_params:,}")
    
    print("\n" + "=" * 80)
    print("✅ ！RWKV")
    print("=" * 80)
    print("\n：")
    print("  from rwkv_module import RWKVBlock")
    print("  rwkv = RWKVBlock(dim=256, num_layers=2)")
    print("  out = rwkv(dense_embeddings)  # [B, C, H, W]")
