""""""
import torch
import torch.nn as nn
import torch.nn.functional as F

class SimpleWaveletTransform(nn.Module):
    """"""
    def __init__(self, in_channels=256, residual_weight=0.1):
        super().__init__()
        
        self.residual_weight = nn.Parameter(torch.tensor(residual_weight))
        
        self.high_freq_branch = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1, bias=False),
        )
        
        self.low_freq_branch = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1, bias=False),
        )
        
        self.fusion = nn.Sequential(
            nn.Conv2d(in_channels * 2, in_channels, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
        )
        
    def forward(self, x, return_components=False):
        """"""
        high_freq = self.high_freq_branch(x)
        low_freq = self.low_freq_branch(x)
        
        fused = self.fusion(torch.cat([high_freq, low_freq], dim=1))
        
        output = x + self.residual_weight * fused
        
        if return_components:
            return output, high_freq, low_freq
        return output
    
    def get_stats(self):
        """"""
        return {
            'residual_weight': self.residual_weight.item(),
            'num_params': sum(p.numel() for p in self.parameters()),
        }

if __name__ == '__main__':
    wavelet = SimpleWaveletTransform(in_channels=256)
    x = torch.randn(2, 256, 64, 64)
    y = wavelet(x)
    
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {y.shape}")
    print(f"Stats: {wavelet.get_stats()}")
    
    assert x.shape == y.shape, "Shape should not change"
    print("✓ Test passed!")
