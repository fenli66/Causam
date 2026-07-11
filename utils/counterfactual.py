""""""

import torch
import torch.nn as nn
import random

class CounterfactualStyleAugmentation(nn.Module):
    """"""
    def __init__(self, p=0.5, in_channels=256):
        super().__init__()
        self.p = p
        from models.sdm import SimpleWaveletTransform
        self.wavelet = SimpleWaveletTransform(in_channels=in_channels)

    def forward(self, x: torch.Tensor, domain_ids=None) -> torch.Tensor:
        """"""
        high_freq = self.wavelet.high_freq_branch(x)
        low_freq = self.wavelet.low_freq_branch(x)

        if self.training and random.random() <= self.p:
            B = low_freq.size(0)
            if B > 1:
                low_freq_swapped = low_freq.clone()

                if domain_ids is not None:
                    d = domain_ids.cpu().tolist()
                    for i in range(B):
                        candidates = [j for j in range(B) if d[j] != d[i]]
                        if candidates:
                            j = random.choice(candidates)
                        else:
                            j = random.choice([k for k in range(B) if k != i])
                        low_freq_swapped[i] = low_freq[j]
                else:
                    idx = torch.randperm(B, device=low_freq.device)
                    low_freq_swapped = low_freq[idx]

                alpha = torch.rand(B, 1, 1, 1, device=low_freq.device)
                low_freq = alpha * low_freq + (1 - alpha) * low_freq_swapped

        fused = self.wavelet.fusion(torch.cat([high_freq, low_freq], dim=1))
        output = x + self.wavelet.residual_weight * fused

        return output
