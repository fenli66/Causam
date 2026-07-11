""""""
import torch
import torch.nn as nn
import torch.nn.functional as F

class MultiDomainAdapter(nn.Module):
    """"""
    def __init__(self, embed_dim=256, num_domains=4):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_domains = num_domains
        
        self.domain_tokens = nn.Parameter(torch.randn(num_domains, embed_dim))
        
        # Domain-specific adapter layers
        self.domain_adapters = nn.ModuleList([
            nn.Sequential(
                nn.Linear(embed_dim, embed_dim // 4),
                nn.ReLU(),
                nn.Linear(embed_dim // 4, embed_dim)
            ) for _ in range(num_domains)
        ])
        
        nn.init.normal_(self.domain_tokens, std=0.02)
        
    def forward(self, x, domain_idx=None, training=True):
        """"""
        B, C, H, W = x.shape
        
        if training:
            assert domain_idx is not None, "domain_idx required in training mode"
            
            if isinstance(domain_idx, torch.Tensor):
                if domain_idx.dim() == 0:
                    domain_idx = domain_idx.item()
                elif domain_idx.numel() == 1:
                    domain_idx = domain_idx.item()
                else:
                    domain_idx = domain_idx[0].item()
            
            domain_idx = int(domain_idx)
            
            domain_token = self.domain_tokens[domain_idx].unsqueeze(0).expand(B, -1)  # [B, C]
            
            adapted_token = self.domain_adapters[domain_idx](domain_token)  # [B, C]
            
            adapted_token = adapted_token.view(B, C, 1, 1).expand(B, C, H, W)
            out = x + adapted_token
            
            return out
        else:
            outputs = []
            for idx in range(self.num_domains):
                domain_token = self.domain_tokens[idx].unsqueeze(0).expand(B, -1)
                adapted_token = self.domain_adapters[idx](domain_token)
                adapted_token = adapted_token.view(B, C, 1, 1).expand(B, C, H, W)
                out = x + adapted_token
                outputs.append(out)
            
            return outputs  # List of [B, C, H, W]
    
    def get_domain_idx(self, image_path):
        """"""
        if 'RECOVERY' in image_path.upper():
            return 0
        elif 'CHASE' in image_path.upper():
            return 1
        elif 'DRIVE' in image_path.upper():
            return 2
        elif 'STARE' in image_path.upper():
            return 3
        else:
            return 0

