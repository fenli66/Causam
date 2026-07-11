# TinyViT placeholder for WaveRNet.
# The actual TinyViT encoder is commented out in waverNet.py (lines 81-93),
# so this file only needs to provide the class name to satisfy the import.
# If you need to actually USE TinyViT, copy the full implementation from
# Medical-SAM-Adapter-main/models/ImageEncoder/tinyvit/tiny_vit.py
# and install the `timm` dependency.

import torch
import torch.nn as nn

class TinyViT(nn.Module):
    """Placeholder TinyViT — not used in WaveRNet's default configuration.

    If activated, replace this file with the full TinyViT implementation
    and install: pip install timm
    """

    def __init__(self, **kwargs):
        super().__init__()
        raise NotImplementedError(
            "TinyViT is a placeholder. To use it, copy the full implementation "
            "from Medical-SAM-Adapter and install `timm`."
        )

    def forward(self, x):
        raise NotImplementedError
