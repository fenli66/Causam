# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# Modified: LoRA-enhanced ViT encoder.
# Note: WaveRNet actually uses AdapterEncoder, this file exists
#       only to satisfy the import in waverNet.py line 12.
#       Re-exports the official ImageEncoderViT as a placeholder.

from .image_encoder import ImageEncoderViT
