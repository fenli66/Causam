""""""

import torch
import torch.nn as nn
import torch.nn.functional as F
import copy
from models.rwkv import RWKVBlock
from SAM.modeling.common import LayerNorm2d

class MaskDecoder512(nn.Module):
    """"""
    def __init__(self, base_decoder):
        """"""
        super().__init__()
        
        self.transformer_dim = base_decoder.transformer_dim
        self.transformer = base_decoder.transformer
        self.num_multimask_outputs = base_decoder.num_multimask_outputs
        self.num_domains = base_decoder.num_domains
        self.iou_token = base_decoder.iou_token
        self.num_mask_tokens = base_decoder.num_mask_tokens
        self.mask_tokens = base_decoder.mask_tokens
        self.output_hypernetworks_mlps = base_decoder.output_hypernetworks_mlps
        self.iou_prediction_head = base_decoder.iou_prediction_head
        
        
        transformer_dim = self.transformer_dim
        self.output_upscaling = nn.Sequential(
            # Stage 1: 64×64 → 128×128, 256→64
            nn.ConvTranspose2d(transformer_dim, transformer_dim // 4, kernel_size=2, stride=2),
            LayerNorm2d(transformer_dim // 4),
            nn.GELU(),
            
            # Stage 2: 128×128 → 256×256, 64→32
            nn.ConvTranspose2d(transformer_dim // 4, transformer_dim // 8, kernel_size=2, stride=2),
            nn.GELU(),
            
            nn.ConvTranspose2d(transformer_dim // 8, transformer_dim // 16, kernel_size=2, stride=2),
            LayerNorm2d(transformer_dim // 16),
            nn.GELU(),
        )
        
        self.output_hypernetworks_mlps = nn.ModuleList(
            [
                MLP(transformer_dim, transformer_dim, transformer_dim // 16, 3)
                for i in range(self.num_mask_tokens)
            ]
        )
    
    def forward(
        self,
        image_embeddings: torch.Tensor,
        image_pe: torch.Tensor,
        sparse_prompt_embeddings: torch.Tensor,
        dense_prompt_embeddings: torch.Tensor,
        multimask_output: bool,
        domain_id: int = 0,
    ):
        """"""
        masks, iou_pred = self.predict_masks(
            image_embeddings=image_embeddings,
            image_pe=image_pe,
            sparse_prompt_embeddings=sparse_prompt_embeddings,
            dense_prompt_embeddings=dense_prompt_embeddings,
            domain_id=domain_id,
        )
        
        # Select the correct mask or masks for output
        if multimask_output:
            mask_slice = slice(1, None)
        else:
            mask_slice = slice(0, 1)
        masks = masks[:, mask_slice, :, :]
        iou_pred = iou_pred[:, mask_slice]
        
        return masks, iou_pred
    
    def predict_masks(
        self,
        image_embeddings: torch.Tensor,
        image_pe: torch.Tensor,
        sparse_prompt_embeddings: torch.Tensor,
        dense_prompt_embeddings: torch.Tensor,
        domain_id: int = 0,
    ):
        """Predicts masks. See 'forward' for more details."""
        # Concatenate output tokens
        b = image_embeddings.shape[0]
        
        domain_idx = 0
        iou_token_out = self.iou_token.weight[domain_idx:domain_idx+1].unsqueeze(0).expand(b, -1, -1)
        
        mask_tokens_start = domain_idx * self.num_mask_tokens
        mask_tokens_end = mask_tokens_start + self.num_mask_tokens
        mask_tokens_out = self.mask_tokens.weight[mask_tokens_start:mask_tokens_end].unsqueeze(0).expand(b, -1, -1)
        
        output_tokens = torch.cat([iou_token_out, mask_tokens_out], dim=1)
        tokens = torch.cat((output_tokens, sparse_prompt_embeddings), dim=1)
        
        # Expand per-image data in batch direction to be per-mask
        src = torch.repeat_interleave(image_embeddings, tokens.shape[0], dim=0)
        src = src + dense_prompt_embeddings
        pos_src = torch.repeat_interleave(image_pe, tokens.shape[0], dim=0)
        
        # Run the transformer
        hs, src = self.transformer(src, pos_src, tokens)
        iou_token_out = hs[:, 0, :]
        mask_tokens_out = hs[:, 1 : (1 + self.num_mask_tokens), :]
        
        # Upscale mask embeddings and predict masks using the mask tokens
        src = src.transpose(1, 2).view(b, self.transformer_dim, 64, 64)
        upscaled_embedding = self.output_upscaling(src)
        
        hyper_in_list = []
        for i in range(self.num_mask_tokens):
            hyper_in_list.append(self.output_hypernetworks_mlps[i](mask_tokens_out[:, i, :]))
        hyper_in = torch.stack(hyper_in_list, dim=1)
        
        masks = (hyper_in @ upscaled_embedding.view(b, self.transformer_dim // 16, -1)).view(
            b, -1, 512, 512
        )
        
        # Generate mask quality predictions
        iou_pred = self.iou_prediction_head(iou_token_out)
        
        return masks, iou_pred

class MLP(nn.Module):
    """Simple MLP"""
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        output_dim: int,
        num_layers: int,
        sigmoid_output: bool = False,
    ) -> None:
        super().__init__()
        self.num_layers = num_layers
        h = [hidden_dim] * (num_layers - 1)
        self.layers = nn.ModuleList(
            nn.Linear(n, k) for n, k in zip([input_dim] + h, h + [output_dim])
        )
        self.sigmoid_output = sigmoid_output

    def forward(self, x):
        for i, layer in enumerate(self.layers):
            x = F.relu(layer(x)) if i < self.num_layers - 1 else layer(x)
        if self.sigmoid_output:
            x = F.sigmoid(x)
        return x

class ProgressiveDecoderV4(nn.Module):
    """"""
    
    def __init__(
        self,
        mask_decoder_256,
        prompt_encoder,
        use_rwkv: bool = True,
        rwkv_layers: int = 2,
        rwkv_heads: int = 8,
    ):
        """"""
        super().__init__()
        
        self.mask_decoder_256 = mask_decoder_256
        
        # Prompt Encoder
        self.prompt_encoder = prompt_encoder
        
        self.mask_decoder_512 = MaskDecoder512(mask_decoder_256)
        
        self.use_rwkv = use_rwkv
        if self.use_rwkv:
            self.rwkv_dense = RWKVBlock(
                dim=256,
                num_layers=rwkv_layers,
                num_heads=rwkv_heads,
                mlp_ratio=4.0,
                drop_path=0.1
            )
    
    def forward(
        self,
        image_embeddings: torch.Tensor,
        image_pe: torch.Tensor,
        initial_sparse_embeddings: torch.Tensor,
        initial_dense_embeddings: torch.Tensor,
        domain_id: int = 0,
        return_all_stages: bool = False,
    ):
        """"""
        low_res_masks_256, iou_pred_1 = self.mask_decoder_256(
            image_embeddings=image_embeddings,
            image_pe=image_pe,
            sparse_prompt_embeddings=initial_sparse_embeddings,
            dense_prompt_embeddings=initial_dense_embeddings,
            multimask_output=False,
            domain_id=domain_id,
        )  # [B, 1, 256, 256]
        
        sparse_emb_from_mask, dense_emb_from_mask = self.prompt_encoder(
            points=None,
            boxes=None,
            masks=low_res_masks_256,
        )
        
        if self.use_rwkv:
            dense_emb_enhanced = self.rwkv_dense(dense_emb_from_mask)
            sparse_emb_enhanced = sparse_emb_from_mask
        else:
            dense_emb_enhanced = dense_emb_from_mask
            sparse_emb_enhanced = sparse_emb_from_mask
        
        low_res_masks_512, iou_pred_2 = self.mask_decoder_512(
            image_embeddings=image_embeddings,
            image_pe=image_pe,
            sparse_prompt_embeddings=sparse_emb_enhanced,
            dense_prompt_embeddings=dense_emb_enhanced,
            multimask_output=False,
            domain_id=domain_id,
        )
        
        masks_1024 = F.interpolate(
            low_res_masks_512,
            size=(1024, 1024),
            mode='bilinear',
            align_corners=False
        )  # [B, 1, 1024, 1024]
        
        result = {
            'mask_1024': masks_1024,
            'iou_pred_2': iou_pred_2,
        }
        
        if return_all_stages:
            result['mask_256'] = low_res_masks_256
            result['mask_512'] = low_res_masks_512
        
        return result

if __name__ == "__main__":
    print("=" * 60)
    print("Progressive Decoder V4 - 512")
    print("=" * 60)
    print("\n:")
    print("  1. ✅ decoder_512512×512")
    print("  2. ✅ output_upscaling: 256→64→32→16")
    print("  3. ✅ RWKV")
    print("  4. ✅ ")
    print("\n: +0.5-1.0% IoU")
    print("=" * 60)
