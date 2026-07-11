import torch.nn as nn
import numpy as np
import torch.nn.functional as F
import torch
import cv2
import os
from SAM.modeling.mask_decoder import MaskDecoder
from SAM.modeling.prompt_encoder import PromptEncoder
from SAM.modeling.transformer import TwoWayTransformer
from SAM.modeling.common import LayerNorm2d
from SAM.modeling.image_encoder import ImageEncoderViT
from SAM.modeling.lora_encoder import ImageEncoderViT as LoRA
from SAM.modeling.small_encoder import TinyViT 
from SAM.modeling.adapter_encoder import ImageEncoderViT as Adapter
from functools import partial
from utils.transforms import ResizeLongestSide
from models.fadf import MultiDomainAdapter
from models.hmpr import ProgressiveDecoderV4
from models.causal_encoder import CausalSpectralEncoder, MINEEstimator
from utils.counterfactual import CounterfactualStyleAugmentation

def PointGenerator(mask, visual=False):
    np.random.seed(42)
    point_coord = []
    point_class = []
    box_coord = []

    if visual!=True:
        mask = mask.cpu().detach().numpy()
        while mask.ndim > 2:
            mask = mask.squeeze()
        if mask.ndim == 1:
            raise ValueError(f"Mask is 1D after squeeze, original shape issue")
    else:
        mask[mask < 255] = 0

    mask = mask.astype(np.uint8)
    if mask.ndim != 2:
        raise ValueError(f"Mask must be 2D, got shape {mask.shape}")
    
    mask_shape = mask.shape
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask * 255)
    for i in range(1, num_labels):
        row, col = int(centroids[i][0]), int(centroids[i][1])
        box_coord.append([stats[i][0], stats[i][1], stats[i][0]+stats[i][2], stats[i][1]+stats[i][3]])
        point_coord.append([row, col])
        point_class.append(1)

    return point_coord, point_class, mask_shape, box_coord

class SAMB(nn.Module):
    def __init__(self, data_path=None, img_size=1024, use_wavelet=False, use_adapter=False, use_progressive=False, use_rwkv=False, use_v4=False, use_causal=False):
        super(SAMB, self).__init__()
        self.use_wavelet = use_wavelet
        self.use_adapter = use_adapter
        self.use_progressive = use_progressive
        self.use_rwkv = use_rwkv
        self.use_v4 = use_v4
        self.use_causal = use_causal
        
        self.progressive_outputs = None

        self.image_encoder = Adapter(
            depth=12,
            embed_dim=768,
            img_size=1024,
            mlp_ratio=4,
            norm_layer=partial(torch.nn.LayerNorm, eps=1e-6),
            num_heads=12,
            patch_size=16,
            qkv_bias=True,
            use_rel_pos=True,
            global_attn_indexes=[2, 5, 8, 11],
            window_size=14,
            out_chans=256
        )

        # self.image_encoder = TinyViT(img_size=1024, in_chans=3, num_classes=1000,
        #         embed_dims=[64, 128, 160, 320],
        #         depths=[2, 2, 6, 2],
        #         num_heads=[2, 4, 5, 10],
        #         window_sizes=[7, 7, 14, 7],
        #         mlp_ratio=4.,
        #         drop_rate=0.,
        #         drop_path_rate=0.0,
        #         use_checkpoint=False,
        #         mbconv_expand_ratio=4.0,
        #         local_conv_size=3,
        #         layer_lr_decay=0.8
        #     )

        self.prompt_encoder = PromptEncoder(
            embed_dim=256,
            image_embedding_size=(img_size // 16, img_size // 16), # 1024 // 16
            input_image_size=(img_size, img_size),
            mask_in_chans=16,
            )
        
        self.mask_decoder = MaskDecoder(
            num_multimask_outputs=3,
            transformer=TwoWayTransformer(
                depth=2,
                embedding_dim=256,
                mlp_dim=2048,
                num_heads=8,
            ),
            transformer_dim=256,
            iou_head_depth=3,
            iou_head_hidden_dim=256,
            num_domains=4,
        )
        
        if self.use_adapter:
            self.multi_domain_adapter = MultiDomainAdapter(embed_dim=256, num_domains=4)
            
        if self.use_causal:
            self.csa = CounterfactualStyleAugmentation(
                p=0.5, in_channels=256
            )
            self.causal_encoder = CausalSpectralEncoder(
                in_channels=256, structure_hidden=128, environment_hidden=64
            )
            self.mine_estimator = MINEEstimator(
                s_dim=256, e_dim=self.causal_encoder.env_dim, hidden_dim=128
            )
        
        if self.use_progressive:
            self.progressive_decoder = ProgressiveDecoderV4(
                mask_decoder_256=self.mask_decoder,
                prompt_encoder=self.prompt_encoder,
                use_rwkv=self.use_rwkv if hasattr(self, 'use_rwkv') else True,
                rwkv_layers=2,
                rwkv_heads=8
            )
        

        self.path = data_path
        self.img_size = img_size
        self.pt = ResizeLongestSide(img_size)

 
    def forward(self, x, mask=None, img_id=None, domain_id=None):

        b = x.shape[0]
        image_embeddings = self.image_encoder(x)
        
        
        if self.use_adapter:
            image_embeddings = self.multi_domain_adapter(image_embeddings, domain_id)
            
        mi_estimate = None
        domain_logits = None
        if self.use_causal:
            if self.training:
                image_embeddings = self.csa(image_embeddings, domain_ids=domain_id)
            s, e, domain_logits = self.causal_encoder(image_embeddings)
            if self.training:
                mi_estimate = self.mine_estimator(s, e)
            image_embeddings = s

        sparse_embeddings, dense_embeddings = self.prompt_encoder(
            points=None,
            boxes=None,
            masks=None,
        )
        image_pe = self.prompt_encoder.get_dense_pe()

        
        outputs_mask = []
        all_ious = []
        
        for idx in range(b): # for each batch 
            
            if domain_id is not None:
                if isinstance(domain_id, (list, tuple, torch.Tensor)):
                    current_domain_id = domain_id[idx]
                else:
                    current_domain_id = domain_id
                    
                if isinstance(current_domain_id, torch.Tensor):
                    current_domain_id = int(current_domain_id.item())
                elif not isinstance(current_domain_id, int):
                    current_domain_id = int(current_domain_id)
            else:
                current_domain_id = 0
            
            if self.use_progressive:
                prog_outputs = self.progressive_decoder(
                    image_embeddings=image_embeddings[idx].unsqueeze(0),
                    image_pe=image_pe,
                    initial_sparse_embeddings=sparse_embeddings,
                    initial_dense_embeddings=dense_embeddings,
                    return_all_stages=False,
                    domain_id=current_domain_id
                )
                
                masks = prog_outputs['mask_1024']  # [1, 1, 1024, 1024]
                score = prog_outputs['iou_pred_2']
            else:
                low_res_masks, score = self.mask_decoder(
                    image_embeddings=image_embeddings[idx].unsqueeze(0),
                    image_pe=image_pe,
                    sparse_prompt_embeddings=sparse_embeddings,
                    dense_prompt_embeddings=dense_embeddings,
                    multimask_output=False,
                    domain_id=current_domain_id
                )

                masks = F.interpolate(low_res_masks, (self.img_size, self.img_size), mode="bilinear", align_corners=False)

            outputs_mask.append(masks.squeeze(0))
            all_ious.append(score.squeeze(0))
            

        pred_masks = torch.stack(outputs_mask, dim=0)
        pred_ious = torch.stack(all_ious, dim=0)
        
        if self.use_causal:
            return pred_masks, pred_ious, mi_estimate, domain_logits
        return pred_masks, pred_ious
    
    def ensemble_predict(self, x, mask=None, img_id=None, trained_domains=None):
        """"""
        if trained_domains is None:
            trained_domains = [0, 1, 2, 3]
        
        b = x.shape[0]
        
        with torch.no_grad():
            outputs = self.forward(x, mask, img_id, domain_id=trained_domains[0])
            best_masks, best_ious = outputs[0], outputs[1]
        
        for domain_idx in trained_domains[1:]:
            with torch.no_grad():
                outputs = self.forward(x, mask, img_id, domain_id=domain_idx)
                pred_mask, pred_iou = outputs[0], outputs[1]
                
                for i in range(b):
                    if pred_iou[i, 0] > best_ious[i, 0]:
                        best_masks[i] = pred_mask[i]
                        best_ious[i] = pred_iou[i]
                
                del pred_mask, pred_iou
                torch.cuda.empty_cache()
        
        return best_masks, best_ious
    
class SAMB_Eval(nn.Module):
    def __init__(self, data_path=None, img_size=1024, use_adapter=False, use_progressive=False, use_rwkv=False, use_v4=False):
        super(SAMB_Eval, self).__init__()
        self.use_adapter = use_adapter
        self.use_progressive = use_progressive
        self.use_rwkv = use_rwkv
        self.use_v4 = use_v4

        self.image_encoder = Adapter(
            depth=12,
            embed_dim=768,
            img_size=1024,
            mlp_ratio=4,
            norm_layer=partial(torch.nn.LayerNorm, eps=1e-6),
            num_heads=12,
            patch_size=16,
            qkv_bias=True,
            use_rel_pos=True,
            global_attn_indexes=[2, 5, 8, 11],
            window_size=14,
            out_chans=256
        )

        # self.image_encoder = TinyViT(img_size=1024, in_chans=3, num_classes=1000,
        #         embed_dims=[64, 128, 160, 320],
        #         depths=[2, 2, 6, 2],
        #         num_heads=[2, 4, 5, 10],
        #         window_sizes=[7, 7, 14, 7],
        #         mlp_ratio=4.,
        #         drop_rate=0.,
        #         drop_path_rate=0.0,
        #         use_checkpoint=False,
        #         mbconv_expand_ratio=4.0,
        #         local_conv_size=3,
        #         layer_lr_decay=0.8
        #     )

        self.prompt_encoder = PromptEncoder(
            embed_dim=256,
            image_embedding_size=(img_size // 16, img_size // 16), # 1024 // 16
            input_image_size=(img_size, img_size),
            mask_in_chans=16,
            )
        
        self.mask_decoder = MaskDecoder(
            num_multimask_outputs=3,
            transformer=TwoWayTransformer(
                depth=2,
                embedding_dim=256,
                mlp_dim=2048,
                num_heads=8,
            ),
            transformer_dim=256,
            iou_head_depth=3,
            iou_head_hidden_dim=256,
            num_domains=4,
        )
        
        
        if self.use_adapter:
            self.multi_domain_adapter = MultiDomainAdapter(embed_dim=256, num_domains=4)
        
        if self.use_progressive:
            self.progressive_decoder = ProgressiveDecoderV4(
                mask_decoder_256=self.mask_decoder,
                prompt_encoder=self.prompt_encoder,
                use_rwkv=self.use_rwkv if hasattr(self, 'use_rwkv') else True,
                rwkv_layers=2,
                rwkv_heads=8
            )
        

        self.path = data_path
        self.img_size = img_size
        self.pt = ResizeLongestSide(img_size)

 
    def forward(self, x, mask=None, img_id=None, domain_id=None):

        b = x.shape[0]
        image_embeddings = self.image_encoder(x)
        
        mi_estimate = None
        domain_logits = None
        if self.use_causal:
            if self.training:
                image_embeddings = self.csa(image_embeddings)
            
            s, e, domain_logits = self.causal_encoder(image_embeddings)
            
            if self.training:
                mi_estimate = self.mine_estimator(s, e)
                
            image_embeddings = s
        if self.use_adapter:
            image_embeddings = self.multi_domain_adapter(image_embeddings, domain_id)

        sparse_embeddings, dense_embeddings = self.prompt_encoder(
            points=None,
            boxes=None,
            masks=None,
        )
        image_pe = self.prompt_encoder.get_dense_pe()

        outputs_mask = []
        all_ious = []
        
        if self.use_progressive:
            for idx in range(b):
                prog_outputs = self.progressive_decoder(
                    image_embeddings=image_embeddings[idx].unsqueeze(0),
                    image_pe=image_pe,
                    initial_sparse_embeddings=sparse_embeddings,
                    initial_dense_embeddings=dense_embeddings,
                    return_all_stages=False,
                    domain_id=0
                )
                
                mask_1024_logits = prog_outputs['mask_1024']
                score = prog_outputs['iou_pred_2']
                
                outputs_mask.append(mask_1024_logits.squeeze(0))
                all_ious.append(score.squeeze(0))
        else:
            for idx in range(b):
                
                if domain_id is not None:
                    if isinstance(domain_id, (list, tuple, torch.Tensor)):
                        current_domain_id = domain_id[idx]
                    else:
                        current_domain_id = domain_id
                        
                    if isinstance(current_domain_id, torch.Tensor):
                        current_domain_id = int(current_domain_id.item())
                    elif not isinstance(current_domain_id, int):
                        current_domain_id = int(current_domain_id)
                else:
                    current_domain_id = 0
        
                low_res_masks, score = self.mask_decoder(
                    image_embeddings=image_embeddings[idx].unsqueeze(0),
                    image_pe=image_pe,
                    sparse_prompt_embeddings=sparse_embeddings,
                    dense_prompt_embeddings=dense_embeddings,
                    multimask_output=True,
                    domain_id=current_domain_id
                )

                best_iou_inds = torch.argmax(score, dim=-1)
                best_idx = best_iou_inds[0].item()
                low_res_masks = low_res_masks[0:1, best_idx:best_idx+1]  # [1, 1, 256, 256]

                masks = F.interpolate(low_res_masks, (self.img_size, self.img_size), mode="bilinear", align_corners=False)

                outputs_mask.append(masks.squeeze(0))
                all_ious.append(score.squeeze(0))
            

        if self.training and self.use_causal:
            return torch.stack(outputs_mask, dim=0), torch.stack(all_ious, dim=0), mi_estimate, domain_logits
        return torch.stack(outputs_mask, dim=0), torch.stack(all_ious, dim=0)

