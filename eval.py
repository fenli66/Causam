""""""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import warnings
warnings.filterwarnings('ignore')

import numpy as np
import torch
from torch.autograd import Variable
import argparse
from datasets.retinal_dataset import TestLoader
from models.waverNet import SAMB
import json
import pandas as pd
from tqdm import tqdm
import albumentations as A
from albumentations.pytorch.transforms import ToTensorV2 as ToTensor
from monai.metrics import MeanIoU, compute_hausdorff_distance
import cv2

torch.set_num_threads(8)

torch.backends.cudnn.benchmark = True
torch.backends.cudnn.enabled = True

def eval_model_dg(model, test_loader, trained_domains, 
                  test_domain_name, output_dir):
    """"""
    model.eval()
    
    monai_iou = MeanIoU(include_background=False, reduction='none')
    
    results = []
    all_weights = []
    train_style_ious = []
    
    all_tp, all_fp, all_tn, all_fn = 0, 0, 0, 0
    
    print(f"\n{'='*80}")
    print(f"🎯  {test_domain_name} (Unseen Domain)")
    print(f"💡  (Hard Ensemble)")
    print(f"{'='*80}\n")
    
    with torch.no_grad():
        for _, img, labels, img_id in tqdm(test_loader, desc=''):
            img = Variable(img.cuda())
            labels = Variable(labels.cuda())
            
            if labels.dim() == 2:
                labels = labels.unsqueeze(0).unsqueeze(0)  # [H, W] → [1, 1, H, W]
            elif labels.dim() == 3:
                labels = labels.unsqueeze(1)  # [B, H, W] → [B, 1, H, W]
            elif labels.dim() == 4 and labels.shape[1] != 1:
                labels = labels[:, :1, :, :]
            
            if labels.shape[-2:] != (1024, 1024):
                labels = torch.nn.functional.interpolate(
                    labels.float(),
                    size=(1024, 1024),
                    mode='nearest'
                )
            
            if labels.max() > 1.0:
                labels = labels / 255.0
            
            with torch.amp.autocast('cuda'):
                pred_mask, pred_iou = model.ensemble_predict(
                    x=img,
                    mask=labels,
                    img_id=img_id,
                    trained_domains=trained_domains
                )
            weights = torch.ones(1, len(trained_domains)) / len(trained_domains)
            
            pred_mask = torch.sigmoid(pred_mask)
            
            score_iou = monai_iou(pred_mask.float(), labels.float())
            
            # Dice = 2 * IoU / (1 + IoU)
            score_dice = 2 * score_iou / (1 + score_iou)
            
            pred_binary = (pred_mask > 0.5).float()
            labels_binary = (labels > 0.5).float()
            
            # Hausdorff Distance
            hd = compute_hausdorff_distance(
                pred_binary, labels_binary, 
                include_background=False, percentile=95
            )
            
            train_style_ious.append(torch.mean(score_iou).item())
            
            for b_idx in range(img.size(0)):
                pb = pred_binary[b_idx].view(-1)
                lb = labels_binary[b_idx].view(-1)
                
                tp_b = ((pb == 1) & (lb == 1)).sum().item()
                fp_b = ((pb == 1) & (lb == 0)).sum().item()
                tn_b = ((pb == 0) & (lb == 0)).sum().item()
                fn_b = ((pb == 0) & (lb == 1)).sum().item()
                
                all_tp += tp_b
                all_fp += fp_b
                all_tn += tn_b
                all_fn += fn_b
                
                precision_b = tp_b / (tp_b + fp_b + 1e-7)
                recall_b = tp_b / (tp_b + fn_b + 1e-7)
                f1_b = 2 * precision_b * recall_b / (precision_b + recall_b + 1e-7)
                accuracy_b = (tp_b + tn_b) / (tp_b + fp_b + tn_b + fn_b + 1e-7)
                specificity_b = tn_b / (tn_b + fp_b + 1e-7)
                
                results.append({
                    'image_id': img_id[b_idx],
                    'iou': score_iou[b_idx].item(),
                    'dice': score_dice[b_idx].item(),
                    'hd': hd[b_idx].item() if not torch.isnan(hd[b_idx]) else 0.0,
                    'precision': precision_b,
                    'recall': recall_b,
                    'f1': f1_b,
                    'accuracy': accuracy_b,
                    'specificity': specificity_b
                })
                
                all_weights.append({
                    'image_id': img_id[b_idx],
                    **{f'domain_{d}_weight': w.item() for d, w in zip(trained_domains, weights[0])}
                })
                
                vis_dir = os.path.join(output_dir, 'visualizations')
                os.makedirs(vis_dir, exist_ok=True)
                
                mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1).cuda()
                std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1).cuda()
                img_rgb = img[b_idx] * std + mean
                img_rgb = img_rgb.clamp(0, 1).cpu().numpy().transpose(1, 2, 0)
                img_rgb = (img_rgb * 255).astype(np.uint8)
                
                mask_np = pred_binary[b_idx].cpu().numpy().squeeze()
                
                overlay = img_rgb.copy()
                overlay[mask_np == 1] = [255, 255, 255]
                
                alpha = 0.7
                blended = cv2.addWeighted(img_rgb, alpha, overlay, 1 - alpha, 0)
                
                blended_bgr = cv2.cvtColor(blended, cv2.COLOR_RGB2BGR)
                
                img_name = str(img_id[b_idx])
                if not img_name.endswith('.png') and not img_name.endswith('.jpg'):
                    img_name += '.png'
                cv2.imwrite(os.path.join(vis_dir, img_name), blended_bgr)
    
    df = pd.DataFrame(results)
    result_path = os.path.join(output_dir, f'{test_domain_name}_results.csv')
    df.to_csv(result_path, index=False)
    
    df_weights = pd.DataFrame(all_weights)
    weights_path = os.path.join(output_dir, f'{test_domain_name}_weights.csv')
    df_weights.to_csv(weights_path, index=False)
    
    mean_iou = df['iou'].mean()
    mean_dice = df['dice'].mean()
    mean_hd = df['hd'].mean()
    std_iou = df['iou'].std()
    std_dice = df['dice'].std()
    std_hd = df['hd'].std()
    
    global_precision = all_tp / (all_tp + all_fp + 1e-7)
    global_recall = all_tp / (all_tp + all_fn + 1e-7)
    global_f1 = 2 * global_precision * global_recall / (global_precision + global_recall + 1e-7)
    global_accuracy = (all_tp + all_tn) / (all_tp + all_fp + all_tn + all_fn + 1e-7)
    global_specificity = all_tn / (all_tn + all_fp + 1e-7)
    
    mean_precision = df['precision'].mean()
    mean_recall = df['recall'].mean()
    mean_f1 = df['f1'].mean()
    mean_accuracy = df['accuracy'].mean()
    mean_specificity = df['specificity'].mean()
    std_precision = df['precision'].std()
    std_recall = df['recall'].std()
    std_f1 = df['f1'].std()
    std_accuracy = df['accuracy'].std()
    std_specificity = df['specificity'].std()
    
    summary_stats = {
        'domain': [test_domain_name],
        'iou_mean': [mean_iou],
        'iou_std': [std_iou],
        'dice_mean': [mean_dice],
        'dice_std': [std_dice],
        'hd_mean': [mean_hd],
        'hd_std': [std_hd],
        'precision_mean': [mean_precision],
        'precision_std': [std_precision],
        'recall_mean': [mean_recall],
        'recall_std': [std_recall],
        'f1_mean': [mean_f1],
        'f1_std': [std_f1],
        'accuracy_mean': [mean_accuracy],
        'accuracy_std': [std_accuracy],
        'specificity_mean': [mean_specificity],
        'specificity_std': [std_specificity],
        'global_precision': [global_precision],
        'global_recall': [global_recall],
        'global_f1': [global_f1],
        'global_accuracy': [global_accuracy],
        'global_specificity': [global_specificity],
        'num_samples': [len(df)]
    }
    
    for d in trained_domains:
        summary_stats[f'domain_{d}_avg_weight'] = [df_weights[f'domain_{d}_weight'].mean()]
        summary_stats[f'domain_{d}_std_weight'] = [df_weights[f'domain_{d}_weight'].std()]
    
    df_summary = pd.DataFrame(summary_stats)
    summary_path = os.path.join(output_dir, 'summary_detailed.csv')
    df_summary.to_csv(summary_path, index=False)
    
    simple_summary = {
        'domain': [test_domain_name],
        'iou': [mean_iou],
        'dice': [mean_dice],
        'hd': [mean_hd]
    }
    df_simple = pd.DataFrame(simple_summary)
    simple_path = os.path.join(output_dir, 'summary.csv')
    df_simple.to_csv(simple_path, index=False)
    
    print(f"\n{'='*80}")
    print(f"📊 {test_domain_name} :")
    print(f"{'='*80}")
    print(f"  ✨ Train-Style IoU:  {np.mean(train_style_ious)*100:.2f}% ()")
    print(f"  ──────────────────────────────────────────")
    print(f"  IoU (): {mean_iou*100:.2f}% (±{std_iou*100:.2f}%)")
    print(f"  Dice:        {mean_dice*100:.2f}% (±{std_dice*100:.2f}%)")
    print(f"  HD:          {mean_hd:.2f} (±{std_hd:.2f})")
    print(f"  Precision:   {global_precision*100:.2f}%")
    print(f"  Recall:      {global_recall*100:.2f}%")
    print(f"  F1 Score:    {global_f1*100:.2f}%")
    print(f"  Accuracy:    {global_accuracy*100:.2f}%")
    print(f"  Specificity: {global_specificity*100:.2f}%")
    print(f"  :      {len(df)}")
    print(f"\n  :")
    for d in trained_domains:
        avg_weight = df_weights[f'domain_{d}_weight'].mean()
        std_weight = df_weights[f'domain_{d}_weight'].std()
        print(f"    Domain {d}: {avg_weight:.3f} (±{std_weight:.3f})")
    print(f"{'='*80}\n")
    
    return df

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='')
    parser.add_argument('--data_config', type=str, required=True)
    parser.add_argument('--checkpoint', type=str, required=True,
                       help='checkpoint (domain_freq_stats)')
    parser.add_argument('--data_root', type=str, default='data',
                       help=' ( images/  masks/ )')
    parser.add_argument('--output_dir', type=str, required=True)
    parser.add_argument('--use_adapter', type=str, default=None,
                       help='Override: use multi-domain adapter (True/False)')
    parser.add_argument('--use_progressive', type=str, default=None,
                       help='Override: use progressive decoder (True/False)')
    parser.add_argument('--use_causal', type=str, default=None,
                       help='Override: use causal CSM-SAM (True/False)')
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    print("\n" + "="*80)
    print("🔍  - Hard Ensemble")
    print("="*80)

    with open(args.data_config, 'r') as f:
        data_config = json.load(f)
        test_files = data_config['test']
        trained_domains = data_config['trained_domains']
        test_domain = data_config['test_domain']
        test_domain_name = data_config['test_domain_name']
    
    print(f"📊 :")
    print(f"  : {test_domain_name} (domain_id={test_domain})")
    print(f"  : {trained_domains}")
    print(f"  : {len(test_files)}")

    print(f"\n📂 checkpoint: {args.checkpoint}")
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    
    config = checkpoint.get('config', {})
    
    if args.use_adapter is not None:
        use_adapter = args.use_adapter.lower() == 'true'
    else:
        use_adapter = config.get('use_adapter', False)
    
    if args.use_progressive is not None:
        use_progressive = args.use_progressive.lower() == 'true'
    else:
        use_progressive = config.get('use_progressive', False)
        
    if args.use_causal is not None:
        use_causal = args.use_causal.lower() == 'true'
    else:
        use_causal = config.get('use_causal', False)
    
    use_v4 = config.get('use_v4', True)
    
    print(f"✓ : A={use_adapter}, P={use_progressive}, C={use_causal}")
    
    model = SAMB(
        img_size=1024,
        use_adapter=use_adapter,
        use_progressive=use_progressive,
        use_v4=use_v4,
        use_causal=use_causal
    )
    
    if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
        missing_keys, unexpected_keys = model.load_state_dict(checkpoint['model_state_dict'], strict=False)
        domain_freq_stats = checkpoint.get('domain_freq_stats', None)
    else:
        missing_keys, unexpected_keys = model.load_state_dict(checkpoint, strict=False)
        domain_freq_stats = None
        print("⚠️  : domain_freq_stats，")
    
    if missing_keys:
        print(f"⚠️  Missing keys: {len(missing_keys)}")
    if unexpected_keys:
        print(f"⚠️  Unexpected keys: {len(unexpected_keys)}")
    
    print(f"✓ ")
    if domain_freq_stats:
        print(f"✓ : {list(domain_freq_stats.keys())}")
    else:
        print(f"⚠️  ，ensemble")
    
    model = model.cuda()
    model.eval()

    test_dataset = TestLoader(
        args.data_root,
        test_files,
        A.Compose([
            A.Resize(1024, 1024),
            A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ToTensor()
        ],
        additional_targets={'mask2': 'mask'})
    )
    
    test_loader = torch.utils.data.DataLoader(
        dataset=test_dataset, 
        batch_size=2,
        num_workers=4,
        pin_memory=True,
        prefetch_factor=2
    )

    df_results = eval_model_dg(
        model, test_loader, trained_domains,
        test_domain_name, args.output_dir
    )

    summary = {
        'domain': test_domain_name,
        'iou': df_results['iou'].mean(),
        'dice': df_results['dice'].mean(),
        'hd': df_results['hd'].mean()
    }
    
    df_summary = pd.DataFrame([summary])
    summary_path = os.path.join(args.output_dir, 'summary.csv')
    df_summary.to_csv(summary_path, index=False)
    
    print(f"✅ ")
    print(f"📁 : {args.output_dir}")
    print(f"  - {test_domain_name}_results.csv ()")
    print(f"  - {test_domain_name}_weights.csv ()")
    print(f"  - summary.csv ()")
    print("="*80 + "\n")
