""""""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import warnings
warnings.filterwarnings('ignore', category=FutureWarning)
warnings.filterwarnings('ignore', category=UserWarning)

import copy
import numpy as np
import matplotlib.pyplot as plt
import torch
from torch.autograd import Variable
import torch.nn as nn
from torch import optim
import time
from torch.optim import lr_scheduler
import pandas as pd
import argparse
from datasets.retinal_dataset import BinaryLoader
from utils.loss import *
from utils.topology_loss import CombinedLoss as CausalCombinedLoss
from tqdm import tqdm
import json
from models.waverNet import SAMB
import albumentations as A
from albumentations.pytorch.transforms import ToTensorV2 as ToTensor
from monai.metrics import MeanIoU

torch.set_num_threads(8)

torch.backends.cudnn.benchmark = True
torch.backends.cudnn.enabled = True

def train_model(model, criterion_mask, optimizer, scheduler, dataloaders, 
                num_epochs=100, output_dir='../outputs/dg', 
                trained_domains=None, test_domain_name='', patience=50):
    """"""
    since = time.time()
    
    os.makedirs(output_dir, exist_ok=True)
    log_file = os.path.join(output_dir, 'train_log.txt')
    with open(log_file, 'w', encoding='utf-8') as f:
        f.write(f"===== Training started for {test_domain_name} (Unseen) =====\n")
        
    def write_log(msg):
        with open(log_file, 'a', encoding='utf-8') as f:
            f.write(msg + '\n')
    
    Loss_list = {'train': [], 'valid': [], 'test': []}
    Accuracy_list = {'train': [], 'valid': [], 'test': []}
    
    best_model_wts = model.state_dict()
    best_iou = 0.0
    best_epoch = 0
    epochs_no_improve = 0
    
    mse_loss = torch.nn.MSELoss()
    monai_iou = MeanIoU(include_background=False, reduction='none')
    
    scaler = torch.amp.GradScaler('cuda')
    
    for epoch in range(start_epoch, num_epochs):
        msg = f'\nEpoch {epoch}/{num_epochs - 1}\n----------'
        print(msg)
        write_log(msg)

        for phase in ['train', 'valid', 'test']:
            if phase == 'train':
                model.train()
            else:
                model.eval()

            running_loss_mask = []
            running_corrects_mask = []
            running_loss_mse = []
        
            pbar = tqdm(dataloaders[phase], 
                       desc=phase,
                       disable=False,
                       leave=True,
                       ncols=80,
                       ascii=False,
                       file=sys.stdout)
            
            for _, img, labels, img_id, domain_id in pbar:
                img = Variable(img.cuda())
                labels = Variable(labels.cuda())
                if domain_id is not None and isinstance(domain_id, torch.Tensor):
                    domain_id = domain_id.cuda()

                with torch.set_grad_enabled(phase == 'train'):
                    with torch.amp.autocast('cuda'):
                        if phase == 'test':
                            pred_mask, pred_iou = model.ensemble_predict(
                                x=img, mask=labels, img_id=img_id, trained_domains=trained_domains
                            )
                            mi_estimate = None
                            domain_logits = None
                        else:
                            outputs = model(x=img, mask=labels, img_id=img_id, domain_id=domain_id)
                            domain_logits = None
                            if isinstance(outputs, tuple) and len(outputs) == 4:
                                pred_mask, pred_iou, mi_estimate, domain_logits = outputs
                            elif isinstance(outputs, tuple) and len(outputs) == 3:
                                pred_mask, pred_iou, mi_estimate = outputs
                            else:
                                pred_mask, pred_iou = outputs
                                mi_estimate = None
                        
                        pred_mask = torch.sigmoid(pred_mask)
                    
                    if hasattr(criterion_mask, 'topo_loss'):
                        # CSM-SAM CombinedLoss
                        loss_dict = criterion_mask(
                            pred_mask.float(), 
                            labels.float(), 
                            mi_estimate=mi_estimate,
                            domain_logits=domain_logits,
                            domain_labels=domain_id.long().cuda() if domain_id is not None else None
                        )
                        loss1 = loss_dict['total']
                    else:
                        loss1 = criterion_mask(pred_mask.float(), labels.float())
                    score_mask1 = monai_iou(pred_mask.float(), labels.float())
                    mse = mse_loss(pred_iou.float(), score_mask1.float())
                    loss = loss1 + mse

                    if phase == 'train':
                        scaler.scale(loss).backward()
                        scaler.step(optimizer)
                        scaler.update()
                        optimizer.zero_grad(set_to_none=True)
                    
                running_loss_mask.append(loss1.item())
                running_corrects_mask.append(torch.mean(score_mask1).item())
                running_loss_mse.append(mse.item())

            epoch_loss = np.mean(running_loss_mask)
            epoch_acc = np.mean(running_corrects_mask)
            epoch_mse = np.mean(running_loss_mse)
            
            Loss_list[phase].append(epoch_loss)
            Accuracy_list[phase].append(epoch_acc)

            msg = f'{phase} Loss: {epoch_loss:.4f} IoU: {epoch_acc:.4f}'
            print(msg)
            write_log(msg)
            
            if phase == 'valid' and epoch_acc >= best_iou:
                best_iou = epoch_acc
                best_model_wts = copy.deepcopy(model.state_dict())
                best_epoch = epoch
                epochs_no_improve = 0
                save_path = os.path.join(output_dir, f'best_model_epoch{epoch}.pth')
                best_checkpoint = {
                    'model_state_dict': best_model_wts,
                    'trained_domains': trained_domains,
                    'best_iou': best_iou,
                    'best_epoch': best_epoch,
                    'config': {
                        'use_adapter': use_adapter,
                        'use_progressive': use_progressive,
                        'use_v4': use_progressive,
                        'use_causal': use_causal
                    }
                }
                torch.save(best_checkpoint, save_path)
                msg = f'✓ Saved best model (IoU: {best_iou:.4f})'
                print(msg)
                write_log(msg)
            elif phase == 'valid':
                epochs_no_improve += 1
                
            if phase == 'valid':
                scheduler.step()
                
                checkpoint_data = {
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'scheduler_state_dict': scheduler.state_dict(),
                    'best_iou': best_iou,
                    'best_epoch': best_epoch,
                    'trained_domains': trained_domains,
                    'config': {
                        'use_adapter': use_adapter,
                        'use_progressive': use_progressive,
                        'use_v4': use_progressive,
                        'use_causal': use_causal
                    }
                }
                torch.save(checkpoint_data, os.path.join(output_dir, 'checkpoint.pth'))
                torch.save(checkpoint_data, os.path.join(output_dir, f'model_epoch_{epoch}.pth'))

        msg = f'Epoch {epoch} completed (no improve: {epochs_no_improve}/{patience})'
        print(msg)
        write_log(msg)
        
        if epochs_no_improve >= patience:
            msg = f'\n⏹️  Early Stopping!  {patience} epoch\n   epoch: {best_epoch}, IoU: {best_iou:.4f}'
            print(msg)
            write_log(msg)
            break
        
    time_elapsed = time.time() - since
    summary_msg = (
        f'\n{"="*80}\n'
        f'✅ Training Complete!\n'
        f'{"="*80}\n'
        f'⏱️  Time: {time_elapsed // 60:.0f}m {time_elapsed % 60:.0f}s\n'
        f'🏆 Best val IoU: {best_iou:.4f} (epoch {best_epoch})'
    )
    print(summary_msg)
    write_log(summary_msg)
    print(f'🎯 Test domain: {test_domain_name} (unseen)')
    print(f'📁 Saved to: {output_dir}')
    print(f'{"="*80}')
    
    model.load_state_dict(best_model_wts)
    
    checkpoint = {
        'model_state_dict': model.state_dict(),
        'domain_freq_stats': {},
        'trained_domains': trained_domains,
        'best_iou': best_iou,
        'best_epoch': best_epoch,
        'config': {
            'use_adapter': use_adapter,
            'use_progressive': use_progressive,
            'use_v4': use_progressive,
            'use_causal': use_causal
        }
    }
    torch.save(checkpoint, os.path.join(output_dir, 'final_checkpoint.pth'))
    print(f"✅ :  +  → {output_dir}/final_checkpoint.pth")
    
    df_train = pd.DataFrame({
        'epoch': range(len(Loss_list['train'])),
        'loss': Loss_list['train'],
        'iou': Accuracy_list['train']
    })
    df_train.to_csv(os.path.join(output_dir, 'train_data.csv'), index=False)
    
    df_valid = pd.DataFrame({
        'epoch': range(len(Loss_list['valid'])),
        'loss': Loss_list['valid'],
        'iou': Accuracy_list['valid']
    })
    df_valid.to_csv(os.path.join(output_dir, 'valid_data.csv'), index=False)
    
    df_test = pd.DataFrame({
        'epoch': range(len(Loss_list['test'])),
        'loss': Loss_list['test'],
        'iou': Accuracy_list['test']
    })
    df_test.to_csv(os.path.join(output_dir, 'test_data.csv'), index=False)
    
    plt.figure(figsize=(12, 4))
    
    plt.subplot(1, 2, 1)
    plt.plot(Loss_list['train'], label='Train Loss')
    plt.plot(Loss_list['valid'], label='Valid Loss')
    plt.plot(Loss_list['test'], label='Test Loss')
    plt.title('Loss')
    plt.legend()
    
    plt.subplot(1, 2, 2)
    plt.plot(Accuracy_list['train'], label='Train IoU')
    plt.plot(Accuracy_list['valid'], label='Valid IoU')
    plt.plot(Accuracy_list['test'], label='Test IoU')
    plt.title('IoU')
    plt.legend()
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'training_curves.png'))
    plt.close()
    
    return model, Loss_list, Accuracy_list

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=' (LODO)')
    parser.add_argument('--data_config', type=str, required=True, 
                       help='LODO (e.g., config_dg_test_chase.json)')
    parser.add_argument('--sam_pretrain', type=str, default='../sam_vit_b_01ec64.pth')
    parser.add_argument('--batch', type=int, default=2)
    parser.add_argument('--lr', type=float, default=0.0001)
    parser.add_argument('--epoch', type=int, default=100)
    parser.add_argument('--output_dir', type=str, required=True)
    parser.add_argument('--use_adapter', type=str, default='True',
                        help='Enable multi-domain adapter module (True/False)')
    parser.add_argument('--use_progressive', type=str, default='True', help='Progressive (True/False)')
    parser.add_argument('--use_causal', type=str, default='False', help='CSM-SAM (True/False)')
    parser.add_argument('--data_root', type=str, default='data',
                       help=' ( images/  masks/ )')
    parser.add_argument('--resume_from', type=str, help='checkpoint')
    args = parser.parse_args()
    
    use_adapter = args.use_adapter.lower() == 'true'
    use_progressive = args.use_progressive.lower() == 'true'
    use_causal = args.use_causal.lower() == 'true'

    os.makedirs(args.output_dir, exist_ok=True)

    print("\n" + "="*80)
    print("🚀  (Leave-One-Domain-Out)")
    print("="*80)

    with open(args.data_config, 'r') as f:
        data_config = json.load(f)
        train_files = data_config['train']
        val_files = data_config['valid']
        test_files = data_config['test']
        trained_domains = data_config['trained_domains']
        test_domain = data_config['test_domain']
        test_domain_name = data_config['test_domain_name']
    
    print(f"📊 :")
    print(f"  : {len(train_files)}  (: {trained_domains})")
    print(f"  : {len(val_files)} ")
    print(f"  : {len(test_files)}  ({test_domain_name}, unseen)")
    
    DOMAIN_MAP = {'CHASE': 0, 'DRIVE': 1, 'RECOVERY': 2, 'STARE': 3}
    train_domain_list = {}
    val_domain_list = {}
    
    for domain_name, domain_id in DOMAIN_MAP.items():
        if domain_id in trained_domains:
            train_domain_list[domain_id] = [f for f in train_files if domain_name in f]
            val_domain_list[domain_id] = [f for f in val_files if domain_name in f]
    
    print(f"  : ", end='')
    for domain_id in trained_domains:
        domain_name = [k for k, v in DOMAIN_MAP.items() if v == domain_id][0]
        print(f"{domain_name}({len(train_domain_list[domain_id])})", end=' ')
    print()

    print("💡  ( + OneOf /)，。")
    train_transform = A.Compose([
        A.Resize(1024, 1024),
        A.HorizontalFlip(p=0.5),
        A.ShiftScaleRotate(shift_limit=0.05, scale_limit=0.1, rotate_limit=15, border_mode=0, p=0.3),
        
        A.OneOf([
            A.RandomBrightnessContrast(brightness_limit=0.15, contrast_limit=0.15, p=1.0),
            A.HueSaturationValue(hue_shift_limit=10, sat_shift_limit=15, val_shift_limit=10, p=1.0),
            A.RandomGamma(gamma_limit=(90, 110), p=1.0),
        ], p=0.4),
        
        A.OneOf([
            A.GaussNoise(var_limit=(10.0, 30.0), p=1.0),
            A.GaussianBlur(blur_limit=(3, 5), p=1.0),
        ], p=0.2),
        
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensor()
    ], additional_targets={'mask2': 'mask'})
    
    train_dataset = BinaryLoader(args.data_root, train_files, train_transform,
                                 domain_list=train_domain_list)
        
    val_dataset = BinaryLoader(args.data_root, val_files, A.Compose([
        A.Resize(1024, 1024),
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensor()
        ], 
        additional_targets={'mask2': 'mask'}), domain_list=val_domain_list)
        
    test_dataset = BinaryLoader(args.data_root, test_files, A.Compose([
        A.Resize(1024, 1024),
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensor()
        ], 
        additional_targets={'mask2': 'mask'}), domain_list={test_domain: test_files})
    
    train_loader = torch.utils.data.DataLoader(
        dataset=train_dataset, 
        batch_size=args.batch, 
        shuffle=True, 
        drop_last=True,
        num_workers=4,
        pin_memory=True,
        prefetch_factor=4,
        persistent_workers=True
    )
    val_loader = torch.utils.data.DataLoader(
        dataset=val_dataset, 
        batch_size=2,
        num_workers=4,
        pin_memory=True,
        prefetch_factor=4,
        persistent_workers=True
    )
    test_loader = torch.utils.data.DataLoader(
        dataset=test_dataset, 
        batch_size=2,
        num_workers=4,
        pin_memory=True,
        prefetch_factor=4,
        persistent_workers=True
    )
    
    dataloaders = {'train': train_loader, 'valid': val_loader, 'test': test_loader}

    a_icon = '✓' if use_adapter else '✗'
    p_icon = '✓' if use_progressive else '✗'
    c_icon = '✓' if use_causal else '✗'
    print(f"\n🚀  CSM-SAM  (Adapter: {a_icon}, Progressive V4: {p_icon}, Causal: {c_icon})")
    
    model = SAMB(
        img_size=1024,
        use_wavelet=True,
        use_adapter=use_adapter,
        use_progressive=use_progressive,
        use_v4=True if use_progressive else False,
        use_causal=use_causal
    )

    encoder_dict = torch.load(args.sam_pretrain)
    
    pre_dict = {k: v for k, v in encoder_dict.items() if list(k.split('.'))[0] == 'image_encoder'}
    model.load_state_dict(pre_dict, strict=False)

    pre_dict = {k: v for k, v in encoder_dict.items() if list(k.split('.'))[0] == 'prompt_encoder'}
    model.load_state_dict(pre_dict, strict=False)

    if torch.cuda.device_count() > 1:
        model = nn.DataParallel(model)

    model = model.cuda()

    start_epoch = 0
    if args.resume_from and os.path.exists(args.resume_from):
        print(f"🔄 checkpoint: {args.resume_from}")
        checkpoint = torch.load(args.resume_from)
        model.load_state_dict(checkpoint['model_state_dict'])
        start_epoch = checkpoint.get('epoch', 0) + 1
        print(f"   epoch {start_epoch}")
    elif args.resume_from:
        print(f"⚠️  checkpoint: {args.resume_from}")
        print("   ")

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"📦 : {trainable/1e6:.1f}M/{total/1e6:.1f}M ({trainable/total*100:.0f}%)")

    if use_causal:
        criterion_mask = CausalCombinedLoss(w_seg=1.0, w_topo=0.1, w_mine=0.1, w_domain=0.3)
        print("🧬 : Dice+Focal + 0.1*clDice + 0.1*MINE + 0.3*Domain")
        
        optimizer_grouped_parameters = [
            {'params': [p for n, p in model.named_parameters() if 'image_encoder' in n and p.requires_grad], 'lr': args.lr * 0.1},
            {'params': [p for n, p in model.named_parameters() if 'causal_encoder' in n and p.requires_grad], 'lr': args.lr},
            {'params': [p for n, p in model.named_parameters() if 'mine_estimator' in n and p.requires_grad], 'lr': args.lr},
            {'params': [p for n, p in model.named_parameters() if 'csa' in n and p.requires_grad], 'lr': args.lr},
            {'params': [p for n, p in model.named_parameters() if not any(nd in n for nd in ['image_encoder', 'causal_encoder', 'mine_estimator', 'csa']) and p.requires_grad], 'lr': args.lr}
        ]
        optimizer = torch.optim.Adam(optimizer_grouped_parameters, lr=args.lr)
    else:
        criterion_mask = CausalCombinedLoss(w_seg=1.0, w_topo=0.2, w_mine=0.0, w_domain=0.0)
        print("🧬 : Dice+Focal + 0.2*clDice ()")
        optimizer = torch.optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=args.lr)
        
    exp_lr_scheduler = lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epoch, eta_min=1e-7)
    
    print("="*80)
    print(f"▶️   {args.epoch} Epochs...")
    model, Loss_list, Accuracy_list = train_model(
        model, criterion_mask, optimizer, exp_lr_scheduler, 
        dataloaders, num_epochs=args.epoch, output_dir=args.output_dir,
        trained_domains=trained_domains, test_domain_name=test_domain_name
    )
