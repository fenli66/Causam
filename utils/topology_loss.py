""""""

import torch
import torch.nn as nn
import torch.nn.functional as F

def soft_erode(img: torch.Tensor) -> torch.Tensor:
    """"""
    if len(img.shape) == 4:
        p1 = -F.max_pool2d(-img, (3, 1), (1, 1), (1, 0))
        p2 = -F.max_pool2d(-img, (1, 3), (1, 1), (0, 1))
        return torch.min(p1, p2)
    else:
        p1 = -F.max_pool1d(-img, 3, 1, 1)
        return p1

def soft_dilate(img: torch.Tensor) -> torch.Tensor:
    """"""
    if len(img.shape) == 4:
        return F.max_pool2d(img, (3, 3), (1, 1), (1, 1))
    else:
        return F.max_pool1d(img, 3, 1, 1)

def soft_open(img: torch.Tensor) -> torch.Tensor:
    """"""
    return soft_dilate(soft_erode(img))

def soft_skeletonize(img: torch.Tensor, num_iter: int = 10) -> torch.Tensor:
    """"""
    img_original = img.clone()
    skel = F.relu(img - soft_open(img))
    
    for _ in range(num_iter):
        img = soft_erode(img)
        delta = F.relu(img - soft_open(img))
        skel = skel + F.relu(delta - skel * delta)
    
    return skel

class SoftClDice(nn.Module):
    """"""
    def __init__(self, num_iter: int = 10, smooth: float = 1.0):
        super().__init__()
        self.num_iter = num_iter
        self.smooth = smooth
    
    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """"""
        skel_pred = soft_skeletonize(pred, self.num_iter)
        skel_target = soft_skeletonize(target, self.num_iter)
        
        tprec = ((skel_pred * target).sum() + self.smooth) / \
                (skel_pred.sum() + self.smooth)
        
        tsens = ((skel_target * pred).sum() + self.smooth) / \
                (skel_target.sum() + self.smooth)
        
        # clDice = harmonic mean of tprec and tsens
        cl_dice = 2.0 * (tprec * tsens) / (tprec + tsens + 1e-7)
        
        return 1.0 - cl_dice

class CombinedLoss(nn.Module):
    """"""
    def __init__(self, w_seg: float = 1.0, w_topo: float = 0.5,
                 w_mine: float = 0.1, w_domain: float = 1.0, cldice_iter: int = 10):
        super().__init__()
        self.w_seg = w_seg
        self.w_topo = w_topo
        self.w_mine = w_mine
        self.w_domain = w_domain
        
        self.seg_loss = BinaryMaskLoss()
        self.topo_loss = SoftClDice(num_iter=cldice_iter)
        self.domain_loss_fn = nn.CrossEntropyLoss()
    
    def forward(self, pred: torch.Tensor, target: torch.Tensor,
                mi_estimate: torch.Tensor = None,
                domain_logits: torch.Tensor = None,
                domain_labels: torch.Tensor = None) -> dict:
        """"""
        l_seg = self.seg_loss(pred, target)
        l_topo = self.topo_loss(pred, target)
        
        total = self.w_seg * l_seg + self.w_topo * l_topo
        
        l_mine = torch.tensor(0.0, device=pred.device)
        if mi_estimate is not None:
            l_mine = -mi_estimate
            total = total + self.w_mine * l_mine
            
        l_domain = torch.tensor(0.0, device=pred.device)
        if domain_logits is not None and domain_labels is not None:
            l_domain = self.domain_loss_fn(domain_logits, domain_labels)
            total = total + self.w_domain * l_domain
        
        return {
            'total': total,
            'seg': l_seg,
            'topo': l_topo,
            'mine': l_mine,
            'domain': l_domain,
        }

class BinaryMaskLoss(nn.Module):
    """"""
    def __init__(self, weight=0.8):
        super().__init__()
        self.weight = weight

    def forward(self, inputs, targets, smooth=1):
        intersection = (inputs * targets).sum()
        dice = (2. * intersection + smooth) / (inputs.sum() + targets.sum() + smooth)
        dice_score = 1 - dice

        BCE = F.binary_cross_entropy(inputs, targets, reduction='mean')
        BCE_EXP = torch.exp(-BCE)
        focal_loss = 0.8 * (1 - BCE_EXP) ** 2 * BCE

        return self.weight * dice_score + (1 - self.weight) * focal_loss

# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
if __name__ == '__main__':
    print("=" * 60)
    print("Topology-Aware Loss ")
    print("=" * 60)

    pred = torch.sigmoid(torch.randn(2, 1, 256, 256))
    target = (torch.rand(2, 1, 256, 256) > 0.7).float()

    cldice = SoftClDice(num_iter=10)
    loss_topo = cldice(pred, target)
    print(f"  ✓ clDice loss: {loss_topo.item():.4f}")

    combined = CombinedLoss(w_seg=1.0, w_topo=0.5, w_mine=0.1)
    mi_fake = torch.tensor(0.5)
    losses = combined(pred, target, mi_estimate=mi_fake)
    print(f"  ✓ Total: {losses['total'].item():.4f}")
    print(f"    Seg:  {losses['seg'].item():.4f}")
    print(f"    Topo: {losses['topo'].item():.4f}")
    print(f"    MINE: {losses['mine'].item():.4f}")

    pred_raw = torch.randn(2, 1, 64, 64, requires_grad=True)
    pred_g = torch.sigmoid(pred_raw)
    target_g = (torch.rand(2, 1, 64, 64) > 0.7).float()
    loss = cldice(pred_g, target_g)
    loss.backward()
    print(f"  ✓ clDice : grad_norm={pred_raw.grad.norm().item():.4f}")

    print("\n✅ ！")
    print("=" * 60)
