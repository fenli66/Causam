# CauSAM: Causal Disentanglement of Structure and Environment for Domain-Generalized Retinal Vessel Segmentation

Official PyTorch implementation of **CauSAM**, a domain generalization framework for robust retinal vessel segmentation. CauSAM explicitly disentangles invariant anatomical structures from device-specific styles using the Segment Anything Model (SAM).



## Quick Start

**1. Installation**
```bash
pip install -r requirements.txt
```

**2. Data Preparation**  
Download DRIVE, STARE, CHASE_DB1, and RECOVERY-FA19 datasets.

**3. Pre-trained Models**  
Download the official SAM ViT-B pre-trained weights (`sam_vit_b_01ec64.pth`) from the [Segment Anything repository](https://github.com/facebookresearch/segment-anything#model-checkpoints) and place it in the `pretrained/` directory.
```bash
mkdir -p pretrained
wget https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth -P pretrained/
```

**4. Training**

```bash
python train.py --config configs/your_config.yaml
# Or use batch scripts: ./run_experiments.sh
```

**5. Evaluation**
```bash
python eval.py --checkpoint path/to/checkpoint.pth
```