# Gradient-Based Meta-Learning with Fast Adaptation Weights for Robust Multi-Centre Polyp Segmentation

## Complete Implementation Guide — MSc Computer Science Project

---

## 1. Project Overview

### 1.1 Problem Statement
Colorectal polyps are precursors to colorectal cancer, the third most common cancer worldwide. Automated polyp segmentation from colonoscopy images is critical for early detection. However, models trained on data from one medical centre often **fail to generalize** to data from other centres due to differences in:
- Endoscope equipment and imaging protocols
- Patient demographics and polyp appearance
- Image resolution, lighting, and colour distribution

This **domain shift** problem makes single-centre models unreliable in real clinical deployment.

### 1.2 Proposed Solution
We propose a **Gradient-Based Meta-Learning** framework (inspired by MAML — Model-Agnostic Meta-Learning) with **Fast Adaptation Weights** that:
1. Learns a robust initialization across multiple centre distributions
2. Rapidly adapts to new/unseen centres with only a few gradient steps
3. Maintains strong baseline performance across all centres simultaneously

### 1.3 Key Contributions
1. A meta-learning framework specifically designed for multi-centre medical image segmentation
2. Fast Adaptation Weight (FAW) module that modulates feature representations for centre-specific adaptation
3. Comprehensive evaluation across 5 benchmark polyp datasets from different centres
4. Ablation studies demonstrating the contribution of each component

---

## 2. Literature Review (Key References)

### Meta-Learning
- **MAML** (Finn et al., 2017): Model-Agnostic Meta-Learning for Fast Adaptation of Deep Networks
- **Reptile** (Nichol et al., 2018): A Scalable Meta-Learning Algorithm
- **Meta-SGD** (Li et al., 2017): Learning to Learn Quickly for Few-Shot Learning
- **ANIL** (Raghu et al., 2020): Almost No Inner Loop — understanding MAML representations

### Polyp Segmentation
- **PraNet** (Fan et al., 2020): Parallel Reverse Attention Network for Polyp Segmentation
- **UACANet** (Kim et al., 2021): Uncertainty Augmented Context Attention
- **Polyp-PVT** (Dong et al., 2023): Polyp Segmentation with Pyramid Vision Transformers
- **SSFormer** (Wang et al., 2022): Stepwise Feature Aggregation with Vision Transformer

### Domain Generalization in Medical Imaging
- **DoFE** (Wang et al., 2020): Domain-oriented Feature Embedding
- **FedDG** (Liu et al., 2021): Federated Domain Generalization
- **SAML** (Liu et al., 2020): Shape-Aware Meta-Learning for Cross-Domain Few-Shot Segmentation

---

## 3. Datasets

### 3.1 Multi-Centre Polyp Datasets

| Dataset | Centre/Source | Images | Resolution | Notes |
|---------|---------------|--------|------------|-------|
| **Kvasir-SEG** | Vestre Viken Health Trust, Norway | 1,000 | 332×487 to 1920×1072 | Diverse polyp sizes |
| **CVC-ClinicDB** | Hospital Clinic, Barcelona | 612 | 384×288 | Standard colonoscopy |
| **CVC-ColonDB** | Hospital Clinic, Barcelona | 380 | 574×500 | Different equipment |
| **ETIS-LaribPolypDB** | Larib, France | 196 | 1225×966 | Challenging small polyps |
| **CVC-300** | Hospital Clinic, Barcelona | 60 | 574×500 | Test-only benchmark |

### 3.2 Download Links
- Kvasir-SEG: https://datasets.simula.no/kvasir-seg/
- CVC-ClinicDB: https://polyp.grand-challenge.org/CVCClinicDB/
- Others: Available through the PraNet repository or SUN database

### 3.3 Data Organization
```
data/
├── CVC-ClinicDB/
│   ├── images/
│   └── masks/
├── Kvasir-SEG/
│   ├── images/
│   └── masks/
├── CVC-ColonDB/
│   ├── images/
│   └── masks/
├── ETIS-LaribPolypDB/
│   ├── images/
│   └── masks/
└── CVC-300/
    ├── images/
    └── masks/
```

---

## 4. Methodology

### 4.1 Architecture Overview

```
┌─────────────────────────────────────────────────────────┐
│                    META-LEARNING FRAMEWORK                │
│                                                          │
│  ┌──────────┐    ┌──────────────┐    ┌──────────────┐   │
│  │  Encoder  │───▶│  FAW Module  │───▶│   Decoder    │   │
│  │ (ResNet34/│    │ (Fast Adapt  │    │ (U-Net style │   │
│  │  PVTv2)   │    │  Weights)    │    │  + ASPP)     │   │
│  └──────────┘    └──────────────┘    └──────────────┘   │
│       │                │                     │           │
│       │         ┌──────┴──────┐              │           │
│       │         │  Task-Spec  │              │           │
│       │         │  Modulation │              │           │
│       │         │  γ_t, β_t   │              │           │
│       │         └─────────────┘              │           │
│       │                                      │           │
│  ┌────┴────────────────────────────────┬─────┘           │
│  │         MAML Inner Loop             │                 │
│  │  θ' = θ - α∇_θ L_task(f_θ)        │                 │
│  │  with FAW: θ' = θ - α·w ⊙ ∇_θ L   │                 │
│  └─────────────────────────────────────┘                 │
│                                                          │
│  ┌─────────────────────────────────────────────┐         │
│  │         MAML Outer Loop                      │         │
│  │  θ ← θ - β∇_θ Σ L_task(f_θ')               │         │
│  └─────────────────────────────────────────────┘         │
└─────────────────────────────────────────────────────────┘
```

### 4.2 Components

#### A. Segmentation Backbone
- **Encoder**: ResNet-34 (pretrained on ImageNet) or PVT-v2-B2
- **Decoder**: U-Net-style decoder with skip connections
- **ASPP Module**: Atrous Spatial Pyramid Pooling for multi-scale context

#### B. Fast Adaptation Weight (FAW) Module
The FAW module learns **per-parameter learning rates and modulation factors**:
- Feature-wise affine transformation: `x' = γ_t * x + β_t`
- Per-parameter adaptive learning rates: `α_i` for each parameter group
- Gradient scaling: modulates gradient magnitude during inner-loop adaptation

#### C. Meta-Learning Algorithm (Modified MAML)
**Inner Loop** (task-specific adaptation):
```
For each task T_i (centre-specific mini-batch):
    1. Sample support set S_i and query set Q_i
    2. Compute loss on S_i: L_S = BCE + Dice(f_θ(S_i))
    3. Compute adapted params: θ'_i = θ - α · w ⊙ ∇_θ L_S
       where w are the fast adaptation weights
```

**Outer Loop** (meta-optimization):
```
Update θ using query set losses with adapted parameters:
    θ ← θ - β ∇_θ Σ_i L_Q(f_θ'_i(Q_i))
```

### 4.3 Loss Function
Combined loss with deep supervision:
```
L_total = λ₁·L_BCE + λ₂·L_Dice + λ₃·L_Focal
```
Where:
- L_BCE: Binary Cross-Entropy for pixel-level classification
- L_Dice: Dice Loss for region-level overlap
- L_Focal: Focal Loss for hard example mining

### 4.4 Training Strategy
- **Leave-One-Centre-Out (LOCO)**: Train on N-1 centres, test on held-out centre
- **Meta-batch**: Sample tasks from different centres
- **Inner steps**: 3-5 gradient steps for adaptation
- **Outer optimizer**: Adam with cosine annealing

---

## 5. Evaluation Metrics

| Metric | Formula | Description |
|--------|---------|-------------|
| **Dice** | 2·|P∩G| / (|P|+|G|) | Region overlap |
| **IoU (Jaccard)** | |P∩G| / |P∪G| | Intersection over Union |
| **Precision** | TP / (TP + FP) | Positive predictive value |
| **Recall** | TP / (TP + FN) | Sensitivity |
| **F2-Score** | 5·P·R / (4·P + R) | Weighted F-measure |
| **MAE** | Σ|P - G| / N | Mean Absolute Error |

---

## 6. Experimental Design

### 6.1 Experiments to Run

1. **Baseline Comparisons**
   - Standard U-Net trained on all centres combined
   - PraNet baseline
   - U-Net + vanilla MAML (no FAW)

2. **Proposed Method**
   - U-Net + MAML + FAW (full method)
   - With ResNet-34 encoder
   - With PVT-v2 encoder

3. **Cross-Centre Generalization (LOCO)**
   - Train on 3 centres → test on each held-out centre
   - Measure adaptation speed (performance vs. number of inner steps)

4. **Ablation Studies**
   - Without FAW module
   - Without ASPP
   - Different number of inner-loop steps (1, 3, 5, 7)
   - Different inner learning rates
   - Effect of support set size

5. **Few-Shot Adaptation**
   - Fine-tune on k={1, 5, 10, 20} images from new centre
   - Compare adaptation speed: MAML+FAW vs. standard fine-tuning

### 6.2 Hyperparameters

| Parameter | Value |
|-----------|-------|
| Image size | 352 × 352 |
| Meta-batch size | 4 (tasks per meta-step) |
| Support set size | 8 images per task |
| Query set size | 8 images per task |
| Inner learning rate (α) | 0.01 |
| Outer learning rate (β) | 1e-4 |
| Inner steps | 5 |
| Epochs | 100 |
| Optimizer (outer) | Adam (β₁=0.9, β₂=0.999) |
| Scheduler | Cosine annealing, T_max=100 |
| Weight decay | 1e-4 |

---

## 7. Project Timeline (Suggested)

| Week | Task |
|------|------|
| 1-2 | Dataset preparation, EDA, baseline U-Net |
| 3-4 | Implement MAML training loop |
| 5-6 | Design and integrate FAW module |
| 7-8 | Full training + LOCO experiments |
| 9-10 | Ablation studies + few-shot experiments |
| 11-12 | Results analysis, visualization, thesis writing |

---

## 8. File Structure

```
meta_polyp_seg/
├── configs/
│   └── config.yaml              # All hyperparameters
├── data/
│   ├── datasets.py              # Dataset classes
│   └── transforms.py            # Data augmentation
├── models/
│   ├── encoder.py               # ResNet/PVT encoder
│   ├── decoder.py               # U-Net decoder + ASPP
│   ├── faw_module.py            # Fast Adaptation Weights
│   └── meta_seg_model.py        # Full segmentation model
├── meta_learning/
│   ├── maml.py                  # MAML algorithm
│   ├── task_sampler.py          # Multi-centre task sampling
│   └── inner_loop.py            # Inner loop logic
├── losses/
│   └── seg_losses.py            # BCE + Dice + Focal
├── utils/
│   ├── metrics.py               # Dice, IoU, etc.
│   └── visualization.py         # Result plotting
├── train_baseline.py            # Standard training
├── train_meta.py                # Meta-learning training
├── evaluate.py                  # Evaluation script
└── PROJECT_GUIDE.md             # This file
```
