# Gradient-Based Meta-Learning with Fast Adaptation Weights for Robust Multi-Centre Polyp Segmentation

**MSc Computer Science Project**

---

## Abstract

Colorectal cancer remains one of the leading causes of cancer-related deaths worldwide, with early detection through polyp identification during colonoscopy being critical for prevention. However, automated polyp segmentation models trained on data from one medical centre often fail when deployed at another due to domain shift caused by differences in imaging equipment, patient demographics, and clinical protocols.

This project proposes a **Model-Agnostic Meta-Learning (MAML)** framework enhanced with a novel **Fast Adaptation Weights (FAW)** module for robust multi-centre polyp segmentation. The approach learns a generalizable model initialization across multiple centres that can rapidly adapt to new, unseen centres with only a few labelled examples. The FAW module introduces three key innovations: (1) learnable per-parameter learning rates, (2) task-conditioned gradient modulation, and (3) FiLM-based feature modulation for centre-specific adaptation.

---

## Project Structure

```
meta_polyp_seg/
├── configs/
│   └── config.yaml              # All hyperparameters and experiment settings
├── data/
│   ├── __init__.py
│   ├── datasets.py              # Multi-centre dataset loaders and episodic sampling
│   └── transforms.py            # Data augmentation pipelines (Albumentations)
├── models/
│   ├── __init__.py
│   ├── encoder.py               # ResNet-34/50 encoder with ASPP module
│   ├── decoder.py               # U-Net decoder with skip connections and deep supervision
│   ├── faw_module.py            # Fast Adaptation Weights module (novel contribution)
│   └── meta_seg_model.py        # Complete segmentation model
├── meta_learning/
│   ├── __init__.py
│   └── maml.py                  # MAML algorithm (inner loop + outer loop)
├── losses/
│   ├── __init__.py
│   └── seg_losses.py            # Combined BCE + Dice + Focal loss
├── utils/
│   ├── __init__.py
│   ├── metrics.py               # Dice, IoU, Precision, Recall, F2, MAE
│   └── visualization.py         # Publication-quality plots and LaTeX tables
├── train_baseline.py            # Standard U-Net training (comparison)
├── train_meta.py                # Meta-learning training with LOCO support
├── evaluate.py                  # Comprehensive evaluation framework
├── setup_verify.py              # Environment and data verification
├── run_experiments.sh           # Master script for all experiments
├── requirements.txt             # Python dependencies
└── README.md                    # This file
```

---

## Methodology

### Problem Statement

Polyp segmentation models suffer from **domain shift** across medical centres due to:
- Different endoscopic imaging equipment (e.g., Olympus vs Fujifilm)
- Varying patient demographics and polyp morphologies
- Different illumination, resolution, and image processing pipelines
- Clinical protocol differences affecting image quality

### Proposed Solution

We formulate multi-centre polyp segmentation as a **meta-learning** problem where each centre represents a distinct task. The model learns to:
1. **Generalize** across centres through meta-optimization
2. **Rapidly adapt** to new centres with few gradient steps

### Architecture Overview

```
Input Image (352×352×3)
        │
        ▼
┌─────────────────┐
│  ResNet-34       │  ← Pretrained ImageNet encoder
│  Encoder         │  → Features at 1/4, 1/8, 1/16, 1/32 resolution
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  ASPP Module     │  ← Multi-scale context (dilations: 6, 12, 18)
│                  │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  FAW Module      │  ← Novel contribution
│  (FiLM-based)    │  → Centre-specific feature modulation
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  U-Net Decoder   │  ← Skip connections + deep supervision
│                  │
└────────┬────────┘
         │
         ▼
   Prediction (352×352×1)
```

### Fast Adaptation Weights (FAW) Module

The FAW module is the **core novel contribution** of this work, consisting of three components:

#### 1. Learnable Per-Parameter Learning Rates
Different layers adapt at different speeds during inner-loop optimization:
```
α_i = exp(β_i)   where β_i is a learned log-learning-rate per stage
```

#### 2. Gradient Modulation
Task-conditioned scaling of gradients allows the model to selectively update parameters based on the current task:
```
g'_i = σ(W_task · z_task) ⊙ g_i
```
where `z_task` is a task embedding derived from the support set features.

#### 3. FiLM-Based Feature Modulation
Feature-wise Linear Modulation (FiLM) applies centre-specific affine transformations:
```
f'_i = γ_task * f_i + β_task
```
where `γ_task` and `β_task` are generated from support set statistics.

### Meta-Learning Framework (MAML)

**Inner Loop (Task-Specific Adaptation):**
```
θ'_i = θ - α · w ⊙ ∇_θ L_support(θ)
```
- Adapts model parameters using support set from a single centre
- 5 gradient steps with FAW-modulated learning rates
- Support set: 4–8 images per task

**Outer Loop (Meta-Optimization):**
```
θ ← θ - β ∇_θ Σ_i L_query(θ'_i)
```
- Optimizes the initialization across all centres
- Evaluates adapted parameters on held-out query set
- Meta-batch: 2–4 tasks per update

### Loss Function

Combined segmentation loss with deep supervision:
```
L_total = λ₁ · L_BCE + λ₂ · L_Dice + λ₃ · L_Focal + L_deep_supervision
```
- **BCE Loss**: Pixel-wise binary cross-entropy (λ₁ = 1.0)
- **Dice Loss**: Region-based overlap (λ₂ = 1.0)
- **Focal Loss**: Hard example mining, γ = 2.0 (λ₃ = 0.5)
- **Deep Supervision**: Auxiliary losses at intermediate decoder stages

---

## Datasets

Five publicly available multi-centre polyp segmentation benchmarks:

| Dataset | Centre | Images | Description |
|---------|--------|--------|-------------|
| **Kvasir-SEG** | Norway (Vestre Viken HF) | 1,000 | Largest polyp dataset, diverse morphologies |
| **CVC-ClinicDB** | Barcelona (Hospital Clinic) | 612 | Standard colonoscopy sequences |
| **CVC-ColonDB** | Barcelona (different equipment) | 380 | Different imaging setup from ClinicDB |
| **ETIS-LaribPolypDB** | France (Larib) | 196 | Challenging early-diagnosis images |
| **CVC-300** | Barcelona (EndoScene) | 60 | Test benchmark for generalization |

### Data Split Configuration

| Role | Centres | Purpose |
|------|---------|---------|
| **Train** | CVC-ClinicDB, Kvasir-SEG, CVC-ColonDB | Meta-training tasks |
| **Validation** | ETIS-LaribPolypDB | Hyperparameter tuning |
| **Test** | CVC-300 | Final evaluation |

### Data Organization

```
data/
├── CVC-ClinicDB/
│   ├── images/          # .png colonoscopy frames
│   └── masks/           # .png binary segmentation masks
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

### Downloading Datasets

The complete dataset bundle is available from the PraNet authors:

**PraNet GitHub**: [github.com/DengPingFan/PraNet](https://github.com/DengPingFan/PraNet)
- **TrainDataset** (Google Drive) — Contains Kvasir-SEG and CVC-ClinicDB
- **TestDataset** (Google Drive) — Contains CVC-ColonDB, ETIS-LaribPolypDB, and CVC-300

Individual downloads:
- Kvasir-SEG: [datasets.simula.no/kvasir-seg](https://datasets.simula.no/kvasir-seg/)
- CVC-ClinicDB: Available via polyp segmentation benchmarks

---

## Installation

### Requirements

- Python 3.8+
- PyTorch 1.12+ with CUDA support
- GPU with 8+ GB VRAM (NVIDIA T4 or better recommended)

### Setup

```bash
# Clone or extract project
cd meta_polyp_seg

# Create virtual environment
python -m venv venv
source venv/bin/activate        # Linux/Mac
# venv\Scripts\activate         # Windows

# Install dependencies
pip install -r requirements.txt

# Verify setup
python setup_verify.py --config configs/config.yaml
```

### Dependencies

```
torch>=1.12.0
torchvision>=0.13.0
albumentations>=1.3.0
opencv-python>=4.5.0
numpy>=1.21.0
pyyaml>=6.0
matplotlib>=3.5.0
seaborn>=0.12.0
scikit-learn>=1.0.0
```

---

## Training

### Step 1: Verify Setup

```bash
python setup_verify.py --config configs/config.yaml
```

This checks dependencies, dataset structure, model creation, and estimates GPU memory requirements.

### Step 2: Baseline Training (Standard U-Net)

```bash
python train_baseline.py --config configs/config.yaml
```

Trains a standard U-Net on all training centres combined (no meta-learning). This serves as the comparison baseline.

- **Duration**: ~2–3 hours on T4 GPU
- **Output**: `outputs/baseline/best_model.pth`

### Step 3: Meta-Learning Training (MAML + FAW)

```bash
python train_meta.py --config configs/config.yaml
```

Trains the proposed meta-learning model with the FAW module.

- **Duration**: ~6–12 hours on T4 GPU
- **Output**: `outputs/meta_faw_*/best_model.pth`

### Step 4: Leave-One-Centre-Out (LOCO) Experiments

```bash
python train_meta.py --config configs/config.yaml --loco CVC-ClinicDB
python train_meta.py --config configs/config.yaml --loco Kvasir-SEG
python train_meta.py --config configs/config.yaml --loco CVC-ColonDB
python train_meta.py --config configs/config.yaml --loco ETIS-LaribPolypDB
python train_meta.py --config configs/config.yaml --loco CVC-300
```

Trains on N-1 centres, tests on the held-out centre. Repeat for each centre.

### Step 5: Run All Experiments

```bash
bash run_experiments.sh
```

Runs baseline, meta-learning, LOCO, and ablation experiments sequentially.

---

## Evaluation

### Full Evaluation

```bash
python evaluate.py --checkpoint outputs/meta_faw_*/best_model.pth --mode full
```

This generates:
- Per-centre metrics (Dice, IoU, Precision, Recall, F2, MAE)
- Adaptation curves (performance vs. inner-loop steps)
- Few-shot adaptation results (k = 1, 5, 10, 20 images)
- Qualitative prediction visualizations
- LaTeX-formatted results tables

### Evaluation Metrics

| Metric | Formula | Description |
|--------|---------|-------------|
| **Dice** | 2\|P∩G\| / (\|P\|+\|G\|) | Region overlap (primary metric) |
| **IoU** | \|P∩G\| / \|P∪G\| | Jaccard similarity index |
| **Precision** | TP / (TP + FP) | Positive predictive value |
| **Recall** | TP / (TP + FN) | Sensitivity / true positive rate |
| **F2-Score** | 5·P·R / (4·P + R) | Weighted harmonic mean |
| **MAE** | Mean(\|P - G\|) | Mean absolute error |

---

## Experiments

### Experiment 1: Baseline vs. Proposed Method

Compares standard U-Net training against MAML + FAW meta-learning across all centres.

### Experiment 2: Leave-One-Centre-Out (LOCO)

Evaluates cross-centre generalization by training on N-1 centres and testing on the held-out centre.

### Experiment 3: Ablation Studies

| Variant | FAW | ASPP | Purpose |
|---------|-----|------|---------|
| Full Model | ✓ | ✓ | Complete proposed method |
| w/o FAW | ✗ | ✓ | Vanilla MAML baseline |
| w/o ASPP | ✓ | ✗ | Impact of multi-scale context |
| w/o both | ✗ | ✗ | Minimal meta-learning |

Additional ablations:
- **Inner steps**: 1, 3, 5, 7, 10 steps
- **Support set size**: 1, 5, 10, 20 images

### Experiment 4: Few-Shot Adaptation

Tests rapid adaptation to new centres with k = {1, 5, 10, 20} labelled examples.

### Experiment 5: Adaptation Curves

Tracks Dice score improvement at each inner-loop gradient step to demonstrate fast adaptation capability.

---

## Hyperparameters

### Model

| Parameter | Value |
|-----------|-------|
| Encoder | ResNet-34 (ImageNet pretrained) |
| Image size | 352 × 352 |
| Decoder channels | [256, 128, 64, 32] |
| ASPP dilations | [6, 12, 18] |
| FAW hidden dim | 64 |

### Meta-Learning

| Parameter | Value |
|-----------|-------|
| Inner learning rate (α) | 0.01 |
| Outer learning rate (β) | 1e-4 |
| Inner steps | 5 |
| Meta-batch size | 2–4 tasks |
| Support set size | 4–8 images/task |
| Query set size | 4–8 images/task |

### Training

| Parameter | Value |
|-----------|-------|
| Epochs | 100 |
| Optimizer | Adam |
| Weight decay | 1e-4 |
| Scheduler | Cosine Annealing |
| Gradient clipping | 1.0 |
| Loss weights (BCE/Dice/Focal) | 1.0 / 1.0 / 0.5 |

---

## Cloud Training (Google Colab / Kaggle)

This project includes ready-to-use notebooks for cloud GPU training:

### Google Colab

- File: `Meta_Polyp_Seg_Colab.ipynb`
- GPU: T4 (free tier) or A100 (Pro)
- Storage: Google Drive for persistent checkpoints
- Runtime: ~4–12 hours GPU/day (free tier)

### Kaggle

- File: `Meta_Polyp_Seg_Kaggle.ipynb`
- GPU: T4 x2 (free)
- Storage: Kaggle Datasets (persistent) + Outputs (downloadable)
- Runtime: 30 hours GPU/week

### Memory Optimization

If out-of-memory errors occur:

```python
FIRST_ORDER = True       # Saves ~40% GPU memory
META_BATCH_SIZE = 1      # Minimum meta-batch
SUPPORT_SIZE = 4         # Smaller support set
QUERY_SIZE = 4           # Smaller query set
```

---

## Results

### Expected Performance

Based on training with the available dataset configuration:

| Method | CVC-300 Dice | ETIS Dice | Avg Dice |
|--------|-------------|-----------|----------|
| Baseline U-Net | ~0.68–0.73 | ~0.55–0.65 | ~0.65–0.70 |
| MAML (vanilla) | ~0.72–0.78 | ~0.60–0.70 | ~0.68–0.74 |
| **MAML + FAW (Ours)** | **~0.75–0.82** | **~0.65–0.75** | **~0.72–0.78** |

*Results depend on dataset completeness and training duration.*

### Outputs

Training produces the following artifacts:

```
outputs/
├── baseline/
│   ├── best_model.pth           # Best baseline checkpoint
│   └── history.json             # Training metrics per epoch
├── meta_faw/
│   ├── best_model.pth           # Best meta-learning checkpoint
│   ├── checkpoint_epoch*.pth    # Periodic checkpoints
│   └── history.json             # Training + evaluation metrics
└── results/
    ├── adaptation_curves.png    # Dice vs. inner-loop steps
    ├── few_shot_curves.png      # Dice vs. number of examples
    ├── predictions_*.png        # Before/after adaptation visuals
    └── results.json             # All numerical results
```

---

## References

### Meta-Learning

1. Finn, C., Abbeel, P., & Levine, S. (2017). **Model-Agnostic Meta-Learning for Fast Adaptation of Deep Networks.** *ICML 2017.*
2. Nichol, A., Achiam, J., & Schulman, J. (2018). **On First-Order Meta-Learning Algorithms.** *arXiv:1803.02999.*
3. Li, Z., Zhou, F., Chen, F., & Li, H. (2017). **Meta-SGD: Learning to Learn Quickly for Few-Shot Learning.** *arXiv:1707.09835.*
4. Raghu, A., Raghu, M., Bengio, S., & Vinyals, O. (2020). **Rapid Learning or Feature Reuse? Towards Understanding the Effectiveness of MAML.** *ICLR 2020.*

### Polyp Segmentation

5. Fan, D.P., Ji, G.P., Zhou, T., et al. (2020). **PraNet: Parallel Reverse Attention Network for Polyp Segmentation.** *MICCAI 2020.*
6. Kim, T., Lee, H., & Kim, D. (2021). **UACANet: Uncertainty Augmented Context Attention for Polyp Segmentation.** *ACM MM 2021.*
7. Dong, B., Wang, W., Fan, D.P., et al. (2023). **Polyp-PVT: Polyp Segmentation with Pyramid Vision Transformers.** *CAAI AI Research 2023.*
8. Wang, W., Xie, E., Li, X., et al. (2022). **SSFormer: Stepped-Scaling Transformer for Polyp Segmentation.** *MICCAI 2022.*

### Domain Generalization in Medical Imaging

9. Wang, S., Yu, L., Li, K., et al. (2020). **DoFE: Domain-oriented Feature Embedding for Generalizable Fundus Image Segmentation.** *IEEE TMI.*
10. Liu, Q., Chen, C., Qin, J., et al. (2021). **FedDG: Federated Domain Generalization on Medical Image Segmentation.** *CVPR 2021.*
11. Liu, Q., Dou, Q., & Heng, P.A. (2020). **Shape-Aware Meta-Learning for Generalizing Prostate MRI Segmentation.** *MICCAI 2020.*

### Datasets

12. Jha, D., et al. (2020). **Kvasir-SEG: A Segmented Polyp Dataset.** *MMM 2020.*
13. Bernal, J., et al. (2015). **WM-DOVA Maps for Accurate Polyp Highlighting in Colonoscopy.** *Computerized Medical Imaging and Graphics.*
14. Silva, J., et al. (2014). **Toward Embedded Detection of Polyps in WCE Images.** *IJCARS.*
15. Vázquez, D., et al. (2017). **A Benchmark for Endoluminal Scene Segmentation of Colonoscopy Images.** *Journal of Healthcare Engineering.*

---

## License

This project is developed for academic research as part of an MSc Computer Science thesis. All datasets used are publicly available research benchmarks. Please cite the original dataset papers if using these datasets.

---

## Acknowledgments

- PraNet authors for the consolidated polyp segmentation benchmark datasets
- PyTorch team for the deep learning framework
- Albumentations library for data augmentation
- ResNet / ImageNet for pretrained encoder weights
