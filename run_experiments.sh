#!/bin/bash
# ============================================================
# run_experiments.sh
# Master script to run all experiments for the project.
# ============================================================

set -e  # Exit on error

echo "============================================"
echo "  Meta-Learning Polyp Segmentation"
echo "  Experiment Runner"
echo "============================================"

# ── Configuration ──
CONFIG="configs/config.yaml"
OUTPUT_BASE="outputs"
TIMESTAMP=$(date +%Y%m%d_%H%M%S)

# ============================================================
# EXPERIMENT 1: BASELINE (Standard U-Net training)
# ============================================================
echo ""
echo "▶ EXPERIMENT 1: Baseline U-Net Training"
echo "─────────────────────────────────────────"
python train_baseline.py \
    --config $CONFIG \
    --output_dir ${OUTPUT_BASE}/baseline_${TIMESTAMP}

# ============================================================
# EXPERIMENT 2: MAML + FAW (Proposed Method)
# ============================================================
echo ""
echo "▶ EXPERIMENT 2: Meta-Learning (MAML + FAW)"
echo "─────────────────────────────────────────"
python train_meta.py \
    --config $CONFIG \
    --output_dir ${OUTPUT_BASE}/meta_faw_${TIMESTAMP}

# ============================================================
# EXPERIMENT 3: LEAVE-ONE-CENTRE-OUT (LOCO)
# ============================================================
echo ""
echo "▶ EXPERIMENT 3: Leave-One-Centre-Out Protocol"
echo "─────────────────────────────────────────"

CENTRES=("CVC-ClinicDB" "Kvasir-SEG" "CVC-ColonDB" "ETIS-LaribPolypDB" "CVC-300")

for CENTRE in "${CENTRES[@]}"; do
    echo ""
    echo "  LOCO: Holding out ${CENTRE}"
    python train_meta.py \
        --config $CONFIG \
        --loco "${CENTRE}" \
        --output_dir ${OUTPUT_BASE}/loco_${CENTRE}_${TIMESTAMP}
done

# ============================================================
# EXPERIMENT 4: ABLATION STUDIES
# ============================================================
echo ""
echo "▶ EXPERIMENT 4: Ablation Studies"
echo "─────────────────────────────────────────"

# 4a: Without FAW (vanilla MAML)
echo "  Ablation: Without FAW"
# Modify config to disable FAW and run
python -c "
import yaml
with open('$CONFIG') as f:
    cfg = yaml.safe_load(f)
cfg['model']['use_faw'] = False
with open('/tmp/config_no_faw.yaml', 'w') as f:
    yaml.dump(cfg, f)
"
python train_meta.py \
    --config /tmp/config_no_faw.yaml \
    --output_dir ${OUTPUT_BASE}/ablation_no_faw_${TIMESTAMP}

# 4b: Without ASPP
echo "  Ablation: Without ASPP"
python -c "
import yaml
with open('$CONFIG') as f:
    cfg = yaml.safe_load(f)
cfg['model']['use_aspp'] = False
with open('/tmp/config_no_aspp.yaml', 'w') as f:
    yaml.dump(cfg, f)
"
python train_meta.py \
    --config /tmp/config_no_aspp.yaml \
    --output_dir ${OUTPUT_BASE}/ablation_no_aspp_${TIMESTAMP}

# 4c: Different inner steps
for STEPS in 1 3 5 7; do
    echo "  Ablation: Inner steps = ${STEPS}"
    python -c "
import yaml
with open('$CONFIG') as f:
    cfg = yaml.safe_load(f)
cfg['meta_learning']['inner_steps'] = $STEPS
with open('/tmp/config_steps_${STEPS}.yaml', 'w') as f:
    yaml.dump(cfg, f)
"
    python train_meta.py \
        --config /tmp/config_steps_${STEPS}.yaml \
        --output_dir ${OUTPUT_BASE}/ablation_steps${STEPS}_${TIMESTAMP}
done

# ============================================================
# EXPERIMENT 5: EVALUATION
# ============================================================
echo ""
echo "▶ EXPERIMENT 5: Full Evaluation"
echo "─────────────────────────────────────────"

BEST_MODEL="${OUTPUT_BASE}/meta_faw_${TIMESTAMP}/best_model.pth"
if [ -f "$BEST_MODEL" ]; then
    python evaluate.py \
        --checkpoint $BEST_MODEL \
        --mode full \
        --output_dir ${OUTPUT_BASE}/final_evaluation_${TIMESTAMP}
else
    echo "  [WARN] Best model not found at $BEST_MODEL"
    echo "  Run individual evaluations after training completes."
fi

echo ""
echo "============================================"
echo "  ALL EXPERIMENTS COMPLETE"
echo "  Results saved to: ${OUTPUT_BASE}/"
echo "============================================"
