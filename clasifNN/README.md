# Stage 4A: MLP-Based Reward Model

## Overview

Stage 4A implements a **lightweight Multi-Layer Perceptron (MLP)** trained on 3,146-dimensional feature vectors to act as a reward model. This demonstrates that a compact architecture can effectively capture human or synthetic judgment variance while maintaining high inference speeds.

---

## Model Summary

| Component | Model | Parameters | Trainable |
|-----------|-------|------------|-----------|
| Embedding | CodeBERT-base | ~125M | Frozen |
| MLP Classifier | Multi-Head | **~3M** | **Yes** |
| **Total** | | ~128M | ~3M |

## Architecture Summary

**Input Features (3,146 dimensions):**
- Question Embedding (768)
- Answer Embedding (768)
- Absolute Difference (768)
- Element-wise Product (768)
- Additional Features (74)

**MLP Output:**
- Consistent Score (0-1)
- Correct Score (0-1)
- Useful Score (0-1)

## Training Summary

| Parameter | Value |
|-----------|-------|
| Optimizer | AdamW |
| Learning Rate | 1e-3 |
| Batch Size | 32 |
| Epochs | 20 |
| Dropout | 0.2 |
| Loss | BCE (per head) |

> **[See ARCHITECTURE.md](./ARCHITECTURE.md)** for detailed architecture diagram and parameter breakdown.

---

## Stage 4B: Markov Chain Extension

The MLP model can be extended with a **Markov chain** to model dependencies between criteria (Consistency → Agreement → Usefulness) for a more holistic reward computation.

---

## Running the Training

```bash
# Activate conda environment
conda activate rlhfenv

# Run training
python clasifNN/train_improved.py
```

## Variants

| Variant | Description |
|---------|-------------|
| `consist_mlp/` | Consistency-focused training |
| `corct_mlp/` | Correctness-focused training |
| `useful_mlp/` | Usefulness-focused training |

## Key Files

| File | Description |
|------|-------------|
| `model.py` | MultiHeadClassifier implementation |
| `embedding.py` | CodeBERT embedding extraction |
| `dataset.py` | Data loading and features |
| `train_improved.py` | Main training pipeline |
| `integrated_system.py` | End-to-end system |

## Results

| Metric | Value |
|--------|-------|
| Training Accuracy | ~85% |
| Validation Accuracy | ~80% |
| Inference Speed | <1ms/sample |
| Memory Usage | ~500MB |
