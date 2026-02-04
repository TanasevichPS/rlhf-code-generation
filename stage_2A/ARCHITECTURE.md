# Stage 2A - Model Architecture & Training Information

## Overview

Stage 2A introduces **contrastive learning** with an improved reward function design to enhance the discriminative capacity of the reward model.

---

## Model / Architecture

**CodeBERT-base + Contrastive Projection Layer**

```
┌─────────────────────────────────────────────────────────────────┐
│                    Stage 2A Architecture                        │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  Input: (Prompt, Response) pairs                                │
│           │                                                     │
│           ▼                                                     │
│  ┌─────────────────────────────────────────┐                   │
│  │       CodeBERT-base Encoder             │                   │
│  │       (microsoft/codebert-base)         │                   │
│  │       - 12 Transformer layers           │                   │
│  │       - 768 hidden size                 │                   │
│  │       - 12 attention heads              │                   │
│  │       - 125M parameters                 │                   │
│  └─────────────────────────────────────────┘                   │
│           │                                                     │
│           ▼                                                     │
│  ┌─────────────────────────────────────────┐                   │
│  │     Contrastive Projection Head         │                   │
│  │     - Linear(768 → 768)                 │                   │
│  │     - LayerNorm(768)                    │                   │
│  │     - GELU activation                   │                   │
│  │     - Dropout(0.1)                      │                   │
│  │     - Linear(768 → 256)                 │                   │
│  │     - L2 Normalization                  │                   │
│  └─────────────────────────────────────────┘                   │
│           │                                                     │
│           ▼                                                     │
│  ┌─────────────────────────────────────────┐                   │
│  │         Reward Head                      │                   │
│  │     - Linear(768*2 → 768)               │                   │
│  │     - LayerNorm + GELU + Dropout        │                   │
│  │     - Linear(768 → 384)                 │                   │
│  │     - LayerNorm + GELU + Dropout        │                   │
│  │     - 3x Linear(384 → 1)                │                   │
│  │       (Consistent, Correct, Useful)     │                   │
│  └─────────────────────────────────────────┘                   │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

---

## Model + Training Information

### Parameter Count

| Component | Parameters |
|-----------|------------|
| CodeBERT-base Encoder | 124,697,433 (~125M) |
| Contrastive Projection Head | 788,480 (~0.8M) |
| Reward Head | 1,181,955 (~1.2M) |
| **Total** | **~127M parameters** |

### Contrastive Learning Configuration

| Parameter | Value |
|-----------|-------|
| Projection Dimension | 256 |
| Margin (for contrastive loss) | 1.0 |
| Temperature (for InfoNCE) | 0.07 |
| Frozen Encoder Layers | 4 (bottom layers) |

### Loss Functions

1. **Maximum Contrastive Loss (Primary)**
   ```
   L = (1-y) * d² + y * max(0, margin-d)²
   ```
   Where:
   - `d` = Euclidean distance between embeddings
   - `y` = Binary label (0=similar, 1=dissimilar)
   - `margin` = 1.0 (minimum distance for dissimilar pairs)

2. **InfoNCE Loss (Auxiliary)**
   ```
   L_InfoNCE = -log(exp(sim(q,k+)/τ) / Σexp(sim(q,ki)/τ))
   ```
   Where τ = 0.07 (temperature)

3. **Combined Loss**
   ```
   L_total = contrastive_weight * L_contrastive + reward_weight * L_reward
   ```
   Default weights: 0.5 each

### Training Configuration

| Parameter | Value |
|-----------|-------|
| Epochs | 20 |
| Batch Size | 8 |
| Effective Batch Size | 32 (with gradient accumulation) |
| Learning Rate | 2e-5 |
| Weight Decay | 0.01 |
| Warmup Ratio | 0.1 |
| Max Gradient Norm | 1.0 |
| Gradient Accumulation Steps | 4 |
| Mixed Precision (AMP) | Enabled |
| EMA Decay | 0.999 |
| Label Smoothing | 0.1 |

### Training Data

| Source | Notes |
|--------|-------|
| Aggregated SFT dataset | `datasets_for_training/sft_dataset.csv` (T2C-CoNaLa + T2T-SO) |
| Extra SFT JSONL | `conala-corpus/conala-train.jsonl`, `conala-corpus/conala-test.jsonl` |
| Synthetic negatives | Mismatched prompt/answer pairs (ratio configurable) |

### Results (20 Epochs)

Results depend on the dataset size, negative sampling ratio, and hardware. See the
generated outputs in `stage_2A/outputs/` for run-specific metrics such as reward
accuracy, reward gap, and validation loss.

### Training Time

- **Total Duration**: ~290 minutes (~4.8 hours)
- **Hardware**: CPU (Intel)
- **Per Epoch**: ~14 minutes

---

## Key Innovations

1. **Contrastive Embedding Space**: The model learns to cluster high-quality code solutions together while pushing low-quality ones apart.

2. **Multi-head Reward Prediction**: Separate heads for Consistent, Correct, and Useful scores allow fine-grained quality assessment.

3. **Hard Negative Mining**: During training, the model focuses on challenging cases where quality differences are subtle.

---

## Files

- `contrastive_model.py` - Model architecture implementation
- `train.py` - Training pipeline
- `metrics.py` - Evaluation metrics (BERTScore, BLEU, CodeBLEU, ROUGE, RUBY)
- `data_loader.py` - Data loading and preprocessing
- `config.py` - Configuration classes
