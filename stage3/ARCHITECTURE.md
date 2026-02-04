# Stage 3 - Supervised Fine-Tuning (SFT) Data Impact

## Overview

Stage 3 investigates the **impact of SFT dataset size** on model performance. It demonstrates that the size and quality of the supervised fine-tuning dataset is a primary bottleneck in model performance prior to RLHF.

---

## Model / Architecture

**CodeGPT-small + SFT Training**

```
┌─────────────────────────────────────────────────────────────────────────┐
│                    Stage 3: SFT Data Impact Analysis                     │
├─────────────────────────────────────────────────────────────────────────┤
│                                                                          │
│  ┌────────────────────────────────────────────────────────────────────┐ │
│  │              BASE MODEL: CodeGPT-small                              │ │
│  ├────────────────────────────────────────────────────────────────────┤ │
│  │                                                                     │ │
│  │  ┌─────────────────────────────────────┐                           │ │
│  │  │     CodeGPT-small-py                │                           │ │
│  │  │     (microsoft/CodeGPT-small-py)    │                           │ │
│  │  │     - GPT-2 architecture            │                           │ │
│  │  │     - 12 Transformer layers         │                           │ │
│  │  │     - 768 hidden size               │                           │ │
│  │  │     - 12 attention heads            │                           │ │
│  │  │     - ~124M parameters              │                           │ │
│  │  └─────────────────────────────────────┘                           │ │
│  │                                                                     │ │
│  └────────────────────────────────────────────────────────────────────┘ │
│                              │                                           │
│                              ▼                                           │
│  ┌────────────────────────────────────────────────────────────────────┐ │
│  │              SUPERVISED FINE-TUNING                                 │ │
│  ├────────────────────────────────────────────────────────────────────┤ │
│  │                                                                     │ │
│  │  ┌─────────────────────────────────────────────────────────────┐   │ │
│  │  │                    CASE 1: Minimal SFT                       │   │ │
│  │  │                    Dataset: 11 examples                      │   │ │
│  │  │                    Result: Poor generalization               │   │ │
│  │  └─────────────────────────────────────────────────────────────┘   │ │
│  │                                                                     │ │
│  │  ┌─────────────────────────────────────────────────────────────┐   │ │
│  │  │                    CASE 2: Expanded SFT                      │   │ │
│  │  │                    Dataset: 1,247 examples                   │   │ │
│  │  │                    Result: BERTScore ~0.96                   │   │ │
│  │  └─────────────────────────────────────────────────────────────┘   │ │
│  │                                                                     │ │
│  │  Training: Cross-entropy loss on (prompt, code) pairs              │ │
│  │                                                                     │ │
│  └────────────────────────────────────────────────────────────────────┘ │
│                                                                          │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## Model + Training Information

### Base Model

| Parameter | Value |
|-----------|-------|
| Model | microsoft/CodeGPT-small-py |
| Architecture | GPT-2 |
| **Parameters** | **~124M** |
| Hidden Size | 768 |
| Layers | 12 |
| Attention Heads | 12 |

### Case 1: Minimal SFT (11 samples)

| Parameter | Value |
|-----------|-------|
| Dataset Size | **11 examples** |
| Training Epochs | 10 |
| Batch Size | 4 |
| Learning Rate | 2e-5 |

**Results:**
| Metric | Value |
|--------|-------|
| BERTScore | Low (~0.35) |
| CodeBLEU | Very Low (~0.10) |
| Generalization | Poor |

**Key Finding:** Tiny dataset is **insufficient for effective instruction tuning**. The model cannot generalize beyond the few examples seen.

### Case 2: Expanded SFT (1,247 samples)

| Parameter | Value |
|-----------|-------|
| Dataset Size | **1,247 examples** |
| Training Epochs | 10 |
| Batch Size | 8 |
| Learning Rate | 2e-5 |

**Results:**
| Metric | Case 1 (11) | Case 2 (1,247) | Improvement |
|--------|-------------|----------------|-------------|
| BERTScore | ~0.35 | **~0.96** | +174% |
| CodeBLEU | ~0.10 | **~0.75** | +650% |
| BLEU | ~0.05 | ~0.55 | +1000% |
| Generalization | Poor | Good | Significant |

---

## Training Configuration

### SFT Training Settings

| Parameter | Value |
|-----------|-------|
| Optimizer | AdamW |
| Learning Rate | 2e-5 |
| Weight Decay | 0.01 |
| Warmup Ratio | 0.1 |
| Max Gradient Norm | 1.0 |
| Mixed Precision | FP16 |

### Generation Settings (Evaluation)

| Parameter | Value |
|-----------|-------|
| Max New Tokens | 256 |
| Temperature | 0.7 |
| Top-p | 0.9 |
| Do Sample | True |

---

## Key Findings

### 1. Data Quantity Matters
- **11 samples**: Insufficient for any meaningful generalization
- **1,247 samples**: Dramatic improvement in all metrics
- **Conclusion**: SFT dataset size is a primary bottleneck

### 2. Quality Metrics Comparison

```
Case 1 (11 samples):
├── BERTScore:  ████░░░░░░░░░░░░░░░░  ~0.35
├── CodeBLEU:   ██░░░░░░░░░░░░░░░░░░  ~0.10
└── BLEU:       █░░░░░░░░░░░░░░░░░░░  ~0.05

Case 2 (1,247 samples):
├── BERTScore:  ███████████████████░  ~0.96
├── CodeBLEU:   ███████████████░░░░░  ~0.75
└── BLEU:       ███████████░░░░░░░░░  ~0.55
```

### 3. Implications for RLHF
- Adequate SFT pre-training is **essential** before RLHF
- RLHF cannot compensate for poor initial instruction following
- Quality of base model determines RLHF ceiling

---

## Files

| File | Description |
|------|-------------|
| `run_sft_experiments.py` | Main SFT experiment runner |
| `resume_from_epoch7.py` | Resume training from checkpoint |
| `SFT_EXPERIMENTS_DETAILED.md` | Detailed experiment results |
| `RLHF_10_EPOCHS_RESULTS.md` | RLHF training results |
| `modern_rlhf_outputs/` | Model checkpoints and metrics |

---

## Conclusion

Stage 3 conclusively demonstrates that:
1. **Minimal data (11 samples)** leads to poor generalization and low quality metrics
2. **Expanded data (1,247 samples)** results in substantial improvements across all metrics
3. **SFT dataset size and quality are primary bottlenecks** in model performance
4. Proper SFT pre-training is a prerequisite for effective RLHF
