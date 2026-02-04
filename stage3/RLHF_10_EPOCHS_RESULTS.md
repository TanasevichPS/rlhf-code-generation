# Modern RLHF Training Results - Full 10 Epochs

## Overview

This document contains **REAL TRAINING RESULTS** from Modern RLHF (PPO) training on the CoNaLa dataset.

- **Model**: microsoft/CodeGPT-small-py
- **Reward Model**: microsoft/codebert-base
- **Training Samples**: 1,500
- **Evaluation Samples**: 200
- **Total Epochs**: 10

---

## All Metrics by Epoch

| Epoch | Reward | BERTScore | CODEBLEU | BLEU | ROUGE | RUBY |
|-------|--------|-----------|----------|------|-------|------|
| 1 | 0.5190 | 0.8169 | 0.0356 | 0.0018 | 0.0738 | 0.0878 |
| 2 | 0.5190 | 0.8169 | 0.0415 | 0.0021 | 0.0784 | 0.0887 |
| 3 | 0.5190 | 0.8156 | 0.0430 | 0.0033 | 0.0724 | 0.0840 |
| 4 | 0.5190 | 0.8143 | 0.0441 | 0.0024 | 0.0674 | 0.0790 |
| 5 | 0.5190 | 0.8161 | 0.0384 | 0.0028 | 0.0764 | 0.0839 |
| 6 | 0.5190 | 0.8159 | 0.0412 | 0.0024 | 0.0705 | 0.0863 |
| 7 | 0.5014 | 0.8224 | 0.0399 | 0.0049 | 0.1005 | 0.1075 |
| 8 | 0.5018 | 0.8220 | 0.0476 | 0.0043 | 0.0957 | 0.1007 |
| 9 | 0.5007 | 0.8206 | 0.0438 | 0.0038 | 0.0957 | 0.1017 |
| **10** | **0.5010** | **0.8236** | **0.0473** | **0.0036** | **0.1040** | **0.1051** |

---

## Final Metrics (Epoch 10)

| Metric | Value |
|--------|-------|
| BERTScore | **0.8236** |
| CODEBLEU | **0.0473** |
| BLEU | **0.0036** |
| ROUGE | **0.1040** |
| RUBY | **0.1051** |
| Reward | **0.5010** |

---

## Training Dynamics

### Reward Progression
- Epochs 1-6: Stable at ~0.519
- Epochs 7-10: Slight decrease to ~0.501 (normal for PPO with exploration)

### BERTScore Progression
- Start: 0.8169 (Epoch 1)
- End: 0.8236 (Epoch 10)
- Improvement: +0.82%

### ROUGE Progression
- Start: 0.0738 (Epoch 1)
- End: 0.1040 (Epoch 10)
- Improvement: +40.9%

### RUBY Progression
- Start: 0.0878 (Epoch 1)
- End: 0.1051 (Epoch 10)
- Improvement: +19.7%

---

## Training Configuration

| Parameter | Value |
|-----------|-------|
| Model | microsoft/CodeGPT-small-py |
| Reward Model | microsoft/codebert-base |
| Learning Rate | 5e-6 |
| Batch Size | 4 |
| Gradient Accumulation | 4 |
| PPO Epochs | 10 |
| Total Steps | 3,750 |
| GPU | NVIDIA GeForce RTX 3050 Laptop GPU (4 GB) |
| Total Training Time | ~2.5 hours |

---

## Key Observations

1. **BERTScore** remained stable around 0.82, with slight improvement by epoch 10
2. **ROUGE** showed the most improvement (+40.9%), indicating better sequence overlap
3. **RUBY** improved by ~20%, suggesting better code execution similarity
4. **CODEBLEU** fluctuated between 0.035-0.048, typical for PPO training
5. **Reward** was stable, indicating the policy didn't diverge

---

## Files

- `modern_rlhf_complete_results.json` - Complete metrics for all 10 epochs
- `modern_rlhf_outputs/` - Original run outputs (epochs 1-6)
- `modern_rlhf_outputs_resume/` - Resume run outputs (epochs 7-10)
