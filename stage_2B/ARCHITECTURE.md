# Stage 2B - Model Architecture & Training Information

## Overview

Stage 2B uses **GPT-2 as a feedback generator** to provide synthetic evaluations along three qualitative criteria (Consistency, Agreement, Usefulness). This feedback is used to train the reward model, enabling it to filter out syntactically incorrect "hallucinations" and dramatically improve code quality metrics.

---

## Model / Architecture

**GPT-2 Feedback Generator + CodeBERT Reward Model**

```
┌─────────────────────────────────────────────────────────────────────────┐
│                       Stage 2B Architecture                              │
├─────────────────────────────────────────────────────────────────────────┤
│                                                                          │
│  ┌────────────────────────────────────────────────────────────────────┐ │
│  │              GPT-2 FEEDBACK GENERATOR                               │ │
│  ├────────────────────────────────────────────────────────────────────┤ │
│  │                                                                     │ │
│  │  Input: (Question, Code Answer)                                     │ │
│  │           │                                                         │ │
│  │           ▼                                                         │ │
│  │  ┌─────────────────────────────────────┐                           │ │
│  │  │        GPT-2 Base Model             │                           │ │
│  │  │        (OpenAI GPT-2)               │                           │ │
│  │  │        - 12 Transformer layers      │                           │ │
│  │  │        - 768 hidden size            │                           │ │
│  │  │        - 12 attention heads         │                           │ │
│  │  │        - 117M parameters            │                           │ │
│  │  └─────────────────────────────────────┘                           │ │
│  │           │                                                         │ │
│  │           ▼                                                         │ │
│  │  ┌─────────────────────────────────────┐                           │ │
│  │  │      Score Predictor Head           │                           │ │
│  │  │      - Linear(768 → 384)            │                           │ │
│  │  │      - LayerNorm + GELU + Dropout   │                           │ │
│  │  │      - Linear(384 → 192)            │                           │ │
│  │  │      - LayerNorm + GELU + Dropout   │                           │ │
│  │  │      - Linear(192 → 3) + Sigmoid    │                           │ │
│  │  └─────────────────────────────────────┘                           │ │
│  │           │                                                         │ │
│  │           ▼                                                         │ │
│  │  Output: [Consistency, Agreement, Usefulness] scores (0-1)         │ │
│  │                                                                     │ │
│  └────────────────────────────────────────────────────────────────────┘ │
│                              │                                           │
│                              │ Feedback Scores                          │
│                              ▼                                           │
│  ┌────────────────────────────────────────────────────────────────────┐ │
│  │              CODEBERT REWARD MODEL                                  │ │
│  ├────────────────────────────────────────────────────────────────────┤ │
│  │                                                                     │ │
│  │  Input: (Question, Code Answer)                                     │ │
│  │           │                                                         │ │
│  │           ▼                                                         │ │
│  │  ┌─────────────────────────────────────┐                           │ │
│  │  │      CodeBERT-base Encoder          │                           │ │
│  │  │      (microsoft/codebert-base)      │                           │ │
│  │  │      - 12 Transformer layers        │                           │ │
│  │  │      - 768 hidden size              │                           │ │
│  │  │      - 125M parameters              │                           │ │
│  │  └─────────────────────────────────────┘                           │ │
│  │           │                                                         │ │
│  │           ▼                                                         │ │
│  │  ┌─────────────────────────────────────┐                           │ │
│  │  │       Shared Reward Layer           │                           │ │
│  │  │       - Linear(768*2 → 768)         │                           │ │
│  │  │       - LayerNorm + GELU + Dropout  │                           │ │
│  │  │       - Linear(768 → 384)           │                           │ │
│  │  │       - LayerNorm + GELU + Dropout  │                           │ │
│  │  └─────────────────────────────────────┘                           │ │
│  │           │                                                         │ │
│  │     ┌─────┴─────┬──────────┬───────────┐                           │ │
│  │     ▼           ▼          ▼           ▼                           │ │
│  │  ┌──────┐  ┌──────┐  ┌──────┐  ┌────────────┐                      │ │
│  │  │Consis│  │Agree │  │Useful│  │Quality     │                      │ │
│  │  │Head  │  │Head  │  │Head  │  │Filter      │                      │ │
│  │  │384→1 │  │384→1 │  │384→1 │  │(Halluc.   │                      │ │
│  │  └──────┘  └──────┘  └──────┘  │Detection) │                      │ │
│  │                                 │384→64→1   │                      │ │
│  │                                 └────────────┘                      │ │
│  │                                                                     │ │
│  └────────────────────────────────────────────────────────────────────┘ │
│                                                                          │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## Model + Training Information

### Component 1: GPT-2 Feedback Generator

| Parameter | Value |
|-----------|-------|
| Model | OpenAI GPT-2 Base |
| Parameters | **117,025,024 (~117M)** |
| Vocabulary Size | 50,257 |
| Hidden Size | 768 |
| Layers | 12 |
| Attention Heads | 12 |
| Max Position | 1024 |

**Score Predictor Head:**
| Layer | Dimensions |
|-------|------------|
| Linear 1 | 768 → 384 |
| Linear 2 | 384 → 192 |
| Linear 3 (output) | 192 → 3 |
| **Head Parameters** | **~530K** |

**Total GPT-2 Module: ~117.5M parameters**

### Component 2: CodeBERT Reward Model

| Parameter | Value |
|-----------|-------|
| Encoder | microsoft/codebert-base |
| Encoder Parameters | **124,697,433 (~125M)** |
| Reward Head Parameters | **~1.5M** |
| Quality Filter Parameters | **~25K** |
| **Total Reward Model** | **~127M parameters** |

### Combined System

| Component | Parameters |
|-----------|------------|
| GPT-2 Feedback Generator | ~117.5M |
| CodeBERT Reward Model | ~127M |
| **Total System** | **~244.5M parameters** |

---

## Training Configuration

### Feedback Generator Settings

| Parameter | Value |
|-----------|-------|
| Temperature | 0.7 |
| Top-p (nucleus sampling) | 0.9 |
| Max Sequence Length | 512 |
| Scoring Criteria | Consistency, Agreement, Usefulness |

### Reward Model Training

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
| Frozen Encoder Layers | 4 (bottom) |

### Loss Functions

**Feedback Alignment Loss:**
```
L_feedback = MSE(predicted_score, gpt2_score)
```

For each criterion: Consistency, Agreement, Usefulness

**Quality Filter Loss (Binary Cross-Entropy):**
```
L_quality = BCE(predicted_quality, quality_label)
```

**Total Loss:**
```
L_total = L_consistency + L_agreement + L_usefulness + 0.2 * L_quality
```

---

## Training Data

| Source | Description | Samples |
|--------|-------------|---------|
| CoNaLa Corpus | Primary code examples (intent → snippet) | ~2,379 |
| SFT Dataset | Question-answer pairs | ~307 |
| **Total** | Combined dataset | ~2,686 |

---

## Expected Results (Target Metrics)

Based on the paper, Stage 2B aims to achieve:

| Metric | Baseline | Stage 2B Target |
|--------|----------|-----------------|
| BERTScore | 0.35 | **0.90** |
| CodeBLEU | 0.23 | **0.80** |
| BLEU | ~0.20 | ~0.65 |
| ROUGE | ~0.30 | ~0.75 |

**Key Improvements:**
- 157% improvement in BERTScore (0.35 → 0.90)
- 248% improvement in CodeBLEU (0.23 → 0.80)

---

## Key Innovations

1. **GPT-2 Synthetic Feedback Loop**: Uses GPT-2 to generate Consistency, Agreement, and Usefulness scores for training data, providing rich supervisory signal.

2. **Hallucination Detection**: Quality filter head specifically trained to identify and filter out syntactically incorrect "hallucinations" that lower average scores.

3. **Multi-Criteria Reward**: Separate reward heads for each quality dimension allow fine-grained control over what constitutes "good" code.

4. **Feedback-Driven Training**: The reward model learns to predict GPT-2's assessments, aligning it with human-like quality judgments.

---

## Files

| File | Description |
|------|-------------|
| `feedback_generator.py` | GPT-2 feedback generator implementation |
| `reward_model.py` | CodeBERT-based reward model with quality filter |
| `train.py` | Training pipeline |
| `config.py` | Configuration classes |
| `__init__.py` | Module exports |

---

## Usage

```bash
# Run Stage 2B training
python -m stage_2B.train --epochs 20 --batch-size 8 --max-samples 2000

# Or use the entry script
python run_stage2b.py --epochs 20
```

---

## Comparison with Stage 2A

| Aspect | Stage 2A | Stage 2B |
|--------|----------|----------|
| **Primary Technique** | Contrastive Learning | Feedback Loop |
| **Feedback Source** | Heuristic quality estimation | GPT-2 generated scores |
| **Loss Function** | Contrastive + InfoNCE | MSE (feedback alignment) |
| **Key Innovation** | Embedding space clustering | Hallucination filtering |
| **Total Parameters** | ~127M | ~244.5M |
| **Target BERTScore** | 0.70+ | 0.90 |
| **Target CodeBLEU** | 0.62+ | 0.80 |
