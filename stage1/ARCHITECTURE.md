# Stage 1 - Baseline RLHF Setup

## Overview

Stage 1 establishes the **initial end-to-end RLHF pipeline** using CodeGPT-small as the policy model and CodeBERT as the reward model. This stage verifies system stability and serves as the baseline for measuring improvements in subsequent stages.

---

## Model / Architecture

**CodeGPT-small (Policy) + CodeBERT-base (Reward)**

```
┌─────────────────────────────────────────────────────────────────────────┐
│                    Stage 1: Baseline RLHF Architecture                   │
├─────────────────────────────────────────────────────────────────────────┤
│                                                                          │
│  ┌────────────────────────────────────────────────────────────────────┐ │
│  │              POLICY MODEL: CodeGPT-small                           │ │
│  ├────────────────────────────────────────────────────────────────────┤ │
│  │                                                                     │ │
│  │  Input: Natural Language Prompt (Code Intent)                      │ │
│  │           │                                                         │ │
│  │           ▼                                                         │ │
│  │  ┌─────────────────────────────────────┐                           │ │
│  │  │     CodeGPT-small-py                │                           │ │
│  │  │     (microsoft/CodeGPT-small-py)    │                           │ │
│  │  │     - GPT-2 architecture            │                           │ │
│  │  │     - 12 Transformer layers         │                           │ │
│  │  │     - 768 hidden size               │                           │ │
│  │  │     - 12 attention heads            │                           │ │
│  │  │     - ~124M parameters              │                           │ │
│  │  └─────────────────────────────────────┘                           │ │
│  │           │                                                         │ │
│  │           ▼                                                         │ │
│  │  Output: Generated Python Code                                     │ │
│  │                                                                     │ │
│  └────────────────────────────────────────────────────────────────────┘ │
│                              │                                           │
│                              │ Generated Code                           │
│                              ▼                                           │
│  ┌────────────────────────────────────────────────────────────────────┐ │
│  │              REWARD MODEL: CodeBERT-base                           │ │
│  ├────────────────────────────────────────────────────────────────────┤ │
│  │                                                                     │ │
│  │  Input: (Prompt, Generated Code)                                   │ │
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
│  │  │       Reward Head                    │                           │ │
│  │  │       - Linear projection            │                           │ │
│  │  │       - Scalar reward output         │                           │ │
│  │  └─────────────────────────────────────┘                           │ │
│  │           │                                                         │ │
│  │           ▼                                                         │ │
│  │  Output: Reward Score (scalar)                                     │ │
│  │                                                                     │ │
│  └────────────────────────────────────────────────────────────────────┘ │
│                              │                                           │
│                              │ Reward Signal                            │
│                              ▼                                           │
│  ┌────────────────────────────────────────────────────────────────────┐ │
│  │              PPO TRAINING                                          │ │
│  │              - Policy gradient optimization                         │ │
│  │              - KL penalty for stability                            │ │
│  │              - Clipped surrogate objective                         │ │
│  └────────────────────────────────────────────────────────────────────┘ │
│                                                                          │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## Model + Training Information

### Policy Model: CodeGPT-small

| Parameter | Value |
|-----------|-------|
| Model | microsoft/CodeGPT-small-py |
| Architecture | GPT-2 |
| **Parameters** | **~124M** |
| Hidden Size | 768 |
| Layers | 12 |
| Attention Heads | 12 |
| Max Position | 1024 |
| Vocabulary | 50,257 |

### Reward Model: CodeBERT-base

| Parameter | Value |
|-----------|-------|
| Model | microsoft/codebert-base |
| Architecture | RoBERTa-based |
| **Parameters** | **~125M** |
| Hidden Size | 768 |
| Layers | 12 |
| Attention Heads | 12 |

### Combined System

| Component | Parameters |
|-----------|------------|
| CodeGPT-small (Policy) | ~124M |
| CodeBERT-base (Reward) | ~125M |
| **Total System** | **~249M parameters** |

---

## Training Configuration

### PPO Settings

| Parameter | Value |
|-----------|-------|
| PPO Epochs | 4 |
| Clip Ratio | 0.2 |
| Value Loss Coefficient | 0.1 |
| Entropy Coefficient | 0.01 |
| KL Penalty | 0.02 |

### Optimization

| Parameter | Value |
|-----------|-------|
| Total Epochs | 10 |
| Learning Rate | 5e-6 |
| Batch Size | 4 |
| Gradient Accumulation | 4 |
| Effective Batch Size | 16 |
| Max Gradient Norm | 1.0 |
| Warmup Steps | 100 |

### Generation Settings

| Parameter | Value |
|-----------|-------|
| Max New Tokens | 256 |
| Temperature | 0.7 |
| Top-p | 0.9 |
| Top-k | 50 |
| Repetition Penalty | 1.2 |

### Reward Weights

| Component | Weight |
|-----------|--------|
| Syntax Reward | 0.2 |
| Execution Reward | 0.3 |
| Semantic Reward | 0.3 |
| Human Preference | 0.2 |

---

## Baseline Results (Targets)

| Metric | Baseline Target |
|--------|-----------------|
| BERTScore | ~0.75 |
| CodeBLEU | ~0.20 |
| BLEU | ~0.05 |
| ROUGE | ~0.15 |
| RUBY | ~0.15 |

**Key Observations:**
- Model successfully generates syntactically valid code
- Low alignment with human preferences (baseline)
- CodeBLEU ~0.20 indicates room for improvement
- Serves as foundation for subsequent stages

---

## Key Characteristics

1. **End-to-End Pipeline**: Verifies that data preparation, reward estimation, and policy optimization work correctly together.

2. **Syntactic Validity**: Model can generate code that parses correctly, but semantic quality is limited.

3. **Baseline Metrics**: Establishes reference points for measuring improvements in later stages.

4. **System Stability**: Confirms the RLHF loop operates without divergence or instability.

---

## Files

| File | Description |
|------|-------------|
| `run_stage1.py` | Main experiment runner |
| `run_stage1_light.py` | Lightweight version for testing |
| `config.py` | Configuration classes |
| `quick_metrics.py` | Fast metrics computation |
| `compute_ruby_codebleu.py` | Code quality metrics |
