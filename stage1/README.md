# Stage 1: Baseline RLHF Experiment

## Overview

Stage 1 establishes a baseline RLHF setup using:
- **Policy Model**: CodeGPT-small (`microsoft/CodeGPT-small-py`)
- **Reward Model**: CodeBERT-base (`microsoft/codebert-base`)
- **Training Method**: PPO (Proximal Policy Optimization)

The primary objective of this stage is to verify that the end-to-end pipeline from data preparation, reward estimation, to policy optimization operates correctly and produces syntactically valid code.

---

## Model Summary

| Component | Model | Parameters |
|-----------|-------|------------|
| Policy Model | CodeGPT-small-py | ~124M |
| Reward Model | CodeBERT-base | ~125M |
| **Total System** | | **~249M** |

## Training Summary

| Parameter | Value |
|-----------|-------|
| Training Method | PPO |
| PPO Epochs | 4 |
| Learning Rate | 5e-6 |
| Batch Size | 4 × 4 = 16 effective |
| Total Epochs | 10 |

> **[See ARCHITECTURE.md](./ARCHITECTURE.md)** for detailed model architecture, parameter breakdown, and training configuration.

## Metrics Evaluated

The following metrics are computed per epoch:

| Metric | Description |
|--------|-------------|
| **BERTScore** | Semantic similarity using BERT embeddings (F1 score) |
| **ROUGE** | ROUGE-L score for summarization quality |
| **BLEU** | N-gram overlap for translation quality |
| **Ruby** | Multi-level code comparison (PDG → AST → Token) |
| **CodeBLEU** | Code-specific BLEU with syntax awareness |

## Original Results (BERTScore, ROUGE, BLEU only)

The original Stage 1 experiment achieved the following results:

| Epoch | BERTScore | ROUGE | BLEU |
|-------|-----------|-------|------|
| 0 | 0.81 | 0.10 | 0.010 |
| 1 | 0.80 | 0.06 | 0.008 |
| 2 | 0.78 | 0.08 | 0.008 |
| 3 | 0.79 | 0.075 | 0.005 |
| 4 | 0.81 | 0.14 | 0.010 |
| 5 | 0.79 | 0.065 | 0.005 |
| 6 | 0.805 | 0.105 | 0.012 |
| 7 | 0.795 | 0.085 | 0.005 |
| 8 | 0.81 | 0.10 | 0.012 |
| 9 | 0.81 | 0.11 | 0.010 |

## Running the Experiment

### Full Version (requires significant GPU memory and time)

```bash
# Activate conda environment
conda activate rlhfenv

# Run the full experiment
python stage1/run_stage1.py
```

### Light Version (optimized for limited GPU memory ~4GB)

For systems with limited GPU memory, use the light version:

```bash
# Activate conda environment
conda activate rlhfenv

# Run the light experiment
python stage1/run_stage1_light.py
```

The light version:
- Uses smaller batch sizes (1 sample at a time)
- Reduces max token generation length
- Uses float16 precision
- Includes memory clearing between generations

**Note**: Generation on 4GB GPU takes ~30-40 seconds per sample, so a full run (10 epochs × 100 eval samples) can take several hours.

## Output Files

Results are saved to `stage1/output/`:
- `stage1_results.json` - Complete experiment results with all 5 metrics
- `stage1_metrics.csv` - Metrics table by epoch
- `light_run.log` - Experiment log (for light version)

## Data

The experiment uses CoNaLa (Code/Natural Language Challenge) dataset:
- Training: 2,379 samples from `conala-corpus/conala-train.jsonl`
- Evaluation: 500 samples from `conala-corpus/conala-test.jsonl`

## Configuration

See `config.py` for detailed configuration options:
- Training parameters (learning rate, batch size, epochs)
- Generation settings (temperature, top_p, max tokens)
- Evaluation settings (batch size, sample count)

## Notes

- Ruby and CodeBLEU metrics require running the experiment from scratch
- Without original model checkpoints, the exact BERTScore/ROUGE/BLEU values may differ slightly due to random generation
- The experiment is computationally intensive - plan for several hours of runtime on consumer GPUs
