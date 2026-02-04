# Stage 3: Supervised Fine-Tuning (SFT) Data Impact

## Overview

Stage 3 investigates the impact of **SFT dataset size** on model performance through two cases:
- **Case 1**: Minimal SFT with only **11 examples** (poor generalization)
- **Case 2**: Expanded SFT with **1,247 examples** (dramatic improvement)

This stage demonstrates that the size and quality of the SFT dataset are primary bottlenecks in model performance prior to RLHF.

---

## Model Summary

| Component | Model | Parameters |
|-----------|-------|------------|
| Base Model | CodeGPT-small-py | ~124M |
| Training | SFT (Cross-entropy) | - |

## Results Summary

| Metric | Case 1 (11 samples) | Case 2 (1,247 samples) |
|--------|---------------------|------------------------|
| BERTScore | ~0.35 | **~0.96** |
| CodeBLEU | ~0.10 | **~0.75** |
| BLEU | ~0.05 | **~0.55** |
| Generalization | Poor | Good |

## Training Summary

| Parameter | Case 1 | Case 2 |
|-----------|--------|--------|
| Dataset Size | 11 | 1,247 |
| Epochs | 10 | 10 |
| Learning Rate | 2e-5 | 2e-5 |

> **[See ARCHITECTURE.md](./ARCHITECTURE.md)** for detailed analysis and findings.

---

## Running the Experiments

```bash
# Activate conda environment
conda activate rlhfenv

# Run SFT experiments
python stage3/run_sft_experiments.py
```

## Output Files

Results are saved in:
- `modern_rlhf_outputs/` - Case 2 checkpoints and metrics
- `SFT_EXPERIMENTS_DETAILED.md` - Detailed experiment documentation
- `RLHF_10_EPOCHS_RESULTS.md` - RLHF training results

## Key Findings

1. **Minimal data (11 samples)**: Insufficient for effective instruction tuning
2. **Expanded data (1,247 samples)**: BERTScore jumps from ~0.35 to ~0.96
3. **Conclusion**: SFT dataset size is a primary bottleneck before RLHF
