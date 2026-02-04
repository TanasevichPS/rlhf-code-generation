"""
Stage 1: Baseline RLHF Experiment
================================

Baseline RLHF setup using:
- CodeGPT-small as the policy model
- CodeBERT-base as the reward model
- PPO training

This stage verifies the end-to-end pipeline operates correctly
and produces syntactically valid code.
"""

from .config import Stage1Config, get_stage1_config
from .run_stage1 import Stage1Experiment

__all__ = ['Stage1Config', 'get_stage1_config', 'Stage1Experiment']
