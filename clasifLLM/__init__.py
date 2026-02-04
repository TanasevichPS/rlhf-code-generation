"""
ClassifLLM - LLM-based Code Quality Classification Pipeline

Uses pretrained LLMs (CodeBERT, CodeT5, etc.) for multi-head classification:
- consistent: Is the answer internally consistent?
- correct: Is the answer technically correct?
- useful: Is the answer useful for the question?
"""

from .model import LLMClassifier, CodeBERTClassifier, CodeT5Classifier
from .integrated_system import LLMTrainingPipeline, train_llm_system

__all__ = [
    'LLMClassifier',
    'CodeBERTClassifier', 
    'CodeT5Classifier',
    'LLMTrainingPipeline',
    'train_llm_system'
]

