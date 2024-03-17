"""
Evaluation module for model assessment
"""

from .metrics import MetricsCalculator, evaluate_sarcasm, evaluate_sentiment, evaluate_emotion

__all__ = [
    'MetricsCalculator',
    'evaluate_sarcasm',
    'evaluate_sentiment',
    'evaluate_emotion'
]
