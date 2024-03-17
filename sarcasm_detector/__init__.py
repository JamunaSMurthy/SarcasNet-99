"""
SarcasNet-99: A Smart Video Analytical Framework for Sarcasm Detection
"""

__version__ = "1.0.0"
__author__ = "SarcasNet-99 Team"

from .models import SarcasNet99
from .datasets import DatasetFactory
from .evaluation import MetricsCalculator
from .inference import SarcasmDetector

__all__ = [
    'SarcasNet99',
    'DatasetFactory',
    'MetricsCalculator',
    'SarcasmDetector'
]
