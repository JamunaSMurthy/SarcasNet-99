"""
Utility functions for SarcasNet-99
"""

import numpy as np
import json
import os
from pathlib import Path
from typing import Dict, List, Tuple, Any, Optional


class Config:
    """Configuration management for SarcasNet-99"""
    
    def __init__(self, config_path: Optional[str] = None):
        """Initialize configuration from file or defaults"""
        self.config = self._load_default_config()
        if config_path and os.path.exists(config_path):
            self.config.update(self._load_from_file(config_path))
    
    @staticmethod
    def _load_default_config() -> Dict:
        """Load default configuration"""
        return {
            'seed': 1337,
            'gpu_device': '0',
            'multimodal': True,
            'text_only': False,
            'contextual': True,
            'rnn_units': 300,
            'dense_units': 100,
            'dropout_rates': [0.7, 0.5, 0.5],
            'batch_size': 32,
            'epochs': 100,
            'early_stopping_patience': 10,
            'learning_rate': 0.001,
            'optimizer': 'adam',
            'numSplit': 8,
        }
    
    @staticmethod
    def _load_from_file(path: str) -> Dict:
        """Load configuration from JSON file"""
        with open(path, 'r') as f:
            return json.load(f)
    
    def get(self, key: str, default: Any = None) -> Any:
        """Get configuration value"""
        return self.config.get(key, default)
    
    def set(self, key: str, value: Any) -> None:
        """Set configuration value"""
        self.config[key] = value
    
    def to_dict(self) -> Dict:
        """Get all configuration as dictionary"""
        return self.config.copy()


class Logger:
    """Simple logging utility"""
    
    @staticmethod
    def log(message: str, level: str = "INFO") -> None:
        """Log message with timestamp"""
        import datetime
        timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        print(f"[{timestamp}] [{level}] {message}")
    
    @staticmethod
    def info(message: str) -> None:
        """Log info message"""
        Logger.log(message, "INFO")
    
    @staticmethod
    def warning(message: str) -> None:
        """Log warning message"""
        Logger.log(message, "WARNING")
    
    @staticmethod
    def error(message: str) -> None:
        """Log error message"""
        Logger.log(message, "ERROR")
    
    @staticmethod
    def debug(message: str) -> None:
        """Log debug message"""
        Logger.log(message, "DEBUG")


def set_seed(seed: int = 1337) -> None:
    """Set random seeds for reproducibility"""
    np.random.seed(seed)
    try:
        import tensorflow as tf
        tf.random.set_seed(seed)
    except ImportError:
        pass
    try:
        import random
        random.seed(seed)
    except ImportError:
        pass


def normalize_features(features: np.ndarray) -> np.ndarray:
    """Normalize feature vectors to [-1, 1]"""
    max_val = np.max(np.abs(features))
    if max_val > 0:
        return features / max_val
    return features


def create_masks(lengths: np.ndarray, max_len: int) -> np.ndarray:
    """
    Create attention masks from sequence lengths
    
    Args:
        lengths: Array of sequence lengths
        max_len: Maximum sequence length
        
    Returns:
        Binary mask array of shape (batch_size, max_len)
    """
    masks = np.zeros((len(lengths), max_len), dtype='float32')
    for i, length in enumerate(lengths):
        masks[i, :int(length)] = 1.0
    return masks


def ensure_dir(path: str) -> str:
    """Ensure directory exists, create if not"""
    Path(path).mkdir(parents=True, exist_ok=True)
    return path


def load_json(path: str) -> Dict:
    """Load JSON file"""
    with open(path, 'r') as f:
        return json.load(f)


def save_json(data: Dict, path: str) -> None:
    """Save data to JSON file"""
    ensure_dir(os.path.dirname(path))
    with open(path, 'w') as f:
        json.dump(data, f, indent=2)


def load_npz(path: str, mmap: bool = False) -> Dict:
    """Load NPZ file"""
    mode = 'r' if mmap else None
    return np.load(path, mmap_mode=mode, allow_pickle=True)


def save_npz(data: Dict, path: str) -> None:
    """Save data as NPZ file"""
    ensure_dir(os.path.dirname(path))
    np.savez_compressed(path, **data)
