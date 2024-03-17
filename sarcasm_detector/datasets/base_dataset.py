"""
Base dataset class and utilities
"""

import numpy as np
from abc import ABC, abstractmethod
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass


@dataclass
class DataSample:
    """Represents a single data sample"""
    utterance: str
    context: List[str]
    speaker: str
    sarcasm_label: int
    sentiment_implicit: Optional[int] = None
    sentiment_explicit: Optional[int] = None
    emotion_implicit: Optional[List[int]] = None
    emotion_explicit: Optional[List[int]] = None
    audio_path: Optional[str] = None
    visual_path: Optional[str] = None
    
    def to_dict(self) -> Dict:
        """Convert to dictionary"""
        return {
            'utterance': self.utterance,
            'context': self.context,
            'speaker': self.speaker,
            'sarcasm_label': self.sarcasm_label,
            'sentiment_implicit': self.sentiment_implicit,
            'sentiment_explicit': self.sentiment_explicit,
            'emotion_implicit': self.emotion_implicit,
            'emotion_explicit': self.emotion_explicit,
            'audio_path': self.audio_path,
            'visual_path': self.visual_path
        }


class BaseDataset(ABC):
    """Base class for all sarcasm datasets"""
    
    def __init__(self, name: str, root_path: str, split: str = 'train'):
        """
        Initialize base dataset
        
        Args:
            name: Dataset name
            root_path: Path to dataset root
            split: 'train', 'val', or 'test'
        """
        self.name = name
        self.root_path = root_path
        self.split = split
        self.samples: List[DataSample] = []
    
    @abstractmethod
    def load_data(self):
        """Load dataset from files"""
        pass
    
    @abstractmethod
    def preprocess(self):
        """Preprocess loaded data"""
        pass
    
    def __len__(self) -> int:
        """Get dataset length"""
        return len(self.samples)
    
    def __getitem__(self, idx: int) -> DataSample:
        """Get sample by index"""
        return self.samples[idx]
    
    def get_utterances(self) -> List[str]:
        """Get all utterances"""
        return [sample.utterance for sample in self.samples]
    
    def get_contexts(self) -> List[List[str]]:
        """Get all contexts"""
        return [sample.context for sample in self.samples]
    
    def get_labels(self) -> np.ndarray:
        """Get sarcasm labels"""
        return np.array([sample.sarcasm_label for sample in self.samples])
    
    def get_sentiment_implicit(self) -> Optional[np.ndarray]:
        """Get implicit sentiment labels"""
        if all(s.sentiment_implicit is not None for s in self.samples):
            return np.array([s.sentiment_implicit for s in self.samples])
        return None
    
    def get_sentiment_explicit(self) -> Optional[np.ndarray]:
        """Get explicit sentiment labels"""
        if all(s.sentiment_explicit is not None for s in self.samples):
            return np.array([s.sentiment_explicit for s in self.samples])
        return None
    
    def get_emotion_implicit(self) -> Optional[np.ndarray]:
        """Get implicit emotion labels"""
        if all(s.emotion_implicit is not None for s in self.samples):
            return np.array([s.emotion_implicit for s in self.samples])
        return None
    
    def get_emotion_explicit(self) -> Optional[np.ndarray]:
        """Get explicit emotion labels"""
        if all(s.emotion_explicit is not None for s in self.samples):
            return np.array([s.emotion_explicit for s in self.samples])
        return None
    
    def to_dict(self) -> Dict:
        """Convert dataset to dictionary"""
        return {
            'name': self.name,
            'split': self.split,
            'samples': [s.to_dict() for s in self.samples]
        }
    
    def stats(self) -> Dict:
        """Get dataset statistics"""
        labels = self.get_labels()
        return {
            'total_samples': len(self),
            'sarcastic': int(np.sum(labels)),
            'non_sarcastic': int(len(labels) - np.sum(labels)),
            'sarcasm_ratio': float(np.mean(labels))
        }
    
    def split_train_val(self, val_size: float = 0.2, 
                       random_state: int = 42) -> Tuple['BaseDataset', 'BaseDataset']:
        """
        Split dataset into train and validation
        
        Args:
            val_size: Validation set proportion
            random_state: Random seed
            
        Returns:
            Tuple of (train_dataset, val_dataset)
        """
        np.random.seed(random_state)
        indices = np.random.permutation(len(self))
        split_idx = int(len(self) * (1 - val_size))
        
        train_indices = indices[:split_idx]
        val_indices = indices[split_idx:]
        
        train_dataset = BaseDataset.__new__(self.__class__)
        train_dataset.__dict__.update(self.__dict__)
        train_dataset.split = 'train'
        train_dataset.samples = [self.samples[i] for i in train_indices]
        
        val_dataset = BaseDataset.__new__(self.__class__)
        val_dataset.__dict__.update(self.__dict__)
        val_dataset.split = 'val'
        val_dataset.samples = [self.samples[i] for i in val_indices]
        
        return train_dataset, val_dataset
