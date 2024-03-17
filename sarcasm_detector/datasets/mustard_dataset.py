"""
MUStARD Dataset loader
MUStARD: A Multimodal Dataset for Sarcasm Detection

Paper: https://www.aclweb.org/anthology/P19-1455/
An updated version SE-MUStARD includes sentiment and emotion labels
"""

import json
import os
import numpy as np
from typing import Dict, List, Optional
from .base_dataset import BaseDataset, DataSample


class MUStARDDataset(BaseDataset):
    """
    MUStARD Dataset for multimodal sarcasm detection
    
    Dataset contains:
    - Utterances from TV shows (Friends, The Big Bang Theory, The Golden Girls, Sarcasmaholics Anonymous)
    - Audio and visual modalities
    - Context (preceding utterances)
    - Binary sarcasm labels
    - Optional: sentiment and emotion labels (SE-MUStARD version)
    """
    
    def __init__(self, 
                 root_path: str = 'data/mustard',
                 split: str = 'train',
                 include_se: bool = True):
        """
        Initialize MUStARD dataset
        
        Args:
            root_path: Path to dataset root
            split: 'train', 'val', or 'test'
            include_se: Include sentiment and emotion labels (SE-MUStARD)
        """
        super().__init__('MUStARD', root_path, split)
        self.include_se = include_se
        self.load_data()
        self.preprocess()
    
    def load_data(self):
        """Load MUStARD dataset from JSON files"""
        # Expected directory structure:
        # data/mustard/
        #    ├── train.json
        #    ├── val.json
        #    ├── test.json
        #    ├── audio/
        #    └── visual/
        
        split_path = os.path.join(self.root_path, f'{self.split}.json')
        
        if not os.path.exists(split_path):
            print(f"Warning: {split_path} not found. Creating empty dataset.")
            return
        
        with open(split_path, 'r') as f:
            data = json.load(f)
        
        for sample_id, sample_data in data.items():
            # Extract basic information
            utterance = sample_data.get('utterance', '')
            context = sample_data.get('context', [])
            speaker = sample_data.get('speaker', '')
            sarcasm = sample_data.get('sarcasm', False)
            
            # Extract optional SE-MUStARD labels
            sentiment_implicit = sample_data.get('implicit-sentiment', None)
            sentiment_explicit = sample_data.get('explicit-sentiment', None)
            emotion_implicit = sample_data.get('implicit-emotion', None)
            emotion_explicit = sample_data.get('explicit-emotion', None)
            
            # Convert sentiment labels to integers (if strings)
            sentiment_implicit = self._sentiment_to_int(sentiment_implicit)
            sentiment_explicit = self._sentiment_to_int(sentiment_explicit)
            
            # Get audio and visual paths
            audio_path = os.path.join(
                self.root_path, 'audio', f'{sample_id}.wav'
            ) if os.path.exists(os.path.join(self.root_path, 'audio')) else None
            
            visual_path = os.path.join(
                self.root_path, 'visual', f'{sample_id}.mat'
            ) if os.path.exists(os.path.join(self.root_path, 'visual')) else None
            
            # Create sample
            sample = DataSample(
                utterance=utterance,
                context=context,
                speaker=speaker,
                sarcasm_label=int(sarcasm),
                sentiment_implicit=sentiment_implicit,
                sentiment_explicit=sentiment_explicit,
                emotion_implicit=emotion_implicit,
                emotion_explicit=emotion_explicit,
                audio_path=audio_path,
                visual_path=visual_path
            )
            
            self.samples.append(sample)
    
    def preprocess(self):
        """Preprocess loaded data"""
        # Validation
        if len(self.samples) == 0:
            print(f"Warning: No samples loaded for {self.split} split")
            return
        
        # Log statistics
        labels = self.get_labels()
        sarcastic_count = np.sum(labels)
        print(f"[{self.name}] Loaded {len(self)} samples from {self.split} split")
        print(f"  Sarcastic: {sarcastic_count} ({100*sarcastic_count/len(self):.1f}%)")
        print(f"  Non-sarcastic: {len(self)-sarcastic_count} ({100*(1-np.mean(labels)):.1f}%)")
    
    @staticmethod
    def _sentiment_to_int(sentiment: Optional[str]) -> Optional[int]:
        """Convert sentiment label to integer"""
        if sentiment is None:
            return None
        
        sentiment_map = {
            'positive': 0,
            'negative': 1,
            'neutral': 2,
            0: 0,
            1: 1,
            2: 2
        }
        
        return sentiment_map.get(sentiment, None)
    
    @staticmethod
    def create_splits(root_path: str, 
                     train_ratio: float = 0.7,
                     val_ratio: float = 0.15,
                     test_ratio: float = 0.15,
                     random_state: int = 42) -> Dict[str, 'MUStARDDataset']:
        """
        Create train/val/test splits from single dataset file
        
        Args:
            root_path: Path to dataset root
            train_ratio: Training set proportion
            val_ratio: Validation set proportion
            test_ratio: Test set proportion
            random_state: Random seed
            
        Returns:
            Dictionary with 'train', 'val', 'test' datasets
        """
        # Load all data
        full_dataset = MUStARDDataset(root_path, split='train')
        
        np.random.seed(random_state)
        indices = np.random.permutation(len(full_dataset))
        
        train_end = int(len(full_dataset) * train_ratio)
        val_end = train_end + int(len(full_dataset) * val_ratio)
        
        splits = {}
        
        for split_name, split_indices in [
            ('train', indices[:train_end]),
            ('val', indices[train_end:val_end]),
            ('test', indices[val_end:])
        ]:
            dataset = MUStARDDataset.__new__(MUStARDDataset)
            dataset.__dict__.update(full_dataset.__dict__)
            dataset.split = split_name
            dataset.samples = [full_dataset.samples[i] for i in split_indices]
            splits[split_name] = dataset
        
        return splits
