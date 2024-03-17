"""
SARC and SARC-derived Datasets (TEDx, GIF Reply)
SARC: A JSON Exhaustive Corpus of Sarcastic Comments

Papers:
- SARC: https://aclanthology.org/D18-1129/
- TEDx: https://arxiv.org/abs/1907.06032
"""

import json
import os
import numpy as np
from typing import Dict, List, Optional, Tuple
from .base_dataset import BaseDataset, DataSample


class SARCDataset(BaseDataset):
    """
    Base SARC Dataset - sarcasm detection in Reddit comments
    
    Characteristics:
    - Large-scale dataset from Reddit
    - Text-only (no audio/video)
    - Balanced sarcastic and non-sarcastic comments
    - Hierarchical structure (comment with context)
    """
    
    def __init__(self,
                 root_path: str = 'data/sarc',
                 split: str = 'train',
                 domain: str = 'main'):
        """
        Initialize SARC dataset
        
        Args:
            root_path: Path to dataset root
            split: 'train', 'val', or 'test'
            domain: 'main' or other domain
        """
        super().__init__('SARC', root_path, split)
        self.domain = domain
        self.load_data()
        self.preprocess()
    
    def load_data(self):
        """Load SARC dataset from JSON files"""
        # Expected directory structure:
        # data/sarc/
        #    ├── train-{domain}.json
        #    ├── test-{domain}.json
        #    └── parents/
        
        split_path = os.path.join(
            self.root_path,
            f'{self.split}-{self.domain}.json'
        )
        
        if not os.path.exists(split_path):
            print(f"Warning: {split_path} not found. Creating empty dataset.")
            return
        
        with open(split_path, 'r') as f:
            lines = f.readlines()
        
        for line in lines:
            try:
                sample_data = json.loads(line.strip())
                
                # Parse SARC format
                utterance = sample_data.get('comment', '')
                sarcasm = sample_data.get('label', 0)
                
                # Get parent comment (context) if available
                parent_id = sample_data.get('parent', None)
                context = []
                if parent_id:
                    context = self._get_parent_comment(parent_id)
                
                sample = DataSample(
                    utterance=utterance,
                    context=[context] if context else [],
                    speaker='',
                    sarcasm_label=int(sarcasm),
                    sentiment_implicit=None,
                    sentiment_explicit=None,
                    emotion_implicit=None,
                    emotion_explicit=None
                )
                
                self.samples.append(sample)
            except Exception as e:
                print(f"Error parsing sample: {e}")
                continue
    
    def preprocess(self):
        """Preprocess loaded data"""
        if len(self.samples) == 0:
            print(f"Warning: No samples loaded for {self.split} split")
            return
        
        labels = self.get_labels()
        sarcastic_count = np.sum(labels)
        print(f"[{self.name}] Loaded {len(self)} samples from {self.split} split")
        print(f"  Sarcastic: {sarcastic_count} ({100*sarcastic_count/len(self):.1f}%)")
        print(f"  Non-sarcastic: {len(self)-sarcastic_count} ({100*(1-np.mean(labels)):.1f}%)")
    
    def _get_parent_comment(self, parent_id: str) -> str:
        """Get parent comment for context"""
        # In real implementation, load from parents/ directory
        parents_dir = os.path.join(self.root_path, 'parents')
        if os.path.exists(parents_dir):
            # Look for parent file
            # Placeholder: return empty string
            pass
        return ''


class SARCTEDxDataset(BaseDataset):
    """
    SARC-TEDx Dataset - Sarcasm detection in TED talks
    
    Characteristics:
    - Curated from TED talk transcripts
    - More formal language than Reddit
    - Could include multimodal data
    - Balanced binary classification
    """
    
    def __init__(self,
                 root_path: str = 'data/sarc_tedx',
                 split: str = 'train'):
        """
        Initialize SARC-TEDx dataset
        
        Args:
            root_path: Path to dataset root
            split: 'train', 'val', or 'test'
        """
        super().__init__('SARC-TEDx', root_path, split)
        self.load_data()
        self.preprocess()
    
    def load_data(self):
        """Load SARC-TEDx dataset"""
        # Expected directory structure:
        # data/sarc_tedx/
        #    ├── train.json
        #    ├── val.json
        #    ├── test.json
        #    ├── transcripts/
        #    └── features/
        
        split_path = os.path.join(self.root_path, f'{self.split}.json')
        
        if not os.path.exists(split_path):
            print(f"Warning: {split_path} not found. Creating empty dataset.")
            return
        
        with open(split_path, 'r') as f:
            data = json.load(f)
        
        for sample_id, sample_data in data.items():
            utterance = sample_data.get('utterance', '')
            context = sample_data.get('context', [])
            speaker = sample_data.get('speaker', '')
            sarcasm = sample_data.get('sarcasm', False)
            source = sample_data.get('source', '')  # Talk ID or source
            
            sample = DataSample(
                utterance=utterance,
                context=context,
                speaker=speaker,
                sarcasm_label=int(sarcasm),
                sentiment_implicit=None,
                sentiment_explicit=None,
                emotion_implicit=None,
                emotion_explicit=None
            )
            
            self.samples.append(sample)
    
    def preprocess(self):
        """Preprocess loaded data"""
        if len(self.samples) == 0:
            print(f"Warning: No samples loaded for {self.split} split")
            return
        
        labels = self.get_labels()
        sarcastic_count = np.sum(labels)
        print(f"[{self.name}] Loaded {len(self)} samples from {self.split} split")
        print(f"  Sarcastic: {sarcastic_count} ({100*sarcastic_count/len(self):.1f}%)")
        print(f"  Non-sarcastic: {len(self)-sarcastic_count} ({100*(1-np.mean(labels)):.1f}%)")


class SARCGIFDataset(BaseDataset):
    """
    SARC-GIF Dataset - Sarcasm detection with GIF Replies
    
    Characteristics:
    - Sarcasm detection in tweets/Reddit with GIF replies
    - Multimodal: text + visual (GIF)
    - Informal language (social media)
    - Visual irony often indicates sarcasm
    """
    
    def __init__(self,
                 root_path: str = 'data/sarc_gif',
                 split: str = 'train'):
        """
        Initialize SARC-GIF dataset
        
        Args:
            root_path: Path to dataset root
            split: 'train', 'val', or 'test'
        """
        super().__init__('SARC-GIF', root_path, split)
        self.load_data()
        self.preprocess()
    
    def load_data(self):
        """Load SARC-GIF dataset"""
        # Expected directory structure:
        # data/sarc_gif/
        #    ├── train.json
        #    ├── val.json
        #    ├── test.json
        #    ├── gifs/
        #    └── frames/
        
        split_path = os.path.join(self.root_path, f'{self.split}.json')
        
        if not os.path.exists(split_path):
            print(f"Warning: {split_path} not found. Creating empty dataset.")
            return
        
        with open(split_path, 'r') as f:
            data = json.load(f)
        
        for sample_id, sample_data in data.items():
            utterance = sample_data.get('text', '')
            sarcasm = sample_data.get('sarcasm', False)
            gif_id = sample_data.get('gif_id', '')
            
            # Get GIF path
            visual_path = os.path.join(
                self.root_path, 'gifs', f'{gif_id}.gif'
            ) if os.path.exists(os.path.join(self.root_path, 'gifs')) else None
            
            sample = DataSample(
                utterance=utterance,
                context=[],
                speaker='',
                sarcasm_label=int(sarcasm),
                sentiment_implicit=None,
                sentiment_explicit=None,
                emotion_implicit=None,
                emotion_explicit=None,
                visual_path=visual_path
            )
            
            self.samples.append(sample)
    
    def preprocess(self):
        """Preprocess loaded data"""
        if len(self.samples) == 0:
            print(f"Warning: No samples loaded for {self.split} split")
            return
        
        labels = self.get_labels()
        sarcastic_count = np.sum(labels)
        print(f"[{self.name}] Loaded {len(self)} samples from {self.split} split")
        print(f"  Sarcastic: {sarcastic_count} ({100*sarcastic_count/len(self):.1f}%)")
        print(f"  Non-sarcastic: {len(self)-sarcastic_count} ({100*(1-np.mean(labels)):.1f}%)")
        
        # Count samples with visual data
        with_visual = sum(1 for s in self.samples if s.visual_path and 
                         os.path.exists(s.visual_path))
        print(f"  Samples with visual data: {with_visual}/{len(self)}")
