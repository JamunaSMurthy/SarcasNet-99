"""
Main preprocessing module for data preparation
"""

import numpy as np
from typing import Dict, List, Tuple, Optional
from .feature_extractor import (
    TextFeatureExtractor, AudioFeatureExtractor, 
    VisualFeatureExtractor, FeatureExtractorFactory
)
from ..utils import normalize_features, create_masks, Logger


class Preprocessor:
    """Main preprocessing class for multimodal data"""
    
    def __init__(self, config: Optional[Dict] = None):
        """
        Initialize preprocessor
        
        Args:
            config: Configuration dictionary with feature dimensions and settings
        """
        self.config = config or {}
        self.text_dim = self.config.get('text_feature_dim', 300)
        self.audio_dim = self.config.get('audio_feature_dim', 128)
        self.visual_dim = self.config.get('visual_feature_dim', 2048)
        
        # Initialize feature extractors
        self.text_extractor = FeatureExtractorFactory.create_text_extractor(self.text_dim)
        self.audio_extractor = FeatureExtractorFactory.create_audio_extractor(self.audio_dim)
        self.visual_extractor = FeatureExtractorFactory.create_visual_extractor(self.visual_dim)
        
        Logger.info("Preprocessor initialized successfully")
    
    def preprocess_text(self, texts: List[str], max_len: int = 50) -> Tuple[np.ndarray, np.ndarray]:
        """
        Preprocess text data
        
        Args:
            texts: List of text strings
            max_len: Maximum sequence length
            
        Returns:
            Tuple of (text_features, text_lengths)
        """
        Logger.info(f"Preprocessing {len(texts)} texts with max_len={max_len}")
        text_features, text_lengths = self.text_extractor.extract_sequence(texts, max_len)
        text_features = normalize_features(text_features)
        return text_features, text_lengths
    
    def preprocess_audio(self, audio_paths: List[str]) -> np.ndarray:
        """
        Preprocess audio data
        
        Args:
            audio_paths: List of paths to audio files
            
        Returns:
            Audio features of shape (batch_size, audio_dim)
        """
        Logger.info(f"Preprocessing {len(audio_paths)} audio files")
        audio_features = self.audio_extractor.batch_extract(audio_paths)
        audio_features = normalize_features(audio_features)
        return audio_features
    
    def preprocess_visual(self, image_paths: List[str]) -> np.ndarray:
        """
        Preprocess visual data
        
        Args:
            image_paths: List of paths to image files
            
        Returns:
            Visual features of shape (batch_size, visual_dim)
        """
        Logger.info(f"Preprocessing {len(image_paths)} images")
        visual_features = self.visual_extractor.batch_extract(image_paths)
        visual_features = normalize_features(visual_features)
        return visual_features
    
    def preprocess_multimodal(self, 
                            texts: List[str],
                            audio_paths: Optional[List[str]] = None,
                            image_paths: Optional[List[str]] = None,
                            text_max_len: int = 50) -> Dict[str, np.ndarray]:
        """
        Preprocess multimodal data
        
        Args:
            texts: List of text strings
            audio_paths: List of paths to audio files (optional)
            image_paths: List of paths to image files (optional)
            text_max_len: Maximum text sequence length
            
        Returns:
            Dictionary with preprocessed features and metadata
        """
        Logger.info("Preprocessing multimodal data")
        
        result = {}
        
        # Process text
        text_features, text_lengths = self.preprocess_text(texts, text_max_len)
        result['text'] = text_features
        result['text_lengths'] = text_lengths
        
        # Process audio if provided
        if audio_paths is not None:
            audio_features = self.preprocess_audio(audio_paths)
            result['audio'] = audio_features
        
        # Process visual if provided
        if image_paths is not None:
            visual_features = self.preprocess_visual(image_paths)
            result['visual'] = visual_features
        
        return result
    
    def create_context_mask(self, lengths: np.ndarray, max_len: int) -> np.ndarray:
        """
        Create attention masks for context
        
        Args:
            lengths: Array of context lengths
            max_len: Maximum length
            
        Returns:
            Binary mask array
        """
        return create_masks(lengths, max_len)
    
    @staticmethod
    def normalize_batch(features: np.ndarray) -> np.ndarray:
        """
        Normalize a batch of features
        
        Args:
            features: Feature array of any shape
            
        Returns:
            Normalized features
        """
        return normalize_features(features)
    
    @staticmethod
    def split_train_test(data: np.ndarray, test_size: float = 0.2, 
                        random_state: int = 42) -> Tuple[np.ndarray, np.ndarray]:
        """
        Split data into train and test sets
        
        Args:
            data: Data array
            test_size: Test set proportion
            random_state: Random seed
            
        Returns:
            Tuple of (train_data, test_data)
        """
        np.random.seed(random_state)
        indices = np.random.permutation(len(data))
        split_idx = int(len(data) * (1 - test_size))
        
        train_indices = indices[:split_idx]
        test_indices = indices[split_idx:]
        
        return data[train_indices], data[test_indices]
