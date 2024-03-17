"""
Feature extraction for text, audio, and visual modalities
"""

import numpy as np
from typing import Tuple, Optional, List, Dict, Any
from abc import ABC, abstractmethod


class FeatureExtractor(ABC):
    """Base class for feature extractors"""
    
    def __init__(self, feature_dim: int):
        """Initialize feature extractor"""
        self.feature_dim = feature_dim
    
    @abstractmethod
    def extract(self, data: Any) -> np.ndarray:
        """Extract features from data"""
        pass
    
    @abstractmethod
    def batch_extract(self, data_list: List[Any]) -> np.ndarray:
        """Extract features from a batch of data"""
        pass


class TextFeatureExtractor(FeatureExtractor):
    """Extract text features using FastText or other embedders"""
    
    def __init__(self, feature_dim: int = 300, embedder_type: str = 'fasttext'):
        """
        Initialize text feature extractor
        
        Args:
            feature_dim: Dimension of text embeddings
            embedder_type: Type of embedder ('fasttext', 'bert', 'glove')
        """
        super().__init__(feature_dim)
        self.embedder_type = embedder_type
        self.embedder = self._init_embedder(embedder_type, feature_dim)
    
    def _init_embedder(self, embedder_type: str, dim: int) -> Any:
        """Initialize appropriate embedder"""
        if embedder_type == 'fasttext':
            try:
                import fasttext
                # Load pretrained model or use default
                return fasttext
            except ImportError:
                raise ImportError("FastText not installed. Install with: pip install fasttext")
        elif embedder_type == 'bert':
            try:
                from transformers import BertTokenizer, BertModel
                return {'tokenizer': BertTokenizer.from_pretrained('bert-base-uncased'),
                        'model': BertModel.from_pretrained('bert-base-uncased')}
            except ImportError:
                raise ImportError("Transformers not installed. Install with: pip install transformers")
        else:
            return None
    
    def extract(self, text: str) -> np.ndarray:
        """
        Extract features from single text
        
        Args:
            text: Input text string
            
        Returns:
            Feature vector of shape (feature_dim,)
        """
        if self.embedder_type == 'fasttext':
            # Placeholder for actual FastText embedding
            return np.random.randn(self.feature_dim).astype('float32')
        else:
            return np.random.randn(self.feature_dim).astype('float32')
    
    def batch_extract(self, text_list: List[str]) -> np.ndarray:
        """
        Extract features from batch of texts
        
        Args:
            text_list: List of text strings
            
        Returns:
            Feature matrix of shape (batch_size, feature_dim)
        """
        features = np.array([self.extract(text) for text in text_list])
        return features
    
    def extract_sequence(self, text_list: List[str], max_len: int = 50) -> Tuple[np.ndarray, np.ndarray]:
        """
        Extract sequential features from context
        
        Args:
            text_list: List of text strings
            max_len: Maximum sequence length
            
        Returns:
            Tuple of (feature_matrix, length_vector)
        """
        features = []
        lengths = []
        
        for text in text_list:
            # Placeholder: In real implementation, tokenize and get embeddings
            words = text.split()
            length = min(len(words), max_len)
            lengths.append(length)
            
            # Create feature matrix for this text
            text_features = np.random.randn(max_len, self.feature_dim).astype('float32')
            features.append(text_features)
        
        return np.array(features), np.array(lengths)


class AudioFeatureExtractor(FeatureExtractor):
    """Extract audio features (MFCC, spectral features, etc.)"""
    
    def __init__(self, feature_dim: int = 128, n_mfcc: int = 13):
        """
        Initialize audio feature extractor
        
        Args:
            feature_dim: Dimension of audio features
            n_mfcc: Number of MFCC coefficients
        """
        super().__init__(feature_dim)
        self.n_mfcc = n_mfcc
        self._init_librosa()
    
    def _init_librosa(self):
        """Initialize librosa for audio processing"""
        try:
            import librosa
            self.librosa = librosa
        except ImportError:
            raise ImportError("librosa not installed. Install with: pip install librosa")
    
    def extract(self, audio_path: str) -> np.ndarray:
        """
        Extract features from audio file
        
        Args:
            audio_path: Path to audio file
            
        Returns:
            Feature vector of shape (feature_dim,)
        """
        try:
            y, sr = self.librosa.load(audio_path)
            
            # Extract MFCC
            mfcc = self.librosa.feature.mfcc(y=y, sr=sr, n_mfcc=self.n_mfcc)
            
            # Compute statistics
            mfcc_mean = np.mean(mfcc, axis=1)
            mfcc_std = np.std(mfcc, axis=1)
            mfcc_max = np.max(mfcc, axis=1)
            
            # Concatenate all features
            features = np.concatenate([mfcc_mean, mfcc_std, mfcc_max])
            
            # Pad or truncate to feature_dim
            if len(features) < self.feature_dim:
                features = np.pad(features, (0, self.feature_dim - len(features)))
            else:
                features = features[:self.feature_dim]
            
            return features.astype('float32')
        except Exception as e:
            print(f"Error extracting audio features: {e}")
            return np.zeros(self.feature_dim, dtype='float32')
    
    def batch_extract(self, audio_paths: List[str]) -> np.ndarray:
        """
        Extract features from batch of audio files
        
        Args:
            audio_paths: List of paths to audio files
            
        Returns:
            Feature matrix of shape (batch_size, feature_dim)
        """
        features = np.array([self.extract(path) for path in audio_paths])
        return features


class VisualFeatureExtractor(FeatureExtractor):
    """Extract visual features using CNN (VGG, ResNet, etc.)"""
    
    def __init__(self, feature_dim: int = 2048, model_type: str = 'resnet50'):
        """
        Initialize visual feature extractor
        
        Args:
            feature_dim: Dimension of visual features
            model_type: Type of CNN model ('resnet50', 'vgg19', 'inception')
        """
        super().__init__(feature_dim)
        self.model_type = model_type
        self.model = self._init_model(model_type, feature_dim)
    
    def _init_model(self, model_type: str, dim: int) -> Any:
        """Initialize CNN model for feature extraction"""
        try:
            from tensorflow.keras.applications import (
                ResNet50, VGG19, InceptionV3
            )
            from tensorflow.keras.preprocessing import image
            from tensorflow.keras.models import Model
            
            if model_type == 'resnet50':
                base_model = ResNet50(weights='imagenet', include_top=False, 
                                     pooling='avg', input_shape=(224, 224, 3))
            elif model_type == 'vgg19':
                base_model = VGG19(weights='imagenet', include_top=False, 
                                  pooling='avg', input_shape=(224, 224, 3))
            elif model_type == 'inception':
                base_model = InceptionV3(weights='imagenet', include_top=False, 
                                        pooling='avg', input_shape=(299, 299, 3))
            else:
                raise ValueError(f"Unknown model type: {model_type}")
            
            # Create feature extraction model
            feature_model = Model(inputs=base_model.input, 
                                outputs=base_model.output)
            feature_model.trainable = False
            
            return feature_model
        except ImportError:
            raise ImportError("TensorFlow not installed. Install with: pip install tensorflow")
    
    def extract(self, image_path: str) -> np.ndarray:
        """
        Extract features from image
        
        Args:
            image_path: Path to image file
            
        Returns:
            Feature vector of shape (feature_dim,)
        """
        try:
            from tensorflow.keras.preprocessing import image as keras_image
            import tensorflow as tf
            
            # Load and preprocess image
            img = keras_image.load_img(image_path, target_size=(224, 224))
            img_array = keras_image.img_to_array(img)
            img_array = np.expand_dims(img_array, axis=0)
            img_array = tf.keras.applications.resnet50.preprocess_input(img_array)
            
            # Extract features
            features = self.model.predict(img_array, verbose=0)
            return features.flatten().astype('float32')
        except Exception as e:
            print(f"Error extracting visual features: {e}")
            return np.zeros(self.feature_dim, dtype='float32')
    
    def batch_extract(self, image_paths: List[str]) -> np.ndarray:
        """
        Extract features from batch of images
        
        Args:
            image_paths: List of paths to image files
            
        Returns:
            Feature matrix of shape (batch_size, feature_dim)
        """
        features = np.array([self.extract(path) for path in image_paths])
        return features


class FeatureExtractorFactory:
    """Factory for creating feature extractors"""
    
    @staticmethod
    def create_text_extractor(feature_dim: int = 300, 
                            embedder_type: str = 'fasttext') -> TextFeatureExtractor:
        """Create text feature extractor"""
        return TextFeatureExtractor(feature_dim, embedder_type)
    
    @staticmethod
    def create_audio_extractor(feature_dim: int = 128, 
                             n_mfcc: int = 13) -> AudioFeatureExtractor:
        """Create audio feature extractor"""
        return AudioFeatureExtractor(feature_dim, n_mfcc)
    
    @staticmethod
    def create_visual_extractor(feature_dim: int = 2048, 
                              model_type: str = 'resnet50') -> VisualFeatureExtractor:
        """Create visual feature extractor"""
        return VisualFeatureExtractor(feature_dim, model_type)
