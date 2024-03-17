"""
Inference module for sarcasm detection
"""

import numpy as np
from typing import Dict, List, Optional
import tensorflow as tf
from ..models import SarcasNet99
from ..preprocessing import Preprocessor
from ..utils import Logger


class SarcasmDetector:
    """
    High-level interface for sarcasm detection inference
    """
    
    def __init__(self,
                 model: SarcasNet99,
                 preprocessor: Optional[Preprocessor] = None,
                 multimodal: bool = True):
        """
        Initialize sarcasm detector
        
        Args:
            model: Trained SarcasNet99 model
            preprocessor: Preprocessor for feature extraction
            multimodal: Whether to use multimodal features
        """
        self.model = model
        self.preprocessor = preprocessor
        self.multimodal = multimodal
        Logger.info("SarcasmDetector initialized")
    
    def predict(self,
               text: str,
               context: Optional[List[str]] = None,
               audio_path: Optional[str] = None,
               image_path: Optional[str] = None) -> Dict:
        """
        Predict sarcasm for a single utterance
        
        Args:
            text: Utterance text
            context: Optional context utterances
            audio_path: Path to audio file (for multimodal)
            image_path: Path to image file (for multimodal)
            
        Returns:
            Dictionary with predictions and probabilities
        """
        # Combine text into batch
        texts = [text]
        contexts = [context] if context else [[]]
        audio_paths = [audio_path] if audio_path else None
        image_paths = [image_path] if image_path else None
        
        predictions = self.batch_predict(texts, contexts, audio_paths, image_paths)
        
        # Return first result
        return {
            'sarcasm_prob': float(predictions['sarcasm'][0, 1]),
            'sarcasm_label': int(np.argmax(predictions['sarcasm'][0])),
            'sentiment_implicit_prob': predictions['sentiment_implicit'][0].tolist(),
            'sentiment_implicit_label': int(np.argmax(predictions['sentiment_implicit'][0])),
            'sentiment_explicit_prob': predictions['sentiment_explicit'][0].tolist(),
            'sentiment_explicit_label': int(np.argmax(predictions['sentiment_explicit'][0])),
            'emotion_implicit_prob': predictions['emotion_implicit'][0].tolist(),
            'emotion_explicit_prob': predictions['emotion_explicit'][0].tolist(),
        }
    
    def batch_predict(self,
                     texts: List[str],
                     contexts: Optional[List[List[str]]] = None,
                     audio_paths: Optional[List[str]] = None,
                     image_paths: Optional[List[str]] = None) -> Dict[str, np.ndarray]:
        """
        Batch prediction
        
        Args:
            texts: List of utterance texts
            contexts: Optional list of context lists
            audio_paths: Optional list of audio paths
            image_paths: Optional list of image paths
            
        Returns:
            Dictionary with batch predictions
        """
        # Preprocess text
        if self.preprocessor:
            text_features, text_lengths = self.preprocessor.preprocess_text(
                texts, max_len=50
            )
        else:
            # Simple bow representation if no preprocessor
            text_features = self._simple_text_features(texts)
            text_lengths = np.array([len(t.split()) for t in texts])
        
        # Prepare input dictionary
        model_inputs = {
            'text': text_features
        }
        
        # Add audio if available
        if audio_paths and self.multimodal and self.preprocessor:
            audio_features = self.preprocessor.preprocess_audio(audio_paths)
            model_inputs['audio'] = audio_features
        else:
            # Dummy audio features
            model_inputs['audio'] = np.random.randn(len(texts), 128).astype('float32')
        
        # Add visual if available
        if image_paths and self.multimodal and self.preprocessor:
            visual_features = self.preprocessor.preprocess_visual(image_paths)
            model_inputs['visual'] = visual_features
        else:
            # Dummy visual features
            model_inputs['visual'] = np.random.randn(len(texts), 2048).astype('float32')
        
        # Get predictions
        raw_outputs = self.model(model_inputs, training=False)
        
        # Convert to numpy if using TensorFlow
        predictions = {}
        for task, output in raw_outputs.items():
            if isinstance(output, tf.Tensor):
                predictions[task] = output.numpy()
            else:
                predictions[task] = output
        
        return predictions
    
    @staticmethod
    def _simple_text_features(texts: List[str], dim: int = 300) -> np.ndarray:
        """Create simple text features for demo purposes"""
        features = []
        for text in texts:
            # Simple: hash-based dummy features
            hash_val = hash(text) % (2**32)
            np.random.seed(hash_val)
            feat = np.random.randn(50, dim).astype('float32')
            features.append(feat)
        return np.array(features)
    
    def predict_proba(self,
                     text: str,
                     context: Optional[List[str]] = None) -> Dict[str, np.ndarray]:
        """
        Get probability distributions for a single instance
        
        Args:
            text: Utterance text
            context: Optional context utterances
            
        Returns:
            Dictionary with probability distributions
        """
        predictions = self.predict(text, context)
        
        return {
            'sarcasm': np.array([1 - predictions['sarcasm_prob'], 
                                predictions['sarcasm_prob']]),
            'sentiment_implicit': np.array(predictions['sentiment_implicit_prob']),
            'sentiment_explicit': np.array(predictions['sentiment_explicit_prob']),
            'emotion_implicit': np.array(predictions['emotion_implicit_prob']),
            'emotion_explicit': np.array(predictions['emotion_explicit_prob']),
        }
    
    @classmethod
    def from_checkpoint(cls,
                       checkpoint_path: str,
                       preprocessor: Optional[Preprocessor] = None,
                       multimodal: bool = True) -> 'SarcasmDetector':
        """
        Load detector from checkpoint
        
        Args:
            checkpoint_path: Path to model checkpoint
            preprocessor: Optional preprocessor
            multimodal: Whether model is multimodal
            
        Returns:
            SarcasmDetector instance
        """
        # Load model
        model = tf.keras.models.load_model(checkpoint_path)
        
        return cls(model, preprocessor, multimodal)
    
    def save(self, path: str) -> None:
        """Save model checkpoint"""
        self.model.save(path)
        Logger.info(f"Model saved to {path}")
