"""
SarcasNet-99: Main model architecture for multimodal sarcasm detection
Based on paper: Sentiment and Emotion help Sarcasm? A Multi-task Learning Framework
"""

import tensorflow as tf
from tensorflow.keras import layers, Model, backend as K
from tensorflow.keras.optimizers import Adam
from typing import List, Dict, Tuple, Optional
import numpy as np

from ..adaptive_fusion import AdaptiveFusionPolicy, ModalityFusionModule
from .attention_layers import MultiheadAttention, TemporalAttention


class SarcasNet99(Model):
    """
    SarcasNet-99: Multi-task learning architecture for sarcasm detection
    with sentiment and emotion prediction
    
    Tasks:
    1. Sarcasm Detection (binary classification)
    2. Sentiment Analysis (implicit and explicit)
    3. Emotion Recognition (implicit and explicit)
    """
    
    def __init__(self,
                 text_dim: int = 300,
                 audio_dim: int = 128,
                 visual_dim: int = 2048,
                 rnn_units: int = 300,
                 dense_units: int = 100,
                 dropout_rates: List[float] = None,
                 num_split: int = 8,
                 multimodal: bool = True,
                 **kwargs):
        """
        Initialize SarcasNet-99
        
        Args:
            text_dim: Text feature dimension
            audio_dim: Audio feature dimension
            visual_dim: Visual feature dimension
            rnn_units: RNN units
            dense_units: Dense layer units
            dropout_rates: [main_dropout, internal_dropout, rnn_dropout]
            num_split: Number of splits for internal attention
            multimodal: Whether to use multimodal or text-only
        """
        super(SarcasNet99, self).__init__(**kwargs)
        
        self.text_dim = text_dim
        self.audio_dim = audio_dim
        self.visual_dim = visual_dim
        self.rnn_units = rnn_units
        self.dense_units = dense_units
        self.num_split = num_split
        self.multimodal = multimodal
        
        # Dropout rates
        if dropout_rates is None:
            dropout_rates = [0.7, 0.5, 0.5]
        self.dropout_main = dropout_rates[0]
        self.dropout_internal = dropout_rates[1]
        self.dropout_rnn = dropout_rates[2]
        
        # Build architecture
        self._build_architecture()
    
    def _build_architecture(self):
        """Build the complete architecture"""
        
        # ===== TEXT MODALITY =====
        self.text_rnn_forward = layers.GRU(self.rnn_units, 
                                          return_sequences=True,
                                          dropout=self.dropout_rnn,
                                          recurrent_dropout=self.dropout_rnn)
        self.text_rnn_backward = layers.GRU(self.rnn_units,
                                           return_sequences=True,
                                           dropout=self.dropout_rnn,
                                           recurrent_dropout=self.dropout_rnn,
                                           go_backwards=True)
        
        self.text_temporal_attn = TemporalAttention(self.dense_units)
        self.text_dense = layers.Dense(self.dense_units, activation='relu')
        self.text_dropout = layers.Dropout(self.dropout_internal)
        
        # ===== AUDIO MODALITY =====
        self.audio_dense = layers.Dense(self.dense_units, activation='relu')
        self.audio_dropout = layers.Dropout(self.dropout_internal)
        
        # ===== VISUAL MODALITY =====
        self.visual_dense = layers.Dense(self.dense_units, activation='relu')
        self.visual_dropout = layers.Dropout(self.dropout_internal)
        
        # ===== MULTIMODAL FUSION =====
        if self.multimodal:
            self.adaptive_fusion = AdaptiveFusionPolicy(
                modalities=['text', 'audio', 'visual'],
                fusion_dim=self.dense_units,
                num_split=self.num_split
            )
        
        # ===== FUSION RNN =====
        self.fusion_rnn = layers.GRU(self.rnn_units,
                                    return_sequences=False,
                                    dropout=self.dropout_rnn,
                                    recurrent_dropout=self.dropout_rnn)
        
        self.fusion_dense = layers.Dense(self.dense_units, activation='relu')
        self.fusion_dropout = layers.Dropout(self.dropout_internal)
        
        # ===== OUTPUT LAYERS (Multi-task learning) =====
        # Task 1: Binary sarcasm classification
        self.sarcasm_output = layers.Dense(2, activation='softmax', 
                                          name='sarcasm')
        
        # Task 2: Implicit sentiment (3 classes: positive, negative, neutral)
        self.sentiment_implicit_output = layers.Dense(3, activation='softmax',
                                                      name='sentiment_implicit')
        
        # Task 3: Explicit sentiment
        self.sentiment_explicit_output = layers.Dense(3, activation='softmax',
                                                      name='sentiment_explicit')
        
        # Task 4: Implicit emotion (9 classes)
        self.emotion_implicit_output = layers.Dense(9, activation='sigmoid',
                                                    name='emotion_implicit')
        
        # Task 5: Explicit emotion
        self.emotion_explicit_output = layers.Dense(9, activation='sigmoid',
                                                    name='emotion_explicit')
    
    def _process_text_modality(self, text_input: tf.Tensor, 
                              training: bool = False) -> tf.Tensor:
        """
        Process text modality with bidirectional RNN and temporal attention
        
        Args:
            text_input: Text features (batch, seq_len, text_dim)
            training: Training flag
            
        Returns:
            Processed text features (batch, dense_units)
        """
        # Bidirectional RNN
        text_forward = self.text_rnn_forward(text_input)
        text_backward = self.text_rnn_backward(text_input)
        text_rnn = layers.concatenate([text_forward, text_backward], axis=-1)
        
        # Temporal attention
        text_attended = self.text_temporal_attn(text_rnn)
        
        # Dense layer
        text_processed = self.text_dense(text_attended)
        text_processed = self.text_dropout(text_processed, training=training)
        
        return text_processed
    
    def _process_audio_modality(self, audio_input: tf.Tensor,
                               training: bool = False) -> tf.Tensor:
        """
        Process audio modality
        
        Args:
            audio_input: Audio features (batch, audio_dim)
            training: Training flag
            
        Returns:
            Processed audio features (batch, dense_units)
        """
        audio_processed = self.audio_dense(audio_input)
        audio_processed = self.audio_dropout(audio_processed, training=training)
        return audio_processed
    
    def _process_visual_modality(self, visual_input: tf.Tensor,
                                training: bool = False) -> tf.Tensor:
        """
        Process visual modality
        
        Args:
            visual_input: Visual features (batch, visual_dim)
            training: Training flag
            
        Returns:
            Processed visual features (batch, dense_units)
        """
        visual_processed = self.visual_dense(visual_input)
        visual_processed = self.visual_dropout(visual_processed, training=training)
        return visual_processed
    
    def call(self, inputs: Dict[str, tf.Tensor], 
            training: bool = False) -> Dict[str, tf.Tensor]:
        """
        Forward pass
        
        Args:
            inputs: Dictionary with keys:
                - 'text': Text features (batch, seq_len, text_dim)
                - 'audio': Audio features (batch, audio_dim) [optional if text_only]
                - 'visual': Visual features (batch, visual_dim) [optional if text_only]
            training: Training flag
            
        Returns:
            Dictionary with task outputs:
                - 'sarcasm': Sarcasm predictions
                - 'sentiment_implicit': Implicit sentiment
                - 'sentiment_explicit': Explicit sentiment
                - 'emotion_implicit': Implicit emotion
                - 'emotion_explicit': Explicit emotion
        """
        # Process text (always present)
        text_features = inputs.get('text')
        text_processed = self._process_text_modality(text_features, training=training)
        
        outputs = {}
        
        if self.multimodal:
            # Process audio and visual
            audio_features = inputs.get('audio')
            visual_features = inputs.get('visual')
            
            audio_processed = self._process_audio_modality(audio_features, training=training)
            visual_processed = self._process_visual_modality(visual_features, training=training)
            
            # Adaptive fusion
            fused = self.adaptive_fusion([text_processed, audio_processed, visual_processed])
        else:
            # Use only text
            fused = text_processed
        
        # Fusion RNN (for temporal modeling of fused features)
        if len(fused.shape) == 2:
            # Add sequence dimension if needed
            fused = tf.expand_dims(fused, axis=1)
        
        fusion_rnn_output = self.fusion_rnn(fused)
        fusion_output = self.fusion_dense(fusion_rnn_output)
        fusion_output = self.fusion_dropout(fusion_output, training=training)
        
        # Multi-task outputs
        outputs['sarcasm'] = self.sarcasm_output(fusion_output)
        outputs['sentiment_implicit'] = self.sentiment_implicit_output(fusion_output)
        outputs['sentiment_explicit'] = self.sentiment_explicit_output(fusion_output)
        outputs['emotion_implicit'] = self.emotion_implicit_output(fusion_output)
        outputs['emotion_explicit'] = self.emotion_explicit_output(fusion_output)
        
        return outputs
    
    def compile_model(self, 
                     learning_rate: float = 0.001,
                     losses: Optional[Dict] = None,
                     loss_weights: Optional[Dict] = None,
                     metrics: Optional[Dict] = None):
        """
        Compile the model with appropriate loss functions
        
        Args:
            learning_rate: Learning rate for optimizer
            losses: Custom loss functions (optional)
            loss_weights: Task weights (optional)
            metrics: Custom metrics (optional)
        """
        if losses is None:
            losses = {
                'sarcasm': 'categorical_crossentropy',
                'sentiment_implicit': 'categorical_crossentropy',
                'sentiment_explicit': 'categorical_crossentropy',
                'emotion_implicit': 'binary_crossentropy',
                'emotion_explicit': 'binary_crossentropy'
            }
        
        if loss_weights is None:
            loss_weights = {
                'sarcasm': 1.0,
                'sentiment_implicit': 0.5,
                'sentiment_explicit': 0.5,
                'emotion_implicit': 0.3,
                'emotion_explicit': 0.3
            }
        
        if metrics is None:
            metrics = {
                'sarcasm': ['accuracy'],
                'sentiment_implicit': ['accuracy'],
                'sentiment_explicit': ['accuracy'],
                'emotion_implicit': ['accuracy'],
                'emotion_explicit': ['accuracy']
            }
        
        optimizer = Adam(learning_rate=learning_rate)
        
        self.compile(
            optimizer=optimizer,
            loss=losses,
            loss_weights=loss_weights,
            metrics=metrics
        )
    
    def get_config(self):
        """Return model configuration"""
        config = {
            'text_dim': self.text_dim,
            'audio_dim': self.audio_dim,
            'visual_dim': self.visual_dim,
            'rnn_units': self.rnn_units,
            'dense_units': self.dense_units,
            'dropout_rates': [self.dropout_main, self.dropout_internal, self.dropout_rnn],
            'num_split': self.num_split,
            'multimodal': self.multimodal,
        }
        return config
