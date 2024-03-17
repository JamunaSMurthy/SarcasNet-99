"""
Adaptive Fusion Policy for multimodal fusion
"""

import numpy as np
from typing import List, Tuple, Dict, Optional
import tensorflow as tf
from tensorflow.keras import layers, backend as K


def attention_mechanism(query: tf.Tensor, key: tf.Tensor, 
                       value: tf.Tensor) -> tf.Tensor:
    """
    Scaled dot-product attention
    
    Args:
        query: Query tensor
        key: Key tensor
        value: Value tensor
        
    Returns:
        Attention output
    """
    # Compute attention scores
    scores = tf.matmul(query, key, transpose_b=True)
    scores = scores / tf.math.sqrt(tf.cast(tf.shape(key)[-1], tf.float32))
    
    # Apply softmax
    weights = tf.nn.softmax(scores, axis=-1)
    
    # Apply weights to values
    output = tf.matmul(weights, value)
    return output


class InternalAttention(layers.Layer):
    """
    Internal attention layer for cross-modal attention
    Computes attention between different modalities
    """
    
    def __init__(self, units: int = 100, **kwargs):
        """
        Initialize internal attention layer
        
        Args:
            units: Number of units in attention mechanism
        """
        super(InternalAttention, self).__init__(**kwargs)
        self.units = units
    
    def build(self, input_shape):
        """Build layer"""
        # input_shape is a list of shapes for [query, key, value]
        self.query_dense = layers.Dense(self.units, activation='relu')
        self.key_dense = layers.Dense(self.units, activation='relu')
        self.value_dense = layers.Dense(self.units, activation='relu')
        super().build(input_shape)
    
    def call(self, inputs: List[tf.Tensor]) -> tf.Tensor:
        """
        Call internal attention
        
        Args:
            inputs: List of [query, key, value] tensors
            
        Returns:
            Attention output
        """
        query, key, value = inputs
        
        # Project to same dimension
        query = self.query_dense(query)
        key = self.key_dense(key)
        value = self.value_dense(value)
        
        # Apply scaled dot-product attention
        return attention_mechanism(query, key, value)


class ExternalAttention(layers.Layer):
    """
    External attention layer for self-attention within modality
    """
    
    def __init__(self, units: int = 100, **kwargs):
        """
        Initialize external attention layer
        
        Args:
            units: Number of units in attention mechanism
        """
        super(ExternalAttention, self).__init__(**kwargs)
        self.units = units
        self.dense = layers.Dense(units, activation='relu')
    
    def call(self, inputs: tf.Tensor) -> tf.Tensor:
        """
        Call external attention (self-attention)
        
        Args:
            inputs: Input tensor
            
        Returns:
            Self-attention output
        """
        # Self-attention: query, key, value are all the same
        projected = self.dense(inputs)
        return attention_mechanism(projected, projected, inputs)


class AdaptiveFusionPolicy(layers.Layer):
    """
    Adaptive Fusion Policy - dynamically weights and combines multimodal features
    
    Based on the paper: learns optimal fusion weights for different modalities
    """
    
    def __init__(self, 
                 modalities: List[str] = ['text', 'audio', 'visual'],
                 fusion_dim: int = 100,
                 num_split: int = 8,
                 **kwargs):
        """
        Initialize adaptive fusion policy
        
        Args:
            modalities: List of modality names
            fusion_dim: Dimension of fusion layer
            num_split: Number of splits for internal attention
        """
        super(AdaptiveFusionPolicy, self).__init__(**kwargs)
        self.modalities = modalities
        self.fusion_dim = fusion_dim
        self.num_split = num_split
        self.num_modalities = len(modalities)
    
    def build(self, input_shapes):
        """Build layer"""
        # Internal attention layers (cross-modal)
        self.internal_attentions = {}
        for i in range(self.num_modalities):
            for j in range(self.num_modalities):
                if i != j:
                    key = f"{self.modalities[i]}_{self.modalities[j]}"
                    self.internal_attentions[key] = InternalAttention(self.fusion_dim)
        
        # External attention layer (self-attention)
        self.external_attention = ExternalAttention(self.fusion_dim)
        
        # Fusion weights (learnable)
        self.fusion_weights = self.add_weight(
            name='fusion_weights',
            shape=(self.num_modalities,),
            initializer='glorot_uniform',
            trainable=True
        )
        
        # Output projection
        self.output_projection = layers.Dense(self.fusion_dim, activation='relu')
        
        super().build(input_shapes)
    
    def call(self, inputs: List[tf.Tensor]) -> tf.Tensor:
        """
        Call adaptive fusion policy
        
        Args:
            inputs: List of modality tensors [text, audio, visual]
            
        Returns:
            Fused feature tensor
        """
        # Reshape inputs for internal attention (split into num_split parts)
        reshaped_inputs = []
        for x in inputs:
            if len(x.shape) == 2:
                # Add sequence dimension if needed
                x = tf.expand_dims(x, axis=1)
            
            # Reshape for multi-head attention
            batch_size = tf.shape(x)[0]
            seq_len = tf.shape(x)[1]
            feat_dim = x.shape[-1]
            
            # Only reshape if divisible by num_split
            if feat_dim % self.num_split == 0:
                x_reshaped = tf.reshape(x, (batch_size, seq_len, 
                                           self.num_split, feat_dim // self.num_split))
            else:
                x_reshaped = x
            
            reshaped_inputs.append(x_reshaped)
        
        # Compute internal attention (cross-modal)
        internal_features = []
        for i in range(self.num_modalities):
            cross_attn_outputs = []
            for j in range(self.num_modalities):
                if i != j:
                    key = f"{self.modalities[i]}_{self.modalities[j]}"
                    # Get flattened versions for attention
                    query_flat = tf.reshape(reshaped_inputs[i], 
                                          (tf.shape(reshaped_inputs[i])[0], -1))
                    key_flat = tf.reshape(reshaped_inputs[j], 
                                         (tf.shape(reshaped_inputs[j])[0], -1))
                    value_flat = key_flat
                    
                    # Apply internal attention
                    attn_out = self.internal_attentions[key](
                        [query_flat, key_flat, value_flat]
                    )
                    cross_attn_outputs.append(attn_out)
            
            if cross_attn_outputs:
                # Concatenate cross-modal attention outputs
                internal_features.append(
                    tf.concat(cross_attn_outputs, axis=-1)
                )
        
        # Apply external attention (self-attention on concatenated features)
        if internal_features:
            concatenated = tf.concat(internal_features, axis=-1)
        else:
            concatenated = tf.concat([tf.reshape(x, (tf.shape(x)[0], -1)) 
                                     for x in inputs], axis=-1)
        
        external_features = self.external_attention(concatenated)
        
        # Adaptive weighting
        # Softmax normalization of fusion weights
        normalized_weights = tf.nn.softmax(self.fusion_weights)
        
        # Weight each modality's features
        weighted_features = []
        for i, x in enumerate(inputs):
            x_flat = tf.reshape(x, (tf.shape(x)[0], -1))
            weighted = x_flat * normalized_weights[i]
            weighted_features.append(weighted)
        
        # Concatenate weighted features with attention outputs
        if weighted_features:
            all_features = tf.concat(weighted_features + [external_features], axis=-1)
        else:
            all_features = external_features
        
        # Project to output dimension
        output = self.output_projection(all_features)
        
        return output
    
    def get_config(self):
        """Return layer configuration"""
        config = super().get_config()
        config.update({
            'modalities': self.modalities,
            'fusion_dim': self.fusion_dim,
            'num_split': self.num_split,
        })
        return config


class ModalityFusionModule(layers.Layer):
    """
    Complete modality fusion module combining internal and external attention
    """
    
    def __init__(self, 
                 num_modalities: int = 3,
                 attention_dim: int = 100,
                 num_split: int = 8,
                 dropout_rate: float = 0.5,
                 **kwargs):
        """
        Initialize modality fusion module
        
        Args:
            num_modalities: Number of modalities to fuse
            attention_dim: Dimension of attention layers
            num_split: Number of splits for attention
            dropout_rate: Dropout rate
        """
        super(ModalityFusionModule, self).__init__(**kwargs)
        self.num_modalities = num_modalities
        self.attention_dim = attention_dim
        self.num_split = num_split
        self.dropout_rate = dropout_rate
    
    def build(self, input_shapes):
        """Build layer"""
        # Internal attention pairs
        self.internal_attentions = [
            [InternalAttention(self.attention_dim) 
             for _ in range(self.num_modalities)]
            for _ in range(self.num_modalities)
        ]
        
        # External attention
        self.external_attention = ExternalAttention(self.attention_dim)
        
        # Fusion layer
        self.fusion_layer = layers.Dense(self.attention_dim, activation='relu')
        self.dropout = layers.Dropout(self.dropout_rate)
        
        super().build(input_shapes)
    
    def call(self, inputs: List[tf.Tensor], training=None) -> tf.Tensor:
        """
        Call modality fusion
        
        Args:
            inputs: List of modality tensors
            training: Training flag
            
        Returns:
            Fused feature tensor
        """
        # Flatten all modalities
        flattened = [tf.reshape(x, (tf.shape(x)[0], -1)) for x in inputs]
        
        # Concatenate for external attention
        concatenated = tf.concat(flattened, axis=-1)
        
        # Apply external attention
        external = self.external_attention(concatenated)
        
        # Fuse
        fused = self.fusion_layer(external)
        fused = self.dropout(fused, training=training)
        
        return fused
