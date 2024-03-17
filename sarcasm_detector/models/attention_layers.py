"""
Attention layer implementations for SarcasNet-99
"""

import tensorflow as tf
from tensorflow.keras import layers


class MultiheadAttention(layers.Layer):
    """
    Multihead attention layer
    """
    
    def __init__(self, d_model: int, num_heads: int, **kwargs):
        """
        Initialize multihead attention
        
        Args:
            d_model: Model dimension
            num_heads: Number of attention heads
        """
        super(MultiheadAttention, self).__init__(**kwargs)
        self.num_heads = num_heads
        self.d_model = d_model
        
        assert d_model % self.num_heads == 0
        
        self.depth = d_model // self.num_heads
        
        self.wq = layers.Dense(d_model)
        self.wk = layers.Dense(d_model)
        self.wv = layers.Dense(d_model)
        
        self.dense = layers.Dense(d_model)
    
    def split_heads(self, x: tf.Tensor) -> tf.Tensor:
        """Split last dimension into (num_heads, depth)"""
        batch_size = tf.shape(x)[0]
        x = tf.reshape(x, (batch_size, -1, self.num_heads, self.depth))
        return tf.transpose(x, perm=[0, 2, 1, 3])
    
    def call(self, v: tf.Tensor, k: tf.Tensor, q: tf.Tensor, mask=None) -> tf.Tensor:
        """Forward pass"""
        batch_size = tf.shape(q)[0]
        
        q = self.wq(q)
        k = self.wk(k)
        v = self.wv(v)
        
        q = self.split_heads(q)
        k = self.split_heads(k)
        v = self.split_heads(v)
        
        scaled_attention, attention_weights = self.scaled_dot_product_attention(
            q, k, v, mask)
        
        scaled_attention = tf.transpose(scaled_attention, perm=[0, 2, 1, 3])
        concat_attention = tf.reshape(scaled_attention, 
                                     (batch_size, -1, self.d_model))
        
        output = self.dense(concat_attention)
        
        return output, attention_weights
    
    @staticmethod
    def scaled_dot_product_attention(q: tf.Tensor, k: tf.Tensor, 
                                    v: tf.Tensor, mask=None):
        """Calculate the attention weights"""
        matmul_qk = tf.matmul(q, k, transpose_b=True)
        
        dk = tf.cast(tf.shape(k)[-1], tf.float32)
        scaled_attention_logits = matmul_qk / tf.math.sqrt(dk)
        
        if mask is not None:
            scaled_attention_logits += (mask * -1e9)
        
        attention_weights = tf.nn.softmax(scaled_attention_logits, axis=-1)
        output = tf.matmul(attention_weights, v)
        
        return output, attention_weights


class TemporalAttention(layers.Layer):
    """
    Temporal attention for sequence processing
    """
    
    def __init__(self, units: int, **kwargs):
        """
        Initialize temporal attention
        
        Args:
            units: Number of units
        """
        super(TemporalAttention, self).__init__(**kwargs)
        self.units = units
        self.W = layers.Dense(units, activation='tanh')
        self.u = layers.Dense(1)
    
    def call(self, inputs: tf.Tensor, mask=None) -> tf.Tensor:
        """
        Apply temporal attention
        
        Args:
            inputs: Input tensor of shape (batch, time, features)
            mask: Optional mask
            
        Returns:
            Context vector
        """
        # Apply dense layer to compute attention scores
        uit = self.W(inputs)
        ait = self.u(uit)
        
        if mask is not None:
            ait = ait + (mask * -1e9)
        
        # Softmax normalization
        ait = tf.nn.softmax(ait, axis=1)
        
        # Weighted sum (context vector)
        weighted_input = inputs * ait
        output = tf.reduce_sum(weighted_input, axis=1)
        
        return output
