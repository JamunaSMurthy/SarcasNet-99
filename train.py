"""
Training script for SarcasNet-99
Trains the multi-task learning model on sarcasm, sentiment, and emotion tasks
"""

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Dict, Optional
import numpy as np
import tensorflow as tf
from tensorflow.keras.callbacks import (
    EarlyStopping, ModelCheckpoint, TensorBoard, ReduceLROnPlateau
)

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from sarcasm_detector.models import SarcasNet99
from sarcasm_detector.preprocessing import Preprocessor
from sarcasm_detector.datasets import DatasetFactory
from sarcasm_detector.evaluation import evaluate_multitask
from sarcasm_detector.utils import Config, Logger, set_seed, ensure_dir


def load_config(config_path: str) -> Dict:
    """Load configuration from JSON file"""
    with open(config_path, 'r') as f:
        return json.load(f)


def prepare_dataset_inputs(dataset, preprocessor, text_max_len=50):
    """Prepare dataset inputs for model"""
    texts = dataset.get_utterances()
    
    # Preprocess text
    text_features, text_lengths = preprocessor.preprocess_text(texts, text_max_len)
    
    # Create dummy audio and visual for now (in real scenario, load from dataset)
    audio_features = np.random.randn(len(texts), 128).astype('float32')
    visual_features = np.random.randn(len(texts), 2048).astype('float32')
    
    # Normalize
    from sarcasm_detector.utils import normalize_features
    audio_features = normalize_features(audio_features)
    visual_features = normalize_features(visual_features)
    
    model_inputs = {
        'text': text_features,
        'audio': audio_features,
        'visual': visual_features,
    }
    
    # Prepare ground truth labels
    ground_truth = {
        'sarcasm': tf.keras.utils.to_categorical(dataset.get_labels(), 2),
    }
    
    # Add sentiment labels if available
    if dataset.get_sentiment_implicit() is not None:
        ground_truth['sentiment_implicit'] = tf.keras.utils.to_categorical(
            dataset.get_sentiment_implicit(), 3
        )
    
    if dataset.get_sentiment_explicit() is not None:
        ground_truth['sentiment_explicit'] = tf.keras.utils.to_categorical(
            dataset.get_sentiment_explicit(), 3
        )
    
    # Add emotion labels if available
    if dataset.get_emotion_implicit() is not None:
        ground_truth['emotion_implicit'] = dataset.get_emotion_implicit()
    
    if dataset.get_emotion_explicit() is not None:
        ground_truth['emotion_explicit'] = dataset.get_emotion_explicit()
    
    return model_inputs, ground_truth


def train(config_path: str = 'configs/config.json',
         output_dir: str = 'results/training'):
    """
    Train SarcasNet-99 model
    
    Args:
        config_path: Path to configuration file
        output_dir: Output directory for results and checkpoints
    """
    # Load configuration
    config = load_config(config_path)
    Logger.info(f"Loaded config from {config_path}")
    
    # Set random seed
    set_seed(config.get('seed', 1337))
    
    # Create output directory
    ensure_dir(output_dir)
    
    # Initialize preprocessor
    preprocessor = Preprocessor(config)
    Logger.info("Initialized preprocessor")
    
    # Load datasets
    dataset_configs = config.get('datasets', {})
    Logger.info(f"Loading {len(dataset_configs)} datasets...")
    
    all_datasets = DatasetFactory.create_multi_dataset(dataset_configs)
    Logger.info(f"Loaded {len(all_datasets)} datasets")
    
    # Use first dataset for now (in real scenario, combine multiple)
    dataset_name = list(all_datasets.keys())[0]
    dataset = all_datasets[dataset_name]
    
    Logger.info(f"Using {dataset_name} dataset")
    Logger.info(f"Dataset stats: {dataset.stats()}")
    
    # Split into train and validation
    train_dataset, val_dataset = dataset.split_train_val(
        val_size=config.get('val_size', 0.2),
        random_state=config.get('seed', 1337)
    )
    
    Logger.info(f"Train samples: {len(train_dataset)}")
    Logger.info(f"Val samples: {len(val_dataset)}")
    
    # Prepare inputs
    train_inputs, train_gt = prepare_dataset_inputs(
        train_dataset, preprocessor, 
        config.get('text_max_len', 50)
    )
    val_inputs, val_gt = prepare_dataset_inputs(
        val_dataset, preprocessor,
        config.get('text_max_len', 50)
    )
    
    Logger.info("Prepared dataset inputs")
    
    # Build model
    model = SarcasNet99(
        text_dim=config.get('text_feature_dim', 300),
        audio_dim=config.get('audio_feature_dim', 128),
        visual_dim=config.get('visual_feature_dim', 2048),
        rnn_units=config.get('rnn_units', 300),
        dense_units=config.get('dense_units', 100),
        dropout_rates=config.get('dropout_rates', [0.7, 0.5, 0.5]),
        num_split=config.get('num_split', 8),
        multimodal=config.get('multimodal', True),
    )
    
    Logger.info("Built SarcasNet99 model")
    
    # Compile model
    model.compile_model(
        learning_rate=config.get('learning_rate', 0.001)
    )
    
    Logger.info("Compiled model")
    
    # Callbacks
    callbacks = [
        EarlyStopping(
            monitor='val_loss',
            patience=config.get('early_stopping_patience', 10),
            restore_best_weights=True
        ),
        ModelCheckpoint(
            filepath=os.path.join(output_dir, 'best_model.h5'),
            monitor='val_loss',
            save_best_only=True
        ),
        TensorBoard(
            log_dir=os.path.join(output_dir, 'logs'),
            histogram_freq=0
        ),
        ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=5,
            min_lr=1e-6
        )
    ]
    
    # Train model
    Logger.info("Starting training...")
    history = model.fit(
        train_inputs,
        train_gt,
        validation_data=(val_inputs, val_gt),
        batch_size=config.get('batch_size', 32),
        epochs=config.get('epochs', 100),
        callbacks=callbacks,
        verbose=1
    )
    
    Logger.info("Training completed")
    
    # Save model
    model_path = os.path.join(output_dir, 'final_model.h5')
    model.save(model_path)
    Logger.info(f"Model saved to {model_path}")
    
    # Evaluate on validation set
    val_predictions = model(val_inputs, training=False)
    
    # Convert to numpy if needed
    val_predictions_np = {}
    for task, pred in val_predictions.items():
        if isinstance(pred, tf.Tensor):
            val_predictions_np[task] = pred.numpy()
        else:
            val_predictions_np[task] = pred
    
    # Evaluate
    eval_results = evaluate_multitask(val_predictions_np, val_gt)
    
    Logger.info("Evaluation Results:")
    Logger.info(json.dumps(eval_results, indent=2))
    
    # Save results
    results_path = os.path.join(output_dir, 'results.json')
    with open(results_path, 'w') as f:
        json.dump(eval_results, f, indent=2)
    
    Logger.info(f"Results saved to {results_path}")
    
    # Save training history
    history_path = os.path.join(output_dir, 'training_history.json')
    with open(history_path, 'w') as f:
        json.dump({k: v.tolist() if isinstance(v, np.ndarray) else v 
                  for k, v in history.history.items()}, f, indent=2)
    
    Logger.info(f"Training history saved to {history_path}")
    
    return model, eval_results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train SarcasNet-99 model')
    parser.add_argument('--config', type=str, default='configs/config.json',
                       help='Path to configuration file')
    parser.add_argument('--output-dir', type=str, default='results/training',
                       help='Output directory for results')
    
    args = parser.parse_args()
    
    train(args.config, args.output_dir)
