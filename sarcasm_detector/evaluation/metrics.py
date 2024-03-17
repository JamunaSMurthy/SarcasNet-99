"""
Metrics calculation for model evaluation
"""

import numpy as np
from typing import Dict, Tuple, Optional, List
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_auc_score,
    precision_recall_curve, roc_curve, auc
)


class MetricsCalculator:
    """Calculate comprehensive evaluation metrics"""
    
    @staticmethod
    def classify_predictions(predictions: np.ndarray) -> np.ndarray:
        """
        Convert probability predictions to class labels
        
        Args:
            predictions: Probability predictions or soft predictions
            
        Returns:
            Hard predictions (class indices)
        """
        if len(predictions.shape) == 1:
            # Binary predictions
            return (predictions > 0.5).astype(int)
        else:
            # Multi-class: take argmax
            return np.argmax(predictions, axis=-1)
    
    @staticmethod
    def classification_metrics(y_true: np.ndarray, 
                              y_pred: np.ndarray,
                              task_name: str = 'Task',
                              labels: List[str] = None) -> Dict:
        """
        Calculate classification metrics
        
        Args:
            y_true: Ground truth labels
            y_pred: Predicted labels
            task_name: Name of task for reporting
            labels: Label names for classification report
            
        Returns:
            Dictionary of metrics
        """
        # Handle soft predictions
        if y_pred.ndim > 1:
            y_pred = np.argmax(y_pred, axis=-1)
        
        accuracy = accuracy_score(y_true, y_pred)
        precision = precision_score(y_true, y_pred, average='weighted', zero_division=0)
        recall = recall_score(y_true, y_pred, average='weighted', zero_division=0)
        f1 = f1_score(y_true, y_pred, average='weighted', zero_division=0)
        
        # Per-class metrics
        precision_per_class = precision_score(y_true, y_pred, 
                                             average=None, zero_division=0)
        recall_per_class = recall_score(y_true, y_pred, 
                                       average=None, zero_division=0)
        f1_per_class = f1_score(y_true, y_pred, 
                               average=None, zero_division=0)
        
        # Confusion matrix
        cm = confusion_matrix(y_true, y_pred)
        
        result = {
            'task': task_name,
            'accuracy': float(accuracy),
            'precision': float(precision),
            'recall': float(recall),
            'f1': float(f1),
            'precision_per_class': precision_per_class.tolist(),
            'recall_per_class': recall_per_class.tolist(),
            'f1_per_class': f1_per_class.tolist(),
            'confusion_matrix': cm.tolist(),
        }
        
        return result
    
    @staticmethod
    def multilabel_metrics(y_true: np.ndarray,
                          y_pred: np.ndarray,
                          threshold: float = 0.5,
                          task_name: str = 'Task') -> Dict:
        """
        Calculate multilabel metrics (for emotion classification)
        
        Args:
            y_true: Binary ground truth matrix (batch_size, num_labels)
            y_pred: Probability predictions or binary predictions
            threshold: Threshold for converting probabilities to binary
            task_name: Name of task for reporting
            
        Returns:
            Dictionary of metrics
        """
        # Convert to binary if needed
        if y_pred.max() <= 1.0 and y_pred.min() >= 0.0 and y_pred.dtype in ['float32', 'float64']:
            y_pred_binary = (y_pred > threshold).astype(int)
        else:
            y_pred_binary = y_pred.astype(int)
        
        # Per-label metrics
        num_labels = y_true.shape[1]
        results = {
            'task': task_name,
            'threshold': threshold,
            'per_label_f1': [],
            'per_label_precision': [],
            'per_label_recall': [],
        }
        
        for label_idx in range(num_labels):
            y_true_label = y_true[:, label_idx]
            y_pred_label = y_pred_binary[:, label_idx]
            
            precision = precision_score(y_true_label, y_pred_label, zero_division=0)
            recall = recall_score(y_true_label, y_pred_label, zero_division=0)
            f1 = f1_score(y_true_label, y_pred_label, zero_division=0)
            
            results['per_label_precision'].append(float(precision))
            results['per_label_recall'].append(float(recall))
            results['per_label_f1'].append(float(f1))
        
        # Macro-averaged metrics
        results['macro_precision'] = float(np.mean(results['per_label_precision']))
        results['macro_recall'] = float(np.mean(results['per_label_recall']))
        results['macro_f1'] = float(np.mean(results['per_label_f1']))
        
        return results


def evaluate_sarcasm(y_true: np.ndarray, 
                     y_pred: np.ndarray) -> Dict:
    """
    Evaluate sarcasm detection task
    
    Args:
        y_true: Ground truth labels (binary)
        y_pred: Model predictions
        
    Returns:
        Evaluation metrics
    """
    return MetricsCalculator.classification_metrics(
        y_true, y_pred,
        task_name='Sarcasm Detection',
        labels=['Non-Sarcastic', 'Sarcastic']
    )


def evaluate_sentiment(y_true: np.ndarray,
                      y_pred: np.ndarray,
                      sentiment_type: str = 'implicit') -> Dict:
    """
    Evaluate sentiment classification task
    
    Args:
        y_true: Ground truth labels (3-class)
        y_pred: Model predictions
        sentiment_type: 'implicit' or 'explicit'
        
    Returns:
        Evaluation metrics
    """
    return MetricsCalculator.classification_metrics(
        y_true, y_pred,
        task_name=f'Sentiment ({sentiment_type})',
        labels=['Positive', 'Negative', 'Neutral']
    )


def evaluate_emotion(y_true: np.ndarray,
                     y_pred: np.ndarray,
                     emotion_type: str = 'implicit') -> Dict:
    """
    Evaluate emotion recognition task
    
    Args:
        y_true: Ground truth labels (multi-label, 9 emotions)
        y_pred: Model predictions
        emotion_type: 'implicit' or 'explicit'
        
    Returns:
        Evaluation metrics
    """
    return MetricsCalculator.multilabel_metrics(
        y_true, y_pred,
        task_name=f'Emotion ({emotion_type})',
        threshold=0.5
    )


def evaluate_multitask(predictions: Dict[str, np.ndarray],
                       ground_truth: Dict[str, np.ndarray],
                       weights: Dict[str, float] = None) -> Dict:
    """
    Evaluate multi-task learning model
    
    Args:
        predictions: Dictionary of task predictions
        ground_truth: Dictionary of ground truth labels
        weights: Task weights for computing weighted average
        
    Returns:
        Comprehensive evaluation results
    """
    if weights is None:
        weights = {
            'sarcasm': 1.0,
            'sentiment_implicit': 0.5,
            'sentiment_explicit': 0.5,
            'emotion_implicit': 0.3,
            'emotion_explicit': 0.3,
        }
    
    results = {
        'per_task': {},
        'weighted_f1': 0.0,
    }
    
    weighted_f1_sum = 0
    weight_sum = 0
    
    # Evaluate sarcasm
    if 'sarcasm' in predictions:
        results['per_task']['sarcasm'] = evaluate_sarcasm(
            ground_truth['sarcasm'],
            predictions['sarcasm']
        )
        f1 = results['per_task']['sarcasm']['f1']
        weight = weights.get('sarcasm', 1.0)
        weighted_f1_sum += f1 * weight
        weight_sum += weight
    
    # Evaluate implicit sentiment
    if 'sentiment_implicit' in predictions:
        results['per_task']['sentiment_implicit'] = evaluate_sentiment(
            ground_truth.get('sentiment_implicit'),
            predictions['sentiment_implicit'],
            'implicit'
        )
        f1 = results['per_task']['sentiment_implicit']['f1']
        weight = weights.get('sentiment_implicit', 0.5)
        weighted_f1_sum += f1 * weight
        weight_sum += weight
    
    # Evaluate explicit sentiment
    if 'sentiment_explicit' in predictions:
        results['per_task']['sentiment_explicit'] = evaluate_sentiment(
            ground_truth.get('sentiment_explicit'),
            predictions['sentiment_explicit'],
            'explicit'
        )
        f1 = results['per_task']['sentiment_explicit']['f1']
        weight = weights.get('sentiment_explicit', 0.5)
        weighted_f1_sum += f1 * weight
        weight_sum += weight
    
    # Evaluate implicit emotion
    if 'emotion_implicit' in predictions:
        results['per_task']['emotion_implicit'] = evaluate_emotion(
            ground_truth.get('emotion_implicit'),
            predictions['emotion_implicit'],
            'implicit'
        )
        macro_f1 = results['per_task']['emotion_implicit'].get('macro_f1', 0)
        weight = weights.get('emotion_implicit', 0.3)
        weighted_f1_sum += macro_f1 * weight
        weight_sum += weight
    
    # Evaluate explicit emotion
    if 'emotion_explicit' in predictions:
        results['per_task']['emotion_explicit'] = evaluate_emotion(
            ground_truth.get('emotion_explicit'),
            predictions['emotion_explicit'],
            'explicit'
        )
        macro_f1 = results['per_task']['emotion_explicit'].get('macro_f1', 0)
        weight = weights.get('emotion_explicit', 0.3)
        weighted_f1_sum += macro_f1 * weight
        weight_sum += weight
    
    # Compute weighted average
    if weight_sum > 0:
        results['weighted_f1'] = weighted_f1_sum / weight_sum
    
    return results
