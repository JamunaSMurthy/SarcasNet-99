# API Reference - SarcasNet-99

Complete API documentation for the SarcasNet-99 codebase.

## Table of Contents
1. [Models API](#models-api)
2. [Preprocessing API](#preprocessing-api)
3. [Datasets API](#datasets-api)
4. [Evaluation API](#evaluation-api)
5. [Inference API](#inference-api)
6. [Utils API](#utils-api)

---

## Models API

### `SarcasNet99`

Main multi-task learning model for sarcasm, sentiment, and emotion detection.

#### Constructor
```python
SarcasNet99(
    text_dim: int = 300,
    audio_dim: int = 128,
    visual_dim: int = 2048,
    rnn_units: int = 300,
    dense_units: int = 100,
    dropout_rates: List[float] = [0.7, 0.5, 0.5],
    num_split: int = 8,
    multimodal: bool = True,
    **kwargs
)
```

#### Parameters
- `text_dim` (int): Dimension of text feature vectors
- `audio_dim` (int): Dimension of audio feature vectors
- `visual_dim` (int): Dimension of visual feature vectors
- `rnn_units` (int): Number of units in GRU layers
- `dense_units` (int): Number of units in dense layers
- `dropout_rates` (List[float]): [main_dropout, internal_dropout, rnn_dropout]
- `num_split` (int): Number of splits for internal attention mechanism
- `multimodal` (bool): Whether to use multimodal fusion (True) or text-only (False)

#### Methods

**`call(inputs, training=False)`**
```python
outputs = model(
    {
        'text': text_features,      # Shape: (batch, seq_len, text_dim)
        'audio': audio_features,    # Shape: (batch, audio_dim)
        'visual': visual_features   # Shape: (batch, visual_dim)
    },
    training=True
)

# Returns dict with keys:
# 'sarcasm': (batch, 2)                  - Binary classification
# 'sentiment_implicit': (batch, 3)       - 3-class classification
# 'sentiment_explicit': (batch, 3)       - 3-class classification
# 'emotion_implicit': (batch, 9)         - Multi-label classification
# 'emotion_explicit': (batch, 9)         - Multi-label classification
```

**`compile_model(learning_rate=0.001, losses=None, loss_weights=None, metrics=None)`**
```python
model.compile_model(
    learning_rate=0.001,
    losses={
        'sarcasm': 'categorical_crossentropy',
        'sentiment_implicit': 'categorical_crossentropy',
        'sentiment_explicit': 'categorical_crossentropy',
        'emotion_implicit': 'binary_crossentropy',
        'emotion_explicit': 'binary_crossentropy'
    },
    loss_weights={
        'sarcasm': 1.0,
        'sentiment_implicit': 0.5,
        'sentiment_explicit': 0.5,
        'emotion_implicit': 0.3,
        'emotion_explicit': 0.3
    }
)
```

**`fit(x, y, batch_size=32, epochs=100, callbacks=None, **kwargs)`**
```python
history = model.fit(
    x={'text': text_train, 'audio': audio_train, 'visual': visual_train},
    y={
        'sarcasm': sarcasm_labels,
        'sentiment_implicit': sentiment_labels,
        # ... more task labels
    },
    batch_size=32,
    epochs=100,
    validation_data=(val_inputs, val_labels),
    callbacks=[EarlyStopping(monitor='val_loss', patience=10)]
)
```

**`get_config()`**
```python
config = model.get_config()
# Returns:
# {
#     'text_dim': 300,
#     'audio_dim': 128,
#     'visual_dim': 2048,
#     'rnn_units': 300,
#     'dense_units': 100,
#     'dropout_rates': [0.7, 0.5, 0.5],
#     'num_split': 8,
#     'multimodal': True
# }
```

---

## Preprocessing API

### `Preprocessor`

Main preprocessing class for feature extraction and normalization.

#### Constructor
```python
Preprocessor(config: Optional[Dict] = None)
```

#### Parameters
- `config` (Dict, optional): Configuration with:
  - `text_feature_dim`: Default 300
  - `audio_feature_dim`: Default 128
  - `visual_feature_dim`: Default 2048

#### Methods

**`preprocess_text(texts, max_len=50)`**
```python
text_features, text_lengths = preprocessor.preprocess_text(
    texts=['Text 1', 'Text 2', ...],
    max_len=50
)
# Returns:
# text_features: shape (batch, max_len, text_feature_dim)
# text_lengths: shape (batch,)
```

**`preprocess_audio(audio_paths)`**
```python
audio_features = preprocessor.preprocess_audio(
    audio_paths=['path/to/audio1.wav', 'path/to/audio2.wav', ...]
)
# Returns: shape (batch, audio_feature_dim)
```

**`preprocess_visual(image_paths)`**
```python
visual_features = preprocessor.preprocess_visual(
    image_paths=['path/to/img1.jpg', 'path/to/img2.jpg', ...]
)
# Returns: shape (batch, visual_feature_dim)
```

**`preprocess_multimodal(texts, audio_paths=None, image_paths=None, text_max_len=50)`**
```python
result = preprocessor.preprocess_multimodal(
    texts=['...'],
    audio_paths=['...'],
    image_paths=['...'],
    text_max_len=50
)
# Returns dict:
# {
#     'text': array of shape (batch, max_len, text_dim),
#     'text_lengths': array of shape (batch,),
#     'audio': array of shape (batch, audio_dim),  # if provided
#     'visual': array of shape (batch, visual_dim)  # if provided
# }
```

### Feature Extractors

**`TextFeatureExtractor`**
```python
from sarcasm_detector.preprocessing import FeatureExtractorFactory

text_extractor = FeatureExtractorFactory.create_text_extractor(
    feature_dim=300,
    embedder_type='fasttext'  # 'fasttext', 'bert', 'glove'
)

features = text_extractor.batch_extract(['Text 1', 'Text 2'])
# Returns: shape (batch, feature_dim)
```

**`AudioFeatureExtractor`**
```python
audio_extractor = FeatureExtractorFactory.create_audio_extractor(
    feature_dim=128,
    n_mfcc=13
)

features = audio_extractor.batch_extract(['audio1.wav', 'audio2.wav'])
# Returns: shape (batch, feature_dim)
```

**`VisualFeatureExtractor`**
```python
visual_extractor = FeatureExtractorFactory.create_visual_extractor(
    feature_dim=2048,
    model_type='resnet50'  # 'resnet50', 'vgg19', 'inception'
)

features = visual_extractor.batch_extract(['img1.jpg', 'img2.jpg'])
# Returns: shape (batch, feature_dim)
```

---

## Datasets API

### `DatasetFactory`

Factory for creating and managing datasets.

#### Methods

**`create_dataset(dataset_name, root_path, split='train', **kwargs)`**
```python
dataset = DatasetFactory.create_dataset(
    dataset_name='mustard',      # 'sarc', 'sarc_tedx', 'sarc_gif'
    root_path='data/datasets/mustard',
    split='train',               # 'train', 'val', 'test'
    include_se=True              # for MUStARD
)
```

**`create_multi_dataset(dataset_configs)`**
```python
configs = {
    'mustard': {
        'dataset_name': 'mustard',
        'path': 'data/datasets/mustard',
        'split': 'train'
    },
    'sarc_gif': {
        'dataset_name': 'sarc_gif',
        'path': 'data/datasets/sarc_gif',
        'split': 'train'
    }
}

datasets = DatasetFactory.create_multi_dataset(configs)
# Returns: dict mapping names to dataset instances
```

**`list_available_datasets()`**
```python
available = DatasetFactory.list_available_datasets()
# Returns: ['mustard', 'sarc', 'sarc_tedx', 'sarc_gif']
```

**`register_dataset(name, dataset_class)`**
```python
from sarcasm_detector.datasets import BaseDataset

class MyDataset(BaseDataset):
    def load_data(self): ...
    def preprocess(self): ...

DatasetFactory.register_dataset('my_dataset', MyDataset)
```

### Dataset Methods

All datasets inherit from `BaseDataset`:

**`get_utterances()`**
```python
utterances = dataset.get_utterances()
# Returns: List[str]
```

**`get_labels()`**
```python
labels = dataset.get_labels()
# Returns: np.ndarray of shape (batch,) with 0/1 values
```

**`get_sentiment_implicit()`**
```python
sentiment = dataset.get_sentiment_implicit()
# Returns: np.ndarray of shape (batch,) with 0-2 values or None
```

**`get_emotion_implicit()`**
```python
emotions = dataset.get_emotion_implicit()
# Returns: np.ndarray of shape (batch, 9) with 0/1 values or None
```

**`get_contexts()`**
```python
contexts = dataset.get_contexts()
# Returns: List[List[str]]
```

**`stats()`**
```python
stats = dataset.stats()
# Returns:
# {
#     'total_samples': int,
#     'sarcastic': int,
#     'non_sarcastic': int,
#     'sarcasm_ratio': float
# }
```

**`split_train_val(val_size=0.2, random_state=42)`**
```python
train_set, val_set = dataset.split_train_val(val_size=0.2)
# Returns: Tuple[Dataset, Dataset]
```

---

## Evaluation API

### `MetricsCalculator`

Static methods for computing evaluation metrics.

**`classification_metrics(y_true, y_pred, task_name='', labels=None)`**
```python
results = MetricsCalculator.classification_metrics(
    y_true=ground_truth_labels,
    y_pred=predictions,
    task_name='Sarcasm Detection'
)
# Returns dict with:
# {
#     'accuracy': float,
#     'precision': float,
#     'recall': float,
#     'f1': float,
#     'precision_per_class': list,
#     'recall_per_class': list,
#     'f1_per_class': list,
#     'confusion_matrix': list[list]
# }
```

**`multilabel_metrics(y_true, y_pred, threshold=0.5, task_name='')`**
```python
results = MetricsCalculator.multilabel_metrics(
    y_true=emotion_labels,    # shape (batch, num_labels)
    y_pred=predictions,       # shape (batch, num_labels)
    threshold=0.5,
    task_name='Emotion'
)
# Returns dict with per-label and macro-averaged metrics
```

### Evaluation Functions

**`evaluate_sarcasm(y_true, y_pred)`**
```python
results = evaluate_sarcasm(ground_truth, predictions)
# Returns: Classification metrics for sarcasm task
```

**`evaluate_sentiment(y_true, y_pred, sentiment_type='implicit')`**
```python
results = evaluate_sentiment(ground_truth, predictions, 'implicit')
# Returns: Classification metrics for sentiment task
```

**`evaluate_emotion(y_true, y_pred, emotion_type='implicit')`**
```python
results = evaluate_emotion(ground_truth, predictions, 'implicit')
# Returns: Multi-label metrics for emotion task
```

**`evaluate_multitask(predictions, ground_truth, weights=None)`**
```python
results = evaluate_multitask(
    predictions={
        'sarcasm': sarcasm_pred,
        'sentiment_implicit': sent_impl_pred,
        # ... more tasks
    },
    ground_truth={
        'sarcasm': sarcasm_gt,
        'sentiment_implicit': sent_impl_gt,
        # ... more tasks
    },
    weights={
        'sarcasm': 1.0,
        'sentiment_implicit': 0.5,
        # ...
    }
)
# Returns:
# {
#     'per_task': { task_name: metrics, ... },
#     'weighted_f1': float
# }
```

---

## Inference API

### `SarcasmDetector`

High-level inference interface.

#### Constructor
```python
SarcasmDetector(
    model: SarcasNet99,
    preprocessor: Optional[Preprocessor] = None,
    multimodal: bool = True
)
```

#### Methods

**`predict(text, context=None, audio_path=None, image_path=None)`**
```python
prediction = detector.predict(
    text="This is definitely the best idea!",
    context=["Context utterance"],
    audio_path='path/to/audio.wav',
    image_path='path/to/image.jpg'
)
# Returns:
# {
#     'sarcasm_prob': float,
#     'sarcasm_label': int (0/1),
#     'sentiment_implicit_prob': list,
#     'sentiment_implicit_label': int,
#     'sentiment_explicit_prob': list,
#     'sentiment_explicit_label': int,
#     'emotion_implicit_prob': list,
#     'emotion_explicit_prob': list
# }
```

**`batch_predict(texts, contexts=None, audio_paths=None, image_paths=None)`**
```python
predictions = detector.batch_predict(
    texts=['Text 1', 'Text 2', ...],
    contexts=[['Context'], ['Context'], ...],
    audio_paths=['audio1.wav', 'audio2.wav', ...],
    image_paths=['img1.jpg', 'img2.jpg', ...]
)
# Returns dict mapping task names to np.ndarray predictions
```

**`predict_proba(text, context=None)`**
```python
proba = detector.predict_proba(text, context)
# Returns dict with probability distributions:
# {
#     'sarcasm': array [prob_not_sarcasm, prob_sarcasm],
#     'sentiment_implicit': array [p_pos, p_neg, p_neu],
#     ...
# }
```

**`from_checkpoint(checkpoint_path, preprocessor=None, multimodal=True)`**
```python
detector = SarcasmDetector.from_checkpoint(
    'results/model.h5',
    preprocessor=preprocessor,
    multimodal=True
)
```

**`save(path)`**
```python
detector.save('my_model.h5')
```

---

## Utils API

### `Config`

Configuration management.

```python
from sarcasm_detector.utils import Config

config = Config('configs/config.json')

# Get value
learning_rate = config.get('learning_rate', default=0.001)

# Set value
config.set('batch_size', 64)

# Convert to dict
config_dict = config.to_dict()
```

### `Logger`

Simple logging utility.

```python
from sarcasm_detector.utils import Logger

Logger.info("Training started")
Logger.warning("Low validation accuracy")
Logger.error("Training failed")
Logger.debug("Batch processed")
```

### Utility Functions

**`set_seed(seed=1337)`**
```python
from sarcasm_detector.utils import set_seed
set_seed(42)
```

**`normalize_features(features)`**
```python
from sarcasm_detector.utils import normalize_features
normalized = normalize_features(features)
# Normalizes to [-1, 1]
```

**`create_masks(lengths, max_len)`**
```python
from sarcasm_detector.utils import create_masks
masks = create_masks(lengths, max_len=50)
# Returns binary attention masks
```

**`ensure_dir(path)`**
```python
from sarcasm_detector.utils import ensure_dir
ensure_dir('results/training')
# Creates directory if not exists
```

**`load_json(path)`** / **`save_json(data, path)`**
```python
from sarcasm_detector.utils import load_json, save_json

data = load_json('data.json')
save_json(data, 'output.json')
```

---

## Exception Handling

Common exceptions you might encounter:

```python
# Dataset not found
try:
    dataset = DatasetFactory.create_dataset('unknown', path)
except ValueError as e:
    print(f"Dataset error: {e}")

# Missing files
try:
    model.load_weights('nonexistent.h5')
except (FileNotFoundError, ValueError) as e:
    print(f"Load error: {e}")

# Dimension mismatch
try:
    output = model(incorrect_inputs)
except (ValueError, tf.errors.InvalidArgumentError) as e:
    print(f"Shape error: {e}")
```

---

## Type Hints

All functions include proper type hints for IDE support:

```python
from typing import Dict, List, Tuple, Optional
import numpy as np
import tensorflow as tf

def example_function(
    data: np.ndarray,
    config: Dict[str, Any],
    batch_size: int = 32
) -> Tuple[np.ndarray, Dict]:
    ...
```

---

**For more examples and use cases, see EXAMPLE_NOTEBOOK.md and README_COMPLETE.md**
