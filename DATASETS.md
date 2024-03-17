# Dataset Documentation - SarcasNet-99

Comprehensive guide for working with supported datasets.

## Table of Contents
1. [MUStARD Dataset](#mustard-dataset)
2. [SARC-TEDx Dataset](#sarc-tedx-dataset)
3. [SARC-GIF Dataset](#sarc-gif-dataset)
4. [Data Format Specifications](#data-format-specifications)
5. [Dataset Loading](#dataset-loading)
6. [Data Statistics](#data-statistics)

---

## MUStARD Dataset

### Overview
**MUStARD** (Multimodal Sarcasm Detection) is a dataset of multimodal utterances from TV shows with sarcasm labels.

### Key Information
- **Language**: English
- **Sources**: Friends, The Big Bang Theory, The Golden Girls, Sarcasmaholics Anonymous
- **Total Samples**: ~4,000 utterances
- **Modalities**: Text, Audio, Visual
- **Task**: Binary sarcasm classification
- **Enhanced Version**: SE-MUStARD includes sentiment and emotion labels
- **Official Repository**: https://github.com/soujanyaporia/MUStARD

### Directory Structure
```
mustard/
├── train.json              # Training split
├── val.json                # Validation split
├── test.json               # Test split
├── audio/
│   ├── 1_60.wav           # Audio features/samples
│   ├── 1_70.wav
│   └── ...
└── visual/
    ├── 1_60.mat           # Visual features
    ├── 1_70.mat
    └── ...
```

### Data Format

```json
{
    "sample_id": {
        "utterance": "It's just a privilege to watch your mind at work.",
        "speaker": "SHELDON",
        "context": [
            "I never would have identified the fingerprints of string theory...",
            "My apologies. What's your plan?"
        ],
        "context_speakers": ["LEONARD", "SHELDON"],
        "sarcasm": true,
        "show": "BBT",
        "implicit-sentiment": "positive",
        "explicit-sentiment": "positive",
        "implicit-emotion": null,
        "explicit-emotion": null
    }
}
```

### Labels

**Sarcasm**: 
- `true`: Sarcastic utterance
- `false`: Non-sarcastic utterance

**Sentiment** (SE-MUStARD):
- Implicit: Implied sentiment
- Explicit: Explicitly expressed sentiment
- Values: "positive", "negative", "neutral"

**Emotion** (SE-MUStARD):
- Implicit: Implied emotions
- Explicit: Explicitly expressed emotions
- 9 emotion classes (anger, anticipation, disgust, fear, joy, sadness, surprise, trust, neutral)

### Loading in Code

```python
from sarcasm_detector.datasets import DatasetFactory

# Load MUStARD dataset
dataset = DatasetFactory.create_dataset(
    'mustard',
    root_path='data/datasets/mustard',
    split='train',
    include_se=True  # Include sentiment & emotion labels
)

# Access data
utterances = dataset.get_utterances()
labels = dataset.get_labels()
sentiment = dataset.get_sentiment_implicit()
stats = dataset.stats()

print(stats)
# Output:
# {
#     'total_samples': 3600,
#     'sarcastic': 1800,
#     'non_sarcastic': 1800,
#     'sarcasm_ratio': 0.5
# }
```

### Statistics
- **Train/Val/Test Split**: 70% / 15% / 15%
- **Class Balance**: Roughly balanced (50% sarcastic)
- **Audio Duration**: 2-30 seconds per utterance
- **Context Length**: 1-5 preceding utterances
- **Feature Dimensions**:
  - Text: 300-dim FastText embeddings
  - Audio: 13-39 MFCC coefficients
  - Visual: 2048-dim ResNet features

---

## SARC-TEDx Dataset

### Overview
**SARC-TEDx** is a curated subset of the SARC dataset focused on TED talk transcripts.

### Key Information
- **Language**: English
- **Domain**: TED talks transcriptions
- **Total Samples**: ~1000+ utterances
- **Modalities**: Text (+ optional: transcribed audio)
- **Task**: Binary sarcasm classification
- **Base Paper**: https://arxiv.org/abs/1907.06032

### Directory Structure
```
sarc_tedx/
├── train.json
├── val.json
├── test.json
├── transcripts/
│   └── (transcript files organized by talk ID)
└── features/
    └── (optional pre-extracted features)
```

### Data Format

```json
{
    "sample_id": {
        "utterance": "Well, that's one way to solve the problem.",
        "context": [
            "Previous speakers or context utterances..."
        ],
        "speaker": "Speaker ID",
        "sarcasm": true,
        "source": "talk_id_12345",
        "timestamp": "00:12:34"
    }
}
```

### Labels

**Sarcasm**:
- `true`: Sarcastic comment
- `false`: Non-sarcastic comment

### Characteristics
- More **formal language** than Reddit or Twitter
- Longer **contextual dependencies**
- **Professional speakers** - more consistent speech patterns
- Clear **turn-taking** structure
- More **subtle sarcasm** compared to other datasets

### Loading in Code

```python
dataset = DatasetFactory.create_dataset(
    'sarc_tedx',
    root_path='data/datasets/sarc_tedx',
    split='train'
)

print(f"Samples: {len(dataset)}")
print(f"Stats: {dataset.stats()}")
```

---

## SARC-GIF Dataset

### Overview
**SARC-GIF** contains sarcastic comments paired with GIF responses, where the GIF often indicates visual irony/sarcasm.

### Key Information
- **Language**: English
- **Sources**: Reddit, Twitter
- **Total Samples**: ~1000+ posts with GIF replies
- **Modalities**: Text + Visual (GIF images)
- **Task**: Binary sarcasm classification
- **Key Feature**: Visual modality is highly predictive of sarcasm

### Directory Structure
```
sarc_gif/
├── train.json
├── val.json
├── test.json
├── gifs/
│   ├── gif_001.gif
│   ├── gif_002.gif
│   └── ...
└── frames/
    └── (extracted frames from GIFs for feature extraction)
```

### Data Format

```json
{
    "sample_id": {
        "text": "Just great, another day at work!",
        "gif_id": "gif_001",
        "sarcasm": true,
        "source": "reddit",
        "subreddit": "funny"
    }
}
```

### Labels

**Sarcasm**:
- `true`: Sarcastic post with ironic/contrasting GIF
- `false`: Non-sarcastic post

### Visual Modality
- **GIF Files**: Typically 1-10 seconds, 30-60 FPS
- **Visual Features**: 
  - Per-frame CNN features (ResNet50: 2048-dim)
  - Temporal pooling (mean, max, attention)
- **Typical Patterns**: 
  - Positive text + negative reaction GIF (contradiction)
  - Negative text + positive reaction GIF (contrast)

### Loading in Code

```python
dataset = DatasetFactory.create_dataset(
    'sarc_gif',
    root_path='data/datasets/sarc_gif',
    split='train'
)

# Check which samples have visual data
samples_with_visual = sum(
    1 for s in dataset.samples 
    if s.visual_path and os.path.exists(s.visual_path)
)
print(f"Samples with visual data: {samples_with_visual}/{len(dataset)}")
```

---

## Data Format Specifications

### Common Fields

All datasets follow a compatible format:

```python
class DataSample:
    utterance: str                          # Main text to classify
    context: List[str]                      # Preceding context
    speaker: str                            # Who said it
    sarcasm_label: int                      # 0/1
    sentiment_implicit: Optional[int]       # 0-2 (pos/neg/neu)
    sentiment_explicit: Optional[int]       # 0-2
    emotion_implicit: Optional[List[int]]   # 9 emotion labels
    emotion_explicit: Optional[List[int]]   # 9 emotion labels
    audio_path: Optional[str]               # Path to audio
    visual_path: Optional[str]              # Path to image/GIF
```

### JSON Structure

All datasets use JSON or JSON-lines format:

**Standard JSON** (MUStARD, SARC-TEDx):
```json
{
    "id_1": { ... },
    "id_2": { ... }
}
```

**JSON Lines** (Optional format):
```
{"id": "1", "text": "...", ...}
{"id": "2", "text": "...", ...}
```

---

## Dataset Loading

### Single Dataset

```python
from sarcasm_detector.datasets import DatasetFactory

# Load any supported dataset
dataset = DatasetFactory.create_dataset(
    dataset_name='mustard',  # 'sarc_tedx', 'sarc_gif', etc.
    root_path='path/to/dataset',
    split='train'  # 'train', 'val', 'test'
)
```

### Multiple Datasets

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

for name, dataset in datasets.items():
    print(f"{name}: {len(dataset)} samples")
```

### Custom Dataset

```python
from sarcasm_detector.datasets import BaseDataset

class MyDataset(BaseDataset):
    def load_data(self):
        # Load your data
        pass
    
    def preprocess(self):
        # Preprocess
        pass

# Register
DatasetFactory.register_dataset('my_dataset', MyDataset)

# Use
dataset = DatasetFactory.create_dataset('my_dataset', 'path')
```

---

## Data Statistics

### MUStARD Statistics

| Metric | Value |
|--------|-------|
| Total Samples | ~4,000 |
| Sarcastic | ~1,960 (49%) |
| Non-sarcastic | ~2,040 (51%) |
| Shows | 4 |
| Language | English |
| Avg Context Length | 2-3 utterances |
| Avg Utterance Length | 10-15 words |

### SARC-TEDx Statistics

| Metric | Value |
|--------|-------|
| Total Samples | ~1,000+ |
| Sarcastic | ~400-450 (40-45%) |
| Non-sarcastic | ~550-600 (55-60%) |
| Talks | 500+ |
| Language | English |
| Avg Context Length | Long (multiple speakers) |
| Avg Utterance Length | 15-25 words |

### SARC-GIF Statistics

| Metric | Value |
|--------|-------|
| Total Samples | ~1,000+ |
| Sarcastic | ~500-600 (50-60%) |
| Non-sarcastic | ~400-500 (40-50%) |
| With Visual | ~95% |
| Language | English |
| Avg Text Length | 5-20 words |
| Avg GIF Duration | 2-8 seconds |

---

## Data Splits

All datasets support train/val/test splits:

```python
# Default splits
dataset = DatasetFactory.create_dataset('mustard', path, split='train')
dataset = DatasetFactory.create_dataset('mustard', path, split='val')
dataset = DatasetFactory.create_dataset('mustard', path, split='test')

# Create custom split
train_data, val_data = dataset.split_train_val(
    val_size=0.2,
    random_state=42
)
```

---

## Download Sources

### Official Sources

**MUStARD**:
```bash
git clone https://github.com/soujanyaporia/MUStARD.git
cd MUStARD
# Follow their setup instructions
```

**SARC & SARC-TEDx**:
```bash
git clone https://github.com/NLPAueb/SARC.git
cd SARC
# Download from their links
```

**SARC-GIF**:
- Contact paper authors or search for community releases

---

## Data Preparation Checklist

- [ ] Download raw datasets
- [ ] Extract JSON files to correct directory
- [ ] Download/extract audio files (if applicable)
- [ ] Download/extract visual files (if applicable)
- [ ] Validate JSON format
- [ ] Check file paths exist
- [ ] Create train/val/test splits if needed
- [ ] Preprocess features (optional)
- [ ] Store preprocessed features for faster loading

---

## Common Issues & Solutions

### Issue: "No such file or directory: dataset/train.json"
```python
# Check file exists
import os
assert os.path.exists('data/datasets/mustard/train.json')

# List available files
os.listdir('data/datasets/mustard/')
```

### Issue: Mismatched audio/visual files
```python
# Check all references exist
dataset = DatasetFactory.create_dataset('mustard', path)
for sample in dataset.samples:
    if sample.audio_path:
        assert os.path.exists(sample.audio_path), f"Missing {sample.audio_path}"
```

### Issue: Memory error with large datasets
```python
# Use memory mapping
from sarcasm_detector.utils import load_npz
data = load_npz('large_dataset.npz', mmap=True)
```

---

**For more details, see README_COMPLETE.md and examples in EXAMPLE_NOTEBOOK.md**
