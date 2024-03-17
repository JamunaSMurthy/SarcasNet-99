# Quick Start Guide - SarcasNet-99

## 5-Minute Setup

### 1. Clone and Setup
```bash
cd SarcasNet-99
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Download Datasets

**Option A: Use Example Data**
```bash
# Create sample dataset structure
mkdir -p data/datasets/mustard/audio data/datasets/mustard/visual
mkdir -p data/datasets/sarc_tedx
mkdir -p data/datasets/sarc_gif/gifs
```

**Option B: Download from Sources**

- **MUStARD**: https://github.com/soujanyaporia/MUStARD
- **SARC-TEDx**: Included in SARC GitHub
- **SARC-GIF**: Contact authors or research communities

### 3. First Training Run

```bash
# Start training with default config
python train.py --config configs/config.json --output-dir results/demo
```

### 4. Make Your First Prediction

```bash
python infer.py \
  --model results/demo/best_model.h5 \
  --text "This is the best day ever!"
```

### 5. Python API Usage

```python
from sarcasm_detector.models import SarcasNet99
from sarcasm_detector.inference import SarcasmDetector
from sarcasm_detector.preprocessing import Preprocessor

# Build model
model = SarcasNet99(multimodal=True)
model.compile_model()

# Setup detector
detector = SarcasmDetector(model, Preprocessor())

# Predict!
result = detector.predict("Great, another meeting!")
print(f"Sarcasm: {result['sarcasm_prob']:.1%}")
```

## Dataset Preparation Details

### MUStARD Dataset

**Format**: JSON with utterance, context, and labels

```bash
# Download from official repository
git clone https://github.com/soujanyaporia/MUStARD.git
cp -r MUStARD/data/mustard_data/* data/datasets/mustard/
```

**Expected Files**:
- `train.json` - Training split
- `val.json` - Validation split  
- `test.json` - Test split
- `audio/` - Audio feature files
- `visual/` - Visual feature files

### SARC-TEDx Dataset

**Format**: JSON lines format

```bash
# Extract from SARC repository
# https://github.com/NLPAueb/SARC
cp sarc_tedx_data/* data/datasets/sarc_tedx/
```

### SARC-GIF Dataset

**Format**: JSON + Image files

```bash
# Organize GIF files
mkdir -p data/datasets/sarc_gif/gifs
# ... place GIF files here
```

## Common Tasks

### Train on Single Dataset
```bash
python train.py --config configs/config.json
```

### Train on Multiple Datasets (Ensemble)
Edit `configs/config.json` to include multiple datasets:
```json
{
  "datasets": {
    "mustard": { "path": "data/datasets/mustard", "split": "train" },
    "sarc_gif": { "path": "data/datasets/sarc_gif", "split": "train" }
  }
}
```

### Batch Inference from File

Prepare `data/samples.json`:
```json
[
  {"text": "This is great!", "context": ["You lost the game"]},
  {"text": "Just wonderful", "context": ["Your house burned down"]}
]
```

```bash
python infer.py --model model.h5 --file data/samples.json --output results.json
```

### Transfer Learning

```python
from sarcasm_detector.models import SarcasNet99

# Load pre-trained model
model = SarcasNet99()
model.load_weights('pretrained_model.h5')

# Fine-tune
model.compile_model(learning_rate=0.0001)  # Lower learning rate
model.fit(new_data, ...)
```

### Custom Evaluation Metrics

```python
from sarcasm_detector.evaluation import MetricsCalculator

results = MetricsCalculator.classification_metrics(
    y_true=ground_truth,
    y_pred=predictions,
    task_name='Sarcasm Detection'
)

print(f"F1 Score: {results['f1']}")
print(f"Precision: {results['precision']}")
print(f"Recall: {results['recall']}")
```

## Troubleshooting

### Issue: "Module not found"
```bash
# Make sure PYTHONPATH includes project root
export PYTHONPATH="${PYTHONPATH}:$(pwd)"
python train.py ...
```

### Issue: GPU Memory Error
Edit `configs/config.json`:
```json
{
  "training": {
    "batch_size": 16  # Reduce from 32
  }
}
```

### Issue: Dataset not loading
```python
# Check dataset directory structure
import os
# Ensure files exist at correct paths
assert os.path.exists('data/datasets/mustard/train.json')
```

### Issue: Slow Inference
- Use `multimodal=False` for text-only (faster)
- Reduce `text_max_len` in config
- Use batch inference for multiple samples

## Next Steps

1. **Explore Examples**: Check `EXAMPLE_NOTEBOOK.md`
2. **Read Full Docs**: See `README_COMPLETE.md`
3. **Understand Architecture**: Review the paper (link in README)
4. **Customize**: Modify model/datasets for your use case
5. **Deploy**: Create web service or API

## Key Files Reference

| File | Purpose |
|------|---------|
| `train.py` | Training script |
| `infer.py` | Inference script |
| `configs/config.json` | Configuration file |
| `sarcasm_detector/models/sarcas_net_99.py` | Main model |
| `sarcasm_detector/datasets/` | Dataset loaders |
| `sarcasm_detector/preprocessing/` | Feature extraction |

## Performance Tips

1. **Use Preprocessing Cache**: Save preprocessed features to avoid recalculation
2. **Batch Processing**: Use batch_predict() for faster inference
3. **Device Placement**: Configure GPU in config.json
4. **Mixed Precision**: Use tf.keras.mixed_precision for faster training

## Support & Resources

- **Paper**: ACL 2020 - https://www.aclweb.org/anthology/2020.acl-main.401
- **MUStARD**: https://github.com/soujanyaporia/MUStARD
- **SARC**: https://github.com/NLPAueb/SARC
- **Documentation**: See README_COMPLETE.md

---

**Ready to detect sarcasm? Start with step 1! 🎯**
