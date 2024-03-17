# SarcasNet-99

A smart video analytical framework for sarcasm detection using novel adaptive fusion network and SarcasNet-99 model.

This implementation is based on the paper published in **The Visual Computer** (Springer, 2024):

> **A smart video analytical framework for sarcasm detection using novel adaptive fusion network and SarcasNet-99 model**  
> *Jamuna Srinivasa Murthy and GM Siddesh*  
> The Visual Computer, Volume 40, Issue 11, Pages 8085-8097, 2024

---

## 📋 Overview

SarcasNet-99 is a multimodal deep learning framework for detecting sarcasm in video content by analyzing text, audio, and visual modalities through a novel adaptive fusion mechanism. The framework performs simultaneous prediction of sarcasm and related attributes (sentiment and emotion) for both implicit and explicit contexts.

### 🎯 Key Features

- **Multimodal Analysis**: Combines text, audio, and visual features for comprehensive sarcasm detection
- **Adaptive Fusion**: Novel attention-based adaptive fusion network for optimal modality combination
- **Multi-task Learning**: Simultaneous prediction of 5 related tasks:
  - Sarcasm detection (binary classification)
  - Implicit sentiment classification (3-class)
  - Explicit sentiment classification (3-class)
  - Implicit emotion classification (9-class)
  - Explicit emotion classification (9-class)
- **Multiple Datasets**: Pre-configured support for MUStARD, SARC-TEDx, and SARC-GIF datasets
- **Easy-to-use API**: Simple inference interface for predictions

---

## 🏗️ Architecture

![SarcasNet-99 Architecture](sarcasm_detector/images/Architecture.png)

The model architecture consists of:
1. **Feature Extraction**: Modality-specific feature extractors (text, audio, visual)
2. **Modality Processing**: Independent processing streams with attention mechanisms
3. **Adaptive Fusion**: Cross-modal attention with learnable fusion weights
4. **Fusion RNN**: Temporal modeling of fused features
5. **Multi-task Heads**: 5 parallel output heads for different prediction tasks

---

## 🚀 Quick Start

### Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/SarcasNet-99.git
cd SarcasNet-99

# Install dependencies
pip install -r requirements.txt
```

### Basic Usage

```python
from sarcasm_detector import SarcasmDetector

# Load model
detector = SarcasmDetector.from_checkpoint('path/to/model')

# Single prediction
result = detector.predict({
    'utterance': 'Oh great, another data science paper',
    'audio_path': 'path/to/audio.wav',
    'visual_path': 'path/to/image.jpg'
})

# Batch predictions
results = detector.batch_predict(utterances_list)
```

### Training

```bash
python train.py --config configs/config.json --output results/
```

### Inference

```bash
python infer.py --model path/to/model --text "Your utterance here"
```

---

## 📚 Documentation

- [QUICKSTART.md](QUICKSTART.md) - 5-minute setup guide
- [API_REFERENCE.md](API_REFERENCE.md) - Complete API documentation
- [DATASETS.md](DATASETS.md) - Dataset specifications and loading
- [EXAMPLE_NOTEBOOK.md](EXAMPLE_NOTEBOOK.md) - Jupyter notebook examples
- [INDEX.md](INDEX.md) - Project index and navigation

---

## 📦 Supported Datasets

- **MUStARD**: Multimodal sarcasm dataset from TV shows (~4,000 samples)
- **SARC-TEDx**: TED talk transcripts with sarcasm annotations (~1,000+ samples)
- **SARC-GIF**: Social media sarcasm with GIF replies (~1,000+ samples)

---

## 📊 Model Performance

Evaluated on multiple benchmark datasets with metrics including:
- Accuracy, Precision, Recall, F1-score
- Per-task and aggregate performance
- Cross-dataset evaluation

---

## 📖 Citation

If you use this project in your research, please cite the original paper:

```bibtex
@article{murthy2024smart,
  title={A smart video analytical framework for sarcasm detection using novel adaptive fusion network and SarcasNet-99 model},
  author={Murthy, Jamuna S and Siddesh, GM},
  journal={The Visual Computer},
  volume={40},
  number={11},
  pages={8085--8097},
  year={2024},
  publisher={Springer}
}
```

---

## 📞 Support

**Author:** Jamuna Srinivasa Murthy  
**Email:** jamunamurthy.s@gmail.com

### Getting Help

- 🐛 **Report Issues**: Open GitHub Issues for bugs and problems
- 📖 **Documentation**: Check detailed documentation in [API_REFERENCE.md](API_REFERENCE.md)
- 💡 **Examples**: Review [EXAMPLE_NOTEBOOK.md](EXAMPLE_NOTEBOOK.md) for usage patterns
- ✉️ **Direct Contact**: Email jamunamurthy.s@gmail.com for questions

---

## 📄 License

This project is licensed under the MIT License - see [LICENSE](LICENSE) file for details.

---

**Publication:** The Visual Computer, Volume 40, Issue 11, Pages 8085-8097, 2024
