"""
Inference script for SarcasNet-99
Perform sarcasm detection on new data
"""

import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent))

from sarcasm_detector.inference import SarcasmDetector
from sarcasm_detector.preprocessing import Preprocessor
from sarcasm_detector.models import SarcasNet99
from sarcasm_detector.utils import Logger


def infer(model_path: str,
         texts: List[str],
         contexts: Optional[List[List[str]]] = None,
         output_path: Optional[str] = None):
    """
    Perform inference on text samples
    
    Args:
        model_path: Path to trained model
        texts: List of utterance texts
        contexts: Optional list of context lists
        output_path: Optional path to save results
    """
    # Load model
    Logger.info(f"Loading model from {model_path}")
    model = SarcasNet99()
    
    # Load weights if model exists
    try:
        model.load_weights(model_path)
        Logger.info("Model weights loaded")
    except Exception as e:
        Logger.warning(f"Could not load weights: {e}")
    
    # Initialize detector
    preprocessor = Preprocessor()
    detector = SarcasmDetector(model, preprocessor)
    
    # Make predictions
    Logger.info(f"Making predictions on {len(texts)} samples...")
    
    results = []
    for i, text in enumerate(texts):
        context = contexts[i] if contexts else None
        prediction = detector.predict(text, context)
        
        result = {
            'text': text,
            'context': context,
            'sarcasm_label': prediction['sarcasm_label'],
            'sarcasm_confidence': prediction['sarcasm_prob'],
            'sentiment_implicit_label': prediction['sentiment_implicit_label'],
            'sentiment_implicit_probs': prediction['sentiment_implicit_prob'],
            'emotion_implicit_probs': prediction['emotion_implicit_prob'],
        }
        
        results.append(result)
        
        # Print result
        label_str = "SARCASTIC" if prediction['sarcasm_label'] == 1 else "NOT SARCASTIC"
        confidence = prediction['sarcasm_prob']
        print(f"\n[Sample {i+1}]")
        print(f"Text: {text}")
        print(f"Prediction: {label_str} ({confidence:.2%} confidence)")
    
    # Save results if requested
    if output_path:
        with open(output_path, 'w') as f:
            json.dump(results, f, indent=2)
        Logger.info(f"Results saved to {output_path}")
    
    return results


def infer_from_file(model_path: str,
                   data_path: str,
                   output_path: Optional[str] = None):
    """
    Perform inference on data from JSON file
    
    Args:
        model_path: Path to trained model
        data_path: Path to JSON file with data
        output_path: Optional path to save results
    """
    # Load data
    with open(data_path, 'r') as f:
        data = json.load(f)
    
    texts = [item.get('text', '') for item in data]
    contexts = [item.get('context', []) for item in data]
    
    # Run inference
    results = infer(model_path, texts, contexts, output_path)
    
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Run inference with SarcasNet-99')
    parser.add_argument('--model', type=str, required=True,
                       help='Path to trained model')
    parser.add_argument('--text', type=str, help='Single text to classify')
    parser.add_argument('--file', type=str,
                       help='JSON file with data for batch inference')
    parser.add_argument('--output', type=str, help='Output file for results')
    
    args = parser.parse_args()
    
    if args.text:
        # Single text inference
        infer(args.model, [args.text], output_path=args.output)
    elif args.file:
        # Batch inference from file
        infer_from_file(args.model, args.file, args.output)
    else:
        print("Please provide either --text or --file argument")
