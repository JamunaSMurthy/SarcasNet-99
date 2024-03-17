#!/usr/bin/env python3
"""
Test script to verify all imports work correctly
"""

import sys

try:
    # Check main package
    from sarcasm_detector import SarcasNet99, DatasetFactory, MetricsCalculator, SarcasmDetector
    print("✅ Main package imports work")
    
    # Check submodules
    from sarcasm_detector.preprocessing import Preprocessor
    print("✅ Preprocessing module imports work")
    
    from sarcasm_detector.models import SarcasNet99
    print("✅ Models module imports work")
    
    from sarcasm_detector.datasets import DatasetFactory
    print("✅ Datasets module imports work")
    
    from sarcasm_detector.evaluation import MetricsCalculator
    print("✅ Evaluation module imports work")
    
    from sarcasm_detector.inference import SarcasmDetector
    print("✅ Inference module imports work")
    
    from sarcasm_detector.utils import Config, Logger
    print("✅ Utils module imports work")
    
    print("\n✨ ALL IMPORTS SUCCESSFUL - Codebase is ready!")
    sys.exit(0)
    
except ImportError as e:
    print(f"❌ Import Error: {e}")
    sys.exit(1)
except Exception as e:
    print(f"❌ Error: {e}")
    sys.exit(1)
