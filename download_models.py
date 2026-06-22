#!/usr/bin/env python3
"""
Utility script to download transformer models directly without using HF API.

Usage:
    python download_models.py                    # Download default gpt2
    python download_models.py gpt2               # Download specific model
    python download_models.py EleutherAI/gpt-neo-125M
    python download_models.py --list             # List recommended models
"""

import sys
from pathlib import Path
from typing import Optional

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent))

from chatbot import download_model_direct, MODELS_CACHE_DIR, MODEL_ID

RECOMMENDED_MODELS = {
    "gpt2": "548M - Good balance, recommended for testing",
    "distilgpt2": "82M - Lightweight, very fast",
    "EleutherAI/gpt-neo-125M": "125M - Very fast and small",
    "EleutherAI/gpt-neo-2.7B": "2.7B - Better quality, requires ~6GB VRAM",
    "EleutherAI/gpt-neox-20b": "20B - High quality, requires high VRAM",
    "mistralai/Mistral-7B-v0.1": "7B - Good quality, requires ~16GB VRAM",
}


def print_usage():
    """Print usage information."""
    print(__doc__)


def list_models():
    """List recommended models."""
    print("\n" + "="*70)
    print("RECOMMENDED TRANSFORMER MODELS")
    print("="*70)
    
    for model_id, description in RECOMMENDED_MODELS.items():
        cached_path = MODELS_CACHE_DIR / model_id.replace("/", "_")
        status = "✅ CACHED" if cached_path.exists() else "❌ Not cached"
        print(f"\n📦 {model_id}")
        print(f"   {description}")
        print(f"   Status: {status}")
        if cached_path.exists():
            size_mb = sum(f.stat().st_size for f in cached_path.rglob("*")) / (1024**2)
            print(f"   Size: {size_mb:.1f} MB")
    
    print("\n" + "="*70)
    print("Add to .env: MODEL_ID={model_id}")
    print("="*70 + "\n")


def download_model(model_id: str):
    """Download a specific model."""
    print(f"\n{'='*70}")
    print(f"DOWNLOADING MODEL: {model_id}")
    print(f"{'='*70}\n")
    
    try:
        path = download_model_direct(model_id, MODELS_CACHE_DIR)
        print(f"\n{'='*70}")
        print(f"✅ SUCCESS! Model cached at: {path}")
        print(f"{'='*70}")
        print(f"\nTo use this model, update .env:")
        print(f"  MODEL_ID={model_id}")
        print()
        return True
    except Exception as e:
        print(f"\n{'='*70}")
        print(f"❌ FAILED! Error: {str(e)}")
        print(f"{'='*70}\n")
        return False


def main():
    """Main entry point."""
    args = sys.argv[1:]
    
    if not args or args[0] in ("--help", "-h", "help"):
        print_usage()
        return 0
    
    if args[0] in ("--list", "-l", "list"):
        list_models()
        return 0
    
    model_id = args[0]
    success = download_model(model_id)
    return 0 if success else 1


if __name__ == "__main__":
    sys.exit(main())
