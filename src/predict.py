"""Standalone inference script for IMDB Sentiment Analysis.

Predicts sentiment on raw, un-tokenized natural language movie reviews.
Loads the best trained model from outputs/ without retraining.
"""

import sys
import json
import argparse
from pathlib import Path
from typing import Tuple, Dict, Any

# Ensure project root is in Python path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import tensorflow as tf

from src.data import (
    get_imdb_word_index,
    tokenize_text,
    INDEX_OFFSET,
    UNK_TOKEN_ID,
    START_TOKEN_ID
)


def find_best_model_path(outputs_dir: Path) -> Tuple[Path, str]:
    """Identify the optimal model saved in outputs/ based on metrics.json.

    Args:
        outputs_dir: Directory containing artifacts and model checkpoints.

    Returns:
        (best_model_path, model_name)
    """
    metrics_file = outputs_dir / "metrics.json"
    if metrics_file.exists():
        try:
            with open(metrics_file, "r", encoding="utf-8") as f:
                data = json.load(f)
            # Find model with highest test accuracy
            best_entry = max(data.values(), key=lambda m: m.get("test_accuracy", 0))
            best_name = best_entry["model_name"]
            ckpt = outputs_dir / f"{best_name}_best.keras"
            if ckpt.exists():
                return ckpt, best_name
        except Exception as e:
            print(f"Warning reading metrics.json: {e}")

    # Fallback to any existing .keras file
    candidates = list(outputs_dir.glob("*_best.keras"))
    if candidates:
        candidate = candidates[0]
        name = candidate.name.replace("_best.keras", "")
        return candidate, name

    raise FileNotFoundError(
        f"No trained model checkpoints found in {outputs_dir}. "
        "Please run training first (e.g. `python run_all.py` or `python src/train.py`)."
    )


def predict_sentiment(
    text: str,
    model: tf.keras.Model = None,
    model_path: Path = None,
    word_index: Dict[str, int] = None,
    maxlen: int = 200,
    num_words: int = 10000
) -> Dict[str, Any]:
    """Predict sentiment and confidence score for a raw text review.

    Args:
        text: Raw natural language review string.
        model: Pre-loaded Keras model (optional).
        model_path: Path to model checkpoint if model is None.
        word_index: IMDB word-to-rank dictionary (optional).
        maxlen: Max sequence length (200).
        num_words: Vocabulary limit (10000).

    Returns:
        Dictionary with 'label', 'confidence', 'probability', and 'model_name'.
    """
    outputs_dir = PROJECT_ROOT / "outputs"

    if model is None:
        if model_path is None:
            model_path, _ = find_best_model_path(outputs_dir)
        model = tf.keras.models.load_model(str(model_path))

    if word_index is None:
        word_index = get_imdb_word_index()

    # Preprocess and tokenize text
    padded_seq = tokenize_text(
        text=text,
        word_index=word_index,
        maxlen=maxlen,
        num_words=num_words
    )

    # Perform inference
    prob = float(model.predict(padded_seq, verbose=0)[0][0])

    if prob >= 0.5:
        label = "Positive"
        confidence = prob
    else:
        label = "Negative"
        confidence = 1.0 - prob

    return {
        "text": text,
        "label": label,
        "confidence": float(confidence),
        "probability": float(prob),
    }


def main():
    parser = argparse.ArgumentParser(description="Classify the sentiment of a movie review.")
    parser.add_argument(
        "--text",
        type=str,
        required=True,
        help="The raw movie review text to analyze."
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Optional architecture to use (lstm, bilstm, gru). Defaults to best performing model."
    )
    args = parser.parse_args()

    outputs_dir = PROJECT_ROOT / "outputs"

    if args.model:
        ckpt_path = outputs_dir / f"{args.model.lower()}_best.keras"
        if not ckpt_path.exists():
            print(f"Error: checkpoint {ckpt_path} not found.")
            sys.exit(1)
        model_name = args.model.lower()
    else:
        ckpt_path, model_name = find_best_model_path(outputs_dir)

    print(f"Loading model: {model_name.upper()} from {ckpt_path.name}...")
    model = tf.keras.models.load_model(str(ckpt_path))
    word_index = get_imdb_word_index()

    result = predict_sentiment(
        text=args.text,
        model=model,
        word_index=word_index
    )

    print("\n" + "=" * 50)
    print(" SENTIMENT PREDICTION RESULT")
    print("=" * 50)
    print(f"Review:      \"{result['text']}\"")
    print(f"Sentiment:   {result['label']}")
    print(f"Confidence:  {result['confidence'] * 100:.2f}%")
    print(f"Probability: {result['probability']:.4f}")
    print("=" * 50 + "\n")


if __name__ == "__main__":
    main()
