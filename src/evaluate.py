"""Evaluation and visualization module for IMDB Sentiment Analysis.

Computes comprehensive metrics:
- Accuracy, Precision, Recall, F1-Score, Loss
- Confusion Matrix plotting and saving
- Loss and Accuracy learning curve plotting
- Extraction and decoding of 5 correctly and 5 incorrectly classified reviews
"""

import sys
import json
from pathlib import Path
from typing import Dict, Any, List, Tuple

# Ensure project root is in Python path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for headless execution and server environments
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)
import tensorflow as tf

from src.data import load_imdb_data, get_imdb_word_index, get_reverse_word_index, decode_review


def plot_learning_curves(
    history_dict: Dict[str, List[float]],
    model_name: str,
    output_path: Path
) -> None:
    """Plot and save loss and accuracy curves across training epochs.

    Args:
        history_dict: Dictionary containing 'loss', 'val_loss', 'accuracy', 'val_accuracy'.
        model_name: Name of architecture.
        output_path: Filepath to save generated PNG plot.
    """
    epochs = range(1, len(history_dict["loss"]) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Loss plot
    axes[0].plot(epochs, history_dict["loss"], "bo-", label="Training Loss")
    axes[0].plot(epochs, history_dict["val_loss"], "ro-", label="Validation Loss")
    axes[0].set_title(f"{model_name.upper()} - Loss Curve", fontsize=13, fontweight="bold")
    axes[0].set_xlabel("Epoch", fontsize=11)
    axes[0].set_ylabel("Binary Crossentropy Loss", fontsize=11)
    axes[0].grid(True, linestyle="--", alpha=0.6)
    axes[0].legend(fontsize=10)

    # Accuracy plot
    axes[1].plot(epochs, history_dict["accuracy"], "bo-", label="Training Accuracy")
    axes[1].plot(epochs, history_dict["val_accuracy"], "ro-", label="Validation Accuracy")
    axes[1].set_title(f"{model_name.upper()} - Accuracy Curve", fontsize=13, fontweight="bold")
    axes[1].set_xlabel("Epoch", fontsize=11)
    axes[1].set_ylabel("Accuracy", fontsize=11)
    axes[1].set_ylim(0.5, 1.0)
    axes[1].grid(True, linestyle="--", alpha=0.6)
    axes[1].legend(fontsize=10)

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(str(output_path), dpi=300)
    plt.close(fig)
    print(f"Saved learning curve to: {output_path}")


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    model_name: str,
    output_path: Path
) -> None:
    """Plot and save confusion matrix heatmap.

    Args:
        y_true: Ground truth binary labels (0 or 1).
        y_pred: Predicted binary labels (0 or 1).
        model_name: Name of the model.
        output_path: Destination filepath for PNG.
    """
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Negative (0)", "Positive (1)"],
        yticklabels=["Negative (0)", "Positive (1)"],
        cbar=True,
        ax=ax
    )
    ax.set_title(f"Confusion Matrix: {model_name.upper()}", fontsize=13, fontweight="bold")
    ax.set_xlabel("Predicted Label", fontsize=11)
    ax.set_ylabel("True Label", fontsize=11)
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(str(output_path), dpi=300)
    plt.close(fig)
    print(f"Saved confusion matrix to: {output_path}")


def evaluate_model(
    model: tf.keras.Model,
    model_name: str,
    x_test: np.ndarray,
    y_test: np.ndarray,
    outputs_dir: Path = None
) -> Dict[str, Any]:
    """Evaluate a trained model on the test dataset and return metric dictionary.

    Args:
        model: Trained Keras model.
        model_name: Name of architecture.
        x_test: Test input sequences.
        y_test: Test ground truth labels.
        outputs_dir: Outputs directory.

    Returns:
        Dictionary of test metrics and predictions.
    """
    if outputs_dir is None:
        outputs_dir = PROJECT_ROOT / "outputs"

    print(f"\nEvaluating {model_name.upper()} on {len(x_test)} test samples...")
    raw_probs = model.predict(x_test, batch_size=128, verbose=1).flatten()
    y_pred = (raw_probs >= 0.5).astype(int)
    y_true = y_test.astype(int)

    test_loss, test_acc = model.evaluate(x_test, y_test, batch_size=128, verbose=0)
    precision = float(precision_score(y_true, y_pred, zero_division=0))
    recall = float(recall_score(y_true, y_pred, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, zero_division=0))

    metrics = {
        "model_name": model_name,
        "test_loss": float(test_loss),
        "test_accuracy": float(test_acc),
        "test_precision": precision,
        "test_recall": recall,
        "test_f1": f1,
        "raw_probs": raw_probs,
        "y_pred": y_pred,
        "y_true": y_true,
    }

    print(f"\nResults for {model_name.upper()}:")
    print(f"  Test Loss:      {test_loss:.4f}")
    print(f"  Test Accuracy:  {test_acc * 100:.2f}%")
    print(f"  Precision:      {precision:.4f}")
    print(f"  Recall:         {recall:.4f}")
    print(f"  F1-Score:       {f1:.4f}")

    return metrics


def extract_sample_predictions(
    x_test: np.ndarray,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    raw_probs: np.ndarray,
    reverse_word_index: Dict[int, str],
    count: int = 5
) -> Dict[str, List[Dict[str, Any]]]:
    """Extract and decode correctly and incorrectly classified reviews.

    Args:
        x_test: Padded test sequences.
        y_true: Ground truth binary labels.
        y_pred: Predicted binary labels.
        raw_probs: Continuous model probabilities.
        reverse_word_index: Offset-corrected index-to-word dictionary.
        count: Number of examples to extract per category (default: 5).

    Returns:
        Dictionary with 'correct' and 'incorrect' lists of decoded reviews and metadata.
    """
    correct_indices = np.where(y_true == y_pred)[0]
    incorrect_indices = np.where(y_true != y_pred)[0]

    correct_samples = []
    for idx in correct_indices[:count]:
        review_text = decode_review(x_test[idx], reverse_word_index)
        correct_samples.append({
            "index": int(idx),
            "true_label": int(y_true[idx]),
            "true_sentiment": "Positive" if y_true[idx] == 1 else "Negative",
            "predicted_label": int(y_pred[idx]),
            "predicted_sentiment": "Positive" if y_pred[idx] == 1 else "Negative",
            "confidence": float(raw_probs[idx] if y_pred[idx] == 1 else 1.0 - raw_probs[idx]),
            "review_text": review_text
        })

    incorrect_samples = []
    for idx in incorrect_indices[:count]:
        review_text = decode_review(x_test[idx], reverse_word_index)
        incorrect_samples.append({
            "index": int(idx),
            "true_label": int(y_true[idx]),
            "true_sentiment": "Positive" if y_true[idx] == 1 else "Negative",
            "predicted_label": int(y_pred[idx]),
            "predicted_sentiment": "Positive" if y_pred[idx] == 1 else "Negative",
            "confidence": float(raw_probs[idx] if y_pred[idx] == 1 else 1.0 - raw_probs[idx]),
            "review_text": review_text
        })

    return {
        "correct_samples": correct_samples,
        "incorrect_samples": incorrect_samples
    }


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Evaluate saved model on test set.")
    parser.add_argument("--model", type=str, default="lstm", choices=["lstm", "bilstm", "gru"])
    parser.add_argument("--checkpoint", type=str, default=None)
    args = parser.parse_args()

    outputs_dir = PROJECT_ROOT / "outputs"
    ckpt = args.checkpoint or str(outputs_dir / f"{args.model}_best.keras")
    if not Path(ckpt).exists():
        print(f"Error: checkpoint {ckpt} does not exist. Train the model first.")
        sys.exit(1)

    model = tf.keras.models.load_model(ckpt)
    _, _, (x_test, y_test) = load_imdb_data()
    metrics = evaluate_model(model, args.model, x_test, y_test, outputs_dir)

    # Plot confusion matrix
    plot_confusion_matrix(
        y_true=metrics["y_true"],
        y_pred=metrics["y_pred"],
        model_name=args.model,
        output_path=outputs_dir / f"{args.model}_confusion_matrix.png"
    )


if __name__ == "__main__":
    main()
