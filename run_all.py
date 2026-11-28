"""Unified orchestration script for IMDB Sentiment Analysis.

ONE command execution that:
1. Loads preprocessed IMDB dataset (train/val/test).
2. Trains all three models: LSTM, BiLSTM, and GRU.
3. Evaluates all three models on the test set.
4. Generates loss and accuracy learning curves for each architecture.
5. Saves comparison.csv and metrics.json.
6. Identifies the best model and generates its confusion matrix.
7. Decodes and saves 5 correctly and 5 incorrectly classified reviews.
8. Displays the final formatted comparison table.
"""

import sys
import json
import time
from pathlib import Path
from typing import Dict, Any

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import tensorflow as tf

from src.data import (
    load_imdb_data,
    get_imdb_word_index,
    get_reverse_word_index,
    set_seeds
)
from src.train import train_model
from src.evaluate import (
    evaluate_model,
    plot_learning_curves,
    plot_confusion_matrix,
    extract_sample_predictions
)


def run_pipeline(
    epochs: int = 8,
    batch_size: int = 128,
    seed: int = 42
) -> pd.DataFrame:
    """Execute end-to-end training and evaluation pipeline for all 3 models.

    Args:
        epochs: Max epochs per architecture.
        batch_size: Training batch size.
        seed: Random seed.

    Returns:
        Pandas DataFrame comparing all 3 architectures.
    """
    outputs_dir = PROJECT_ROOT / "outputs"
    outputs_dir.mkdir(parents=True, exist_ok=True)

    set_seeds(seed)

    print("=" * 70)
    print(" STARTING END-TO-END SENTIMENT ANALYSIS PIPELINE")
    print(" Architectures: LSTM, BiLSTM, GRU")
    print(f" Max Epochs: {epochs} | Batch Size: {batch_size} | Seed: {seed}")
    print("=" * 70)

    # Pre-load dataset once for evaluation
    print("\nLoading dataset for evaluation...")
    (x_train, y_train), (x_val, y_val), (x_test, y_test) = load_imdb_data(
        num_words=10000,
        maxlen=200,
        val_split=0.2,
        seed=seed
    )

    models_to_train = ["lstm", "bilstm", "gru"]
    all_metrics: Dict[str, Dict[str, Any]] = {}
    evaluation_results: Dict[str, Dict[str, Any]] = {}

    pipeline_start = time.perf_counter()

    for model_name in models_to_train:
        print(f"\n{'#' * 60}")
        print(f" STEP: TRAINING & EVALUATING {model_name.upper()}")
        print(f"{'#' * 60}")

        # Train model
        train_result = train_model(
            model_name=model_name,
            epochs=epochs,
            batch_size=batch_size,
            outputs_dir=outputs_dir,
            seed=seed
        )

        model = train_result["model"]
        history = train_result["history"]

        # Plot learning curves
        curve_path = outputs_dir / f"{model_name}_learning_curves.png"
        plot_learning_curves(history, model_name, curve_path)

        # Evaluate on test set
        eval_result = evaluate_model(
            model=model,
            model_name=model_name,
            x_test=x_test,
            y_test=y_test,
            outputs_dir=outputs_dir
        )
        evaluation_results[model_name] = eval_result

        # Combine training and evaluation metadata
        all_metrics[model_name] = {
            "model_name": model_name,
            "architecture": model_name.upper(),
            "total_parameters": train_result["total_params"],
            "training_time_seconds": round(train_result["training_time_seconds"], 2),
            "epochs_trained": train_result["epochs_trained"],
            "test_loss": round(eval_result["test_loss"], 4),
            "test_accuracy": round(eval_result["test_accuracy"], 4),
            "test_precision": round(eval_result["test_precision"], 4),
            "test_recall": round(eval_result["test_recall"], 4),
            "test_f1": round(eval_result["test_f1"], 4),
        }

    total_pipeline_time = time.perf_counter() - pipeline_start

    # Save metrics.json
    metrics_json_path = outputs_dir / "metrics.json"
    with open(metrics_json_path, "w", encoding="utf-8") as f:
        json.dump(all_metrics, f, indent=2)
    print(f"\nSaved metrics summary to: {metrics_json_path}")

    # Create and save comparison DataFrame
    comparison_df = pd.DataFrame(list(all_metrics.values()))
    comparison_csv_path = outputs_dir / "comparison.csv"
    comparison_df.to_csv(comparison_csv_path, index=False)
    print(f"Saved comparison table to: {comparison_csv_path}")

    # Determine best model based on test accuracy
    best_model_name = comparison_df.loc[comparison_df["test_accuracy"].idxmax()]["model_name"]
    best_eval = evaluation_results[best_model_name]
    print(f"\nBest performing model: {best_model_name.upper()} (Test Accuracy: {best_eval['test_accuracy'] * 100:.2f}%)")

    # Generate Confusion Matrix for best model
    cm_path = outputs_dir / "confusion_matrix_best.png"
    plot_confusion_matrix(
        y_true=best_eval["y_true"],
        y_pred=best_eval["y_pred"],
        model_name=f"{best_model_name} (Best Model)",
        output_path=cm_path
    )

    # Extract 5 correctly and 5 incorrectly classified reviews
    print("\nExtracting and decoding 5 correctly and 5 incorrectly classified reviews...")
    word_index = get_imdb_word_index()
    reverse_word_index = get_reverse_word_index(word_index)

    sample_dict = extract_sample_predictions(
        x_test=x_test,
        y_true=best_eval["y_true"],
        y_pred=best_eval["y_pred"],
        raw_probs=best_eval["raw_probs"],
        reverse_word_index=reverse_word_index,
        count=5
    )

    samples_json_path = outputs_dir / "sample_classifications.json"
    with open(samples_json_path, "w", encoding="utf-8") as f:
        json.dump(sample_dict, f, indent=2)
    print(f"Saved sample classifications to: {samples_json_path}")

    # Display Final Results Table
    print("\n" + "=" * 80)
    print(" FINAL MODEL COMPARISON TABLE")
    print("=" * 80)
    display_df = comparison_df[[
        "architecture", "total_parameters", "training_time_seconds",
        "epochs_trained", "test_accuracy", "test_precision", "test_recall", "test_f1"
    ]].copy()
    display_df["test_accuracy"] = (display_df["test_accuracy"] * 100).map("{:.2f}%".format)
    print(display_df.to_string(index=False))
    print("=" * 80)
    print(f"Total pipeline execution time: {total_pipeline_time:.2f} seconds ({total_pipeline_time / 60:.2f} minutes)")

    # Print sample decoded reviews
    print("\n" + "-" * 80)
    print(" SAMPLE CORRECT PREDICTIONS (FIRST 2 SHOWN):")
    for s in sample_dict["correct_samples"][:2]:
        print(f"  [Index {s['index']}] True: {s['true_sentiment']} | Pred: {s['predicted_sentiment']} (Conf: {s['confidence'] * 100:.2f}%)")
        print(f"  Text: {s['review_text'][:120]}...\n")

    print("-" * 80)
    print(" SAMPLE INCORRECT PREDICTIONS (FIRST 2 SHOWN):")
    for s in sample_dict["incorrect_samples"][:2]:
        print(f"  [Index {s['index']}] True: {s['true_sentiment']} | Pred: {s['predicted_sentiment']} (Conf: {s['confidence'] * 100:.2f}%)")
        print(f"  Text: {s['review_text'][:120]}...\n")
    print("-" * 80)

    return comparison_df


if __name__ == "__main__":
    run_pipeline(epochs=8, batch_size=128, seed=42)
