"""Training script for IMDB Sentiment Analysis models.

Supports training LSTM, BiLSTM, and GRU models with:
- Configurable epochs, batch size, and learning rate via CLI arguments
- Adam optimizer and binary crossentropy loss
- EarlyStopping on validation loss (patience=2, restore_best_weights=True)
- ModelCheckpoint saving the best performing model in native Keras format
- Training time measurement and history serialization
"""

import os
import sys
import json
import time
import argparse
from pathlib import Path
from typing import Dict, Any

# Ensure project root is in Python path for clean relative imports
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import tensorflow as tf
from src.data import load_imdb_data, set_seeds
from src.models import get_model_by_name


def train_model(
    model_name: str = "lstm",
    epochs: int = 8,
    batch_size: int = 128,
    learning_rate: float = 0.001,
    outputs_dir: Path = None,
    seed: int = 42
) -> Dict[str, Any]:
    """Train a specified sentiment analysis architecture.

    Callbacks Rationale:
        - EarlyStopping(monitor='val_loss', patience=2, restore_best_weights=True):
          Prevents overfitting. Deep recurrent networks on text data typically reach
          peak validation performance within 3-5 epochs. Continuing training increases
          validation loss even as training accuracy climbs towards 99%. Restoring best
          weights guarantees the final evaluated model is at its empirical sweet spot.
        - ModelCheckpoint:
          Persists the model weights corresponding to the lowest validation loss to disk,
          enabling reliable out-of-the-box inference without retraining.

    Args:
        model_name: Architecture to train ('lstm', 'bilstm', 'gru').
        epochs: Maximum training epochs.
        batch_size: Mini-batch size (128 balances gradient stability and memory speed).
        learning_rate: Learning rate for Adam optimizer.
        outputs_dir: Destination folder for weights and history.
        seed: Random seed for reproducibility.

    Returns:
        Dictionary containing model, history, training duration, and param count.
    """
    model_name = model_name.strip().lower()
    if outputs_dir is None:
        outputs_dir = PROJECT_ROOT / "outputs"
    outputs_dir.mkdir(parents=True, exist_ok=True)

    set_seeds(seed)

    print(f"\n=======================================================")
    print(f" Loading IMDB Dataset (num_words=10000, maxlen=200)...")
    print(f"=======================================================")
    (x_train, y_train), (x_val, y_val), (x_test, y_test) = load_imdb_data(
        num_words=10000,
        maxlen=200,
        val_split=0.2,
        seed=seed
    )
    print(f"Train samples: {x_train.shape[0]} | Validation samples: {x_val.shape[0]} | Test samples: {x_test.shape[0]}")

    print(f"\nBuilding model architecture: {model_name.upper()}...")
    model = get_model_by_name(
        model_name=model_name,
        vocab_size=10000,
        embedding_dim=128,
        hidden_units=64,
        dropout_rate=0.5,
        max_length=200
    )
    model.summary()

    total_params = model.count_params()

    checkpoint_path = outputs_dir / f"{model_name}_best.keras"

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=2,
            restore_best_weights=True,
            verbose=1
        ),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(checkpoint_path),
            monitor="val_loss",
            save_best_only=True,
            verbose=1
        ),
    ]

    print(f"\nTraining {model_name.upper()} for up to {epochs} epochs (batch_size={batch_size})...")
    start_time = time.perf_counter()

    history = model.fit(
        x_train,
        y_train,
        validation_data=(x_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=callbacks,
        verbose=1
    )

    training_time = time.perf_counter() - start_time
    print(f"\nTraining completed in {training_time:.2f} seconds ({training_time / 60:.2f} minutes).")

    # Save training history to JSON for downstream plotting and analysis
    history_dict = {k: [float(v) for v in vals] for k, vals in history.history.items()}
    history_path = outputs_dir / f"{model_name}_history.json"
    with open(history_path, "w", encoding="utf-8") as f:
        json.dump(history_dict, f, indent=2)

    # Ensure final best model is saved
    model.save(str(checkpoint_path))
    print(f"Best model saved to: {checkpoint_path}")

    return {
        "model_name": model_name,
        "model": model,
        "checkpoint_path": checkpoint_path,
        "history": history_dict,
        "training_time_seconds": training_time,
        "total_params": total_params,
        "epochs_trained": len(history_dict["loss"])
    }


def main():
    parser = argparse.ArgumentParser(description="Train an LSTM/BiLSTM/GRU model on IMDB reviews.")
    parser.add_argument(
        "--model",
        type=str,
        default="lstm",
        choices=["lstm", "bilstm", "gru"],
        help="Model architecture to train (lstm, bilstm, gru)."
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=8,
        help="Maximum number of epochs to train (default: 8)."
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=128,
        help="Mini-batch size (default: 128)."
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=0.001,
        help="Learning rate for Adam optimizer (default: 0.001)."
    )
    parser.add_argument(
        "--outputs-dir",
        type=str,
        default=str(PROJECT_ROOT / "outputs"),
        help="Directory to save model weights and history."
    )
    args = parser.parse_args()

    train_model(
        model_name=args.model,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        outputs_dir=Path(args.outputs_dir)
    )


if __name__ == "__main__":
    main()
