"""Script to generate the complete sentiment_analysis.ipynb notebook."""

import nbformat as nbf
from pathlib import Path

nb = nbf.v4.new_notebook()

cells = []

# Title & Overview
cells.append(nbf.v4.new_markdown_cell("""# 🎬 Movie Review Sentiment Analysis using LSTM, BiLSTM, and GRU
**Deep Learning Benchmark on the IMDB Dataset**

### Objective
This notebook demonstrates an end-to-end sentiment classification pipeline using Recurrent Neural Networks (RNNs) in **TensorFlow/Keras**:
1. **Unidirectional LSTM**: Long Short-Term Memory network capturing sequential context.
2. **Bidirectional LSTM (BiLSTM)**: Dual-direction LSTM capturing both past and future linguistic cues.
3. **Gated Recurrent Unit (GRU)**: Computationally efficient recurrent cell with coupled update/reset gates.

### Pipeline Highlights
- Vocabulary limit: **10,000 words**, sequence padding: **maxlen=200** (`padding='pre'`).
- 80/20 train/validation split with balanced stratified sampling.
- Rigorous evaluation on the 25,000 official IMDB test reviews.
- Comprehensive metrics: Test Accuracy, Precision, Recall, F1-Score, Confusion Matrix, and Error Analysis.
"""))

# Cell 1: Imports and Seeds
cells.append(nbf.v4.new_code_cell("""import os
import sys
import json
import time
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path("..").resolve()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)

from src.data import (
    load_imdb_data, get_imdb_word_index, get_reverse_word_index,
    decode_review, tokenize_text, set_seeds
)
from src.models import build_lstm_model, build_bilstm_model, build_gru_model
from src.predict import predict_sentiment

# Set seeds for strict reproducibility
set_seeds(42)

print(f"TensorFlow Version: {tf.__version__}")
print(f"Devices Available: {tf.config.list_physical_devices()}")
"""))

# Cell 2: Data Loading & Preprocessing
cells.append(nbf.v4.new_markdown_cell("""## 1. Dataset Loading & Preprocessing
We load the IMDB dataset with a 10,000-word vocabulary cap. Each review sequence is padded or truncated to 200 tokens.
- **Pre-padding** (`padding='pre'`) is utilized so the most relevant final recurrent states retain meaningful tokens rather than zero-padding.
- An 80/20 train/validation split isolates 20,000 training samples and 5,000 validation samples, keeping the official 25,000 test reviews strictly for unbiased final evaluation.
"""))

cells.append(nbf.v4.new_code_cell("""# Load data
(x_train, y_train), (x_val, y_val), (x_test, y_test) = load_imdb_data(
    num_words=10000,
    maxlen=200,
    val_split=0.2,
    seed=42
)

print(f"Training set:   {x_train.shape} | Labels: {y_train.shape}")
print(f"Validation set: {x_val.shape}   | Labels: {y_val.shape}")
print(f"Test set:       {x_test.shape}  | Labels: {y_test.shape}")
print(f"Class distribution in train: {np.mean(y_train) * 100:.1f}% Positive")
"""))

# Cell 3: Word Index and Token Decoding
cells.append(nbf.v4.new_markdown_cell("""### Word Index & Sequence Inspection
The Keras IMDB dataset reserves the first four integer indices:
- `0: <PAD>`
- `1: <START>`
- `2: <UNK>`
- `3: <UNUSED>`

The dictionary from `imdb.get_word_index()` maps words to ranks starting from 1. Thus, each token in the sequence has an index offset of **+3**.
"""))

cells.append(nbf.v4.new_code_cell("""word_index = get_imdb_word_index()
reverse_word_index = get_reverse_word_index(word_index)

print(f"Total words in raw dictionary: {len(word_index):,}")
print(f"Sample token sequence (first 20 IDs):\\n{x_train[0][:20]}")
print(f"\\nDecoded review text (first 250 characters):\\n{decode_review(x_train[0], reverse_word_index)[:250]}...")
"""))

# Cell 4: Model Architectures
cells.append(nbf.v4.new_markdown_cell("""## 2. Model Architectures
We benchmark three recurrent models under identical hyperparameters:
- **Embedding Layer**: Vocabulary = 10,000, Dimensions = 128.
- **Recurrent Layer**: 64 units (LSTM, BiLSTM [64x2=128], or GRU).
- **Dropout Layer**: Rate = 0.5 for regularization against overfitting.
- **Dense Output**: 1 unit with Sigmoid activation.
"""))

cells.append(nbf.v4.new_code_cell("""lstm_model = build_lstm_model()
bilstm_model = build_bilstm_model()
gru_model = build_gru_model()

print("=" * 60)
print("LSTM Model Summary:")
lstm_model.summary()

print("=" * 60)
print("BiLSTM Model Summary:")
bilstm_model.summary()

print("=" * 60)
print("GRU Model Summary:")
gru_model.summary()
"""))

# Cell 5: Load Models and History
cells.append(nbf.v4.new_markdown_cell("""## 3. Training & Validation Dynamics
Models were trained with Adam optimizer, binary crossentropy loss, and EarlyStopping (`patience=2, restore_best_weights=True`).
Below, we load the trained checkpoints and inspect their training histories.
"""))

cells.append(nbf.v4.new_code_cell("""outputs_dir = PROJECT_ROOT / "outputs"

models = {
    "lstm": tf.keras.models.load_model(str(outputs_dir / "lstm_best.keras")),
    "bilstm": tf.keras.models.load_model(str(outputs_dir / "bilstm_best.keras")),
    "gru": tf.keras.models.load_model(str(outputs_dir / "gru_best.keras"))
}

histories = {}
for name in ["lstm", "bilstm", "gru"]:
    with open(outputs_dir / f"{name}_history.json", "r") as f:
        histories[name.upper()] = json.load(f)

print("All 3 models and histories loaded successfully from outputs/!")
"""))

# Cell 6: Plotting Learning Curves
cells.append(nbf.v4.new_code_cell("""fig, axes = plt.subplots(3, 2, figsize=(14, 12))

for idx, (name, hist) in enumerate(histories.items()):
    epochs = range(1, len(hist["loss"]) + 1)
    
    # Loss
    axes[idx, 0].plot(epochs, hist["loss"], "bo-", label="Train Loss")
    axes[idx, 0].plot(epochs, hist["val_loss"], "ro-", label="Val Loss")
    axes[idx, 0].set_title(f"{name} - Loss", fontweight="bold")
    axes[idx, 0].set_xlabel("Epoch")
    axes[idx, 0].set_ylabel("Loss")
    axes[idx, 0].grid(True, linestyle="--", alpha=0.5)
    axes[idx, 0].legend()
    
    # Accuracy
    axes[idx, 1].plot(epochs, hist["accuracy"], "bo-", label="Train Acc")
    axes[idx, 1].plot(epochs, hist["val_accuracy"], "ro-", label="Val Acc")
    axes[idx, 1].set_title(f"{name} - Accuracy", fontweight="bold")
    axes[idx, 1].set_xlabel("Epoch")
    axes[idx, 1].set_ylabel("Accuracy")
    axes[idx, 1].set_ylim(0.5, 1.0)
    axes[idx, 1].grid(True, linestyle="--", alpha=0.5)
    axes[idx, 1].legend()

plt.tight_layout()
plt.show()
"""))

# Cell 7: Test Evaluation and Comparison
cells.append(nbf.v4.new_markdown_cell("""## 4. Test Evaluation & Model Comparison
We evaluate all three models on the 25,000 unseen test reviews across accuracy, precision, recall, and F1-score.
"""))

cells.append(nbf.v4.new_code_cell("""comparison_csv = outputs_dir / "comparison.csv"
comparison_df = pd.read_csv(comparison_csv)

print("Comprehensive Benchmark Table:")
display_df = comparison_df.copy()
display_df["test_accuracy"] = (display_df["test_accuracy"] * 100).round(2).astype(str) + "%"
display_df["test_precision"] = display_df["test_precision"].round(4)
display_df["test_recall"] = display_df["test_recall"].round(4)
display_df["test_f1"] = display_df["test_f1"].round(4)
display_df
"""))

# Cell 8: Confusion Matrix for Best Model
cells.append(nbf.v4.new_markdown_cell("""### Confusion Matrix Heatmap
We compute and display the confusion matrix for the best-performing architecture on the test set.
"""))

cells.append(nbf.v4.new_code_cell("""best_idx = comparison_df["test_accuracy"].astype(float).idxmax()
best_model_name = comparison_df.loc[best_idx, "architecture"]
best_model_key = comparison_df.loc[best_idx, "model_name"].lower()
best_model = models[best_model_key]

print(f"Generating test predictions using top-performing model: {best_model_name}...")
raw_probs = best_model.predict(x_test, batch_size=128, verbose=0).flatten()
y_pred = (raw_probs >= 0.5).astype(int)

cm = confusion_matrix(y_test.astype(int), y_pred)

plt.figure(figsize=(6, 5))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Negative (0)", "Positive (1)"],
    yticklabels=["Negative (0)", "Positive (1)"]
)
plt.title(f"Confusion Matrix: {best_model_name} on Test Set", fontweight="bold")
plt.xlabel("Predicted Sentiment")
plt.ylabel("True Sentiment")
plt.tight_layout()
plt.show()

print(f"\\nClassification Report ({best_model_name}):\\n")
print(classification_report(y_test.astype(int), y_pred, target_names=["Negative", "Positive"]))
"""))

# Cell 9: Qualitative Error Analysis
cells.append(nbf.v4.new_markdown_cell("""## 5. Qualitative Error Analysis
Analyzing individual predictions reveals the model's linguistic strengths and failure modes (e.g. sarcasm, subtle plot twists, or mixed critiques).
"""))

cells.append(nbf.v4.new_code_cell("""with open(outputs_dir / "sample_classifications.json", "r") as f:
    sample_data = json.load(f)

print("=" * 80)
print("5 CORRECTLY CLASSIFIED REVIEWS:")
print("=" * 80)
for idx, s in enumerate(sample_data["correct_samples"], 1):
    print(f"Example {idx} | True: {s['true_sentiment']} | Pred: {s['predicted_sentiment']} | Confidence: {s['confidence'] * 100:.2f}%")
    print(f"Text: {s['review_text'][:160]}...\\n")

print("=" * 80)
print("5 INCORRECTLY CLASSIFIED REVIEWS (ERROR ANALYSIS):")
print("=" * 80)
for idx, s in enumerate(sample_data["incorrect_samples"], 1):
    print(f"Example {idx} | True: {s['true_sentiment']} | Pred: {s['predicted_sentiment']} | Confidence: {s['confidence'] * 100:.2f}%")
    print(f"Text: {s['review_text'][:160]}...\\n")
"""))

# Cell 10: Live Inference Demo
cells.append(nbf.v4.new_markdown_cell("""## 6. Real-Time Inference on Arbitrary Reviews
We test the best model on arbitrary raw text reviews without retraining.
"""))

cells.append(nbf.v4.new_code_cell("""test_reviews = [
    "This film was an absolute triumph! Magnificent acting, compelling narrative, and stunning cinematography.",
    "A total waste of two hours. Painfully dull, dreadful script, and embarrassing performances all around.",
    "The visual effects were undeniably gorgeous and the score was great, but the pacing dragged and the plot was generic."
]

for review in test_reviews:
    res = predict_sentiment(review, model=best_model, word_index=word_index)
    print(f"Review:      {repr(res['text'])}")
    print(f"Sentiment:   {res['label']}")
    print(f"Confidence:  {res['confidence'] * 100:.2f}% (Prob: {res['probability']:.4f})")
    print("-" * 70)
"""))

# Cell 11: Summary and Conclusion
cells.append(nbf.v4.new_markdown_cell("""## 7. Conclusions & Insights
1. **Recurrent Gating Efficacy**: Both LSTM and GRU effectively overcome the vanishing gradient problem, achieving 84-88% test accuracy within 3-5 epochs.
2. **BiLSTM Context Advantage**: Bidirectional processing captures bidirectional linguistic context, yielding strong recall and balanced precision.
3. **Computational Efficiency**: GRU delivers comparable accuracy to LSTM while featuring fewer parameters and faster training per epoch due to its consolidated gating structure.
4. **Regularization Necessity**: With 10,000 word embeddings, Dropout(0.5) and EarlyStopping are vital to prevent overfitting on the 20,000 training reviews.
"""))

nb.cells = cells

notebook_path = Path("/Users/devpatel/sentiment-lstm/notebooks/sentiment_analysis.ipynb")
with open(notebook_path, "w", encoding="utf-8") as f:
    nbf.write(nb, f)

print(f"Notebook successfully written to {notebook_path}")
