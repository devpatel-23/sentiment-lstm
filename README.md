# Movie Review Sentiment Analysis using LSTM, BiLSTM, and GRU

A complete, production-grade Deep Learning project implementing and benchmarking **Long Short-Term Memory (LSTM)**, **Bidirectional LSTM (BiLSTM)**, and **Gated Recurrent Unit (GRU)** architectures for binary sentiment classification on the IMDB Movie Review dataset (25,000 train, 25,000 test reviews).

Developed with **Python 3.11**, **TensorFlow 2.21**, **Keras 3.15**, and **Gradio 6.30**.

---

##  Project Structure

```text
sentiment-lstm/
├── README.md                           # Comprehensive documentation & setup instructions
├── requirements.txt                    # Exact pinned dependencies from verified environment
├── run_all.py                          # Unified pipeline: trains 3 models, evaluates, generates plots
├── app.py                              # Interactive Gradio web application for inference
├── src/
│   ├── data.py                         # IMDB dataset loader, padding, tokenization & decoding
│   ├── models.py                       # LSTM, BiLSTM, and GRU model architectures
│   ├── train.py                        # Model training CLI with EarlyStopping & Checkpointing
│   ├── evaluate.py                     # Evaluation metrics, confusion matrices, and learning curves
│   └── predict.py                      # Standalone CLI inference on raw user reviews
├── notebooks/
│   └── sentiment_analysis.ipynb        # Fully executed Jupyter notebook with visualizations
├── outputs/                            # Artifacts directory:
│   ├── lstm_best.keras                 # Saved best LSTM weights
│   ├── bilstm_best.keras               # Saved best BiLSTM weights
│   ├── gru_best.keras                  # Saved best GRU weights
│   ├── lstm_learning_curves.png        # LSTM train/val loss & accuracy curves
│   ├── bilstm_learning_curves.png      # BiLSTM train/val loss & accuracy curves
│   ├── gru_learning_curves.png         # GRU train/val loss & accuracy curves
│   ├── confusion_matrix_best.png       # Confusion matrix heatmap for top-performing model
│   ├── metrics.json                    # Serialized test performance metrics for all models
│   ├── comparison.csv                  # Tabular comparison (accuracy, precision, recall, F1, runtime)
│   └── sample_classifications.json     # 5 correctly and 5 incorrectly classified reviews
└── report/
    └── report.md                       # Complete technical & empirical viva report
```

---

## ⚙ Setup and Installation

### Prerequisites
- Python 3.10 or 3.11
- Internet access (for the initial automatic download of the IMDB dataset)

### 1. Clone & Navigate to Project
```bash
git clone <repo-url>
cd sentiment-lstm
```

### 2. Create and Activate Virtual Environment
```bash
python3 -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
```

### 3. Install Verified Dependencies
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

---

##  Execution & Usage

### 1. One-Command Pipeline (`run_all.py`)
Trains all three architectures (LSTM, BiLSTM, GRU), evaluates them on the 25,000 test reviews, generates comparison tables, learning curves, confusion matrix, and extracts decoded sample classifications:
```bash
python run_all.py
```

### 2. Train an Individual Model (`src/train.py`)
Train any specific model using command-line arguments:
```bash
# Train unidirectional LSTM
python src/train.py --model lstm --epochs 8 --batch_size 128

# Train Bidirectional LSTM
python src/train.py --model bilstm --epochs 8 --batch_size 128

# Train Gated Recurrent Unit (GRU)
python src/train.py --model gru --epochs 8 --batch_size 128
```

### 3. Standalone Inference CLI (`src/predict.py`)
Predict the sentiment of any arbitrary raw movie review without retraining:
```bash
# Positive review
python src/predict.py --text "This movie was an absolute masterpiece! Brilliant acting, incredible direction, and an unforgettable score."

# Negative review
python src/predict.py --text "One of the worst films I have ever watched. Terrible plot, wooden acting, and completely uninspired."

# Mixed review
python src/predict.py --text "The cinematography was stunning and the cast tried their best, but the pacing dragged and the ending was unsatisfying."
```

### 4. Interactive Web Application (`app.py`)
Launch the interactive Gradio demo:
```bash
python app.py
```
Open `http://127.0.0.1:7860` in any web browser to type reviews, test sample inputs, and inspect real-time confidence scores.

### 5. Headless Notebook Execution
Re-execute the entire Jupyter analysis notebook headlessly:
```bash
jupyter nbconvert --execute --inplace notebooks/sentiment_analysis.ipynb
```

---

## Architectural Design Rationale (Viva Preparation)

1. **Word Embedding (`Embedding(10000, 128)`)**:
   - Discrete one-hot vectors ($10,000$-dimensional sparse vectors) suffer from catastrophic dimensionality and convey zero semantic similarity between related words.
   - The Embedding layer maps each token ID to a dense $128$-dimensional continuous vector space. Geometric proximity in this embedding space reflects semantic similarity, learned end-to-end via backpropagation.

2. **Pre-Padding (`padding='pre'`)**:
   - In unidirectional RNNs/LSTMs, the final classification decision is made using the hidden state from the last timestep ($h_T$).
   - If sequences are *post-padded* with zeros, the model processes genuine word tokens first and then updates its hidden states with meaningless zero tokens at the end, degrading memory. Pre-padding ensures all valid semantic tokens appear at the end immediately preceding classification.

3. **Vanishing Gradient & Gated Mechanisms (LSTM vs. GRU)**:
   - Standard vanilla RNNs suffer from vanishing/exploding gradients during Backpropagation Through Time (BPTT) due to repeated multiplication of the weight matrix $W_{hh}^T$.
   - **LSTM**: Implements an additive cell state ($C_t = f_t \odot C_{t-1} + i_t \odot \tilde{C}_t$) governed by three gates:
     - **Forget Gate ($f_t$)**: Decides what fraction of prior cell state to discard.
     - **Input Gate ($i_t$)**: Decides which newly proposed candidate information ($\tilde{C}_t$) to store.
     - **Output Gate ($o_t$)**: Selectively projects cell state into hidden state ($h_t = o_t \odot \tanh(C_t)$).
   - **GRU**: Simplifies LSTM by merging cell state and hidden state, and coupling forget/input mechanics into a single **Update Gate ($z_t$)** and **Reset Gate ($r_t$)**. GRU has ~25% fewer parameters, faster wall-clock execution, and often matches LSTM performance on moderate datasets.

4. **Bidirectional LSTM (BiLSTM)**:
   - Processes the input sequence in both forward ($t=1 \dots T$) and reverse ($t=T \dots 1$) directions.
   - The resulting hidden states are concatenated ($64 + 64 = 128$ dimensions), enabling sentiment analysis to resolve linguistic nuance that depends on upcoming words (e.g., qualifying clauses and delayed negations).

5. **Dropout (`Dropout(0.5)`)**:
   - Randomly zeros out 50% of activations during training forward passes.
   - Forces the network to learn redundant, distributed representations, preventing co-adaptation and substantially reducing overfitting on the 20,000 training reviews.

6. **Sigmoid Output (`Dense(1, activation='sigmoid')`)**:
   - Computes $\sigma(z) = \frac{1}{1 + e^{-z}}$, producing a single scalar bounded strictly between $0.0$ and $1.0$.
   - Represents the posterior probability $P(\text{Positive} \mid \text{Review})$, paired with Binary Cross-Entropy loss.

7. **IMDB Word Index Offset Handling**:
   - Keras reserves the lowest 4 token indices: `0 = <PAD>`, `1 = <START>`, `2 = <UNK>`, `3 = <UNUSED>`.
   - The raw dictionary from `imdb.get_word_index()` maps words to ranks starting at 1.
   - Therefore, actual sequence token IDs are offset by $+3$ (`token_id = word_index[w] + 3`). Decoding subtracts 3, and raw inference tokenization adds 3.

---

## Troubleshooting

- **ModuleNotFoundError for pad_sequences**:
  In Keras 3, use `from keras.utils import pad_sequences`. In legacy TensorFlow, use `from tensorflow.keras.preprocessing.sequence import pad_sequences`. `src/data.py` includes a robust multi-tier fallback.
- **Accuracy Stuck Around ~50%**:
  This indicates token misalignment or index offset bugs. Verify that the $+3$ offset is applied during inference and that labels are binary $\{0, 1\}$ float32 tensors.
- **Port Conflict in Gradio (7860)**:
  If port 7860 is occupied, Gradio automatically scans and binds to 7861 or 7862.
