"""Model architecture definitions for IMDB Sentiment Analysis.

Defines three recurrent neural network architectures:
1. LSTM: Unidirectional Long Short-Term Memory
2. BiLSTM: Bidirectional Long Short-Term Memory
3. GRU: Gated Recurrent Unit
"""

from typing import Tuple
import tensorflow as tf
from tensorflow.keras import layers, models


def build_lstm_model(
    vocab_size: int = 10000,
    embedding_dim: int = 128,
    lstm_units: int = 64,
    dropout_rate: float = 0.5,
    max_length: int = 200,
    learning_rate: float = 1e-3
) -> tf.keras.Model:
    """Build and compile a unidirectional LSTM sentiment classifier.

    Architecture:
        Input(shape=(max_length,))
        -> Embedding(input_dim=vocab_size, output_dim=embedding_dim)
        -> LSTM(units=lstm_units)
        -> Dropout(rate=dropout_rate)
        -> Dense(1, activation='sigmoid')

    Design Rationale:
        - Embedding(10000, 128): Converts high-dimensional, sparse one-hot words into
          dense, continuous 128-d vectors. Learns semantic word relationships during training.
        - LSTM(64): Uses three gates (input, forget, output) and an internal cell state
          to regulate gradient flow, overcoming vanishing gradients over 200 timesteps.
        - Dropout(0.5): Regularizes representations by randomly dropping 50% of recurrent
          features during training, mitigating severe overfitting on text data.
        - Dense(1, sigmoid): Compresses the final output into a [0, 1] probability range,
          the canonical activation for binary classification.

    Args:
        vocab_size: Size of vocabulary (default: 10000).
        embedding_dim: Dimension of learned word embeddings (default: 128).
        lstm_units: Number of memory cells in LSTM layer (default: 64).
        dropout_rate: Dropout probability for regularization (default: 0.5).
        max_length: Length of input sequences (default: 200).
        learning_rate: Adam optimizer learning rate (default: 0.001).

    Returns:
        Compiled tf.keras.Model.
    """
    model = models.Sequential(
        [
            layers.Input(shape=(max_length,), dtype="int32", name="input_tokens"),
            layers.Embedding(
                input_dim=vocab_size,
                output_dim=embedding_dim,
                name="embedding_layer"
            ),
            layers.LSTM(units=lstm_units, name="lstm_layer"),
            layers.Dropout(rate=dropout_rate, name="dropout_layer"),
            layers.Dense(units=1, activation="sigmoid", name="output_layer"),
        ],
        name="LSTM_Sentiment"
    )

    optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate)
    model.compile(
        optimizer=optimizer,
        loss="binary_crossentropy",
        metrics=["accuracy"]
    )
    return model


def build_bilstm_model(
    vocab_size: int = 10000,
    embedding_dim: int = 128,
    lstm_units: int = 64,
    dropout_rate: float = 0.5,
    max_length: int = 200,
    learning_rate: float = 1e-3
) -> tf.keras.Model:
    """Build and compile a Bidirectional LSTM sentiment classifier.

    Architecture:
        Input(shape=(max_length,))
        -> Embedding(input_dim=vocab_size, output_dim=embedding_dim)
        -> Bidirectional(LSTM(units=lstm_units))
        -> Dropout(rate=dropout_rate)
        -> Dense(1, activation='sigmoid')

    Design Rationale:
        - Bidirectional: Runs two independent LSTM passes over the sequence—one forward
          (t=1..T) and one backward (t=T..1). Their hidden representations (64 + 64 = 128)
          are concatenated. This allows each word's representation to integrate both preceding
          and succeeding semantic context (critical for detecting negated sentiments like
          "not only good, but spectacular").
        - Dropout(0.5): Necessary to avoid overfitting the doubled hidden state dimension (128).
        - Dense(1, sigmoid): Outputs the final sentiment probability.

    Args:
        vocab_size: Size of vocabulary (default: 10000).
        embedding_dim: Dimension of learned word embeddings (default: 128).
        lstm_units: Hidden units for each directional LSTM cell (default: 64).
        dropout_rate: Dropout probability for regularization (default: 0.5).
        max_length: Length of input sequences (default: 200).
        learning_rate: Adam optimizer learning rate (default: 0.001).

    Returns:
        Compiled tf.keras.Model.
    """
    model = models.Sequential(
        [
            layers.Input(shape=(max_length,), dtype="int32", name="input_tokens"),
            layers.Embedding(
                input_dim=vocab_size,
                output_dim=embedding_dim,
                name="embedding_layer"
            ),
            layers.Bidirectional(
                layers.LSTM(units=lstm_units),
                name="bilstm_layer"
            ),
            layers.Dropout(rate=dropout_rate, name="dropout_layer"),
            layers.Dense(units=1, activation="sigmoid", name="output_layer"),
        ],
        name="BiLSTM_Sentiment"
    )

    optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate)
    model.compile(
        optimizer=optimizer,
        loss="binary_crossentropy",
        metrics=["accuracy"]
    )
    return model


def build_gru_model(
    vocab_size: int = 10000,
    embedding_dim: int = 128,
    gru_units: int = 64,
    dropout_rate: float = 0.5,
    max_length: int = 200,
    learning_rate: float = 1e-3
) -> tf.keras.Model:
    """Build and compile a Gated Recurrent Unit (GRU) sentiment classifier.

    Architecture:
        Input(shape=(max_length,))
        -> Embedding(input_dim=vocab_size, output_dim=embedding_dim)
        -> GRU(units=gru_units)
        -> Dropout(rate=dropout_rate)
        -> Dense(1, activation='sigmoid')

    Design Rationale:
        - GRU(64): A streamlined recurrent architecture combining forget and input gates
          into an update gate, and merging cell state with hidden state.
          Contains ~25% fewer parameters than a comparable LSTM (3 gate matrices vs 4),
          leading to faster training per epoch and lower memory requirements with competitive
          expressive capacity on sentiment benchmarks.
        - Dropout(0.5): Prevents overfitting on dense recurrent weights.
        - Dense(1, sigmoid): Calibrated binary classification output.

    Args:
        vocab_size: Size of vocabulary (default: 10000).
        embedding_dim: Dimension of learned word embeddings (default: 128).
        gru_units: Number of recurrent units in GRU layer (default: 64).
        dropout_rate: Dropout probability for regularization (default: 0.5).
        max_length: Length of input sequences (default: 200).
        learning_rate: Adam optimizer learning rate (default: 0.001).

    Returns:
        Compiled tf.keras.Model.
    """
    model = models.Sequential(
        [
            layers.Input(shape=(max_length,), dtype="int32", name="input_tokens"),
            layers.Embedding(
                input_dim=vocab_size,
                output_dim=embedding_dim,
                name="embedding_layer"
            ),
            layers.GRU(units=gru_units, name="gru_layer"),
            layers.Dropout(rate=dropout_rate, name="dropout_layer"),
            layers.Dense(units=1, activation="sigmoid", name="output_layer"),
        ],
        name="GRU_Sentiment"
    )

    optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate)
    model.compile(
        optimizer=optimizer,
        loss="binary_crossentropy",
        metrics=["accuracy"]
    )
    return model


def get_model_by_name(
    model_name: str,
    vocab_size: int = 10000,
    embedding_dim: int = 128,
    hidden_units: int = 64,
    dropout_rate: float = 0.5,
    max_length: int = 200
) -> tf.keras.Model:
    """Factory function to build a model by name ('lstm', 'bilstm', or 'gru').

    Args:
        model_name: Case-insensitive model name.
        vocab_size: Vocabulary size.
        embedding_dim: Embedding dimension.
        hidden_units: Number of recurrent hidden units.
        dropout_rate: Dropout fraction.
        max_length: Max sequence length.

    Returns:
        Compiled Keras Model.
    """
    name = model_name.strip().lower()
    if name == "lstm":
        return build_lstm_model(
            vocab_size=vocab_size,
            embedding_dim=embedding_dim,
            lstm_units=hidden_units,
            dropout_rate=dropout_rate,
            max_length=max_length
        )
    elif name == "bilstm":
        return build_bilstm_model(
            vocab_size=vocab_size,
            embedding_dim=embedding_dim,
            lstm_units=hidden_units,
            dropout_rate=dropout_rate,
            max_length=max_length
        )
    elif name == "gru":
        return build_gru_model(
            vocab_size=vocab_size,
            embedding_dim=embedding_dim,
            gru_units=hidden_units,
            dropout_rate=dropout_rate,
            max_length=max_length
        )
    else:
        raise ValueError(f"Unknown model name '{model_name}'. Choose from 'lstm', 'bilstm', 'gru'.")
