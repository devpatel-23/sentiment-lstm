"""Data loading and preprocessing module for IMDB Sentiment Analysis.

Handles loading the IMDB dataset, reproducible train/validation splitting,
sequence padding/truncating, word index management, text decoding,
and raw text tokenization for inference.
"""

import os
import re
import random
from pathlib import Path
from typing import Tuple, Dict, Any, List

import numpy as np
import tensorflow as tf

# Handle differences between Keras 3 and tf.keras sequence utilities
try:
    from keras.utils import pad_sequences
except (ImportError, AttributeError):
    try:
        from tensorflow.keras.preprocessing.sequence import pad_sequences
    except (ImportError, AttributeError):
        pad_sequences = tf.keras.preprocessing.sequence.pad_sequences

from sklearn.model_selection import train_test_split

# IMDB dataset special token conventions
INDEX_OFFSET = 3  # Indices 0, 1, 2, 3 are reserved for PAD, START, UNK, UNUSED
PAD_TOKEN_ID = 0
START_TOKEN_ID = 1
UNK_TOKEN_ID = 2
UNUSED_TOKEN_ID = 3


def set_seeds(seed: int = 42) -> None:
    """Set random seeds across Python, NumPy, and TensorFlow for full reproducibility.

    Args:
        seed: Integer seed value (default: 42).
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def load_imdb_data(
    num_words: int = 10000,
    maxlen: int = 200,
    val_split: float = 0.2,
    seed: int = 42
) -> Tuple[Tuple[np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray]]:
    """Load IMDB dataset, split train into train/validation, and apply padding.

    Why maxlen=200?
        Movie reviews vary widely in length. 200 words captures the salient sentiment
        while keeping computational graphs memory-efficient and preventing extreme
        gradient vanishing across lengthy recurrent unrollings.

    Why padding='pre'?
        In unidirectional recurrent models (LSTM / GRU), the final hidden state or
        output is passed to downstream dense classification layers. Pre-padding ensures
        meaningful tokens reside at the tail end of the sequence, preventing zero-padding
        from overwriting the accumulated recurrent memory at the final step.

    Args:
        num_words: Top most frequent words to retain from the vocabulary.
        maxlen: Fixed sequence length after padding/truncation.
        val_split: Fraction of the official training set reserved for validation.
        seed: Random seed for deterministic data splitting.

    Returns:
        ((x_train, y_train), (x_val, y_val), (x_test, y_test))
    """
    set_seeds(seed)

    # Load official IMDB split (25,000 train, 25,000 test)
    (x_train_full, y_train_full), (x_test, y_test) = tf.keras.datasets.imdb.load_data(
        num_words=num_words,
        seed=seed
    )

    # Stratified 80/20 train/validation split from the official training set
    # Preserves 50% positive / 50% negative label balance in both partitions
    x_train, x_val, y_train, y_val = train_test_split(
        x_train_full,
        y_train_full,
        test_size=val_split,
        random_state=seed,
        stratify=y_train_full
    )

    # Pre-pad sequences to fixed length of maxlen=200
    x_train = pad_sequences(x_train, maxlen=maxlen, padding="pre", truncating="pre")
    x_val = pad_sequences(x_val, maxlen=maxlen, padding="pre", truncating="pre")
    x_test = pad_sequences(x_test, maxlen=maxlen, padding="pre", truncating="pre")

    # Cast binary target labels to float32 for binary crossentropy loss computation
    y_train = np.array(y_train, dtype=np.float32)
    y_val = np.array(y_val, dtype=np.float32)
    y_test = np.array(y_test, dtype=np.float32)

    return (x_train, y_train), (x_val, y_val), (x_test, y_test)


def get_imdb_word_index() -> Dict[str, int]:
    """Fetch the raw word-to-index dictionary from Keras IMDB dataset.

    Returns:
        Dictionary mapping word string to its 1-based rank frequency.
    """
    return tf.keras.datasets.imdb.get_word_index()


def get_reverse_word_index(word_index: Dict[str, int] = None) -> Dict[int, str]:
    """Build the index-to-word dictionary accounting for the +3 offset.

    In Keras IMDB dataset, the words in word_index are ranked starting at 1.
    However, in tokenized sequences, the first 4 indices are reserved:
        0 -> <PAD>
        1 -> <START>
        2 -> <UNK>
        3 -> <UNUSED>
    Therefore, token ID in sequences equals word_index[word] + 3.

    Args:
        word_index: Optional word-to-index dict. Fetches automatically if None.

    Returns:
        Dictionary mapping integer token ID to word string.
    """
    if word_index is None:
        word_index = get_imdb_word_index()

    reverse_index = {idx + INDEX_OFFSET: word for word, idx in word_index.items()}
    reverse_index[PAD_TOKEN_ID] = "<PAD>"
    reverse_index[START_TOKEN_ID] = "<START>"
    reverse_index[UNK_TOKEN_ID] = "<UNK>"
    reverse_index[UNUSED_TOKEN_ID] = "<UNUSED>"
    return reverse_index


def decode_review(
    encoded_seq: List[int] | np.ndarray,
    reverse_word_index: Dict[int, str],
    skip_special_tokens: bool = True
) -> str:
    """Decode an integer sequence back into human-readable text.

    Args:
        encoded_seq: 1D array or list of token integers.
        reverse_word_index: Inverted word index mapping token ID to word.
        skip_special_tokens: If True, excludes <PAD>, <START>, and <UNUSED> tags.

    Returns:
        Reconstructed string review.
    """
    words = []
    for token_id in encoded_seq:
        word = reverse_word_index.get(int(token_id), "<UNK>")
        if skip_special_tokens and word in ("<PAD>", "<START>", "<UNUSED>"):
            continue
        words.append(word)
    return " ".join(words)


def tokenize_text(
    text: str,
    word_index: Dict[str, int],
    maxlen: int = 200,
    num_words: int = 10000
) -> np.ndarray:
    """Tokenize and pad an arbitrary raw string review for inference.

    Pipeline:
        1. Lowercase text.
        2. Extract words matching alphanumeric regex.
        3. Prepend START token (1).
        4. Map each word: if word in word_index and (word_index[w] + 3) < num_words,
           use (word_index[w] + 3), else map to UNK (2).
        5. Pad sequence to maxlen=200 using pre-padding.

    Args:
        text: Raw review string.
        word_index: Raw IMDB word index dictionary.
        maxlen: Fixed output sequence length (default: 200).
        num_words: Vocabulary ceiling (default: 10000).

    Returns:
        2D numpy array of shape (1, maxlen) ready for model.predict().
    """
    # Normalize and extract individual word tokens
    words = re.findall(r"\b[a-zA-Z0-9']+\b", text.lower())

    tokens = [START_TOKEN_ID]
    for w in words:
        if w in word_index:
            idx = word_index[w] + INDEX_OFFSET
            if idx < num_words:
                tokens.append(idx)
            else:
                tokens.append(UNK_TOKEN_ID)
        else:
            tokens.append(UNK_TOKEN_ID)

    padded = pad_sequences([tokens], maxlen=maxlen, padding="pre", truncating="pre")
    return padded
