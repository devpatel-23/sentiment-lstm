"""Gradio Web Application for Movie Review Sentiment Analysis.

Provides an interactive GUI to classify arbitrary user-provided movie reviews
into Positive or Negative sentiment with associated confidence metrics.
Loads the trained model checkpoint from outputs/ without retraining.
"""

import sys
from pathlib import Path
from typing import Tuple, Dict

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import gradio as gr
import tensorflow as tf

from src.data import get_imdb_word_index, tokenize_text
from src.predict import find_best_model_path, predict_sentiment

# Cache model and word index globally for fast inference
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
_MODEL = None
_WORD_INDEX = None
_MODEL_NAME = "LSTM"


def get_resources():
    """Lazily load model and word index once."""
    global _MODEL, _WORD_INDEX, _MODEL_NAME
    if _MODEL is None:
        ckpt_path, _MODEL_NAME = find_best_model_path(OUTPUTS_DIR)
        print(f"Loading {_MODEL_NAME.upper()} model from {ckpt_path}...")
        _MODEL = tf.keras.models.load_model(str(ckpt_path))
    if _WORD_INDEX is None:
        _WORD_INDEX = get_imdb_word_index()
    return _MODEL, _WORD_INDEX, _MODEL_NAME


def classify_review(text: str) -> Tuple[Dict[str, float], str]:
    """Classify input review and return probability dict and markdown summary.

    Args:
        text: User review string.

    Returns:
        (label_probabilities_dict, detailed_markdown_text)
    """
    if not text or not text.strip():
        return {"Positive": 0.5, "Negative": 0.5}, "Please enter a valid movie review."

    model, word_index, model_name = get_resources()
    result = predict_sentiment(
        text=text,
        model=model,
        word_index=word_index
    )

    prob = result["probability"]
    positive_prob = prob
    negative_prob = 1.0 - prob

    probs_dict = {
        "Positive": round(positive_prob, 4),
        "Negative": round(negative_prob, 4)
    }

    badge_color = "#28a745" if result["label"] == "Positive" else "#dc3545"

    summary_md = f"""
### Analysis Result
- **Predicted Sentiment**: <span style="color: {badge_color}; font-size: 1.2em; font-weight: bold;">{result['label']}</span>
- **Confidence**: **{result['confidence'] * 100:.2f}%**
- **Model Used**: {model_name.upper()}
- **Raw Sigmoid Output**: `{result['probability']:.4f}`
"""
    return probs_dict, summary_md


# Define sample reviews for convenient 1-click testing in the UI
EXAMPLE_REVIEWS = [
    ["This movie was an absolute masterpiece! Brilliant acting, incredible direction, and an unforgettable score."],
    ["One of the worst films I have ever watched. Terrible plot, wooden acting, and completely uninspired."],
    ["The cinematography was stunning and the cast tried their best, but the pacing dragged and the ending was unsatisfying."]
]


def build_app() -> gr.Blocks:
    """Construct and configure the Gradio Blocks UI."""
    with gr.Blocks(title="IMDB Movie Review Sentiment Analysis") as demo:
        gr.Markdown(
            """
            # 🎬 Movie Review Sentiment Analysis
            ### Powered by Deep Learning (LSTM / BiLSTM / GRU) on the IMDB Dataset
            Type or paste any film review below to predict whether the sentiment is **Positive** or **Negative**.
            """
        )

        with gr.Row():
            with gr.Column(scale=3):
                input_text = gr.Textbox(
                    lines=5,
                    placeholder="Type your movie review here... (e.g. 'A breathtaking visual journey with stellar performances.')",
                    label="Movie Review Text"
                )
                with gr.Row():
                    clear_btn = gr.Button("Clear", variant="secondary")
                    submit_btn = gr.Button("Analyze Sentiment", variant="primary")

                gr.Examples(
                    examples=EXAMPLE_REVIEWS,
                    inputs=input_text,
                    label="Sample Reviews (Click to try)"
                )

            with gr.Column(scale=2):
                label_output = gr.Label(num_top_classes=2, label="Sentiment Probabilities")
                markdown_output = gr.Markdown(label="Prediction Details")

        submit_btn.click(
            fn=classify_review,
            inputs=input_text,
            outputs=[label_output, markdown_output]
        )
        input_text.submit(
            fn=classify_review,
            inputs=input_text,
            outputs=[label_output, markdown_output]
        )
        clear_btn.click(
            fn=lambda: ("", {"Positive": 0.5, "Negative": 0.5}, ""),
            inputs=[],
            outputs=[input_text, label_output, markdown_output]
        )

    return demo


def main():
    demo = build_app()
    demo.launch(server_name="127.0.0.1", server_port=7860, share=False, theme=gr.themes.Soft())


if __name__ == "__main__":
    main()
