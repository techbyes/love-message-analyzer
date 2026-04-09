import streamlit as st
import os
import json
from typing import Any, Optional, Tuple


st.set_page_config(page_title="Love Message Analyzer using Sentiment Analysis", layout="centered")
st.header("Love Message Analyzer using Sentiment Analysis")
st.write(
    "Enter a short message to classify sentiment as Positive or Negative."
)

css = """
.stApp, .main, .block-container {
  background: linear-gradient(180deg, #ff6fa3 0%, #c2185b 100%) !important;
}
body, .stApp, .main, .block-container, h1, h2, h3, p, span, label {
  color: #000000 !important;
}
"""

st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def get_pretrained_classifier(model_id: str) -> Optional[Any]:
    try:
        return _cached_model(model_id)
    except Exception as exc:
        st.error(f"Failed to load model '{model_id}': {exc}")
        return None


@st.cache_resource
def _cached_model(model_id: str):
    from transformers import pipeline

    return pipeline("sentiment-analysis", model=model_id)


def interpret_model_output(raw_output) -> Tuple[str, float]:
    label = raw_output[0]["label"]
    score = float(raw_output[0]["score"])

    if "star" in label.lower():
        try:
            stars = int(label.split()[0])
            sentiment = "Positive" if stars >= 3 else "Negative"
        except Exception:
            sentiment = "Positive" if score >= 0.5 else "Negative"
    else:
        sentiment = "Positive" if label.upper().startswith("POS") else "Negative"

    return sentiment, score


model_name = st.selectbox(
    "Select model",
    [
        "distilbert-base-uncased-finetuned-sst-2-english",
        "nlptown/bert-base-multilingual-uncased-sentiment",
    ],
)

st.write("Choose an example or enter custom text.")

if "user_text" not in st.session_state:
    st.session_state.user_text = ""

with st.expander("Examples (click to insert)"):
    col1, col2, col3 = st.columns(3)
    if col1.button("I miss you so much"):
        st.session_state.user_text = "I miss you so much"
    if col2.button("We need to talk about us"):
        st.session_state.user_text = "We need to talk about us"
    if col3.button("Thanks for being there"):
        st.session_state.user_text = "Thanks for being there"

user_text = st.text_area(
    "Your message",
    key="user_text",
    height=120,
    placeholder='e.g. "I had a great time with you last night"',
)

if st.button("Analyze message"):
    if not st.session_state.user_text.strip():
        st.warning("Please enter a message to analyze.")
    else:
        classifier = get_pretrained_classifier(model_name)
        if classifier is None:
            st.error("Model unavailable. Try a different model or check network access.")
        else:
            with st.spinner("Running the model..."):
                try:
                    raw = classifier(user_text, truncation=True)
                except Exception as e:
                    st.error(f"Error while running the model: {e}")
                    raw = None

            if raw:
                sentiment, confidence = interpret_model_output(raw)
                st.subheader("Result")
                label_text = f"{sentiment} — {confidence * 100:.1f}% confidence"
                if sentiment == "Positive":
                    st.success(label_text)
                else:
                    st.error(label_text)

                st.markdown("**Details**")
                st.write(raw)
                if st.checkbox("Explain prediction"):
                    st.info(
                        "Prediction uses a pretrained Transformer sentiment classifier. "
                        "Confidence indicates model certainty for the selected label."
                    )


st.sidebar.title("Evaluation")
if st.sidebar.checkbox("Show metrics"):
    metrics_path = "metrics.json"
    if os.path.exists(metrics_path):
        with open(metrics_path, "r") as f:
            data = json.load(f)
        m = data.get("metrics", data)
        st.sidebar.write(f"Model: {data.get('model', model_name)}")
        acc = m.get("accuracy")
        if acc is not None:
            st.sidebar.metric("Accuracy", f"{acc:.3f}")
            st.sidebar.progress(acc)
        st.sidebar.write(f"Precision: {m.get('precision', 'n/a')}")
        st.sidebar.write(f"Recall: {m.get('recall', 'n/a')}")
        st.sidebar.write(f"F1 Score: {m.get('f1', 'n/a')}")
        st.sidebar.write("Confusion matrix")
        st.sidebar.json({
            "TP": m.get("tp"),
            "FP": m.get("fp"),
            "FN": m.get("fn"),
            "TN": m.get("tn"),
        })
    else:
        st.sidebar.info("No metrics.json found — run the evaluation script to generate metrics.")