
import streamlit as st
import pandas as pd
import numpy as np
import joblib

from pathlib import Path
from src.predict import load_model, predict
from src.context_model import predict_with_context

st.set_page_config(
    page_title="Beyond Literal Meaning AI",
    page_icon="🧠",
    layout="wide"
)

# -------------------- STYLING --------------------

st.markdown("""
<style>
.stApp {
    background: radial-gradient(circle at 15% 0%, #1c2943 0,
    #0b1020 38%, #0b1020 100%);
    color: #f2f5fa;
}
.block-container {
    max-width: 1180px;
    padding-top: 1.6rem;
}
.hero {
    padding: 1.6rem;
    border: 1px solid #33425d;
    border-radius: 22px;
    background: linear-gradient(120deg,#18243b,#273956);
}
.hero p {
    color: #c7d3e4;
    font-size: 1.05rem;
}
.research {
    padding: 1.2rem;
    border: 1px solid #33425d;
    border-radius: 16px;
    background: #141e32;
}
</style>

<div class='hero'>
<h1>🧠 Beyond Literal Meaning AI</h1>
<p>Emotion, sarcasm, irony and implied meaning — beyond the words themselves.</p>
</div>
""", unsafe_allow_html=True)


# -------------------- MODEL LOADING --------------------

@st.cache_resource
def load_hybrid_models():
    folder = Path("models/hybrid")

    files = {
        "emotion_vectorizer": "emotion_vectorizer.joblib",
        "emotion_model": "emotion_model.joblib",
        "sarcasm_vectorizer": "sarcasm_vectorizer.joblib",
        "sarcasm_model": "sarcasm_model.joblib",
        "metadata": "metadata.json"
    }

    loaded = {}

    for key, filename in files.items():
        path = folder / filename
        if not path.exists():
            raise FileNotFoundError(f"Missing hybrid artifact: {path}")

        if filename.endswith(".json"):
            import json
            with open(path, "r") as f:
                loaded[key] = json.load(f)
        else:
            loaded[key] = joblib.load(path)

    return loaded


baseline_model = load_model()
real_model = Path("models/tfidf_logreg.joblib").exists()

hybrid_models = None
hybrid_error = None

try:
    hybrid_models = load_hybrid_models()
except Exception as e:
    hybrid_error = str(e)


# -------------------- HYBRID PREDICTION --------------------

def predict_hybrid(text, models):
    emotion_vectorizer = models["emotion_vectorizer"]
    emotion_model = models["emotion_model"]
    sarcasm_vectorizer = models["sarcasm_vectorizer"]
    sarcasm_model = models["sarcasm_model"]

    threshold = models["metadata"]["sarcasm_threshold"]

    emotion_x = emotion_vectorizer.transform([text])
    sarcasm_x = sarcasm_vectorizer.transform([text])

    emotion_probabilities = emotion_model.predict_proba(emotion_x)[0]
    sarcasm_probability = sarcasm_model.predict_proba(sarcasm_x)[0][1]

    # Convert the two-stage output into four category scores.
    probabilities = {}

    for label, probability in zip(
        emotion_model.classes_,
        emotion_probabilities
    ):
        probabilities[label] = float(
            probability * (1 - sarcasm_probability)
        )

    probabilities["SARCASTIC / IRONIC"] = float(sarcasm_probability)

    predicted_emotion = emotion_model.classes_[
        np.argmax(emotion_probabilities)
    ]

    if sarcasm_probability >= threshold:
        predicted_label = "SARCASTIC / IRONIC"
    else:
        predicted_label = predicted_emotion

    return {
        "label": predicted_label,
        "confidence": probabilities[predicted_label],
        "probabilities": probabilities,
        "sarcasm_probability": float(sarcasm_probability),
        "threshold": threshold
    }


# -------------------- SIDEBAR --------------------

with st.sidebar:
    st.markdown("### Categories")
    st.write("😔 SAD / DISTRESSED")
    st.write("😂 AMUSED / LAUGHING")
    st.write("🙃 SARCASTIC / IRONIC")
    st.write("🟦 NEUTRAL")

    st.caption(
        "Predictions are model estimates, not objective emotional assessments."
    )

    st.markdown("### Available models")
    st.write(
        "TF-IDF + Logistic Regression"
        if real_model else "Curated demo model"
    )

    if hybrid_models:
        st.write("Hybrid emotion + sarcasm classifier")
    else:
        st.warning("Hybrid model files unavailable.")

    st.caption("DistilBERT was evaluated separately as a research model.")


# -------------------- EXAMPLES --------------------

examples = {
    "Sarcasm": "Oh fantastic, another group project where I get to do everything while everyone else disappears. Truly the teamwork experience of a lifetime 🙃",
    "Amused": "I just watched him confidently wave back at someone who wasn't waving at him and then pretend he was stretching 😭😂",
    "Distressed": "I have been trying to keep everything together for weeks. Every time I think one problem is finally solved, something else goes wrong and I feel exhausted.",
    "Neutral": "The review meeting has been moved to Wednesday at 11:30 AM. Please upload the revised document before the meeting."
}

with st.expander("Try a sample"):
    sample = st.selectbox("Example", list(examples))

    if st.button("Load example"):
        st.session_state["input_text"] = examples[sample]


# -------------------- PREDICTION INTERFACE --------------------

available_engines = ["TF-IDF + Logistic Regression"]

if hybrid_models:
    available_engines.append("Hybrid")

engine = st.radio(
    "Choose prediction model",
    available_engines,
    horizontal=True
)

if engine == "Hybrid":
    mode = "Text-only"
    st.caption(
        "Hybrid architecture: three-class emotion classifier "
        "+ binary sarcasm specialist."
    )
else:
    mode = st.radio(
        "Mode",
        ["Text-only", "Context-assisted"],
        horizontal=True
    )

text = st.text_area(
    "Text to analyse",
    key="input_text",
    height=220,
    placeholder="Paste a sentence, paragraph, emoji-rich message or statement…"
)

context = ""
situation = ""
compare = False

if mode == "Context-assisted":
    c1, c2 = st.columns(2)

    with c1:
        context = st.text_area("Previous conversation", height=140)

    with c2:
        situation = st.text_area("Situation / background", height=140)

    compare = st.checkbox(
        "Compare text-only and context-assisted predictions",
        True
    )


# -------------------- RUN PREDICTION --------------------

if st.button("Analyse meaning", type="primary", use_container_width=True):

    if not text.strip():
        st.error("Enter text first.")

    elif baseline_model is None:
        st.error("Baseline model unavailable.")

    elif engine == "Hybrid" and hybrid_models is None:
        st.error("Hybrid model files are unavailable.")

    else:
        if engine == "Hybrid":
            result = predict_hybrid(text, hybrid_models)
            baseline = None
        else:
            result = (
                predict(baseline_model, text)
                if mode == "Text-only"
                else predict_with_context(
                    baseline_model, text, context, situation
                )
            )

            baseline = (
                predict(baseline_model, text)
                if mode == "Context-assisted" and compare
                else None
            )

        st.subheader("Prediction")
        st.metric(
            result["label"],
            f"Score: {result['confidence']:.1%}"
        )

        if engine == "Hybrid":
            st.caption(
                f"Sarcasm specialist score: "
                f"{result['sarcasm_probability']:.1%} | "
                f"Override threshold: {result['threshold']:.2f}"
            )
        else:
            st.caption(
                f"Processed into {result.get('chunks', 1)} chunk(s). "
                "Scores are not calibrated certainty."
            )

        if baseline:
            x, y = st.columns(2)

            with x:
                st.metric(
                    "Text-only",
                    baseline["label"],
                    f"{baseline['confidence']:.1%}"
                )

            with y:
                st.metric(
                    "With context",
                    result["label"],
                    f"{result['confidence']:.1%}"
                )

            st.write(
                "Prediction changed after context was added."
                if baseline["label"] != result["label"]
                else "Prediction remained the same after context was added."
            )

        scores = pd.DataFrame({
            "Category": list(result["probabilities"]),
            "Score": list(result["probabilities"].values())
        }).set_index("Category")

        st.subheader("Category score distribution")
        st.bar_chart(scores)

        if result.get("chunks", 1) > 1:
            st.subheader("Chunk-level predictions")
            st.write(result["chunk_predictions"])

        if engine == "Hybrid":
            st.info(
                "The hybrid uses a separate sarcasm specialist. "
                "Its threshold increases sarcasm recall but can also "
                "cause neutral messages to be flagged as sarcastic."
            )
        else:
            st.info(
                "The model may misread slang, culture-specific references, "
                "mixed emotions, long paragraphs or sarcasm. "
                "Do not use it to judge a person's mental state."
            )


# -------------------- RESEARCH RESULTS --------------------

st.divider()
st.header("📊 Research & Model Evaluation")

st.markdown("""
The project evaluates traditional machine learning, transformer-based
classification and a two-stage hybrid architecture for four-category
emotion and sarcasm detection.
""")

st.markdown("### Overall model comparison")

comparison = pd.DataFrame({
    "Model": [
        "TF-IDF baseline (hybrid experiment)",
        "Hybrid emotion + sarcasm",
        "DistilBERT",
        "BERT-Tiny"
    ],
    "Accuracy": [77.93, 77.32, 81.62, 78.81],
    "Macro F1": [71.34, 71.49, 75.71, 62.75],
    "Weighted F1": [78.51, 78.19, 81.87, 76.24]
})

st.dataframe(comparison, use_container_width=True, hide_index=True)

st.bar_chart(
    comparison.set_index("Model")[
        ["Accuracy", "Macro F1", "Weighted F1"]
    ]
)

# -------------------- HYBRID ANALYSIS --------------------

st.markdown("### Hybrid model: sarcasm specialist")

h1, h2, h3 = st.columns(3)

with h1:
    st.metric("Sarcasm precision", "44.0%")

with h2:
    st.metric("Sarcasm recall", "74.3%", "+8.4 percentage points")

with h3:
    st.metric("Sarcasm F1", "56.0%", "+1 percentage point")

st.markdown("""
The hybrid architecture separates general emotion classification from
sarcasm detection. A three-class emotion classifier predicts Sad,
Amused or Neutral, while a binary specialist estimates sarcasm probability.
A threshold selected on validation data determines whether the final
prediction is overridden to Sarcastic / Ironic.
""")

threshold_results = pd.DataFrame({
    "Threshold": [0.40, 0.45, 0.50, 0.54, 0.60, 0.65, 0.70],
    "Precision": [43.7, 45.7, 47.5, 49.8, 50.4, 52.4, 53.8],
    "Recall": [74.6, 71.9, 69.7, 66.4, 59.4, 55.9, 50.7],
    "F1-score": [55.1, 55.9, 56.5, 56.9, 54.5, 54.1, 52.2]
})

st.markdown("#### Validation threshold analysis")
st.dataframe(
    threshold_results,
    use_container_width=True,
    hide_index=True
)

st.caption(
    "Threshold 0.54 was selected using validation data. "
    "The hybrid test results were evaluated separately."
)

# -------------------- DISTILBERT --------------------

st.markdown("### DistilBERT per-class performance")

class_results = pd.DataFrame({
    "Category": [
        "AMUSED / LAUGHING",
        "NEUTRAL",
        "SAD / DISTRESSED",
        "SARCASTIC / IRONIC"
    ],
    "Precision": [84.33, 87.41, 73.99, 52.99],
    "Recall": [85.21, 84.69, 75.24, 62.70],
    "F1-score": [84.77, 86.03, 74.61, 57.44]
})

st.dataframe(
    class_results,
    use_container_width=True,
    hide_index=True
)

# -------------------- RESEARCH INTERPRETATION --------------------

st.markdown("""
<div class='research'>
<b>Research interpretation</b><br><br>

DistilBERT achieved the strongest overall results in the reported
transformer comparison, with 81.62% accuracy and 75.71% macro F1.<br><br>

The hybrid architecture increased sarcasm recall from approximately
65.9% to 74.3%, while macro F1 increased slightly from 71.34% to 71.49%.
This improvement came with lower accuracy and more false-positive
sarcasm predictions, illustrating the precision-recall trade-off.<br><br>

BERT-Tiny achieved 78.81% accuracy but a lower macro F1 of 62.75%,
indicating weaker balanced performance across the four classes.<br><br>

The deployed application runs TF-IDF and the hybrid model locally.
DistilBERT and BERT-Tiny were evaluated separately and are presented
as research comparisons.<br><br>

The context-assisted interface uses the existing TF-IDF model with
additional context concatenated to the input. It is not a separately
trained conversational model.
</div>
""", unsafe_allow_html=True)

st.caption(
    "The hybrid comparison uses the same 3,417-example held-out test "
    "split for its baseline and hybrid. DistilBERT and BERT-Tiny "
    "results are from their separately reported experiments. "
    "Dataset-source and class-imbalance limitations apply."
)

st.divider()
st.caption(
    "Academic research prototype • Four-category text classifier • "
    "RV University"
)
