
import streamlit as st
import pandas as pd
from src.predict import load_model, predict
from src.context_model import predict_with_context
from pathlib import Path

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


# -------------------- MODEL --------------------

model = load_model()
real_model = Path("models/tfidf_logreg.joblib").exists()

if model is None:
    st.error("No model artifact found. Check the models folder.")
elif not real_model:
    st.warning("DEMO MODEL: This is a curated demonstration model, not the research model.")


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

    st.markdown("### Deployed model")
    st.write("TF-IDF + Logistic Regression" if real_model else "Curated demo model")
    st.caption("DistilBERT was evaluated separately as the advanced research model.")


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


if st.button("Analyse meaning", type="primary", use_container_width=True):

    if not text.strip():
        st.error("Enter text first.")

    elif model is None:
        st.error("Model unavailable.")

    else:
        result = (
            predict(model, text)
            if mode == "Text-only"
            else predict_with_context(model, text, context, situation)
        )

        baseline = (
            predict(model, text)
            if mode == "Context-assisted" and compare
            else None
        )

        st.subheader("Prediction")
        st.metric(result["label"], f"Score: {result['confidence']:.1%}")

        st.caption(
            f"Processed into {result['chunks']} chunk(s). "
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

        if result["chunks"] > 1:
            st.subheader("Chunk-level predictions")
            st.write(result["chunk_predictions"])

        st.info(
            "The model may misread slang, culture-specific references, "
            "mixed emotions, long paragraphs or sarcasm. "
            "Do not use it to judge a person's mental state."
        )


# -------------------- RESEARCH RESULTS --------------------

st.divider()
st.header("📊 Research & Model Evaluation")

st.markdown("""
The project compares a traditional machine-learning classifier
against a fine-tuned transformer model using a four-category
emotion and sarcasm classification task.
""")

m1, m2 = st.columns(2)

with m1:
    st.markdown("### TF-IDF + Logistic Regression")
    st.metric("Test Accuracy", "78.67%")
    st.metric("Macro F1", "71.98%")
    st.metric("Weighted F1", "79.14%")

with m2:
    st.markdown("### DistilBERT")
    st.metric("Test Accuracy", "81.62%", "+2.96 percentage points")
    st.metric("Macro F1", "75.71%", "+3.73 percentage points")
    st.metric("Weighted F1", "81.87%")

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

comparison = pd.DataFrame({
    "Model": [
        "TF-IDF + Logistic Regression",
        "DistilBERT"
    ],
    "Accuracy": [78.67, 81.62],
    "Macro F1": [71.98, 75.71],
    "Weighted F1": [79.14, 81.87]
})

st.markdown("### Model comparison")
st.bar_chart(
    comparison.set_index("Model")[["Accuracy", "Macro F1", "Weighted F1"]]
)

st.markdown("""
<div class='research'>
<b>Research interpretation</b><br><br>
DistilBERT achieved higher test accuracy and macro F1 than
the TF-IDF baseline. However, SARCASTIC / IRONIC remained
the most challenging category, with an F1-score of 57.44%.<br><br>
The deployed interactive application uses TF-IDF + Logistic
Regression. DistilBERT was trained and evaluated separately.
The context-assisted interface concatenates available context
with the input; it is not a separately trained conversational model.
</div>
""", unsafe_allow_html=True)

st.caption(
    "Evaluation: 3,417 held-out test samples. "
    "Results are based on mapped GoEmotions and TweetEval-Irony data. "
    "Dataset-source and class-imbalance limitations apply."
)

st.divider()
st.caption(
    "Academic research prototype • Four-category text classifier • "
    "RV University"
)
