import streamlit as st
import pandas as pd
from src.predict import load_model, predict
from src.context_model import predict_with_context
from pathlib import Path
import json

st.set_page_config(page_title="Beyond Literal Meaning AI",page_icon="🧠",layout="wide")
st.markdown("""<style>.stApp{background:radial-gradient(circle at 15% 0%,#1c2943 0,#0b1020 38%,#0b1020 100%);color:#f2f5fa}.block-container{max-width:1180px;padding-top:1.6rem}.hero{padding:1.6rem;border:1px solid #33425d;border-radius:22px;background:linear-gradient(120deg,#18243b,#273956)}.hero p{color:#c7d3e4;font-size:1.05rem}</style><div class='hero'><h1>🧠 Beyond Literal Meaning AI</h1><p>Emotion, sarcasm, irony and implied meaning — beyond the words themselves.</p></div>""",unsafe_allow_html=True)
model=load_model()
real_model=Path("models/tfidf_logreg.joblib").exists()
if model is None: st.error("No model artifact found. Run the training instructions in README.")
elif not real_model: st.warning("DEMO MODEL: trained on a small curated demonstration set. It proves the interface works but is not research-grade and must not be presented as final experimental results.")
with st.sidebar:
 st.markdown("### Categories")
 st.write("😔 SAD / DISTRESSED")
 st.write("😂 AMUSED / LAUGHING")
 st.write("🙃 SARCASTIC / IRONIC")
 st.write("🟦 NEUTRAL")
 st.caption("Predictions are model estimates, not objective emotional assessments.")
 st.markdown("### Model status")
 st.write("Public-data model" if real_model else "Curated demo model")
examples={"Sarcasm":"Oh fantastic, another group project where I get to do everything while everyone else disappears. Truly the teamwork experience of a lifetime 🙃","Amused":"I just watched him confidently wave back at someone who wasn't waving at him and then pretend he was stretching 😭😂","Distressed":"I have been trying to keep everything together for weeks. Every time I think one problem is finally solved, something else goes wrong and I feel exhausted.","Neutral":"The review meeting has been moved to Wednesday at 11:30 AM. Please upload the revised document before the meeting."}
with st.expander("Try a sample"):
 sample=st.selectbox("Example",list(examples))
 if st.button("Load example"): st.session_state["input_text"]=examples[sample]
mode=st.radio("Mode",["Text-only","Context-assisted"],horizontal=True)
text=st.text_area("Text to analyse",key="input_text",height=220,placeholder="Paste a sentence, paragraph, emoji-rich message or statement…")
context=situation=""; compare=False
if mode=="Context-assisted":
 c1,c2=st.columns(2)
 with c1: context=st.text_area("Previous conversation",height=140)
 with c2: situation=st.text_area("Situation / background",height=140)
 compare=st.checkbox("Compare text-only and context-assisted predictions",True)
if st.button("Analyse meaning",type="primary",use_container_width=True):
 if not text.strip(): st.error("Enter text first.")
 elif model is None: st.error("Model unavailable.")
 else:
  result=predict(model,text) if mode=="Text-only" else predict_with_context(model,text,context,situation)
  baseline=predict(model,text) if mode=="Context-assisted" and compare else None
  st.subheader("Prediction")
  st.metric(result["label"],f"Score: {result['confidence']:.1%}")
  st.caption(f"Processed into {result['chunks']} chunk(s). Scores are not calibrated certainty.")
  if baseline:
   x,y=st.columns(2)
   with x: st.metric("Text-only",baseline["label"],f"{baseline['confidence']:.1%}")
   with y: st.metric("With context",result["label"],f"{result['confidence']:.1%}")
   st.write("Prediction changed after context was added." if baseline["label"]!=result["label"] else "Prediction remained the same after context was added.")
  scores=pd.DataFrame({"Category":list(result["probabilities"]),"Score":list(result["probabilities"].values())}).set_index("Category")
  st.subheader("Category score distribution"); st.bar_chart(scores)
  if result["chunks"]>1: st.subheader("Chunk-level predictions"); st.write(result["chunk_predictions"])
  st.info("The model may misread slang, culture-specific references, mixed emotions, long paragraphs or sarcasm. Do not use it to judge a person's mental state.")
st.divider(); st.caption("Academic research prototype • Four-category text classifier")
