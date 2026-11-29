from pathlib import Path
import joblib, numpy as np
MODEL_PATH=Path(__file__).resolve().parents[1]/"models"/"tfidf_logreg.joblib"
DEMO_MODEL_PATH=Path(__file__).resolve().parents[1]/"models"/"demo_model.joblib"

def load_model(prefer_demo=True):
    if MODEL_PATH.exists(): return joblib.load(MODEL_PATH)
    if prefer_demo and DEMO_MODEL_PATH.exists(): return joblib.load(DEMO_MODEL_PATH)
    return None

def split_chunks(text, max_chars=850):
    text=(text or "").strip()
    if not text: return []
    import re
    parts=re.split(r"(?<=[.!?])\s+|\n+",text)
    chunks=[]; current=""
    for part in parts:
        part=part.strip()
        if not part: continue
        if len(part)>max_chars:
            if current: chunks.append(current); current=""
            chunks.extend(part[i:i+max_chars] for i in range(0,len(part),max_chars))
            continue
        candidate=(current+" "+part).strip()
        if current and len(candidate)>max_chars: chunks.append(current); current=part
        else: current=candidate
    if current: chunks.append(current)
    return chunks or [text]

def predict(model,text):
    chunks=split_chunks(text)
    if not chunks: raise ValueError("Text is empty")
    vectors=model.predict_proba(chunks)
    avg=np.mean(vectors,axis=0)
    classes=list(model.classes_); idx=int(np.argmax(avg))
    return {"label":classes[idx],"confidence":float(avg[idx]),"probabilities":{classes[i]:float(avg[i]) for i in range(len(classes))},"chunks":len(chunks),"chunk_predictions":[classes[int(np.argmax(p))] for p in vectors]}
