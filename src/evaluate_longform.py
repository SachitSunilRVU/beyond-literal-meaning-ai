"""Evaluate the trained baseline on the small, human-authored long-form challenge set.
This is an illustrative challenge set, not a statistically representative benchmark.
"""
from pathlib import Path
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, classification_report
from predict import load_model, predict
ROOT=Path(__file__).resolve().parents[1]
INPUT=ROOT/"data"/"longform_challenge.csv"
OUT=ROOT/"reports"/"longform_challenge_results.csv"

def main():
    model=load_model()
    if model is None: raise SystemExit("Train baseline first")
    df=pd.read_csv(INPUT)
    rows=[]
    for _,r in df.iterrows():
        p=predict(model,r.text)
        rows.append({"text":r.text,"true_label":r.label,"prediction":p["label"],"confidence":p["confidence"],"correct":p["label"]==r.label,"chunks":p["chunks"]})
    out=pd.DataFrame(rows); out.to_csv(OUT,index=False)
    print("Curated long-form challenge (small, not representative)")
    print("Accuracy:",accuracy_score(out.true_label,out.prediction))
    print("Macro F1:",f1_score(out.true_label,out.prediction,average="macro",zero_division=0))
    print(classification_report(out.true_label,out.prediction,zero_division=0))
    print("Saved:",OUT)
if __name__=="__main__": main()
