"""Optional DistilBERT fine-tuning experiment. Run in Colab with GPU recommended.
Uses original source splits where available to avoid selecting checkpoints on the test set.
"""
from pathlib import Path
import json
import pandas as pd
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, classification_report
from datasets import Dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification, TrainingArguments, Trainer
ROOT=Path(__file__).resolve().parents[1]
CSV=ROOT/"data"/"mapped_training_data.csv"
OUT=ROOT/"models"/"distilbert_4class"
MODEL_NAME="distilbert-base-uncased"
SEED=42

def main():
    if not CSV.exists(): raise SystemExit("Run src/build_dataset.py first")
    df=pd.read_csv(CSV).dropna(subset=["text","label"])
    labels=sorted(df.label.unique().tolist()); label2id={l:i for i,l in enumerate(labels)}; id2label={i:l for l,i in label2id.items()}
    train=df[df.source_split.astype(str).str.lower().eq("train")].copy()
    val=df[df.source_split.astype(str).str.lower().eq("validation")].copy()
    test=df[df.source_split.astype(str).str.lower().eq("test")].copy()
    if train.empty or val.empty or test.empty:
        from sklearn.model_selection import train_test_split
        train, remainder=train_test_split(df,test_size=.2,random_state=SEED,stratify=df.label)
        val, test=train_test_split(remainder,test_size=.5,random_state=SEED,stratify=remainder.label)
        split_note="stratified random fallback"
    else:
        split_note="original source train/validation/test"
    train=train[train.label.isin(label2id)].copy(); val=val[val.label.isin(label2id)].copy(); test=test[test.label.isin(label2id)].copy()
    def make_ds(frame):
        ds=Dataset.from_pandas(frame[["text","label"]].reset_index(drop=True))
        ds=ds.map(lambda x:{"labels":label2id[x["label"]]}, remove_columns=["label"])
        return ds
    train_ds=make_ds(train); val_ds=make_ds(val); test_ds=make_ds(test)
    tokenizer=AutoTokenizer.from_pretrained(MODEL_NAME)
    def tokenize(batch): return tokenizer(batch["text"],truncation=True,max_length=256)
    train_ds=train_ds.map(tokenize,batched=True); val_ds=val_ds.map(tokenize,batched=True); test_ds=test_ds.map(tokenize,batched=True)
    model=AutoModelForSequenceClassification.from_pretrained(MODEL_NAME,num_labels=len(labels),id2label=id2label,label2id=label2id)
    def metrics(p):
        pred=np.argmax(p.predictions,axis=1)
        return {"accuracy":accuracy_score(p.label_ids,pred),"macro_f1":f1_score(p.label_ids,pred,average="macro",zero_division=0)}
    args=TrainingArguments(output_dir=str(OUT/"checkpoints"),eval_strategy="epoch",save_strategy="epoch",learning_rate=2e-5,per_device_train_batch_size=16,per_device_eval_batch_size=32,num_train_epochs=3,weight_decay=.01,load_best_model_at_end=True,metric_for_best_model="macro_f1",logging_steps=100,report_to="none",seed=SEED)
    trainer=Trainer(model=model,args=args,train_dataset=train_ds,eval_dataset=val_ds,processing_class=tokenizer,compute_metrics=metrics)
    trainer.train(); test_result=trainer.evaluate(test_ds); test_pred=trainer.predict(test_ds)
    trainer.save_model(OUT); tokenizer.save_pretrained(OUT)
    pred=np.argmax(test_pred.predictions,axis=1)
    report=classification_report(test_pred.label_ids,pred,output_dict=True,zero_division=0)
    result={"labels":labels,"split_note":split_note,"train_rows":len(train),"validation_rows":len(val),"test_rows":len(test),"test_metrics":test_result,"test_classification_report":report}
    (ROOT/"reports"/"transformer_metrics.json").write_text(json.dumps(result,indent=2,default=float),encoding="utf-8")
    print("Labels:",labels); print("Split:",split_note); print("Test:",test_result); print(classification_report(test_pred.label_ids,pred,zero_division=0))
if __name__=="__main__": main()
