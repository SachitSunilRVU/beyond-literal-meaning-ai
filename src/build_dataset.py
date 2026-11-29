"""Build a four-class dataset from public Hugging Face datasets.

The mapping is intentionally transparent and noisy: this is a project mapping,
not an official equivalence between the original dataset labels and our classes.
"""
from pathlib import Path
import pandas as pd
from datasets import load_dataset

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
DATA.mkdir(exist_ok=True)

LABELS = ["SAD / DISTRESSED", "AMUSED / LAUGHING", "SARCASTIC / IRONIC", "NEUTRAL"]
SAD = {"sadness", "grief", "disappointment", "remorse", "fear", "nervousness"}
AMUSED = {"amusement", "joy", "excitement"}


def map_goemotions(label_names):
    names = set(label_names)
    hits = int(bool(names & SAD)) + int(bool(names & AMUSED)) + int("neutral" in names)
    if hits != 1:
        return None  # discard ambiguous and unmapped examples
    if names & SAD:
        return LABELS[0]
    if names & AMUSED:
        return LABELS[1]
    if "neutral" in names:
        return LABELS[3]
    return None



def load_goemotions():
    print("Loading GoEmotions (simplified)...")
    ds = load_dataset("go_emotions", "simplified")
    names = ds["train"].features["labels"].feature.names
    out = []
    for split_name, split in ds.items():
        for row in split:
            label_names = [names[i] for i in row["labels"]]
            label = map_goemotions(label_names)
            if label:
                out.append({"text": row["text"], "label": label, "source": "GoEmotions", "source_split": split_name, "text_type": "short_or_social", "is_public_source": True})
    return pd.DataFrame(out)



def load_irony():
    print("Loading TweetEval irony...")
    ds = load_dataset("cardiffnlp/tweet_eval", "irony")
    out = []
    for split_name, split in ds.items():
        for row in split:
            label = LABELS[2] if int(row["label"]) == 1 else LABELS[3]
            out.append({"text": row["text"], "label": label, "source": "TweetEval-Irony", "source_split": split_name, "text_type": "short_or_social", "is_public_source": True})
    return pd.DataFrame(out)



def clean_and_save():
    df = pd.concat([load_goemotions(), load_irony()], ignore_index=True)
    df["text"] = df["text"].astype(str).str.strip()
    df = df[df["text"].str.len() >= 3]
    df = df.drop_duplicates(subset=["text"])
    df = df[df["label"].isin(LABELS)]
    path = DATA / "mapped_training_data.csv"
    df.to_csv(path, index=False)
    print(f"Saved {len(df):,} rows to {path}")
    print("Class distribution:\n", df.label.value_counts())
    print("Source distribution:\n", pd.crosstab(df.source, df.label))
    print("Length distribution:\n", pd.cut(df.text.str.len(), [0,40,120,300,1000,10000], labels=["very_short","short","medium","long","very_long"], include_lowest=True).value_counts())
    return df

if __name__ == "__main__":
    clean_and_save()
