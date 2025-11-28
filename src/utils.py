import re
import pandas as pd

def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-z0-9\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def load_dataset(path):
    df = pd.read_csv(path, encoding="latin1")
    df = df.iloc[:, :2]
    df.columns = ["label", "text"]
    df["text"] = df["text"].astype(str).apply(clean_text)
    df["label"] = df["label"].map({"ham": 0, "spam": 1})
    return df
