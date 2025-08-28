
import re
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

def basic_clean(text: str) -> str:
    """Lowercase, strip URLs, punctuation/numbers-only tokens, and extra spaces."""
    if not isinstance(text, str):
        return ""
    t = text.lower()
    t = re.sub(r"http\S+|www\.\S+", " ", t)
    t = re.sub(r"[^a-z\s]", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t

def load_dataset(csv_path: str) -> pd.DataFrame:
    """Load a CSV with columns: label,text (label in {ham,spam})."""
    df = pd.read_csv(csv_path)
    assert set(df.columns) >= {"label", "text"}, "CSV must have 'label' and 'text' columns."
    df = df.dropna(subset=["label", "text"]).copy()
    df["label"] = df["label"].str.lower().str.strip()
    df = df[df["label"].isin(["ham", "spam"])]
    return df

def vectorize_texts(train_texts, val_texts, max_features=10000):
    vec = TfidfVectorizer(
        preprocessor=basic_clean,
        ngram_range=(1,2),
        max_features=max_features,
        min_df=1
    )
    X_train = vec.fit_transform(train_texts)
    X_val = vec.transform(val_texts)
    return vec, X_train, X_val

def train_val_split(df, test_size=0.2, random_state=42):
    y = (df["label"] == "spam").astype(int).values
    X_train_texts, X_val_texts, y_train, y_val = train_test_split(
        df["text"].values, y, test_size=test_size, random_state=random_state, stratify=y
    )
    return X_train_texts, X_val_texts, y_train, y_val

def evaluate_binary(y_true, y_pred):
    acc = accuracy_score(y_true, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="binary", zero_division=0)
    return {"accuracy": acc, "precision": precision, "recall": recall, "f1": f1}
