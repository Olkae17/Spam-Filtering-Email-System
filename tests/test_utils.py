
import os
import numpy as np
from utils import basic_clean, load_dataset, train_val_split, vectorize_texts, evaluate_binary

def test_basic_clean():
    s = "WIN $$$ now at https://bad.link!!!"
    out = basic_clean(s)
    assert "https" not in out
    assert out.islower()
    assert "$" not in out

def test_load_and_split():
    csv_path = os.getenv("CSV_PATH", "/mnt/data/spam_filter_m1/sample_data.csv")
    df = load_dataset(csv_path)
    assert set(df["label"].unique()).issubset({"ham","spam"})
    Xtr, Xval, ytr, yval = train_val_split(df, test_size=0.5, random_state=42)
    assert len(Xtr) + len(Xval) == len(df)

def test_vectorize_and_metrics():
    csv_path = os.getenv("CSV_PATH", "/mnt/data/spam_filter_m1/sample_data.csv")
    df = load_dataset(csv_path)
    Xtr, Xval, ytr, yval = train_val_split(df, test_size=0.5, random_state=42)
    vec, Xtr_m, Xval_m = vectorize_texts(Xtr, Xval, max_features=1000)
    assert Xtr_m.shape[0] == len(Xtr)
    assert Xval_m.shape[0] == len(Xval)
    # dummy prediction to test metrics function
    y_pred = np.zeros_like(yval)
    m = evaluate_binary(yval, y_pred)
    assert set(["accuracy","precision","recall","f1"]).issubset(set(m.keys()))
