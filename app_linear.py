
import argparse
import joblib
import numpy as np
from sklearn.linear_model import LinearRegression
from utils import load_dataset, train_val_split, vectorize_texts, evaluate_binary

def main(args):
    df = load_dataset(args.csv)
    X_train_texts, X_val_texts, y_train, y_val = train_val_split(df, test_size=args.test_size, random_state=42)
    vec, X_train, X_val = vectorize_texts(X_train_texts, X_val_texts, max_features=args.max_features)

    # Train Linear Regression on binary targets (0/1)
    reg = LinearRegression()
    reg.fit(X_train, y_train)

    # Predict continuous scores then threshold at 0.5
    y_scores = reg.predict(X_val)
    y_pred = (y_scores >= 0.5).astype(int)
    metrics = evaluate_binary(y_val, y_pred)

    if args.model_out:
        joblib.dump({"vectorizer": vec, "model": reg}, args.model_out)

    print("Linear Regression (threshold=0.5) metrics:", metrics)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Spam Classifier - Linear Regression as Classifier")
    parser.add_argument("--csv", type=str, required=True, help="Path to dataset CSV with columns: label,text")
    parser.add_argument("--model_out", type=str, default="", help="Optional path to save trained model via joblib")
    parser.add_argument("--test_size", type=float, default=0.2, help="Validation split size")
    parser.add_argument("--max_features", type=int, default=10000, help="TF-IDF max features")
    args = parser.parse_args()
    main(args)
