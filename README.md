
# Milestone 1 – Spam Filtering Email System

This starter kit contains:
- `spam_m1.ipynb` — end-to-end notebook (Logistic, Linear, Perceptron)
- `app_logistic.py` — CLI app (Logistic Regression)
- `app_linear.py` — CLI app (Linear Regression as classifier)
- `utils.py` — shared helpers
- `tests/test_utils.py` — lightweight unit tests (pytest-style)
- `sample_data.csv` — tiny offline dataset
- `presentation_m1_spam_filter.pptx` — 5-slide summary

> Swap in a full dataset (e.g., SMS Spam Collection, Enron Spam) by changing the CSV path.

## Quickstart

### 1) Create & activate environment
```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS/Linux
source .venv/bin/activate
pip install -U pip
pip install scikit-learn pandas joblib pytest python-pptx
```

### 2) Run notebook
Open `spam_m1.ipynb` in Jupyter and update `csv_path` to your dataset.

### 3) Run apps
```bash
python app_logistic.py --csv sample_data.csv --model_out logistic_model.joblib
python app_linear.py   --csv sample_data.csv --model_out linear_model.joblib
```

### 4) Run tests
```bash
pytest -q
```

## Notes on Linear Regression as Classifier
This is included to meet the assignment spec. It regresses on 0/1 targets and uses a 0.5 threshold to classify. In practice, **Logistic Regression** is the preferred baseline for binary classification.

## Suggested Datasets (replace locally)
- SMS Spam Collection (UCI/Kaggle)
- Enron Spam dataset

## NXU-Style References (placeholders)
- [1] Scikit-learn Developers. *scikit-learn: Machine Learning in Python*. Version used: latest stable.
- [2] Salton, G., & McGill, M. *Introduction to Modern Information Retrieval*. (TF-IDF background).
- [3] Dataset source: Provide full citation of the dataset you ultimately use (title, URL, access date).

*Prepared on: 2025-08-19*
