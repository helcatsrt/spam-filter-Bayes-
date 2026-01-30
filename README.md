# Gaussian Naive Bayes Spam Filter (Spambase)

This project trains a **Gaussian Naive Bayes** model for spam detection using the Spambase dataset.

## What's included
- `gnb_model.py` — train + evaluate (train/test), **cross-validation**, **ROC/AUC**, and **save model**
- `gnb_predict.py` — load a saved model and predict on new rows
- `GaussianNB_Spambase.ipynb` — Jupyter notebook version
- `requirements.txt` — dependencies
- `.gitignore` — ignores common Python artifacts + optional dataset

> Dataset file `spambase_csv.csv` is **not included** in this zip. Place it in the repo root.

## Quick start

```bash
pip install -r requirements.txt
python gnb_model.py --data spambase_csv.csv
```

## Save a model (default output: `models/gnb_spambase.joblib`)
```bash
python gnb_model.py --data spambase_csv.csv --save-model
```

## Predict using the saved model
```bash
python gnb_predict.py --model models/gnb_spambase.joblib --data spambase_csv.csv --n 5
```

## Notes
- Target column must be named `class` (0 = not spam, 1 = spam).
- Features are treated as continuous and modeled with class-conditional Gaussians.
