import argparse
import os

import numpy as np
import pandas as pd
from joblib import dump
from sklearn.model_selection import StratifiedKFold, train_test_split, cross_val_predict
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    roc_auc_score,
    roc_curve,
)

def load_data(path: str) -> tuple[pd.DataFrame, pd.Series]:
    df = pd.read_csv(path)
    if "class" not in df.columns:
        raise ValueError("Expected a target column named 'class' (0 = not spam, 1 = spam).")
    X = df.drop(columns=["class"])
    y = df["class"]
    return X, y

def evaluate_holdout(X, y, test_size=0.2, random_state=42):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    model = GaussianNB()
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    acc = accuracy_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_proba)

    print("=== Holdout evaluation (train/test split) ===")
    print(f"Accuracy: {acc:.4f}")
    print(f"ROC AUC : {auc:.4f}")
    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, digits=4))

    fpr, tpr, thresh = roc_curve(y_test, y_proba)
    roc_df = pd.DataFrame({"fpr": fpr, "tpr": tpr, "threshold": thresh})
    return model, roc_df

def evaluate_cross_validation(X, y, folds=5, random_state=42):
    # Cross-validated predicted probabilities for ROC/AUC (out-of-fold predictions)
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=random_state)
    model = GaussianNB()

    y_pred_cv = cross_val_predict(model, X, y, cv=cv, method="predict")
    y_proba_cv = cross_val_predict(model, X, y, cv=cv, method="predict_proba")[:, 1]

    acc = accuracy_score(y, y_pred_cv)
    auc = roc_auc_score(y, y_proba_cv)

    print(f"=== {folds}-Fold Cross-Validation (out-of-fold) ===")
    print(f"CV Accuracy: {acc:.4f}")
    print(f"CV ROC AUC : {auc:.4f}")
    print("\nCV Confusion Matrix:")
    print(confusion_matrix(y, y_pred_cv))

    fpr, tpr, thresh = roc_curve(y, y_proba_cv)
    roc_df = pd.DataFrame({"fpr": fpr, "tpr": tpr, "threshold": thresh})
    return roc_df

def main():
    parser = argparse.ArgumentParser(description="Gaussian Naive Bayes on Spambase-like CSV data.")
    parser.add_argument("--data", default="spambase_csv.csv", help="Path to CSV with features + 'class' label.")
    parser.add_argument("--test-size", type=float, default=0.2, help="Holdout test size fraction.")
    parser.add_argument("--folds", type=int, default=5, help="Number of CV folds.")
    parser.add_argument("--save-model", action="store_true", help="Save trained model to disk (trained on full data).")
    parser.add_argument("--model-out", default="models/gnb_spambase.joblib", help="Where to save the model.")
    args = parser.parse_args()

    X, y = load_data(args.data)

    # 1) Holdout evaluation
    model, roc_holdout = evaluate_holdout(X, y, test_size=args.test_size)

    # Save ROC curve points for plotting elsewhere if desired
    os.makedirs("reports", exist_ok=True)
    roc_holdout.to_csv("reports/roc_holdout_points.csv", index=False)
    print("\nSaved holdout ROC points to reports/roc_holdout_points.csv")

    # 2) Cross-validation evaluation
    roc_cv = evaluate_cross_validation(X, y, folds=args.folds)
    roc_cv.to_csv("reports/roc_cv_points.csv", index=False)
    print("Saved CV ROC points to reports/roc_cv_points.csv")

    # 3) Optionally train on full data and save model
    if args.save_model:
        full_model = GaussianNB()
        full_model.fit(X, y)
        os.makedirs(os.path.dirname(args.model_out), exist_ok=True)
        dump(full_model, args.model_out)
        print(f"\nSaved model to {args.model_out}")

if __name__ == "__main__":
    main()
