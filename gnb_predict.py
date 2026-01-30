import argparse
import pandas as pd
from joblib import load

def main():
    parser = argparse.ArgumentParser(description="Predict with a saved GaussianNB model.")
    parser.add_argument("--model", default="models/gnb_spambase.joblib", help="Path to saved .joblib model.")
    parser.add_argument("--data", default="spambase_csv.csv", help="CSV to predict on (may include 'class').")
    parser.add_argument("--n", type=int, default=10, help="Show first N predictions.")
    args = parser.parse_args()

    model = load(args.model)
    df = pd.read_csv(args.data)
    if "class" in df.columns:
        X = df.drop(columns=["class"])
    else:
        X = df

    proba_spam = model.predict_proba(X)[:, 1]
    pred = (proba_spam >= 0.5).astype(int)

    out = df.head(args.n).copy()
    out["pred_class"] = pred[: args.n]
    out["pred_spam_probability"] = proba_spam[: args.n]
    print(out[["pred_class", "pred_spam_probability"]].to_string(index=False))

if __name__ == "__main__":
    main()
