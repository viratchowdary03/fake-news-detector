"""
train_compare_models.py
========================
Run this once, from the project root, to train the model and generate
everything the app needs in model/:

    model/vectorizer.jb        fitted TF-IDF vectorizer
    model/lr_model.jb          fitted Logistic Regression (the model app.py uses)
    model/model_metrics.json   confusion matrix + comparison table shown in the
                               interface's "Model Insights" panel

It follows the same cleaning / split / TF-IDF steps as the notebook, so the
numbers line up with the model app.py actually loads (Logistic Regression;
here with max_iter=1000 to be safe about convergence). It then trains three
familiar baselines alongside it purely for comparison: Decision Tree,
Random Forest and Gradient Boosting (these can take a while).

Dataset: download the "Fake and Real News Dataset" from Kaggle and put
Fake.csv and True.csv in the data/ folder (see data/README.md).

Usage:
    python train_compare_models.py
    python train_compare_models.py --fake path/to/Fake.csv --true path/to/True.csv
"""

import argparse
import json
import os
import re
import string
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier


def clean_text(text: str) -> str:
    """Identical to the notebook's and app.py's clean_text — keep all three in sync."""
    text = text.lower()
    text = re.sub(r"\[.*?\]", "", text)
    text = re.sub(r"https?://\S+|www\.\S+", "", text)
    text = re.sub(r"<.*?>+", "", text)
    text = re.sub("[%s]" % re.escape(string.punctuation), "", text)
    text = re.sub(r"\n", "", text)
    text = re.sub(r"\w*\d\w*", "", text)
    return text


def evaluate(name, clf, xv_train, ytrain, xv_test, ytest):
    clf.fit(xv_train, ytrain)
    pred = clf.predict(xv_test)
    return clf, {
        "name": name,
        "accuracy": round(accuracy_score(ytest, pred), 4),
        "precision": round(precision_score(ytest, pred), 4),
        "recall": round(recall_score(ytest, pred), 4),
        "f1": round(f1_score(ytest, pred), 4),
    }, pred


def main():
    parser = argparse.ArgumentParser()
    root = Path(__file__).resolve().parent
    parser.add_argument("--fake", default=str(root / "data" / "Fake.csv"), help="Path to Fake.csv (default: data/Fake.csv)")
    parser.add_argument("--true", default=str(root / "data" / "True.csv"), help="Path to True.csv (default: data/True.csv)")
    parser.add_argument("--out-dir", default=str(root / "model"), help="Where to write output files (default: model/)")
    args = parser.parse_args()

    for path in (args.fake, args.true):
        if not os.path.exists(path):
            parser.error(
                f"{path} not found. Download the 'Fake and Real News Dataset' "
                "from Kaggle and put Fake.csv and True.csv in the data/ folder."
            )

    print(f"Loading {args.fake} and {args.true} ...")
    fake = pd.read_csv(args.fake)
    true = pd.read_csv(args.true)
    fake["class"] = 0
    true["class"] = 1

    data = pd.concat([fake, true], axis=0)
    data = data.drop(columns=[c for c in ["title", "subject", "date"] if c in data.columns])
    data.reset_index(drop=True, inplace=True)

    print("Cleaning text ...")
    data["text"] = data["text"].apply(clean_text)

    x = data["text"]
    y = data["class"]
    xtrain, xtest, ytrain, ytest = train_test_split(x, y, test_size=0.25, random_state=42)

    vectorizer = TfidfVectorizer()
    xv_train = vectorizer.fit_transform(xtrain)
    xv_test = vectorizer.transform(xtest)

    candidates = [
        ("Logistic Regression", LogisticRegression(max_iter=1000)),
        ("Decision Tree", DecisionTreeClassifier(random_state=42)),
        ("Random Forest", RandomForestClassifier(random_state=42, n_estimators=200)),
        ("Gradient Boosting", GradientBoostingClassifier(random_state=42)),
    ]

    comparison = []
    lr_model = None
    lr_pred = None

    for name, clf in candidates:
        print(f"Training {name} ...")
        fitted, metrics, pred = evaluate(name, clf, xv_train, ytrain, xv_test, ytest)
        comparison.append(metrics)
        if name == "Logistic Regression":
            lr_model = fitted
            lr_pred = pred

    # Confusion matrix for the deployed model (Logistic Regression), laid
    # out as [[TN, FP], [FN, TP]] with 0 = fake, 1 = real, matching the
    # notebook's class labels.
    cm = confusion_matrix(ytest, lr_pred, labels=[0, 1]).tolist()

    metrics_payload = {
        "primaryModel": "Logistic Regression",
        "testSetSize": int(len(ytest)),
        "confusionMatrix": {
            "labels": ["Fake", "Real"],
            "matrix": cm,  # matrix[i][j] = actual i, predicted j
        },
        "comparison": sorted(comparison, key=lambda m: m["accuracy"], reverse=True),
    }

    os.makedirs(args.out_dir, exist_ok=True)

    out = Path(args.out_dir)
    joblib.dump(vectorizer, out / "vectorizer.jb")
    joblib.dump(lr_model, out / "lr_model.jb")
    with open(out / "model_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)

    print(f"\nDone. Wrote vectorizer.jb, lr_model.jb and model_metrics.json to {out}")
    for name in ("vectorizer.jb", "lr_model.jb"):
        print(f"  {name}: {(out / name).stat().st_size / 1e6:.1f} MB (GitHub rejects files over 100 MB)")
    print(json.dumps(metrics_payload, indent=2))


if __name__ == "__main__":
    main()
