import os
import re
import logging
import argparse
import warnings

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
)

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

# Constants
DATA_PATH = os.path.join("data", "Data.csv")
RESULTS_DIR = "results"
ENCODING = "ISO-8859-1"
TRAIN_CUTOFF = "20130101"   # 80/20 chronological split: train 2000–2012, test 2013–2016
HEADLINE_COLS = [str(i) for i in range(25)]  
NGRAM_RANGE = (2, 2)        # Bigrams shown to work well on this task
MAX_FEATURES = 5000
RANDOM_STATE = 42


# Data Loading & Splitting 
def load_data(path: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Load dataset and split chronologically into train / test.
    Time-based split is critical: we must never train on future news.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Dataset not found at '{path}'.\n"
            "Download from: https://www.kaggle.com/datasets/aaron7sun/stocknews\n"
            "and place Data.csv in the data/ directory."
        )

    df = pd.read_csv(path, encoding=ENCODING)
    logger.info(f"Loaded {len(df)} rows. Columns: {list(df.columns[:5])} ...")

    # Chronological split (no shuffle, preserving temporal order)
    train = df[df["Date"] < TRAIN_CUTOFF].copy()
    test = df[df["Date"] >= TRAIN_CUTOFF].copy()

    logger.info(f"Train: {len(train)} days  |  Test: {len(test)} days")
    logger.info(
        f"Label distribution — Train: {dict(train['Label'].value_counts())} "
        f"| Test: {dict(test['Label'].value_counts())}"
    )
    return train, test


# Preprocessing
def clean_and_combine_headlines(df: pd.DataFrame) -> list[str]:
    """
    For each day, combine the top-25 headlines into one document.
    Steps:
      1. Keep only letters (removes b'...' byte-string artifacts)
      2. Lowercase
      3. Join all 25 headlines for the day into one string
    """
    # Select the 25 headline columns (Top1 to Top25: renamed to "0" to "24")
    news_cols = df.columns[2:27]
    data = df[news_cols].copy()

    # Remove non-alpha characters (handles b'' prefix from byte strings)
    data = data.replace(r"[^a-zA-Z\s]", " ", regex=True)

    combined = []
    for _, row in data.iterrows():
        day_text = " ".join(str(h).lower() for h in row.values)
        combined.append(day_text)

    logger.info(f"Combined headlines for {len(combined)} days")
    return combined


# Feature Engineering 
def build_features(
    train_texts: list[str],
    test_texts: list[str],
    method: str = "bow",
):
    """
    Vectorize the headline documents.
    Fit ONLY on train data; transform both.
    """
    logger.info(f"Building features with: {method.upper()}")

    if method == "tfidf":
        vectorizer = TfidfVectorizer(
            max_features=MAX_FEATURES, ngram_range=NGRAM_RANGE
        )
    else:  # bow
        vectorizer = CountVectorizer(
            max_features=MAX_FEATURES, ngram_range=NGRAM_RANGE
        )

    X_train = vectorizer.fit_transform(train_texts)
    X_test = vectorizer.transform(test_texts)

    logger.info(f"Train features: {X_train.shape}  |  Test features: {X_test.shape}")
    return X_train, X_test, vectorizer


# Model Training & Evaluation 
def evaluate_model(model, X_train, X_test, y_train, y_test, name: str) -> dict:
    """Train a model and print a full evaluation report."""
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)

    roc = None
    if hasattr(model, "predict_proba"):
        y_proba = model.predict_proba(X_test)[:, 1]
        roc = roc_auc_score(y_test, y_proba)

    print(f"\n{'=' * 60}")
    print(f"  {name}")
    print(f"{'=' * 60}")
    print(f"  Accuracy : {acc:.4f}  ({acc*100:.2f}%)")
    if roc:
        print(f"  ROC-AUC  : {roc:.4f}")
    print()
    print(classification_report(y_test, y_pred, target_names=["Market Down", "Market Up"]))

    return {
        "name": name, "model": model, "accuracy": acc,
        "roc_auc": roc, "cm": cm, "y_pred": y_pred,
    }


def run_all_models(
    X_train, X_test, y_train, y_test, method: str, save_plots: bool = True
):
    """Train and compare Random Forest, Gradient Boosting, and Logistic Regression."""
    os.makedirs(RESULTS_DIR, exist_ok=True)

    models = [
        (
            RandomForestClassifier(
                n_estimators=200, criterion="entropy",
                max_features="sqrt", random_state=RANDOM_STATE, n_jobs=-1
            ),
            "Random Forest (n=200, entropy)"
        ),
        (
            GradientBoostingClassifier(
                n_estimators=100, learning_rate=0.1,
                max_depth=3, random_state=RANDOM_STATE
            ),
            "Gradient Boosting (n=100)"
        ),
        (
            LogisticRegression(max_iter=1000, C=1.0, random_state=RANDOM_STATE),
            "Logistic Regression"
        ),
    ]

    results = []
    for model, name in models:
        result = evaluate_model(model, X_train, X_test, y_train, y_test, name)
        results.append(result)

    # Summary
    print(f"\n{'=' * 60}")
    print("  COMPARISON SUMMARY")
    print(f"{'=' * 60}")
    for r in sorted(results, key=lambda x: x["accuracy"], reverse=True):
        roc_str = f"ROC-AUC: {r['roc_auc']:.4f}" if r["roc_auc"] else "ROC-AUC: N/A"
        print(f"  {r['name'][:42]:42s}  Acc: {r['accuracy']:.4f}  {roc_str}")
    print("=" * 60)

    if save_plots:
        best = max(results, key=lambda x: x["accuracy"])
        _plot_confusion_matrix(best["cm"], best["name"])
        _plot_accuracy_comparison(results)
        _plot_label_distribution(y_train, y_test)
        logger.info(f"Plots saved to '{RESULTS_DIR}/'")

    return results


# Plots 
def _plot_confusion_matrix(cm: np.ndarray, model_name: str):
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=["Down", "Up"],
        yticklabels=["Down", "Up"],
        ax=ax,
    )
    ax.set_title(f"Confusion Matrix\n{model_name}", fontsize=12, fontweight="bold")
    ax.set_ylabel("Actual")
    ax.set_xlabel("Predicted")
    plt.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "confusion_matrix.png"), dpi=150)
    plt.show()


def _plot_accuracy_comparison(results: list):
    names = [r["name"].split("(")[0].strip() for r in results]
    accs = [r["accuracy"] for r in results]
    colors = ["#4CAF50" if a == max(accs) else "#90CAF9" for a in accs]

    fig, ax = plt.subplots(figsize=(8, 4))
    bars = ax.barh(names, accs, color=colors, edgecolor="black")
    for bar, acc in zip(bars, accs):
        ax.text(acc + 0.002, bar.get_y() + bar.get_height() / 2,
                f"{acc*100:.1f}%", va="center", fontweight="bold")
    ax.set_xlim(0, 1.0)
    ax.set_xlabel("Test Accuracy")
    ax.set_title("Model Comparison — News→Stock Prediction", fontsize=13, fontweight="bold")
    ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "model_comparison.png"), dpi=150)
    plt.show()


def _plot_label_distribution(y_train: pd.Series, y_test: pd.Series):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, (y, split) in zip(axes, [(y_train, "Train"), (y_test, "Test")]):
        counts = y.value_counts().sort_index()
        ax.bar(["Market Down (0)", "Market Up (1)"], counts.values,
               color=["#F44336", "#4CAF50"], edgecolor="black")
        for i, v in enumerate(counts.values):
            ax.text(i, v + 0.5, str(v), ha="center", fontweight="bold")
        ax.set_title(f"{split} Label Distribution")
        ax.set_ylabel("Days")
        ax.grid(axis="y", alpha=0.3)
    fig.suptitle("Market Movement Distribution", fontsize=13, fontweight="bold")
    plt.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "label_distribution.png"), dpi=150)
    plt.show()


# CLI 
def main():
    parser = argparse.ArgumentParser(
        description="Predict stock market movement from news headlines"
    )
    parser.add_argument(
        "--method", choices=["bow", "tfidf"], default="bow",
        help="Feature extraction method (default: bow)"
    )
    parser.add_argument("--no-plots", action="store_true", help="Skip saving plots")
    args = parser.parse_args()

    logger.info(f"Starting News→Stock Sentiment Analysis  [method={args.method}]")

    train, test = load_data(DATA_PATH)

    train_texts = clean_and_combine_headlines(train)
    test_texts = clean_and_combine_headlines(test)

    X_train, X_test, vectorizer = build_features(train_texts, test_texts, method=args.method)
    y_train = train["Label"]
    y_test = test["Label"]

    run_all_models(X_train, X_test, y_train, y_test, method=args.method,
                   save_plots=not args.no_plots)

    logger.info("Done.")


if __name__ == "__main__":
    main()
