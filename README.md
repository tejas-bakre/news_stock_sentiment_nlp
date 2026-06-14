# News Headline Sentiment → Stock Market Prediction

An NLP project that predicts whether the **Dow Jones Industrial Average** will go **UP** or **DOWN** on a given trading day, based on the top-25 news headlines published that day.

This project uses a **chronological train/test split** (no data leakage from the future) and compares three ML classifiers.

## Results

| Model | Accuracy | Notes |
|-------|----------|-------|
| Random Forest (n=200) | ~52% | Slightly above chance |
| Gradient Boosting | ~47–53% | Varies with data split |
| Logistic Regression | ~47–53% | Linear baseline |

> **Note:** Stock market prediction from news headlines is a genuinely hard problem. ~50% accuracy is near-chance, which reflects how difficult it is to predict markets from headlines alone. This is consistent with published research. The project demonstrates the NLP pipeline — don't be surprised by modest accuracy.

## Project Structure

```
news_stock_sentiment_nlp/
├── news_stock_predictor.py  # Main training & evaluation script
├── requirements.txt
├── data/
│   └── Data.csv             # Kaggle stock news dataset (~7.3MB)
└── results/                 # Auto-generated after running
    ├── confusion_matrix.png
    ├── model_comparison.png
    └── label_distribution.png
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate    # macOS / Linux
pip install -r requirements.txt
```

## Usage

```bash
# Default: Bigram Bag-of-Words
python news_stock_predictor.py

# Use TF-IDF instead
python news_stock_predictor.py --method tfidf

# Skip saving plots
python news_stock_predictor.py --no-plots
```

## How It Works

1. **Chronological Split** — Training data: before Jan 1 2015. Test data: Jan 2015 onward. This is crucial to avoid look-ahead bias.
2. **Headline Combination** — The 25 daily headlines are concatenated into one document per day.
3. **Feature Extraction** — Bigram Bag-of-Words or TF-IDF (5,000 features). Bigrams capture two-word phrases like "interest rate" or "oil price".
4. **Models Compared:**
   - **Random Forest** — Ensemble of 200 decision trees, entropy criterion
   - **Gradient Boosting** — Boosted trees with learning rate 0.1
   - **Logistic Regression** — Baseline linear model
5. **Evaluation** — Accuracy, ROC-AUC, classification report, confusion matrix, and model comparison chart.

## Dataset

**Daily News for Stock Market Prediction** by Aaron7Sun  
- 8 years of DJIA data (2008–2016) with top-25 Reddit WorldNews headlines per day  
- Labels: `0` = DJIA closed equal/lower, `1` = DJIA closed higher  
- Source: [Kaggle Dataset](https://www.kaggle.com/datasets/aaron7sun/stocknews)

## Disclaimer

This is a research/learning project. Do **not** use these predictions for actual financial decisions.

## Tech Stack

- **Python 3.9+**
- `scikit-learn` — vectorizers, classifiers, metrics
- `pandas` / `numpy` — data handling
- `matplotlib` / `seaborn` — visualization
