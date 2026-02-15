"""
Train a spam classifier using supervised learning and text preprocessing.
Uses TF-IDF features and Multinomial Naive Bayes.
"""
import os
import urllib.request
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report

from text_preprocessing import preprocess_text

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
DATA_PATH = os.path.join(DATA_DIR, "sms_spam.csv")
MODEL_PATH = os.path.join(BASE_DIR, "model.joblib")
SMS_TSV_URL = "https://raw.githubusercontent.com/justmarkham/pycon-2016-tutorial/master/data/sms.tsv"


def download_dataset():
    """Download UCI SMS Spam Collection (TSV) and save as CSV."""
    os.makedirs(DATA_DIR, exist_ok=True)
    print("Downloading SMS Spam dataset...")
    urllib.request.urlretrieve(SMS_TSV_URL, os.path.join(DATA_DIR, "sms.tsv"))
    df = pd.read_csv(os.path.join(DATA_DIR, "sms.tsv"), sep="\t", header=None, names=["label", "message"])
    df.to_csv(DATA_PATH, index=False)
    print(f"Saved to {DATA_PATH}")


def load_data(path: str):
    """Load SMS spam dataset. Expects CSV with columns: label, message."""
    df = pd.read_csv(path, encoding="utf-8")
    df.columns = df.columns.str.strip().str.lower()
    if "label" not in df.columns or "message" not in df.columns:
        df.columns = ["label", "message"]
    return df


def train():
    """Load data, preprocess, train pipeline, save model."""
    if not os.path.exists(DATA_PATH):
        try:
            download_dataset()
        except Exception as e:
            raise FileNotFoundError(
                f"Dataset not found at {DATA_PATH} and download failed: {e}. "
                "Add data/sms_spam.csv (columns: label, message) manually."
            ) from e

    df = load_data(DATA_PATH)
    df["label"] = df["label"].str.strip().str.lower()
    df = df[df["label"].isin(["spam", "ham"])]
    df["processed"] = df["message"].astype(str).apply(preprocess_text)
    df = df[df["processed"].str.len() > 0]

    X = df["processed"]
    y = (df["label"] == "spam").astype(int)  # 1 = spam, 0 = ham

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    pipeline = Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    max_features=10000,
                    ngram_range=(1, 2),
                    min_df=1,
                    max_df=0.95,
                    sublinear_tf=True,
                ),
            ),
            ("clf", MultinomialNB(alpha=0.1)),
        ]
    )

    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)
    print("Accuracy:", accuracy_score(y_test, y_pred))
    print(classification_report(y_test, y_pred, target_names=["ham", "spam"]))

    joblib.dump(pipeline, MODEL_PATH)
    print(f"Model saved to {MODEL_PATH}")
    return pipeline
