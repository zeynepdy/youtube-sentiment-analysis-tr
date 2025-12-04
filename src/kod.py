import os 
import pandas as pd
import argparse
import logging
import sys
from datetime import datetime
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, accuracy_score
import joblib

def load_data(csv_path: str) -> pd.DataFrame:
  
    if not os.path.exists(csv_path):
        logging.error("CSV not found: %s", csv_path)
        raise FileNotFoundError(f"CSV not found: {csv_path}")

    df = pd.read_csv(csv_path)
    required = {"comment", "text_label"}
    if not required.issubset(set(df.columns)):
        raise ValueError(f"CSV must contain columns: {required}. Found: {set(df.columns)}")

    df = df.dropna(subset=["comment", "text_label"])
    # ensure labels are strings (avoid dtype issues)
    df["text_label"] = df["text_label"].astype(str)
    return df


def build_pipeline() -> Pipeline:
   
    pipeline = Pipeline([
        (
            "tfidf",
            TfidfVectorizer(
                max_features=5000,
                ngram_range=(1, 2),
                
            ),
        ),
        (
            "clf",
            LogisticRegression(
                max_iter=1000,
                n_jobs=-1
            ),
        ),
    ])
    return pipeline

def parse_args():
    parser = argparse.ArgumentParser(description="Train YouTube sentiment model")
    parser.add_argument("--data-path", type=str, default=os.path.join("data", "youtube_comments_clean.csv"))
    parser.add_argument("--model-path", type=str, default=os.path.join("models", "youtube_sentiment_model.joblib"))
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--random-state", type=int, default=42)
    return parser.parse_args()

def validate_args(args):
    if not 0.0 < args.test_size < 1.0:
        raise ValueError(f"--test-size must be between 0 and 1. Got: {args.test_size}")

def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

    args = parse_args()
    try:
        validate_args(args)
    except Exception as e:
        logging.error("Invalid arguments: %s", e)
        sys.exit(2)

    data_path = args.data_path
    model_path = args.model_path
    test_size = args.test_size
    random_state = args.random_state

    logging.info("Loading data from: %s", data_path)
    try:
        df = load_data(data_path)
    except Exception as e:
        logging.error("Failed to load data: %s", e)
        sys.exit(1)

    X = df["comment"]
    y = df["text_label"]
    n_classes = y.nunique()
    if n_classes < 2:
        logging.error("Need at least 2 label classes to train. Found: %d", n_classes)
        sys.exit(3)

    class_counts = y.value_counts()
    min_count = int(class_counts.min()) if not class_counts.empty else 0
    if min_count < 2:
        logging.warning(
            "Some classes have less than 2 samples; falling back to non-stratified split. Class counts: %s",
            class_counts.to_dict(),
        )
        stratify_arg = None
    else:
        stratify_arg = y

    try:
        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=test_size,
            random_state=random_state,
            stratify=stratify_arg,
        )
    except Exception as e:
        logging.error("Failed to split data: %s", e)
        sys.exit(4)

    model = build_pipeline()
    try:
        model.fit(X_train, y_train)
    except Exception as e:
        logging.error("Training failed: %s", e)
        sys.exit(5)

    try:
        y_pred = model.predict(X_test)
    except Exception as e:
        logging.error("Prediction failed: %s", e)
        sys.exit(6)

    logging.info("Accuracy: %.4f", accuracy_score(y_test, y_pred))
    logging.info("Classification report:\n%s", classification_report(y_test, y_pred))

    out_dir = os.path.dirname(model_path) or "."
    os.makedirs(out_dir, exist_ok=True)
    if "{timestamp}" in model_path:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        model_path = model_path.replace("{timestamp}", ts)

    try:
        joblib.dump(model, model_path, compress=3)
    except Exception as e:
        logging.error("Failed to save model: %s", e)
        sys.exit(7)

    logging.info("Model kaydedildi: %s", model_path)
if __name__ == "__main__":
    main()
