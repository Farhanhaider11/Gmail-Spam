import json
import logging
import pickle
import zipfile
from io import BytesIO
from pathlib import Path
from urllib.request import urlopen

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, confusion_matrix, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB

from app.services.logging_config import setup_logging
from app.services.preprocessing import preprocess_text

setup_logging()
logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
RAW_DATA_PATH = DATA_DIR / "SMSSpamCollection"
CACHE_DATA_PATH = DATA_DIR / "spam_dataset.csv"
MODEL_DIR = BASE_DIR / "saved_models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)
DATA_DIR.mkdir(parents=True, exist_ok=True)

DATASET_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/00228/smsspamcollection.zip"
)
DATASET_ARCHIVE_MEMBER = "SMSSpamCollection"
TRAINING_SAMPLE_SIZE = 2000
TEST_SIZE = 0.2
RANDOM_STATE = 42


def download_dataset(url: str = DATASET_URL) -> Path:
    logger.info("Downloading dataset from %s", url)

    with urlopen(url, timeout=30) as response:
        archive_bytes = response.read()

    with zipfile.ZipFile(BytesIO(archive_bytes)) as archive:
        raw_dataset = archive.read(DATASET_ARCHIVE_MEMBER)

    RAW_DATA_PATH.write_bytes(raw_dataset)
    logger.info("Dataset downloaded and cached at %s", RAW_DATA_PATH)
    return RAW_DATA_PATH


def load_raw_dataset(path: Path) -> pd.DataFrame:
    dataset = pd.read_csv(
        path,
        sep="\t",
        header=None,
        names=["label", "text"],
        encoding="utf-8",
    )
    dataset = dataset.dropna(subset=["label", "text"]).copy()
    return dataset


def sample_dataset(dataset: pd.DataFrame, sample_size: int = TRAINING_SAMPLE_SIZE) -> pd.DataFrame:
    if len(dataset) <= sample_size:
        return dataset.sample(frac=1.0, random_state=RANDOM_STATE).reset_index(drop=True)

    sampled = dataset.groupby("label", group_keys=False).apply(
        lambda group: group.sample(
            n=max(1, round(sample_size * len(group) / len(dataset))),
            random_state=RANDOM_STATE,
        )
    )
    sampled = sampled.sample(frac=1.0, random_state=RANDOM_STATE).reset_index(drop=True)
    return sampled.head(sample_size)


def prepare_dataset() -> pd.DataFrame:
    dataset_path = download_dataset()
    dataset = load_raw_dataset(dataset_path)
    dataset = sample_dataset(dataset)
    dataset["processed_text"] = dataset["text"].astype(str).map(preprocess_text)
    dataset.to_csv(CACHE_DATA_PATH, index=False)
    logger.info("Prepared %s rows for fast training.", len(dataset))
    return dataset


def train_and_save() -> dict:
    dataset = prepare_dataset()
    features = dataset["processed_text"]
    labels = dataset["label"]

    x_train, x_test, y_train, y_test = train_test_split(
        features,
        labels,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=labels,
    )

    vectorizer = TfidfVectorizer(max_features=2000, ngram_range=(1, 1))
    x_train_vec = vectorizer.fit_transform(x_train)
    x_test_vec = vectorizer.transform(x_test)

    model = MultinomialNB()
    model.fit(x_train_vec, y_train)

    predictions = model.predict(x_test_vec)
    metrics = {
        "dataset_url": DATASET_URL,
        "sample_size": int(len(dataset)),
        "accuracy": round(float(accuracy_score(y_test, predictions)), 4),
        "precision": round(
            float(precision_score(y_test, predictions, pos_label="spam", zero_division=0)),
            4,
        ),
        "recall": round(
            float(recall_score(y_test, predictions, pos_label="spam", zero_division=0)), 4
        ),
        "confusion_matrix": confusion_matrix(
            y_test, predictions, labels=["ham", "spam"]
        ).tolist(),
        "train_size": int(len(x_train)),
        "test_size": int(len(x_test)),
    }

    with (MODEL_DIR / "spam_classifier.pkl").open("wb") as model_file:
        pickle.dump(model, model_file)

    with (MODEL_DIR / "tfidf_vectorizer.pkl").open("wb") as vectorizer_file:
        pickle.dump(vectorizer, vectorizer_file)

    with (MODEL_DIR / "metrics.json").open("w", encoding="utf-8") as metrics_file:
        json.dump(metrics, metrics_file, indent=2)

    logger.info("Fast training complete. Metrics: %s", metrics)
    return metrics


if __name__ == "__main__":
    train_and_save()
