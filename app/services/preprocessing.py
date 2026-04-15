import re
from functools import lru_cache
from typing import List

from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS


@lru_cache(maxsize=1)
def _load_stopwords() -> set[str]:
    return set(ENGLISH_STOP_WORDS)


def preprocess_text(text: str, use_stemming: bool = True) -> str:
    normalized = text.lower()
    normalized = re.sub(r"[^a-z0-9\s]", " ", normalized)
    tokens = normalized.split()

    filtered_tokens: List[str] = [
        token for token in tokens if token not in _load_stopwords()
    ]

    if use_stemming:
        stemmer = PorterStemmer()
        filtered_tokens = [stemmer.stem(token) for token in filtered_tokens]

    return " ".join(filtered_tokens)
