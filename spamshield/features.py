"""Text normalization, handcrafted spam signals, and a reusable sklearn transformer.

The design keeps the model fully self-contained: every transformation used at
training time is inside the saved pipeline, so the API cannot drift from the
training code.
"""

from __future__ import annotations

import re
from collections.abc import Iterable

import numpy as np
from scipy import sparse
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import MaxAbsScaler

URL_RE = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)
EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
MONEY_RE = re.compile(
    r"(?:[$£€₹]\s?\d[\d,.]*|\b\d+(?:\.\d+)?\s?(?:dollars|pounds|rupees|usd|gbp|inr)\b)",
    re.IGNORECASE,
)
PHONE_RE = re.compile(r"(?:\+?\d[\d ()-]{7,}\d)")
NUMBER_RE = re.compile(r"\b\d+\b")

# Stable order; this is also the order of the numeric block in the feature matrix.
SIGNAL_NAMES: tuple[str, ...] = (
    "char_count",
    "word_count",
    "avg_word_length",
    "digit_ratio",
    "uppercase_ratio",
    "exclamation_count",
    "question_count",
    "url_count",
    "email_count",
    "phone_count",
    "money_count",
    "shortcode_count",
    "repeated_punctuation",
    "urgency_words",
    "reward_words",
    "action_words",
)

URGENCY_WORDS = ("urgent", "now", "today", "limited", "expires", "act", "last", "hurry")
REWARD_WORDS = ("free", "win", "winner", "prize", "cash", "reward", "bonus", "gift", "congrat")
ACTION_WORDS = ("call", "click", "text", "reply", "claim", "subscribe", "visit", "stop")

_TOKEN_REPLACEMENTS: tuple[tuple[re.Pattern[str], str], ...] = (
    (URL_RE, " urltoken "),
    (EMAIL_RE, " emailtoken "),
    (MONEY_RE, " moneytoken "),
    (PHONE_RE, " phonetoken "),
    (NUMBER_RE, " numbertoken "),
)


def normalize_text(text: object) -> str:
    """Normalize a message while preserving token-level spam signals.

    URLs, emails, phone numbers and amounts are replaced with sentinel tokens
    instead of being deleted: their *presence* is highly predictive, and the
    TF-IDF vectorizer can learn those tokens as features.
    """
    if not isinstance(text, str):
        return ""
    cleaned = text.lower()
    for pattern, replacement in _TOKEN_REPLACEMENTS:
        cleaned = pattern.sub(replacement, cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def extract_signal_vector(text: object) -> np.ndarray:
    """Return handcrafted numeric features computed from the raw message."""
    if not isinstance(text, str) or not text:
        return np.zeros(len(SIGNAL_NAMES), dtype=np.float64)

    words = re.findall(r"\b\w+\b", text)
    lowered = text.lower()
    chars = len(text)
    word_count = len(words)
    digits = sum(ch.isdigit() for ch in text)
    letters = sum(ch.isalpha() for ch in text)

    values = (
        min(chars / 200.0, 5.0),
        min(word_count / 40.0, 5.0),
        min(sum(len(w) for w in words) / max(word_count, 1) / 12.0, 3.0),
        digits / max(chars, 1),
        sum(ch.isupper() for ch in text) / max(letters, 1),
        min(text.count("!") / 5.0, 4.0),
        min(text.count("?") / 5.0, 4.0),
        min(len(URL_RE.findall(text)) / 3.0, 4.0),
        min(len(EMAIL_RE.findall(text)) / 2.0, 4.0),
        min(len(PHONE_RE.findall(text)) / 2.0, 4.0),
        min(len(MONEY_RE.findall(text)) / 3.0, 4.0),
        min(len(re.findall(r"\b\d{4,6}\b", text)) / 2.0, 4.0),
        min(len(re.findall(r"([!?$€£₹])\1+", text)) / 3.0, 4.0),
        sum(word in URGENCY_WORDS for word in lowered.split()) / 3.0,
        sum(word in REWARD_WORDS for word in lowered.split()) / 3.0,
        sum(word in ACTION_WORDS for word in lowered.split()) / 3.0,
    )
    return np.asarray(values, dtype=np.float64)


def signals_as_dict(text: object) -> dict[str, float]:
    """Human-readable version of :func:`extract_signal_vector` for the API."""
    vector = extract_signal_vector(text)
    return {
        name: round(float(value), 3)
        for name, value in zip(SIGNAL_NAMES, vector, strict=False)
    }


class SpamFeatureExtractor(BaseEstimator, TransformerMixin):
    """Combine word TF-IDF, character TF-IDF and handcrafted signals.

    Keeping this as a sklearn transformer means ``joblib.dump(pipeline)``
    contains every fitted component needed for inference.
    """

    def __init__(
        self,
        max_word_features: int = 20_000,
        max_char_features: int = 30_000,
        min_df: int = 2,
    ) -> None:
        self.max_word_features = max_word_features
        self.max_char_features = max_char_features
        self.min_df = min_df

    def _normalized(self, texts: Iterable[object]) -> list[str]:
        return [normalize_text(text) for text in texts]

    def fit(self, texts: Iterable[object], y: object = None) -> SpamFeatureExtractor:
        normalized = self._normalized(texts)

        self.word_vectorizer_ = TfidfVectorizer(
            ngram_range=(1, 2),
            min_df=self.min_df,
            max_df=0.95,
            max_features=self.max_word_features,
            sublinear_tf=True,
            strip_accents="unicode",
            token_pattern=r"(?u)\b\w+\b",
        )
        self.char_vectorizer_ = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 5),
            min_df=self.min_df,
            max_features=self.max_char_features,
            sublinear_tf=True,
            strip_accents="unicode",
        )
        self.word_vectorizer_.fit(normalized)
        self.char_vectorizer_.fit(normalized)

        raw_signals = np.vstack([extract_signal_vector(text) for text in texts])
        self.signal_scaler_ = MaxAbsScaler().fit(raw_signals)
        return self

    def transform(self, texts: Iterable[object]) -> sparse.csr_matrix:
        if not hasattr(self, "word_vectorizer_"):
            raise RuntimeError("SpamFeatureExtractor must be fitted before transform().")
        normalized = self._normalized(texts)
        raw_texts = list(texts)

        word_features = self.word_vectorizer_.transform(normalized)
        char_features = self.char_vectorizer_.transform(normalized)
        signal_features = self.signal_scaler_.transform(
            np.vstack([extract_signal_vector(text) for text in raw_texts])
        )
        return sparse.hstack(
            [word_features, char_features, sparse.csr_matrix(signal_features)],
            format="csr",
        )

    def get_feature_names_out(self, input_features: object = None) -> np.ndarray:
        """Names used by the explanation layer (word:, char:, signal:)."""
        word_names = [f"word:{name}" for name in self.word_vectorizer_.get_feature_names_out()]
        char_names = [f"char:{name}" for name in self.char_vectorizer_.get_feature_names_out()]
        signal_names = [f"signal:{name}" for name in SIGNAL_NAMES]
        return np.asarray([*word_names, *char_names, *signal_names], dtype=object)


def pretty_feature(name: str) -> str:
    """Turn an internal feature name into a short label for the dashboard."""
    namespace, _, token = name.partition(":")
    replacements = {
        "urltoken": "link",
        "emailtoken": "email address",
        "phonetoken": "phone number",
        "moneytoken": "money amount",
        "numbertoken": "number",
    }
    token = replacements.get(token, token.replace("_", " "))
    if namespace == "signal":
        return token
    return token
