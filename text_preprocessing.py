"""
Text preprocessing module for spam detection.
Uses tokenization, lowercasing, stop-word removal, and stemming.
"""
import re
import string

try:
    import nltk
    from nltk.corpus import stopwords
    from nltk.tokenize import word_tokenize
    from nltk.stem import PorterStemmer
except ImportError:
    nltk = None

# Ensure NLTK data is available (run once)
def _ensure_nltk_data():
    if nltk is None:
        return
    try:
        nltk.data.find("tokenizers/punkt")
    except LookupError:
        nltk.download("punkt", quiet=True)
    try:
        nltk.data.find("corpora/stopwords")
    except LookupError:
        nltk.download("stopwords", quiet=True)


def preprocess_text(text: str) -> str:
    """
    Preprocess raw text for classification:
    1. Lowercase
    2. Remove URLs
    3. Remove email addresses
    4. Remove punctuation and extra whitespace
    5. Tokenize
    6. Remove stop words
    7. Stem tokens
    8. Join back to string
    """
    if not text or not isinstance(text, str):
        return ""

    _ensure_nltk_data()

    # Lowercase
    text = text.lower().strip()

    # Remove URLs
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)

    # Remove email addresses
    text = re.sub(r"\S+@\S+\.\S+", " ", text)

    # Remove numbers (optional - keep if you want "winner" context from "winner 123")
    # text = re.sub(r'\d+', ' ', text)

    # Remove punctuation
    text = text.translate(str.maketrans("", "", string.punctuation))

    # Normalize whitespace
    text = re.sub(r"\s+", " ", text).strip()

    if not text:
        return ""

    if nltk is not None:
        try:
            tokens = word_tokenize(text)
            stop_words = set(stopwords.words("english"))
            stemmer = PorterStemmer()
            tokens = [
                stemmer.stem(t)
                for t in tokens
                if t not in stop_words and len(t) > 1
            ]
            return " ".join(tokens)
        except Exception:
            pass

    # Fallback: simple split and strip
    return " ".join(w for w in text.split() if len(w) > 1)
