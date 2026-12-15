"""SpamShield: an explainable SMS spam classification toolkit."""

from .features import SpamFeatureExtractor, extract_signal_vector, normalize_text

__version__ = "1.0.0"
__all__ = [
    "SpamFeatureExtractor",
    "extract_signal_vector",
    "normalize_text",
    "__version__",
]
