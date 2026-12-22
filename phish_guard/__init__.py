"""PhishGuard ML — Automated & Explainable Phishing Email Classifier."""

__version__ = "1.0.0"

from phish_guard.models import EmailSample, FeatureClue, PredictionResult

__all__ = [
    "__version__",
    "EmailSample",
    "FeatureClue",
    "PredictionResult",
]
