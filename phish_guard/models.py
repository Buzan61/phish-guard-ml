"""Data models for PhishGuard ML."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class EmailLink:
    """Represents a URL found in plain text or HTML anchor tags."""

    url: str
    anchor_text: str = ""
    domain: str = ""
    anchor_domain: str = ""


@dataclass
class EmailSample:
    """Normalized email message ready for feature extraction and classification."""

    source: str = ""
    subject: str = ""
    sender: str = ""
    sender_display: str = ""
    reply_to: str = ""
    return_path: str = ""
    body_text: str = ""
    body_html: str = ""
    spf_status: str = "unknown"    # pass | fail | softfail | neutral | none | unknown
    dkim_status: str = "unknown"   # pass | fail | none | unknown
    dmarc_status: str = "unknown"  # pass | fail | none | unknown
    received_hops: int = 0
    links: List[EmailLink] = field(default_factory=list)
    attachments: List[str] = field(default_factory=list)
    label: Optional[int] = None    # 1 = phishing, 0 = legitimate, None = unlabeled

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class FeatureClue:
    """Single human-readable feature contribution explaining a prediction."""

    feature: str
    direction: str  # "phishing" or "legitimate"
    contribution: float
    value: float
    explanation: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class PredictionResult:
    """Classification verdict, probability, risk tier, and top feature clues."""

    source: str
    subject: str
    sender: str
    verdict: str             # "PHISHING" | "SUSPICIOUS" | "LEGITIMATE"
    predicted_label: int     # 1 = phishing, 0 = legitimate
    phishing_probability: float
    legitimate_probability: float
    confidence: float
    phishing_clues: List[FeatureClue] = field(default_factory=list)
    legitimate_clues: List[FeatureClue] = field(default_factory=list)
    extracted_urls: List[str] = field(default_factory=list)
    attachments: List[str] = field(default_factory=list)
    summary_explanation: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
