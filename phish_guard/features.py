"""Interpretable security feature & TF-IDF n-gram extraction for PhishGuard ML."""

from __future__ import annotations

import ipaddress
import re
from typing import Dict, List, Tuple

from phish_guard.email_parser import extract_domain
from phish_guard.models import EmailSample

TRUSTED_BRANDS: Dict[str, List[str]] = {
    "microsoft": ["microsoft.com", "office.com", "live.com", "outlook.com"],
    "office 365": ["microsoft.com", "office.com"],
    "paypal": ["paypal.com"],
    "google": ["google.com", "accounts.google.com", "gmail.com"],
    "amazon": ["amazon.com", "amazon.in", "aws.amazon.com"],
    "apple": ["apple.com", "icloud.com"],
    "github": ["github.com"],
    "okta": ["okta.com"],
    "docusign": ["docusign.com", "docusign.net"],
    "chase": ["chase.com"],
    "fedex": ["fedex.com"],
    "dhl": ["dhl.com"],
    "dropbox": ["dropbox.com"],
}

URL_SHORTENERS = {
    "bit.ly",
    "tinyurl.com",
    "t.co",
    "goo.gl",
    "ow.ly",
    "is.gd",
    "rb.gy",
    "cutt.ly",
    "shorturl.at",
}

SUSPICIOUS_TLDS = {
    "tk",
    "ml",
    "ga",
    "cf",
    "gq",
    "xyz",
    "top",
    "click",
    "zip",
    "mov",
    "work",
    "support",
    "buzz",
    "icu",
    "cfd",
}

RISKY_ATTACHMENT_EXTS = {
    ".html",
    ".htm",
    ".hta",
    ".iso",
    ".img",
    ".lnk",
    ".exe",
    ".scr",
    ".vbs",
    ".js",
    ".jse",
    ".ps1",
    ".bat",
    ".cmd",
    ".docm",
    ".xlsm",
}

URGENCY_RE = re.compile(
    r"\b(?:urgent|immediately|action required|account suspended|suspended|locked|unauthorized|"
    r"verify your account|within 24 hours|expires today|final notice|overdue|deactivat\w+|"
    r"security alert|unusual sign[- ]in)\b",
    re.IGNORECASE,
)

CREDENTIAL_OR_PAYMENT_RE = re.compile(
    r"\b(?:password|passcode|otp|verification code|confirm your identity|sign in below|"
    r"reset your password|wire transfer|gift card|bank details|routing number|invoice attached|"
    r"update billing|payment failed|ssn|social security)\b",
    re.IGNORECASE,
)

TOKEN_RE = re.compile(r"[a-z0-9]{2,}")

STOP_WORDS = {
    "the", "and", "for", "that", "with", "this", "from", "have", "your", "you",
    "are", "was", "were", "will", "not", "can", "all", "has", "had", "our",
    "http", "https", "www", "com", "org", "net",
}

STRUCTURAL_FEATURE_NAMES: List[str] = [
    "sec:from_reply_to_mismatch",
    "sec:display_brand_spoof",
    "sec:auth_spf_fail",
    "sec:auth_dkim_fail",
    "sec:auth_dmarc_fail",
    "sec:auth_all_pass",
    "sec:has_ip_url",
    "sec:has_punycode_or_lookalike",
    "sec:has_href_anchor_mismatch",
    "sec:has_url_shortener",
    "sec:has_suspicious_tld",
    "sec:risky_attachment",
    "sec:urgency_cues",
    "sec:credential_payment_ask",
    "sec:high_link_density",
    "sec:exclamation_or_caps_pressure",
]

FEATURE_DESCRIPTIONS: Dict[str, str] = {
    "sec:from_reply_to_mismatch": "Reply-To or Return-Path domain differs from the visible From sender domain",
    "sec:display_brand_spoof": "Sender display name impersonates a known brand while the actual domain does not match",
    "sec:auth_spf_fail": "SPF authentication failed or softfailed for the sending server",
    "sec:auth_dkim_fail": "DKIM cryptographic email signature failed or is missing",
    "sec:auth_dmarc_fail": "DMARC policy alignment check failed",
    "sec:auth_all_pass": "SPF, DKIM, and DMARC authentication all passed cleanly",
    "sec:has_ip_url": "Email embeds a link pointing directly to a raw IP address instead of a domain",
    "sec:has_punycode_or_lookalike": "Link or sender uses punycode (xn--) or a brand lookalike/typosquat domain",
    "sec:has_href_anchor_mismatch": "HTML link display text shows a different domain than its actual href target",
    "sec:has_url_shortener": "Email hides destination links behind a URL shortener",
    "sec:has_suspicious_tld": "Sender or link uses a high-risk / abuse-prone top-level domain",
    "sec:risky_attachment": "Email includes a high-risk attachment extension (.html, .xlsm, .iso, .lnk, .exe, etc.)",
    "sec:urgency_cues": "Language uses urgency, suspension threats, or countdown pressure",
    "sec:credential_payment_ask": "Body requests passwords, OTP codes, billing updates, or urgent payments",
    "sec:high_link_density": "Message contains multiple external links relative to its length",
    "sec:exclamation_or_caps_pressure": "Subject/body uses excessive exclamation marks or all-caps urgency words",
}


def _is_ip_host(host: str) -> bool:
    try:
        ipaddress.ip_address(host.strip("[]"))
        return True
    except ValueError:
        return False


def _domain_matches_brand(domain: str, allowed: List[str]) -> bool:
    return any(domain == d or domain.endswith("." + d) for d in allowed)


def _is_lookalike_domain(domain: str) -> bool:
    if not domain:
        return False
    if "xn--" in domain:
        return True
    normalized = (
        domain.replace("0", "o")
        .replace("1", "l")
        .replace("3", "e")
        .replace("5", "s")
        .replace("rn", "m")
        .replace("vv", "w")
    )
    for brand, official_domains in TRUSTED_BRANDS.items():
        brand_slug = brand.replace(" ", "")
        if len(brand_slug) < 4:
            continue
        if (brand_slug in domain or brand_slug in normalized) and not _domain_matches_brand(domain, official_domains):
            return True
    return False


def extract_structural_features(sample: EmailSample) -> Dict[str, float]:
    """Compute interpretable header, URL, attachment, and linguistic security features."""
    from_dom = extract_domain(sample.sender)
    reply_dom = extract_domain(sample.reply_to)
    return_dom = extract_domain(sample.return_path)

    mismatch = 0.0
    if from_dom and reply_dom and from_dom != reply_dom:
        mismatch = 1.0
    elif from_dom and return_dom and from_dom != return_dom and not return_dom.endswith("." + from_dom):
        mismatch = 0.7

    display_lower = sample.sender_display.lower()
    brand_spoof = 0.0
    for brand, official_domains in TRUSTED_BRANDS.items():
        if brand in display_lower and from_dom and not _domain_matches_brand(from_dom, official_domains):
            brand_spoof = 1.0
            break

    spf_fail = 1.0 if sample.spf_status in {"fail", "softfail"} else 0.0
    dkim_fail = 1.0 if sample.dkim_status == "fail" else 0.0
    dmarc_fail = 1.0 if sample.dmarc_status == "fail" else 0.0
    all_pass = 1.0 if (
        sample.spf_status == "pass"
        and sample.dkim_status == "pass"
        and sample.dmarc_status == "pass"
    ) else 0.0

    has_ip_url = 0.0
    has_lookalike = 1.0 if _is_lookalike_domain(from_dom) else 0.0
    href_mismatch = 0.0
    has_shortener = 0.0
    has_susp_tld = 0.0

    all_domains = [from_dom] if from_dom else []
    for link in sample.links:
        dom = link.domain or extract_domain(link.url)
        if not dom:
            continue
        all_domains.append(dom)
        if _is_ip_host(dom):
            has_ip_url = 1.0
        if _is_lookalike_domain(dom):
            has_lookalike = 1.0
        if link.anchor_domain and dom != link.anchor_domain and not dom.endswith("." + link.anchor_domain):
            href_mismatch = 1.0
        if dom in URL_SHORTENERS:
            has_shortener = 1.0

    for dom in all_domains:
        tld = dom.rsplit(".", 1)[-1] if "." in dom else ""
        if tld in SUSPICIOUS_TLDS:
            has_susp_tld = 1.0
            break

    risky_att = 0.0
    for att in sample.attachments:
        low_att = att.strip().lower()
        if any(low_att.endswith(ext) for ext in RISKY_ATTACHMENT_EXTS):
            risky_att = 1.0
            break

    combined_text = f"{sample.subject}\n{sample.body_text}"
    urgency_hits = len(URGENCY_RE.findall(combined_text))
    cred_hits = len(CREDENTIAL_OR_PAYMENT_RE.findall(combined_text))
    exclam_hits = combined_text.count("!")
    caps_words = sum(1 for w in re.findall(r"\b[A-Z]{4,}\b", combined_text) if w not in {"HTTP", "HTTPS", "HTML", "DMARC", "DKIM"})

    return {
        "sec:from_reply_to_mismatch": mismatch,
        "sec:display_brand_spoof": brand_spoof,
        "sec:auth_spf_fail": spf_fail,
        "sec:auth_dkim_fail": dkim_fail,
        "sec:auth_dmarc_fail": dmarc_fail,
        "sec:auth_all_pass": all_pass,
        "sec:has_ip_url": has_ip_url,
        "sec:has_punycode_or_lookalike": has_lookalike,
        "sec:has_href_anchor_mismatch": href_mismatch,
        "sec:has_url_shortener": has_shortener,
        "sec:has_suspicious_tld": has_susp_tld,
        "sec:risky_attachment": risky_att,
        "sec:urgency_cues": min(1.0, urgency_hits / 2.0),
        "sec:credential_payment_ask": min(1.0, cred_hits / 2.0),
        "sec:high_link_density": 1.0 if len(sample.links) >= 3 else 0.0,
        "sec:exclamation_or_caps_pressure": min(1.0, (exclam_hits + caps_words) / 4.0),
    }


def tokenize_email(sample: EmailSample) -> List[str]:
    """Tokenize subject, body, and sender domain into weighted unigrams and bigrams."""
    subj_tokens = [t for t in TOKEN_RE.findall(sample.subject.lower()) if t not in STOP_WORDS]
    body_tokens = [t for t in TOKEN_RE.findall(sample.body_text.lower()) if t not in STOP_WORDS]
    from_dom = extract_domain(sample.sender)
    dom_tokens = [f"dom:{part}" for part in TOKEN_RE.findall(from_dom)] if from_dom else []

    # Repeat subject tokens twice to reflect higher subject signal weight
    unigrams = subj_tokens + subj_tokens + body_tokens + dom_tokens
    bigrams = [f"{a}_{b}" for a, b in zip(subj_tokens + body_tokens, (subj_tokens + body_tokens)[1:])]
    return [f"tok:{t}" for t in (unigrams + bigrams)]


def explain_feature(feature_name: str, direction: str) -> str:
    """Return a plain-English explanation for why a feature influenced the verdict."""
    if feature_name in FEATURE_DESCRIPTIONS:
        return FEATURE_DESCRIPTIONS[feature_name]
    if feature_name.startswith("tok:dom:"):
        dom_tok = feature_name[len("tok:dom:") :]
        return f"Sender domain token '{dom_tok}' correlates with {direction} emails in training data"
    if feature_name.startswith("tok:"):
        phrase = feature_name[4:].replace("_", " ")
        return f"Email text contains phrase/word '{phrase}', a learned {direction} clue"
    return f"Feature '{feature_name}' supports {direction} classification"


def extract_combined_tokens_and_security(sample: EmailSample) -> Tuple[Dict[str, float], List[str]]:
    """Return (structural_feature_dict, text_tokens_list)."""
    return extract_structural_features(sample), tokenize_email(sample)
