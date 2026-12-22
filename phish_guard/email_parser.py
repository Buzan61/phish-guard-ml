"""Email (.eml) and labeled dataset (JSON/JSONL/CSV) parsers for PhishGuard ML."""

from __future__ import annotations

import csv
import email
import html
import io
import json
import re
from email import policy
from email.message import EmailMessage
from email.utils import parseaddr
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse

from phish_guard.models import EmailLink, EmailSample

URL_RE = re.compile(r"https?://[^\s<>\"'\)\]]+", re.IGNORECASE)
TAG_RE = re.compile(r"<[^>]+>")
WS_RE = re.compile(r"\s+")


class _AnchorExtractor(HTMLParser):
    """Extract <a href="...">text</a> links and visible text from HTML email bodies."""

    def __init__(self) -> None:
        super().__init__()
        self._in_a = False
        self._in_skip = False
        self._current_href = ""
        self._current_text: List[str] = []
        self.anchors: List[tuple[str, str]] = []
        self.text_parts: List[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, Optional[str]]]) -> None:
        t = tag.lower()
        if t in {"script", "style"}:
            self._in_skip = True
        elif t == "a":
            self._in_a = True
            self._current_text = []
            self._current_href = ""
            for k, v in attrs:
                if k.lower() == "href" and v:
                    self._current_href = v.strip()

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in {"script", "style"}:
            self._in_skip = False
        elif t == "a" and self._in_a:
            anchor_txt = WS_RE.sub(" ", "".join(self._current_text)).strip()
            if self._current_href:
                self.anchors.append((self._current_href, anchor_txt))
            self._in_a = False

    def handle_data(self, data: str) -> None:
        if self._in_skip:
            return
        self.text_parts.append(data)
        if self._in_a:
            self._current_text.append(data)


def extract_domain(url_or_email: str) -> str:
    """Extract lowercase hostname/domain from a URL or email address."""
    raw = (url_or_email or "").strip()
    if not raw:
        return ""
    if "@" in raw and "://" not in raw:
        return raw.rsplit("@", 1)[-1].strip("<>").lower()
    if "://" in raw:
        parsed = urlparse(raw)
        host = (parsed.hostname or "").lower()
        return host
    return ""


def _extract_auth_status(headers_text: str, mech: str) -> str:
    m = re.search(rf"\b{mech}\s*=\s*(pass|fail|softfail|neutral|temperror|permerror|none)\b", headers_text, re.IGNORECASE)
    return m.group(1).lower() if m else "unknown"


def _build_links(text: str, html_body: str) -> tuple[List[EmailLink], str]:
    links: List[EmailLink] = []
    seen_urls: set[str] = set()
    visible_html_text = ""

    if html_body:
        parser = _AnchorExtractor()
        parser.feed(html_body)
        visible_html_text = WS_RE.sub(" ", html.unescape(" ".join(parser.text_parts))).strip()
        for href, anchor_txt in parser.anchors:
            if not href.lower().startswith(("http://", "https://")):
                continue
            seen_urls.add(href)
            anchor_dom = ""
            anchor_url_match = URL_RE.search(anchor_txt)
            if anchor_url_match:
                anchor_dom = extract_domain(anchor_url_match.group(0))
            elif re.match(r"^[a-z0-9.-]+\.[a-z]{2,}$", anchor_txt.strip(), re.IGNORECASE):
                anchor_dom = anchor_txt.strip().lower()
            links.append(
                EmailLink(
                    url=href,
                    anchor_text=anchor_txt,
                    domain=extract_domain(href),
                    anchor_domain=anchor_dom,
                )
            )

    combined_text = "\n".join(p for p in [text, visible_html_text] if p).strip()
    for match in URL_RE.findall(combined_text):
        url = match.rstrip(".,;:!?)")
        if url not in seen_urls:
            seen_urls.add(url)
            links.append(EmailLink(url=url, domain=extract_domain(url)))

    return links, combined_text


def parse_eml_bytes(raw_bytes: bytes, source: str = "<memory>.eml") -> EmailSample:
    """Parse raw RFC 5322 .eml bytes into an EmailSample."""
    msg = email.message_from_bytes(raw_bytes, policy=policy.default)
    assert isinstance(msg, EmailMessage)

    from_display, from_addr = parseaddr(str(msg.get("From", "")))
    _, reply_to_addr = parseaddr(str(msg.get("Reply-To", "")))
    _, return_path_addr = parseaddr(str(msg.get("Return-Path", "")))

    auth_headers = "\n".join(
        str(v)
        for v in [
            *(msg.get_all("Authentication-Results") or []),
            *(msg.get_all("Received-SPF") or []),
        ]
    )

    plain_parts: List[str] = []
    html_parts: List[str] = []
    attachments: List[str] = []

    if msg.is_multipart():
        for part in msg.walk():
            cdisp = (part.get_content_disposition() or "").lower()
            fname = part.get_filename()
            if fname or cdisp == "attachment":
                if fname:
                    attachments.append(str(fname))
                continue
            ctype = part.get_content_type()
            try:
                content = part.get_content()
            except Exception:
                payload = part.get_payload(decode=True) or b""
                content = payload.decode("utf-8", errors="replace")
            if isinstance(content, bytes):
                content = content.decode("utf-8", errors="replace")
            if ctype == "text/plain":
                plain_parts.append(str(content))
            elif ctype == "text/html":
                html_parts.append(str(content))
    else:
        ctype = msg.get_content_type()
        try:
            content = msg.get_content()
        except Exception:
            payload = msg.get_payload(decode=True) or b""
            content = payload.decode("utf-8", errors="replace")
        if ctype == "text/html":
            html_parts.append(str(content))
        else:
            plain_parts.append(str(content))

    body_plain = "\n".join(plain_parts).strip()
    body_html = "\n".join(html_parts).strip()
    links, combined_text = _build_links(body_plain, body_html)

    return EmailSample(
        source=source,
        subject=str(msg.get("Subject", "")).strip(),
        sender=from_addr.strip().lower(),
        sender_display=from_display.strip(),
        reply_to=reply_to_addr.strip().lower(),
        return_path=return_path_addr.strip().lower(),
        body_text=combined_text,
        body_html=body_html,
        spf_status=_extract_auth_status(auth_headers, "spf"),
        dkim_status=_extract_auth_status(auth_headers, "dkim"),
        dmarc_status=_extract_auth_status(auth_headers, "dmarc"),
        received_hops=len(msg.get_all("Received") or []),
        links=links,
        attachments=attachments,
        label=None,
    )


def parse_eml_file(path: Path) -> EmailSample:
    """Read and parse an .eml file from disk."""
    return parse_eml_bytes(path.read_bytes(), source=str(path))


def _normalize_label(raw_label: Any) -> Optional[int]:
    if raw_label is None or raw_label == "":
        return None
    if isinstance(raw_label, bool):
        return 1 if raw_label else 0
    if isinstance(raw_label, (int, float)):
        return 1 if int(raw_label) == 1 else 0
    txt = str(raw_label).strip().lower()
    if txt in {"1", "phish", "phishing", "spam", "malicious", "fake", "true"}:
        return 1
    if txt in {"0", "legit", "legitimate", "ham", "benign", "safe", "real", "false"}:
        return 0
    raise ValueError(f"Unrecognized email label: {raw_label!r}")


def sample_from_dict(obj: Dict[str, Any], source: str = "") -> EmailSample:
    """Convert a JSON/CSV dictionary record into an EmailSample."""
    sender_display, sender_addr = parseaddr(str(obj.get("sender", "") or obj.get("from", "")))
    if not sender_display:
        sender_display = str(obj.get("sender_display", "")).strip()
    if not sender_addr:
        sender_addr = str(obj.get("sender", "")).strip().lower()

    body_text = str(obj.get("body", "") or obj.get("body_text", "")).strip()
    body_html = str(obj.get("body_html", "")).strip()
    links, combined_text = _build_links(body_text, body_html)

    # Also merge explicit URLs list if provided in structured JSON datasets
    seen = {lk.url for lk in links}
    raw_urls = obj.get("urls") or []
    if isinstance(raw_urls, str):
        raw_urls = [u.strip() for u in raw_urls.split(",") if u.strip()]
    for u in raw_urls:
        u_str = str(u).strip()
        if u_str and u_str not in seen:
            seen.add(u_str)
            links.append(EmailLink(url=u_str, domain=extract_domain(u_str)))

    raw_atts = obj.get("attachments") or []
    if isinstance(raw_atts, str):
        raw_atts = [a.strip() for a in raw_atts.split(",") if a.strip()]

    return EmailSample(
        source=source or str(obj.get("id", "dataset")),
        subject=str(obj.get("subject", "")).strip(),
        sender=sender_addr.lower(),
        sender_display=sender_display,
        reply_to=str(obj.get("reply_to", "")).strip().lower(),
        return_path=str(obj.get("return_path", "")).strip().lower(),
        body_text=combined_text,
        body_html=body_html,
        spf_status=str(obj.get("spf_status", "unknown")).strip().lower(),
        dkim_status=str(obj.get("dkim_status", "unknown")).strip().lower(),
        dmarc_status=str(obj.get("dmarc_status", "unknown")).strip().lower(),
        received_hops=int(obj.get("received_hops", 1) or 1),
        links=links,
        attachments=[str(a) for a in raw_atts],
        label=_normalize_label(obj.get("label")),
    )


def load_dataset(path: Path) -> List[EmailSample]:
    """Load a labeled dataset from JSON, JSONL, or CSV."""
    text = path.read_text(encoding="utf-8-sig")
    ext = path.suffix.lower()
    samples: List[EmailSample] = []

    if ext == ".csv":
        for idx, row in enumerate(csv.DictReader(io.StringIO(text)), start=1):
            samples.append(sample_from_dict(dict(row), source=f"{path.name}:{idx}"))
        return samples

    stripped = text.strip()
    if stripped.startswith("["):
        arr = json.loads(stripped)
        return [sample_from_dict(item, source=f"{path.name}:{i}") for i, item in enumerate(arr, 1)]

    for idx, line in enumerate(stripped.splitlines(), start=1):
        if line.strip():
            samples.append(sample_from_dict(json.loads(line), source=f"{path.name}:{idx}"))
    return samples


def load_email_inputs(paths: List[str]) -> List[EmailSample]:
    """Load unlabeled or labeled emails from .eml, .json, .jsonl, .csv files or directories."""
    samples: List[EmailSample] = []
    for raw in paths:
        p = Path(raw)
        if not p.exists():
            raise FileNotFoundError(f"Email input path not found: {raw}")
        if p.is_file():
            if p.suffix.lower() == ".eml":
                samples.append(parse_eml_file(p))
            else:
                samples.extend(load_dataset(p))
        else:
            for child in sorted(p.rglob("*")):
                if child.is_file():
                    if child.suffix.lower() == ".eml":
                        samples.append(parse_eml_file(child))
                    elif child.suffix.lower() in {".json", ".jsonl", ".csv"}:
                        samples.extend(load_dataset(child))
    return samples
