# PhishGuard ML — Automated & Explainable Phishing Email Detector

An end-to-end, automated machine-learning phishing email detector that trains on labeled real (`legitimate`) and fake (`phishing`) emails, classifies incoming `.eml` or JSON/CSV messages, and **explains the exact clues driving each decision**.

---

## How It Works

1. **Email & Header Parsing (`phish_guard.email_parser`)**
   - Parses raw RFC 5322 `.eml` messages (plain text + HTML parts, `From`, `Reply-To`, `Return-Path`, `Authentication-Results` for `SPF`/`DKIM`/`DMARC`, attachments, and `<a href="...">` link anchor mismatches) as well as JSON/JSONL/CSV datasets.
2. **Security Signals + TF-IDF N-Grams (`phish_guard.features`)**
   - Combines **16 explicit security signals** (brand display-name spoofing, `From`/`Reply-To` mismatch, SPF/DKIM/DMARC pass or fail, raw IP URLs, punycode/lookalike domains, HTML anchor-vs-href mismatch, URL shorteners, suspicious TLDs, risky attachments, urgency pressure, credential/payment requests) with **unigram + bigram TF-IDF text features**.
3. **Explainable Classifier (`phish_guard.classifier`)**
   - Trains an L2-regularized Logistic Regression model (NumPy Adam optimizer) serialized safely as JSON (`models/phish_model.json`, no `pickle`).
   - Because predictions are linear in feature space ($w^\top x + b$), every email prediction reports the **exact positive log-odds clues pushing toward PHISHING** and **negative clues pushing toward LEGITIMATE**.
4. **Automated Triage & Folder Watching (`phish_guard.cli`)**
   - Auto-trains on first run if `models/phish_model.json` does not exist, supports batch scanning, JSON/Markdown reporting, and automated `watch` mode for incoming `.eml` folders.

---

## Installation

```powershell
git clone https://github.com/Buzan61/phish-guard-ml.git
cd phish-guard-ml
pip install -r requirements.txt
```

## Quick Start

### 1. Train & Evaluate the Classifier
```powershell
python -m phish_guard train
```

### 2. Analyze Sample Emails (with Explainable Clues)
```powershell
python -m phish_guard analyze samples/
```

Export both JSON and Markdown triage reports:
```powershell
python -m phish_guard analyze samples/ --format both --output reports/phish_triage
```

### 3. Automated Folder Watcher
Monitor an inbox drop folder and automatically generate `.triage.json` and `.triage.md` reports for every incoming email:
```powershell
# Run once (great for automation / cron / CI)
python -m phish_guard watch samples/ --out-dir triage_output --once

# Continuous live monitoring
python -m phish_guard watch incoming_emails/ --out-dir triage_output --interval 2
```

---

## Running Tests

```powershell
python -m pytest -v
```

## License

MIT License — Copyright (c) 2026 Buzan61
