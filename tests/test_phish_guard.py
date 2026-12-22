"""Tests for PhishGuard ML."""

from __future__ import annotations

import json
from pathlib import Path

from phish_guard.classifier import ExplainablePhishClassifier
from phish_guard.cli import DEFAULT_DATASET_PATH, main, train_and_evaluate
from phish_guard.email_parser import load_dataset, parse_eml_file, sample_from_dict
from phish_guard.features import extract_structural_features
from phish_guard.reporter import render_json, render_markdown

SAMPLES_DIR = Path(__file__).resolve().parent.parent / "samples"


def test_parse_eml_extracts_headers_anchor_mismatch_and_attachments():
    m365 = parse_eml_file(SAMPLES_DIR / "phishing_m365.eml")
    assert m365.sender == "alerts@micros0ft-support.xyz"
    assert m365.reply_to == "harvest-desk@verify-mail-now.top"
    assert m365.spf_status == "fail"
    assert m365.dkim_status == "fail"
    assert m365.dmarc_status == "fail"
    assert any(lk.domain == "micros0ft-auth-portal.xyz" and lk.anchor_domain == "login.microsoft.com" for lk in m365.links)

    bec = parse_eml_file(SAMPLES_DIR / "phishing_bec_invoice.eml")
    assert "Overdue_Invoice_9021.html" in bec.attachments
    assert bec.spf_status == "softfail"

    legit = parse_eml_file(SAMPLES_DIR / "legit_github_pr.eml")
    assert legit.spf_status == "pass"
    assert legit.dkim_status == "pass"
    assert legit.dmarc_status == "pass"


def test_structural_security_features():
    m365 = parse_eml_file(SAMPLES_DIR / "phishing_m365.eml")
    feats = extract_structural_features(m365)
    assert feats["sec:from_reply_to_mismatch"] == 1.0
    assert feats["sec:display_brand_spoof"] == 1.0
    assert feats["sec:auth_spf_fail"] == 1.0
    assert feats["sec:has_punycode_or_lookalike"] == 1.0
    assert feats["sec:has_href_anchor_mismatch"] == 1.0
    assert feats["sec:has_suspicious_tld"] == 1.0
    assert feats["sec:urgency_cues"] > 0.0

    legit = parse_eml_file(SAMPLES_DIR / "legit_github_pr.eml")
    legit_feats = extract_structural_features(legit)
    assert legit_feats["sec:auth_all_pass"] == 1.0
    assert legit_feats["sec:from_reply_to_mismatch"] == 0.0
    assert legit_feats["sec:display_brand_spoof"] == 0.0

    ip_sample = sample_from_dict({
        "sender": "admin@test.tk",
        "subject": "OTP",
        "body": "Visit http://192.0.2.5/login and https://bit.ly/abc",
        "attachments": ["payload.xlsm"],
    })
    ip_feats = extract_structural_features(ip_sample)
    assert ip_feats["sec:has_ip_url"] == 1.0
    assert ip_feats["sec:has_url_shortener"] == 1.0
    assert ip_feats["sec:risky_attachment"] == 1.0


def test_train_evaluate_and_json_roundtrip(tmp_path):
    model_path = tmp_path / "phish_model.json"
    clf, metrics = train_and_evaluate(DEFAULT_DATASET_PATH, model_path, cv_folds=5)
    assert model_path.exists()
    assert metrics["total_samples"] >= 60
    assert metrics["holdout"]["accuracy"] >= 0.90
    assert metrics["cross_validation"]["f1"] >= 0.90

    reloaded = ExplainablePhishClassifier.load(model_path)
    m365 = parse_eml_file(SAMPLES_DIR / "phishing_m365.eml")
    assert abs(clf.predict_proba(m365) - reloaded.predict_proba(m365)) < 1e-9

    clues = reloaded.global_top_clues(top_n=8)
    assert len(clues["top_phishing_indicators"]) > 0
    assert len(clues["top_legitimate_indicators"]) > 0


def test_explainable_predictions_on_sample_emls(tmp_path):
    model_path = tmp_path / "phish_model.json"
    clf, _ = train_and_evaluate(DEFAULT_DATASET_PATH, model_path, cv_folds=5)

    res_m365 = clf.predict_and_explain(parse_eml_file(SAMPLES_DIR / "phishing_m365.eml"))
    assert res_m365.verdict == "PHISHING"
    assert res_m365.phishing_probability >= 0.70
    assert len(res_m365.phishing_clues) > 0
    assert any("sec:" in c.feature for c in res_m365.phishing_clues)

    res_bec = clf.predict_and_explain(parse_eml_file(SAMPLES_DIR / "phishing_bec_invoice.eml"))
    assert res_bec.verdict == "PHISHING"
    assert len(res_bec.phishing_clues) > 0

    res_legit = clf.predict_and_explain(parse_eml_file(SAMPLES_DIR / "legit_github_pr.eml"))
    assert res_legit.verdict == "LEGITIMATE"
    assert res_legit.legitimate_probability > 0.70
    assert len(res_legit.legitimate_clues) > 0

    md = render_markdown([res_m365, res_legit])
    js = json.loads(render_json([res_m365, res_legit]))
    assert "Clues Pushing Toward PHISHING" in md
    assert "Clues Pushing Toward LEGITIMATE" in md
    assert js["summary"]["PHISHING"] == 1
    assert js["summary"]["LEGITIMATE"] == 1


def test_cli_autotrain_analyze_and_watch_once(tmp_path):
    model_path = tmp_path / "auto_model.json"
    out_prefix = tmp_path / "reports" / "triage"
    rc = main([
        "analyze",
        str(SAMPLES_DIR),
        "--model",
        str(model_path),
        "--format",
        "both",
        "--output",
        str(out_prefix),
    ])
    assert rc == 0
    assert model_path.exists()
    assert (tmp_path / "reports" / "triage.json").exists()
    assert (tmp_path / "reports" / "triage.md").exists()

    watch_out = tmp_path / "watch_out"
    rc2 = main([
        "watch",
        str(SAMPLES_DIR),
        "--out-dir",
        str(watch_out),
        "--model",
        str(model_path),
        "--once",
    ])
    assert rc2 == 0
    assert (watch_out / "phishing_m365.triage.json").exists()
    assert (watch_out / "legit_github_pr.triage.md").exists()
