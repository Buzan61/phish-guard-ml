"""Trainable, explainable Logistic Regression + TF-IDF phishing classifier."""

from __future__ import annotations

import json
import math
import random
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from phish_guard.features import (
    STRUCTURAL_FEATURE_NAMES,
    explain_feature,
    extract_combined_tokens_and_security,
)
from phish_guard.models import EmailSample, FeatureClue, PredictionResult


def _sigmoid(z: np.ndarray) -> np.ndarray:
    z_clipped = np.clip(z, -35.0, 35.0)
    return 1.0 / (1.0 + np.exp(-z_clipped))


class ExplainablePhishClassifier:
    """L2-regularized Logistic Regression on TF-IDF n-grams + security header/URL features."""

    def __init__(
        self,
        max_vocab: int = 2000,
        min_df: int = 2,
        l2_reg: float = 0.01,
        learning_rate: float = 0.35,
        epochs: int = 450,
    ) -> None:
        self.max_vocab = max_vocab
        self.min_df = min_df
        self.l2_reg = l2_reg
        self.learning_rate = learning_rate
        self.epochs = epochs

        self.feature_names: List[str] = []
        self.token_idf: Dict[str, float] = {}
        self.weights: np.ndarray = np.zeros(0, dtype=np.float64)
        self.bias: float = 0.0
        self.training_metrics: Dict[str, Any] = {}

    def _fit_vectorizer(self, samples: List[EmailSample]) -> None:
        df_counts: Counter[str] = Counter()
        total_docs = max(1, len(samples))
        for s in samples:
            _, tokens = extract_combined_tokens_and_security(s)
            for tok in set(tokens):
                df_counts[tok] += 1

        effective_min_df = self.min_df if len(samples) >= 8 else 1
        kept_tokens = [
            tok for tok, cnt in df_counts.most_common() if cnt >= effective_min_df
        ][: self.max_vocab]

        self.token_idf = {
            tok: math.log((1.0 + total_docs) / (1.0 + df_counts[tok])) + 1.0
            for tok in kept_tokens
        }
        self.feature_names = list(STRUCTURAL_FEATURE_NAMES) + kept_tokens

    def vectorize(self, sample: EmailSample) -> np.ndarray:
        """Convert an EmailSample into a dense feature vector matching self.feature_names."""
        sec_feats, tokens = extract_combined_tokens_and_security(sample)
        vec = np.zeros(len(self.feature_names), dtype=np.float64)

        num_sec = len(STRUCTURAL_FEATURE_NAMES)
        for idx, fname in enumerate(STRUCTURAL_FEATURE_NAMES):
            # Scale structural security features to balance with unit-norm TF-IDF block
            vec[idx] = sec_feats.get(fname, 0.0) * 1.5

        if tokens and len(self.feature_names) > num_sec:
            tf_counts = Counter(tokens)
            token_index = {name: i for i, name in enumerate(self.feature_names[num_sec:], start=num_sec)}
            tfidf_slice = np.zeros(len(self.feature_names) - num_sec, dtype=np.float64)
            for tok, cnt in tf_counts.items():
                if tok in token_index:
                    j = token_index[tok] - num_sec
                    tfidf_slice[j] = (1.0 + math.log(cnt)) * self.token_idf[tok]
            norm = np.linalg.norm(tfidf_slice)
            if norm > 0:
                tfidf_slice /= norm
            vec[num_sec:] = tfidf_slice

        return vec

    def fit(self, samples: List[EmailSample]) -> "ExplainablePhishClassifier":
        """Fit TF-IDF vocabulary and Logistic Regression weights via Adam gradient descent."""
        labeled = [s for s in samples if s.label is not None]
        if len(labeled) < 4:
            raise ValueError("Need at least 4 labeled email samples to train classifier.")

        self._fit_vectorizer(labeled)
        X = np.vstack([self.vectorize(s) for s in labeled])
        y = np.array([int(s.label) for s in labeled], dtype=np.float64)

        n_samples, n_features = X.shape
        w = np.zeros(n_features, dtype=np.float64)
        b = 0.0

        # Adam optimizer state
        m_w = np.zeros(n_features, dtype=np.float64)
        v_w = np.zeros(n_features, dtype=np.float64)
        m_b = 0.0
        v_b = 0.0
        beta1, beta2, eps = 0.9, 0.999, 1e-8

        for step in range(1, self.epochs + 1):
            preds = _sigmoid(X @ w + b)
            err = preds - y
            grad_w = (X.T @ err) / n_samples + self.l2_reg * w
            grad_b = float(np.mean(err))

            m_w = beta1 * m_w + (1.0 - beta1) * grad_w
            v_w = beta2 * v_w + (1.0 - beta2) * (grad_w ** 2)
            m_b = beta1 * m_b + (1.0 - beta1) * grad_b
            v_b = beta2 * v_b + (1.0 - beta2) * (grad_b ** 2)

            m_w_hat = m_w / (1.0 - beta1 ** step)
            v_w_hat = v_w / (1.0 - beta2 ** step)
            m_b_hat = m_b / (1.0 - beta1 ** step)
            v_b_hat = v_b / (1.0 - beta2 ** step)

            w -= self.learning_rate * m_w_hat / (np.sqrt(v_w_hat) + eps)
            b -= self.learning_rate * m_b_hat / (math.sqrt(v_b_hat) + eps)

        self.weights = w
        self.bias = b
        return self

    def predict_proba(self, sample: EmailSample) -> float:
        """Return calibrated probability P(phishing | sample)."""
        vec = self.vectorize(sample)
        logit = float(np.dot(self.weights, vec) + self.bias)
        return float(_sigmoid(np.array([logit]))[0])

    def predict_and_explain(self, sample: EmailSample, top_clues: int = 6) -> PredictionResult:
        """Classify an email and return exact feature-contribution clues."""
        vec = self.vectorize(sample)
        contribs = self.weights * vec
        logit = float(np.sum(contribs) + self.bias)
        p_phish = float(_sigmoid(np.array([logit]))[0])
        p_legit = 1.0 - p_phish

        if p_phish >= 0.70:
            verdict = "PHISHING"
        elif p_phish >= 0.45:
            verdict = "SUSPICIOUS"
        else:
            verdict = "LEGITIMATE"

        predicted_label = 1 if p_phish >= 0.50 else 0
        confidence = max(p_phish, p_legit)

        phishing_clues: List[FeatureClue] = []
        legitimate_clues: List[FeatureClue] = []

        for idx, val in enumerate(vec):
            if val == 0.0:
                continue
            c = float(contribs[idx])
            if abs(c) < 1e-4:
                continue
            fname = self.feature_names[idx]
            if c > 0:
                phishing_clues.append(
                    FeatureClue(
                        feature=fname,
                        direction="phishing",
                        contribution=round(c, 4),
                        value=round(float(val), 4),
                        explanation=explain_feature(fname, "phishing"),
                    )
                )
            else:
                legitimate_clues.append(
                    FeatureClue(
                        feature=fname,
                        direction="legitimate",
                        contribution=round(c, 4),
                        value=round(float(val), 4),
                        explanation=explain_feature(fname, "legitimate"),
                    )
                )

        phishing_clues.sort(key=lambda x: -x.contribution)
        legitimate_clues.sort(key=lambda x: x.contribution)

        phishing_clues = phishing_clues[:top_clues]
        legitimate_clues = legitimate_clues[:top_clues]

        if verdict in {"PHISHING", "SUSPICIOUS"} and phishing_clues:
            reasons = "; ".join(c.explanation for c in phishing_clues[:3])
            summary = f"Classified as {verdict} ({p_phish:.1%} phishing probability). Key clues: {reasons}."
        elif legitimate_clues:
            reasons = "; ".join(c.explanation for c in legitimate_clues[:3])
            summary = f"Classified as {verdict} ({p_legit:.1%} legitimate probability). Key clues: {reasons}."
        else:
            summary = f"Classified as {verdict} ({p_phish:.1%} phishing probability)."

        return PredictionResult(
            source=sample.source,
            subject=sample.subject,
            sender=sample.sender,
            verdict=verdict,
            predicted_label=predicted_label,
            phishing_probability=round(p_phish, 4),
            legitimate_probability=round(p_legit, 4),
            confidence=round(confidence, 4),
            phishing_clues=phishing_clues,
            legitimate_clues=legitimate_clues,
            extracted_urls=[lk.url for lk in sample.links],
            attachments=list(sample.attachments),
            summary_explanation=summary,
        )

    def global_top_clues(self, top_n: int = 12) -> Dict[str, List[Dict[str, Any]]]:
        """Return globally highest-weighted phishing and legitimate clues learned."""
        pairs = list(zip(self.feature_names, self.weights.tolist()))
        phish = sorted(pairs, key=lambda kv: -kv[1])[:top_n]
        legit = sorted(pairs, key=lambda kv: kv[1])[:top_n]
        return {
            "top_phishing_indicators": [
                {"feature": k, "weight": round(v, 4), "meaning": explain_feature(k, "phishing")}
                for k, v in phish if v > 0
            ],
            "top_legitimate_indicators": [
                {"feature": k, "weight": round(v, 4), "meaning": explain_feature(k, "legitimate")}
                for k, v in legit if v < 0
            ],
        }

    def save(self, path: Path) -> None:
        """Persist trained model cleanly as JSON (no pickle)."""
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": 1,
            "max_vocab": self.max_vocab,
            "min_df": self.min_df,
            "l2_reg": self.l2_reg,
            "feature_names": self.feature_names,
            "token_idf": self.token_idf,
            "weights": self.weights.tolist(),
            "bias": self.bias,
            "training_metrics": self.training_metrics,
        }
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "ExplainablePhishClassifier":
        """Load a JSON-serialized model."""
        data = json.loads(path.read_text(encoding="utf-8"))
        model = cls(
            max_vocab=int(data.get("max_vocab", 2000)),
            min_df=int(data.get("min_df", 2)),
            l2_reg=float(data.get("l2_reg", 0.01)),
        )
        model.feature_names = list(data["feature_names"])
        model.token_idf = {k: float(v) for k, v in data["token_idf"].items()}
        model.weights = np.array(data["weights"], dtype=np.float64)
        model.bias = float(data["bias"])
        model.training_metrics = dict(data.get("training_metrics", {}))
        return model


def compute_classification_metrics(y_true: List[int], y_pred: List[int]) -> Dict[str, Any]:
    """Compute accuracy, precision, recall, F1, and confusion matrix."""
    tp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 1 and yp == 1)
    tn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 0 and yp == 0)
    fp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 0 and yp == 1)
    fn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 1 and yp == 0)

    total = max(1, len(y_true))
    accuracy = (tp + tn) / total
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    return {
        "samples": len(y_true),
        "accuracy": round(accuracy, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "confusion_matrix": {"tp": tp, "tn": tn, "fp": fp, "fn": fn},
    }


def stratified_split(
    samples: List[EmailSample],
    test_ratio: float = 0.25,
    seed: int = 42,
) -> Tuple[List[EmailSample], List[EmailSample]]:
    """Split labeled emails into stratified train/test sets."""
    rng = random.Random(seed)
    pos = [s for s in samples if s.label == 1]
    neg = [s for s in samples if s.label == 0]
    rng.shuffle(pos)
    rng.shuffle(neg)

    p_cut = max(1, int(len(pos) * test_ratio))
    n_cut = max(1, int(len(neg) * test_ratio))

    test_set = pos[:p_cut] + neg[:n_cut]
    train_set = pos[p_cut:] + neg[n_cut:]
    rng.shuffle(train_set)
    rng.shuffle(test_set)
    return train_set, test_set


def cross_validate_classifier(
    samples: List[EmailSample],
    folds: int = 5,
    seed: int = 42,
) -> Dict[str, Any]:
    """Run stratified k-fold cross-validation and return averaged metrics."""
    rng = random.Random(seed)
    pos = [s for s in samples if s.label == 1]
    neg = [s for s in samples if s.label == 0]
    rng.shuffle(pos)
    rng.shuffle(neg)

    k = max(2, min(folds, len(pos), len(neg)))
    fold_buckets: List[List[EmailSample]] = [[] for _ in range(k)]
    for i, item in enumerate(pos):
        fold_buckets[i % k].append(item)
    for i, item in enumerate(neg):
        fold_buckets[i % k].append(item)

    all_true: List[int] = []
    all_pred: List[int] = []
    for i in range(k):
        test_fold = fold_buckets[i]
        train_fold = [item for j, b in enumerate(fold_buckets) if j != i for item in b]
        clf = ExplainablePhishClassifier().fit(train_fold)
        for item in test_fold:
            prob = clf.predict_proba(item)
            all_true.append(int(item.label or 0))
            all_pred.append(1 if prob >= 0.5 else 0)

    metrics = compute_classification_metrics(all_true, all_pred)
    metrics["folds"] = k
    return metrics
