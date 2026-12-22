"""Automated CLI for training, evaluating, analyzing, and watching email queues."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from phish_guard.classifier import (
    ExplainablePhishClassifier,
    compute_classification_metrics,
    cross_validate_classifier,
    stratified_split,
)
from phish_guard.email_parser import load_dataset, load_email_inputs, parse_eml_file
from phish_guard.reporter import (
    print_console_results,
    render_json,
    render_markdown,
    write_output_files,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATASET_PATH = REPO_ROOT / "data" / "emails_dataset.jsonl"
DEFAULT_MODEL_PATH = REPO_ROOT / "models" / "phish_model.json"


def train_and_evaluate(
    dataset_path: Path,
    model_out: Path,
    cv_folds: int = 5,
) -> tuple[ExplainablePhishClassifier, Dict[str, object]]:
    """Train classifier on labeled emails, compute holdout + CV metrics, and save model."""
    samples = load_dataset(dataset_path)
    labeled = [s for s in samples if s.label is not None]
    train_set, test_set = stratified_split(labeled, test_ratio=0.25, seed=42)

    eval_clf = ExplainablePhishClassifier().fit(train_set)
    y_true = [int(s.label or 0) for s in test_set]
    y_pred = [1 if eval_clf.predict_proba(s) >= 0.5 else 0 for s in test_set]
    holdout_metrics = compute_classification_metrics(y_true, y_pred)
    cv_metrics = cross_validate_classifier(labeled, folds=cv_folds, seed=42)

    # Fit final production model on the full labeled dataset
    final_clf = ExplainablePhishClassifier().fit(labeled)
    summary_metrics = {
        "dataset": str(dataset_path),
        "total_samples": len(labeled),
        "phishing_samples": sum(1 for s in labeled if s.label == 1),
        "legitimate_samples": sum(1 for s in labeled if s.label == 0),
        "holdout": holdout_metrics,
        "cross_validation": cv_metrics,
    }
    final_clf.training_metrics = summary_metrics
    final_clf.save(model_out)
    return final_clf, summary_metrics


def load_or_autotrain(model_path: Path, dataset_path: Path = DEFAULT_DATASET_PATH) -> ExplainablePhishClassifier:
    """Load saved model or automatically train from the default dataset if absent."""
    if model_path.exists():
        return ExplainablePhishClassifier.load(model_path)
    clf, _ = train_and_evaluate(dataset_path, model_path)
    return clf


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="phish-guard",
        description="Automated & Explainable Phishing Email Detector (TF-IDF + Header/URL Security Signals).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    train_p = sub.add_parser("train", help="Train and evaluate the phishing classifier on labeled emails.")
    train_p.add_argument("--dataset", default=str(DEFAULT_DATASET_PATH), help="Path to labeled JSON/JSONL/CSV dataset")
    train_p.add_argument("--model-out", default=str(DEFAULT_MODEL_PATH), help="Output JSON model path")
    train_p.add_argument("--cv", type=int, default=5, help="Number of cross-validation folds (default: 5)")

    eval_p = sub.add_parser("evaluate", help="Show model metrics and top global phishing vs legitimate clues.")
    eval_p.add_argument("--dataset", default=str(DEFAULT_DATASET_PATH), help="Labeled dataset path")
    eval_p.add_argument("--model", default=str(DEFAULT_MODEL_PATH), help="Model path")
    eval_p.add_argument("--top-n", type=int, default=10, help="Number of top clues per class")

    analyze_p = sub.add_parser("analyze", help="Classify .eml files or email datasets and explain clues.")
    analyze_p.add_argument("paths", nargs="+", help="Email file(s) (.eml/.json/.jsonl/.csv) or directories")
    analyze_p.add_argument("--model", default=str(DEFAULT_MODEL_PATH), help="Trained model JSON path")
    analyze_p.add_argument("--top-clues", type=int, default=6, help="Max clues per direction to display")
    analyze_p.add_argument("--format", choices=["table", "json", "md", "both"], default="table")
    analyze_p.add_argument("--output", help="Output path/prefix when saving JSON/Markdown reports")

    watch_p = sub.add_parser("watch", help="Automatically monitor an inbox folder and triage new .eml/JSON emails.")
    watch_p.add_argument("inbox_dir", help="Directory to watch for incoming .eml or .json/.jsonl emails")
    watch_p.add_argument("--out-dir", default="triage_output", help="Directory where triage JSON/MD reports are saved")
    watch_p.add_argument("--model", default=str(DEFAULT_MODEL_PATH), help="Trained model JSON path")
    watch_p.add_argument("--interval", type=float, default=2.0, help="Polling interval in seconds")
    watch_p.add_argument("--once", action="store_true", help="Process current files once and exit")

    return parser


def _print_train_summary(clf: ExplainablePhishClassifier, metrics: Dict[str, object]) -> None:
    con = Console()
    ho = metrics["holdout"]
    cv = metrics["cross_validation"]
    con.print(
        Panel.fit(
            (
                f"[bold green]Model Trained Successfully[/bold green]\n"
                f"Samples: {metrics['total_samples']} "
                f"(Phishing={metrics['phishing_samples']}, Legitimate={metrics['legitimate_samples']})\n"
                f"Holdout (25%): Accuracy={ho['accuracy']:.1%} | Precision={ho['precision']:.1%} | "
                f"Recall={ho['recall']:.1%} | F1={ho['f1']:.1%}\n"
                f"{cv['folds']}-Fold CV: Accuracy={cv['accuracy']:.1%} | Precision={cv['precision']:.1%} | "
                f"Recall={cv['recall']:.1%} | F1={cv['f1']:.1%}"
            ),
            title="PhishGuard ML Training Summary",
        )
    )

    clues = clf.global_top_clues(top_n=8)
    table = Table(title="Top Learned Global Clues")
    table.add_column("Class", style="bold")
    table.add_column("Feature")
    table.add_column("Weight", justify="right")
    table.add_column("Meaning")
    for item in clues["top_phishing_indicators"]:
        table.add_row("[red]PHISHING[/red]", item["feature"], f"+{item['weight']:.3f}", item["meaning"])
    for item in clues["top_legitimate_indicators"]:
        table.add_row("[green]LEGITIMATE[/green]", item["feature"], f"{item['weight']:.3f}", item["meaning"])
    con.print(table)


def run_watch_cycle(
    inbox_dir: Path,
    out_dir: Path,
    clf: ExplainablePhishClassifier,
    processed: set[str],
    top_clues: int = 6,
) -> int:
    """Process any unseen .eml/.json/.jsonl files in inbox_dir and write triage reports."""
    out_dir.mkdir(parents=True, exist_ok=True)
    count = 0
    for child in sorted(inbox_dir.iterdir()):
        if not child.is_file():
            continue
        if child.suffix.lower() not in {".eml", ".json", ".jsonl"}:
            continue
        key = str(child.resolve())
        if key in processed:
            continue

        if child.suffix.lower() == ".eml":
            samples = [parse_eml_file(child)]
        else:
            samples = load_dataset(child)

        results = [clf.predict_and_explain(s, top_clues=top_clues) for s in samples]
        base = out_dir / f"{child.stem}.triage"
        write_output_files(results, "both", str(base))
        print_console_results(results)
        processed.add(key)
        count += len(results)
    return count


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "train":
        clf, metrics = train_and_evaluate(Path(args.dataset), Path(args.model_out), cv_folds=args.cv)
        _print_train_summary(clf, metrics)
        return 0

    if args.command == "evaluate":
        clf = load_or_autotrain(Path(args.model), Path(args.dataset))
        if not clf.training_metrics:
            clf, metrics = train_and_evaluate(Path(args.dataset), Path(args.model))
        else:
            metrics = clf.training_metrics
        _print_train_summary(clf, metrics)
        return 0

    if args.command == "analyze":
        clf = load_or_autotrain(Path(args.model))
        samples = load_email_inputs(args.paths)
        results = [clf.predict_and_explain(s, top_clues=args.top_clues) for s in samples]
        if args.output and args.format in {"json", "md", "both"}:
            for p in write_output_files(results, args.format, args.output):
                print(f"Wrote report: {p}")
            return 0
        if args.format == "json":
            print(render_json(results))
        elif args.format == "md":
            print(render_markdown(results))
        elif args.format == "both":
            print(render_markdown(results))
            print("\n--- JSON ---\n")
            print(render_json(results))
        else:
            print_console_results(results)
        return 0

    if args.command == "watch":
        inbox = Path(args.inbox_dir)
        inbox.mkdir(parents=True, exist_ok=True)
        out_dir = Path(args.out_dir)
        clf = load_or_autotrain(Path(args.model))
        processed: set[str] = set()
        if args.once:
            run_watch_cycle(inbox, out_dir, clf, processed)
            return 0

        print(f"Watching '{inbox}' every {args.interval}s (Ctrl+C to stop)...")
        try:
            while True:
                run_watch_cycle(inbox, out_dir, clf, processed)
                time.sleep(args.interval)
        except KeyboardInterrupt:
            return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
