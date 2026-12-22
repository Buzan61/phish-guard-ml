"""Console, JSON, and Markdown explainable reporting for PhishGuard ML."""

from __future__ import annotations

import json
from pathlib import Path
from typing import List

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from phish_guard.models import PredictionResult


def render_json(results: List[PredictionResult]) -> str:
    """Serialize prediction results and feature clues to JSON."""
    payload = {
        "total_analyzed": len(results),
        "summary": {
            "PHISHING": sum(1 for r in results if r.verdict == "PHISHING"),
            "SUSPICIOUS": sum(1 for r in results if r.verdict == "SUSPICIOUS"),
            "LEGITIMATE": sum(1 for r in results if r.verdict == "LEGITIMATE"),
        },
        "results": [r.to_dict() for r in results],
    }
    return json.dumps(payload, indent=2)


def render_markdown(results: List[PredictionResult]) -> str:
    """Render a detailed Markdown triage report showing clues for each email."""
    lines = [
        "# PhishGuard ML — Explainable Email Triage Report",
        "",
        f"- **Emails Analyzed:** {len(results)}",
        f"- **PHISHING:** {sum(1 for r in results if r.verdict == 'PHISHING')}",
        f"- **SUSPICIOUS:** {sum(1 for r in results if r.verdict == 'SUSPICIOUS')}",
        f"- **LEGITIMATE:** {sum(1 for r in results if r.verdict == 'LEGITIMATE')}",
        "",
    ]

    for res in results:
        lines.extend([
            f"## [{res.verdict}] {res.subject or '(no subject)'}",
            f"- **Source:** `{res.source}`",
            f"- **Sender:** `{res.sender or '-'}`",
            f"- **Phishing Probability:** `{res.phishing_probability:.1%}` | **Legitimate Probability:** `{res.legitimate_probability:.1%}`",
            f"- **Summary:** {res.summary_explanation}",
            "",
        ])

        if res.phishing_clues:
            lines.extend([
                "### Clues Pushing Toward PHISHING",
                "",
                "| Feature | Log-Odds Contribution | Clue Explanation |",
                "|---|---:|---|",
            ])
            for c in res.phishing_clues:
                lines.append(f"| `{c.feature}` | `+{c.contribution:.4f}` | {c.explanation} |")
            lines.append("")

        if res.legitimate_clues:
            lines.extend([
                "### Clues Pushing Toward LEGITIMATE",
                "",
                "| Feature | Log-Odds Contribution | Clue Explanation |",
                "|---|---:|---|",
            ])
            for c in res.legitimate_clues:
                lines.append(f"| `{c.feature}` | `{c.contribution:.4f}` | {c.explanation} |")
            lines.append("")

        if res.extracted_urls:
            lines.append(f"- **Extracted URLs:** {', '.join(f'`{u}`' for u in res.extracted_urls)}")
        if res.attachments:
            lines.append(f"- **Attachments:** {', '.join(f'`{a}`' for a in res.attachments)}")
        lines.append("")

    return "\n".join(lines)


def print_console_results(results: List[PredictionResult], console: Console | None = None) -> None:
    """Print explainable verdicts and feature clues to the terminal."""
    con = console or Console()
    for res in results:
        color = "red" if res.verdict == "PHISHING" else ("yellow" if res.verdict == "SUSPICIOUS" else "green")
        con.print(
            Panel.fit(
                (
                    f"[bold {color}]Verdict: {res.verdict}[/bold {color}] "
                    f"(Phishing: [bold]{res.phishing_probability:.1%}[/bold] | "
                    f"Legitimate: [bold]{res.legitimate_probability:.1%}[/bold])\n"
                    f"Source: {res.source}\n"
                    f"Sender: {res.sender or '-'}\n"
                    f"Subject: {res.subject or '(no subject)'}\n"
                    f"Why: {res.summary_explanation}"
                ),
                title="Email Classification & Explanation",
            )
        )

        table = Table(title="Top Clues Driving This Verdict")
        table.add_column("Direction", style="bold")
        table.add_column("Feature")
        table.add_column("Weight Impact", justify="right")
        table.add_column("Explanation")

        for c in res.phishing_clues:
            table.add_row("[red]PHISHING[/red]", c.feature, f"+{c.contribution:.3f}", c.explanation)
        for c in res.legitimate_clues:
            table.add_row("[green]LEGITIMATE[/green]", c.feature, f"{c.contribution:.3f}", c.explanation)

        if res.phishing_clues or res.legitimate_clues:
            con.print(table)


def write_output_files(results: List[PredictionResult], fmt: str, output_base: str) -> List[str]:
    """Save JSON and/or Markdown triage reports."""
    written: List[str] = []
    base = Path(output_base)
    base.parent.mkdir(parents=True, exist_ok=True)
    if fmt in {"json", "both"}:
        p = base if base.suffix == ".json" else Path(f"{output_base}.json")
        p.write_text(render_json(results), encoding="utf-8")
        written.append(str(p))
    if fmt in {"md", "both"}:
        p = base if base.suffix == ".md" else Path(f"{output_base}.md")
        p.write_text(render_markdown(results), encoding="utf-8")
        written.append(str(p))
    return written
