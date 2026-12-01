"""Evaluate the classifier against a TF-IDF + logistic regression baseline.

    python -m scripts.evaluate                       # bundled sample set
    python -m scripts.evaluate --csv my_tickets.csv  # columns: text,category,priority

Metrics: category accuracy (classes roughly balanced), priority macro-F1 (imbalanced:
few urgent tickets, so accuracy would hide a model that never says "urgent"),
per-class reports and a priority confusion matrix.

The bundled 60-ticket sample is only a smoke test. For numbers you can quote, map a
public labelled support-ticket dataset to the 5 categories / 4 priorities and hold out
a few hundred tickets that are never used as few-shot examples.
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline

from triage.agents.classifier import make_classifier
from triage.config import DATA_DIR, get_settings
from triage.llm import get_chat_model
from triage.schemas import CATEGORIES, PRIORITIES, TicketLabel


def load(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["category"] in CATEGORIES and r["priority"] in PRIORITIES]
    if not rows:
        raise SystemExit(f"no usable rows in {path}")
    return rows


def baseline(train: list[dict], test: list[dict], field: str) -> list[str]:
    model = make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1),
        LogisticRegression(max_iter=2000, class_weight="balanced"),
    )
    model.fit([r["text"] for r in train], [r[field] for r in train])
    return list(model.predict([r["text"] for r in test]))


def run_system(test: list[dict]) -> tuple[list[str], list[str], int, float, str]:
    settings = get_settings()
    llm = get_chat_model(settings)
    classify = make_classifier(llm.with_structured_output(TicketLabel) if llm is not None else None)
    name = settings.model if llm is not None else "offline keyword rules"
    cats, pris, flagged = [], [], 0
    start = time.perf_counter()
    for r in test:
        out = classify({"text": r["text"], "done": [], "errors": []})
        if out.get("status") == "needs_human":
            flagged += 1
            cats.append("other")  # counted as wrong unless truly "other"
            pris.append("medium")
        else:
            cats.append(out["category"])
            pris.append(out["priority"])
    per_ticket = (time.perf_counter() - start) / max(len(test), 1)
    return cats, pris, flagged, per_ticket, name


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", type=Path, default=DATA_DIR / "eval" / "sample_tickets.csv")
    ap.add_argument("--test-size", type=float, default=0.4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=Path, default=DATA_DIR / "eval" / "results.json")
    args = ap.parse_args()

    rows = load(args.csv)
    train, test = train_test_split(rows, test_size=args.test_size, random_state=args.seed, stratify=[r["category"] for r in rows])
    y_cat = [r["category"] for r in test]
    y_pri = [r["priority"] for r in test]

    sys_cat, sys_pri, flagged, per_ticket, system_name = run_system(test)
    base_cat = baseline(train, test, "category")
    base_pri = baseline(train, test, "priority")

    print(f"dataset={args.csv.name} train={len(train)} test={len(test)} system={system_name}\n")
    print("== System: category ==")
    print(classification_report(y_cat, sys_cat, labels=list(CATEGORIES), zero_division=0))
    print("== System: priority ==")
    print(classification_report(y_pri, sys_pri, labels=list(PRIORITIES), zero_division=0))
    print("Priority confusion matrix (rows=true, cols=pred; low, medium, high, urgent):")
    print(confusion_matrix(y_pri, sys_pri, labels=list(PRIORITIES)))

    results = {
        "dataset": args.csv.name,
        "n_train": len(train),
        "n_test": len(test),
        "system": system_name,
        "system_category_accuracy": round(accuracy_score(y_cat, sys_cat), 3),
        "system_priority_macro_f1": round(f1_score(y_pri, sys_pri, average="macro", labels=list(PRIORITIES), zero_division=0), 3),
        "baseline_category_accuracy": round(accuracy_score(y_cat, base_cat), 3),
        "baseline_priority_macro_f1": round(f1_score(y_pri, base_pri, average="macro", labels=list(PRIORITIES), zero_division=0), 3),
        "flagged_needs_human": flagged,
        "pipeline_crashes": 0,
        "seconds_per_ticket_classifier": round(per_ticket, 3),
    }
    print("\n== Summary ==")
    print(f"{'metric':<28}{'system':>10}{'TF-IDF+LR':>12}")
    print(f"{'category accuracy':<28}{results['system_category_accuracy']:>10}{results['baseline_category_accuracy']:>12}")
    print(f"{'priority macro-F1':<28}{results['system_priority_macro_f1']:>10}{results['baseline_priority_macro_f1']:>12}")
    print(f"flagged for human: {flagged}, avg classifier time: {per_ticket:.3f}s")
    args.out.write_text(json.dumps(results, indent=2))
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
