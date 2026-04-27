"""Compute ROUGE scores for before/after inference results."""

from __future__ import annotations

import json
from pathlib import Path


def compute_rouge(predictions: list[str], references: list[str]) -> dict[str, float]:
    from rouge_score import rouge_scorer as rs

    scorer = rs.RougeScorer(["rouge1", "rougeL"], use_stemmer=True)
    r1_scores, rl_scores = [], []
    for pred, ref in zip(predictions, references):
        s = scorer.score(ref, pred)
        r1_scores.append(s["rouge1"].fmeasure)
        rl_scores.append(s["rougeL"].fmeasure)
    return {
        "rouge1": sum(r1_scores) / len(r1_scores),
        "rougeL": sum(rl_scores) / len(rl_scores),
    }


def evaluate_and_print(
    before_path: str,
    after_path: str,
    reference_path: str | None = None,
) -> None:
    with open(before_path) as f:
        before = json.load(f)
    with open(after_path) as f:
        after = json.load(f)

    # If no reference, compare after vs before (self-comparison gives insight on change magnitude)
    before_texts = [r["response"] for r in before]
    after_texts = [r["response"] for r in after]

    if reference_path and Path(reference_path).exists():
        with open(reference_path) as f:
            refs = [r["response"] for r in json.load(f)]
        b_scores = compute_rouge(before_texts, refs)
        a_scores = compute_rouge(after_texts, refs)
        label = "vs reference"
    else:
        # Compare how much the responses changed
        b_scores = {"rouge1": 0.0, "rougeL": 0.0}
        a_scores = compute_rouge(after_texts, before_texts)
        label = "after vs before (change magnitude)"

    print("\n" + "=" * 55)
    print(f"ROUGE Evaluation ({label})")
    print("=" * 55)
    print(f"{'Metric':<12} {'Before':>10} {'After':>10} {'Delta':>10}")
    print("-" * 55)
    for metric in ["rouge1", "rougeL"]:
        delta = a_scores[metric] - b_scores[metric]
        sign = "+" if delta >= 0 else ""
        print(
            f"{metric:<12} {b_scores[metric]:>10.4f} {a_scores[metric]:>10.4f} "
            f"{sign}{delta:>9.4f}"
        )
    print("=" * 55)
