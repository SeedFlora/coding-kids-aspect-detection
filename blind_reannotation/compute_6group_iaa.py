"""Compute Cohen's kappa, PABAK, micro-F1, and exact match for blinded 6-group re-annotation."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import numpy as np
from sklearn.metrics import cohen_kappa_score, f1_score

GROUP_LABELS = [
    "curriculum_and_programs",
    "facilities_and_environment",
    "general_experience",
    "learner_experience",
    "service_ops_and_value",
    "teaching_and_instructors",
]


def load_key(path: Path) -> dict[str, set[str]]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    return {r["review_id"]: set(r["groups_verified"]) for r in rows}


def load_csv(path: Path) -> dict[str, list[int]]:
    out = {}
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            rid = row["review_id"].strip()
            out[rid] = [
                1 if str(row.get(g, "")).strip().lower() in ("1", "true", "yes", "y", "x") else 0
                for g in GROUP_LABELS
            ]
    return out


def compare(name: str, y_a: np.ndarray, y_b: np.ndarray) -> dict:
    fa, fb = y_a.ravel(), y_b.ravel()
    per_group = []
    kappas = []
    for j, g in enumerate(GROUP_LABELS):
        aj, bj = y_a[:, j], y_b[:, j]
        k = float(cohen_kappa_score(aj, bj)) if (len(set(aj)) > 1 or len(set(bj)) > 1) else None
        if k is not None and not np.isnan(k):
            kappas.append(k)
        per_group.append(
            {
                "group": g,
                "pos_a": int(aj.sum()),
                "pos_b": int(bj.sum()),
                "agreement": round(float(np.mean(aj == bj)), 4),
                "kappa": None if k is None else round(k, 4),
            }
        )
    return {
        "comparison": name,
        "n_reviews": int(len(y_a)),
        "n_decisions": int(fa.size),
        "raw_agreement": float(np.mean(fa == fb)),
        "pooled_cohen_kappa": float(cohen_kappa_score(fa, fb)),
        "pabak": float(2 * np.mean(fa == fb) - 1),
        "micro_f1": float(f1_score(fa, fb, zero_division=0)),
        "mean_group_kappa": float(np.mean(kappas)) if kappas else None,
        "exact_match": float(np.mean(np.all(y_a == y_b, axis=1))),
        "per_group": per_group,
    }


def main():
    ap = argparse.ArgumentParser(description="Score blinded 6-group aspect re-annotation CSVs.")
    ap.add_argument("--answer-key", type=Path, required=True, help="Local JSONL key with review_id and groups_verified.")
    ap.add_argument("--annotator1", type=Path, required=True, help="Completed CSV from annotator 1.")
    ap.add_argument("--annotator2", type=Path, default=None, help="Optional completed CSV from annotator 2.")
    ap.add_argument("--out", type=Path, default=None, help="Optional output JSON report path.")
    args = ap.parse_args()

    key = load_key(args.answer_key)
    rids = sorted(key)
    y_ref = np.array([[1 if g in key[r] else 0 for g in GROUP_LABELS] for r in rids], dtype=int)
    a1 = load_csv(args.annotator1)
    y1 = np.array([a1[r] for r in rids], dtype=int)
    rep = {"annotator1_vs_frozen": compare("annotator1_vs_frozen", y_ref, y1)}
    if args.annotator2:
        a2 = load_csv(args.annotator2)
        y2 = np.array([a2[r] for r in rids], dtype=int)
        rep["annotator2_vs_frozen"] = compare("annotator2_vs_frozen", y_ref, y2)
        rep["annotator1_vs_annotator2"] = compare("annotator1_vs_annotator2", y1, y2)
    if args.out:
        args.out.write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
