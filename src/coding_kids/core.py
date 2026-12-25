"""Leakage-controlled splitting, fitting, thresholding, and evaluation primitives."""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import hashlib
import json
import unicodedata
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score


def read_jsonl(path: str | Path) -> list[dict]:
    return [json.loads(x) for x in Path(path).read_text(encoding="utf-8-sig").splitlines() if x.strip()]


def dump_json(path: str | Path, obj) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def write_jsonl(path: str | Path, rows: list[dict]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def duplicate_family_hash(text: str) -> str:
    """Normalized Unicode NFC + casefold + collapsed whitespace SHA-256 family key."""
    norm = " ".join(unicodedata.normalize("NFC", text).casefold().split())
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()


def load_config(path: str | Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def load_data(data_path: str | Path, labels_path: str | Path):
    rows = read_jsonl(data_path)
    labels = json.loads(Path(labels_path).read_text(encoding="utf-8-sig"))
    if isinstance(labels, dict):
        labels = labels.get("labels", labels.get("aspects", list(labels)))
    assert len(labels) == 21 and labels == sorted(labels), labels
    index = {r["review_id"]: i for i, r in enumerate(rows)}
    assert len(index) == len(rows)
    y = np.array([[int(label in r["aspects_verified"]) for label in labels] for r in rows], dtype=np.uint8)
    return rows, labels, index, y


def checked_split(split: dict, rows: list[dict], index: dict[str, int]):
    """Assert zero ID overlap, zero duplicate-family overlap, zero branch overlap, and provider holdout."""
    sets = [set(split[k]) for k in ("fit_ids", "validation_ids", "test_ids")]
    assert not (sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2]), "Overlapping review IDs across splits"
    for ids in sets:
        assert all(rows[index[i]]["supervised_evaluation_eligible"] for i in ids)
        assert all(rows[index[i]]["gold_status"] == "HUMAN_VERIFIED" for i in ids)
    families = [{rows[index[i]]["duplicate_family"] for i in ids} for ids in sets]
    assert not (families[0] & families[1] or families[0] & families[2] or families[1] & families[2]), "Duplicate-family leak"
    assert all(rows[index[i]]["provider"] != split["provider"] for i in sets[0] | sets[1])
    assert all(rows[index[i]]["provider"] == split["provider"] for i in sets[2])
    fit_branches = {rows[index[i]]["branch_key"] for i in sets[0]}
    val_branches = {rows[index[i]]["branch_key"] for i in sets[1]}
    assert not (fit_branches & val_branches), "Branch leak between fit and validation"
    return [np.array([index[i] for i in split[k]], dtype=int) for k in ("fit_ids", "validation_ids", "test_ids")]


def get_texts(rows: list[dict], ids: np.ndarray, view: str) -> list[str]:
    key = {"raw": "text_model", "masked": "text_entity_masked"}[view]
    return [rows[int(i)][key] for i in ids]


class BinaryHeads:
    """Independent deterministic L-BFGS binary heads with explicit absent-class handling."""

    def __init__(self, C: float = 1.0, weighted: bool = False, max_iter: int = 1000, tol: float = 1e-6):
        self.C = C
        self.weighted = weighted
        self.max_iter = max_iter
        self.tol = tol

    def fit(self, x, y: np.ndarray, fit_ids: list[str]):
        assert len(x.shape) == 2 and x.shape[0] == len(y) == len(fit_ids)
        self.fit_ids_ = list(fit_ids)
        self.heads_ = []
        self.head_status_ = []
        self.support_ = y.sum(axis=0).astype(int).tolist()
        for j in range(y.shape[1]):
            values = np.unique(y[:, j])
            if len(values) == 1:
                self.heads_.append(float(values[0]))
                self.head_status_.append("UNSEEN_LABEL_IN_FIT" if values[0] == 0 else "ONLY_POSITIVE_IN_FIT")
            else:
                head = LogisticRegression(
                    C=self.C,
                    solver="lbfgs",
                    class_weight="balanced" if self.weighted else None,
                    max_iter=self.max_iter,
                    tol=self.tol,
                )
                head.fit(x, y[:, j])
                self.heads_.append(head)
                self.head_status_.append("FIT")
        return self

    def predict_proba(self, x) -> np.ndarray:
        return np.column_stack(
            [np.full(x.shape[0], h) if isinstance(h, float) else h.predict_proba(x)[:, 1] for h in self.heads_]
        )


def confusion(y: np.ndarray, pred: np.ndarray) -> np.ndarray:
    yy = np.asarray(y, dtype=bool)
    pp = np.asarray(pred, dtype=bool)
    return np.stack([(yy & pp).sum(0), (~yy & pp).sum(0), (yy & ~pp).sum(0), (~yy & ~pp).sum(0)], axis=1)


def micro_f1(y: np.ndarray, pred: np.ndarray) -> float:
    tp, fp, fn, _ = confusion(y, pred).sum(0)
    return float(2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) else 0.0


def select_thresholds(y: np.ndarray, proba: np.ndarray, cfg: dict):
    grid = cfg["threshold_grid"]
    global_t = max(grid, key=lambda t: (micro_f1(y, proba >= t), -abs(t - 0.5), t))
    thresholds = np.full(y.shape[1], global_t, dtype=float)
    eligible = []
    for j in range(y.shape[1]):
        pos = int(y[:, j].sum())
        neg = len(y) - pos
        if pos >= cfg["per_label_min_positive"] and neg >= cfg["per_label_min_negative"]:
            thresholds[j] = max(grid, key=lambda t: (micro_f1(y[:, [j]], proba[:, [j]] >= t), -abs(t - 0.5), t))
            eligible.append(j)
    return float(global_t), thresholds, eligible


def metrics(y: np.ndarray, pred: np.ndarray, proba: np.ndarray, labels: list[str]) -> dict:
    conf = confusion(y, pred)
    per_label = []
    for j, label in enumerate(labels):
        tp, fp, fn, tn = map(int, conf[j])
        support = tp + fn
        precision = tp / (tp + fp) if tp + fp else None
        recall = tp / support if support else None
        f1 = 2 * tp / (2 * tp + fp + fn) if support else None
        ap = float(average_precision_score(y[:, j], proba[:, j])) if support and support < len(y) else None
        per_label.append(
            dict(
                aspect=label,
                support=support,
                tp=tp,
                fp=fp,
                fn=fn,
                tn=tn,
                precision=precision,
                recall=recall,
                f1=f1,
                average_precision=ap,
            )
        )
    union = np.logical_or(y, pred).sum(1)
    inter = np.logical_and(y, pred).sum(1)
    macro_values = [x["f1"] for x in per_label if x["f1"] is not None]
    aps = [x["average_precision"] for x in per_label if x["average_precision"] is not None]
    return dict(
        n=len(y),
        micro_f1=micro_f1(y, pred),
        macro_f1_supported=float(np.mean(macro_values)) if macro_values else None,
        macro_labels_evaluable=len(macro_values),
        mean_average_precision_evaluable=float(np.mean(aps)) if aps else None,
        average_precision_labels_evaluable=len(aps),
        sample_jaccard=float(np.mean(np.divide(inter, union, out=np.ones(len(y)), where=union != 0))),
        hamming_loss=float(np.mean(y != pred)),
        exact_match=float(np.mean(np.all(y == pred, axis=1))),
        per_label=per_label,
    )
