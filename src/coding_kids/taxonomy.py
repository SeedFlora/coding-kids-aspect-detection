"""Consolidation mapping (21 frozen aspects -> 6 majority groups) and fit-only ML-ROS."""
from __future__ import annotations

import numpy as np

GROUP_MAP: dict[str, list[str]] = {
    "curriculum_and_programs": [
        "content_structure",
        "age_level_fit",
        "progression_pace",
        "events_competitions",
    ],
    "facilities_and_environment": [
        "physical_environment",
        "location_access",
        "tools_technology",
        "safety_supervision",
    ],
    "general_experience": [
        "general_experience",
    ],
    "learner_experience": [
        "student_engagement",
        "learning_outcomes",
    ],
    "service_ops_and_value": [
        "admin_service_communication",
        "parent_progress_reporting",
        "trial_enrollment",
        "scheduling_availability",
        "billing_record_accuracy",
        "price_value_promotions",
    ],
    "teaching_and_instructors": [
        "teacher_care",
        "teacher_general",
        "teacher_quality",
        "teaching_method",
    ],
}

GROUP_LABELS: list[str] = sorted(GROUP_MAP.keys())
EXTENDED_C: list[float] = [0.1, 1.0, 10.0, 30.0, 100.0, 300.0, 1000.0]
MLROS_MAX_RATIO: float = 0.50
MLROS_SEED: int = 42


def build_6group_targets(orig_labels: list[str], y21: np.ndarray) -> np.ndarray:
    """Map an (N, 21) binary indicator matrix to the (N, 6) consolidated group matrix."""
    covered = sorted(a for aids in GROUP_MAP.values() for a in aids)
    if covered != sorted(orig_labels):
        raise ValueError("GROUP_MAP must partition all 21 original codebook aspects exactly.")
    lab_idx = {lab: i for i, lab in enumerate(orig_labels)}
    y6 = np.zeros((y21.shape[0], len(GROUP_LABELS)), dtype=np.uint8)
    for j, group in enumerate(GROUP_LABELS):
        cols = [lab_idx[a] for a in GROUP_MAP[group]]
        y6[:, j] = (y21[:, cols].sum(axis=1) > 0).astype(np.uint8)
    return y6


def mlros_resample_indices(
    y_fit: np.ndarray,
    max_ratio: float = MLROS_MAX_RATIO,
    seed: int = MLROS_SEED,
) -> tuple[np.ndarray, dict]:
    """Multi-Label Random Oversampling (ML-ROS) applied strictly to source-fit indices."""
    rng = np.random.default_rng(seed)
    n_orig = len(y_fit)
    budget = int(round(n_orig * max_ratio))
    counts = y_fit.sum(axis=0).astype(float)
    orig_counts = counts.copy()
    if counts.min() <= 0:
        raise ValueError("Every target group must have at least one positive instance in fit.")
    orig_ir = float(counts.max() / counts.min())

    pos_pools = [np.flatnonzero(y_fit[:, j] == 1) for j in range(y_fit.shape[1])]
    added_idx: list[int] = []

    for _ in range(budget):
        max_c = counts.max()
        irlbl = max_c / np.maximum(counts, 1.0)
        mean_ir = float(irlbl.mean())
        minority = np.flatnonzero(irlbl > mean_ir)
        if len(minority) == 0:
            break
        target_j = int(minority[np.argmax(irlbl[minority])])
        pool = pos_pools[target_j]
        if len(pool) == 0:
            break
        chosen = int(pool[rng.integers(0, len(pool))])
        added_idx.append(chosen)
        counts += y_fit[chosen]

    resampled_local = np.concatenate([np.arange(n_orig, dtype=int), np.array(added_idx, dtype=int)])
    final_ir = float(counts.max() / counts.min())
    labels = GROUP_LABELS if y_fit.shape[1] == len(GROUP_LABELS) else [f"label_{i}" for i in range(y_fit.shape[1])]
    stats = {
        "n_fit_original": int(n_orig),
        "n_clones_added": int(len(added_idx)),
        "n_fit_resampled": int(len(resampled_local)),
        "clone_fraction": float(len(added_idx) / n_orig),
        "orig_counts": {g: int(c) for g, c in zip(labels, orig_counts)},
        "resampled_counts": {g: int(c) for g, c in zip(labels, counts)},
        "orig_max_min_ratio": orig_ir,
        "resampled_max_min_ratio": final_ir,
    }
    return resampled_local, stats
