import json
from pathlib import Path
import numpy as np

from coding_kids.taxonomy import GROUP_LABELS, GROUP_MAP, build_6group_targets, mlros_resample_indices
from coding_kids.verify_release import run_synthetic_smoke

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_group_map_partitions_21_aspects_exactly():
    labels_21 = json.loads((REPO_ROOT / "configs" / "label_map_21.json").read_text(encoding="utf-8-sig"))
    flattened = [a for aids in GROUP_MAP.values() for a in aids]
    assert len(flattened) == 21
    assert len(set(flattened)) == 21
    assert sorted(flattened) == sorted(labels_21)
    assert len(GROUP_LABELS) == 6


def test_build_6group_targets_or_aggregation():
    labels_21 = json.loads((REPO_ROOT / "configs" / "label_map_21.json").read_text(encoding="utf-8-sig"))
    y21 = np.zeros((2, 21), dtype=np.uint8)
    y21[0, labels_21.index("teacher_care")] = 1
    y21[0, labels_21.index("teacher_quality")] = 1
    y21[1, labels_21.index("billing_record_accuracy")] = 1
    y6 = build_6group_targets(labels_21, y21)
    assert y6.shape == (2, 6)
    assert y6[0, GROUP_LABELS.index("teaching_and_instructors")] == 1
    assert y6[0].sum() == 1
    assert y6[1, GROUP_LABELS.index("service_ops_and_value")] == 1
    assert y6[1].sum() == 1


def test_mlros_reduces_imbalance_ratio_strictly_on_fit():
    rng = np.random.default_rng(123)
    y_fit = np.zeros((200, 6), dtype=np.uint8)
    probs = [0.22, 0.28, 0.55, 0.52, 0.18, 0.44]
    for j, p in enumerate(probs):
        y_fit[:, j] = (rng.random(200) < p).astype(np.uint8)
    idx, stats = mlros_resample_indices(y_fit, max_ratio=0.5, seed=42)
    assert len(idx) <= 300
    assert stats["resampled_max_min_ratio"] < stats["orig_max_min_ratio"]
    assert np.array_equal(idx[:200], np.arange(200))


def test_end_to_end_synthetic_lopo_smoke_pipeline():
    res = run_synthetic_smoke(REPO_ROOT)
    assert res["synthetic_smoke_ok"] is True
    assert res["summary_rows"] >= 10
