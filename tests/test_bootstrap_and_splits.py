from pathlib import Path
import json
import numpy as np

from coding_kids.evaluate import contrast_bootstrap
from coding_kids.verify_release import verify_split_manifest

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_split_manifest_sha256_and_disjointness():
    report = verify_split_manifest(REPO_ROOT)
    assert report["folds_verified"] == 6
    total_test = sum(f["counts"]["test"] for f in report["folds"])
    assert total_test == 2237


def test_contrast_bootstrap_detects_clear_improvement():
    rows_by_id = {}
    preds = {"model_a": {}, "model_b": {}}
    for prov in ("Prov1", "Prov2"):
        preds["model_a"][prov] = {}
        preds["model_b"][prov] = {}
        for i in range(40):
            rid = f"{prov}_{i}"
            rows_by_id[rid] = {"duplicate_family": f"fam_{rid}", "branch_key": f"{prov}_b{i % 4}"}
            gold = [1, 0, 1, 0, 0, 1]
            pred_a = [1, 0, 0, 1, 0, 1]  # worse
            pred_b = [1, 0, 1, 0, 0, 1]  # perfect
            preds["model_a"][prov][rid] = {"gold": gold, "predictions": pred_a}
            preds["model_b"][prov][rid] = {"gold": gold, "predictions": pred_b}

    cfg = {
        "primary_contrast": {"a": "model_a", "b": "model_b"},
        "bootstrap_replicates": 200,
        "bootstrap_seed": 20261016,
    }
    res = contrast_bootstrap(preds, rows_by_id, cfg, unit="duplicate_family")
    assert res["point_estimate"] > 0.25
    assert res["percentile_95_ci"][0] > 0.20


def test_bundled_results_tables_load_cleanly():
    stats = json.loads((REPO_ROOT / "results" / "corpus_6group_stats.json").read_text(encoding="utf-8-sig"))
    assert stats["n_supervised_reviews"] == 2237
    assert stats["n_groups"] == 6
    assert stats["total_positives"] == 5217
