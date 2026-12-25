import importlib.util
from pathlib import Path
import numpy as np

from coding_kids.verify_release import verify_release_hygiene

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_release_hygiene_no_manuscripts_or_raw_texts():
    res = verify_release_hygiene(REPO_ROOT)
    assert res["hygiene_passed"] is True

    # Ensure blank re-annotation template contains header only (no raw reviews)
    tpl_lines = (
        REPO_ROOT / "blind_reannotation" / "blind_reannotation_6group_template.csv"
    ).read_text(encoding="utf-8").splitlines()
    assert len(tpl_lines) == 1
    assert "review_text" in tpl_lines[0]

    # Ensure no raw review JSONL exists anywhere in repo
    jsonl_files = [
        p for p in REPO_ROOT.rglob("*.jsonl")
        if ".git" not in p.parts
    ]
    assert jsonl_files == []


def test_iaa_script_computes_exact_agreement():
    iaa_path = REPO_ROOT / "blind_reannotation" / "compute_6group_iaa.py"
    spec = importlib.util.spec_from_file_location("compute_6group_iaa", iaa_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    y_a = np.array([[1, 0, 1, 0, 0, 1], [0, 1, 0, 1, 1, 0]])
    y_b = np.array([[1, 0, 1, 0, 0, 1], [0, 1, 0, 1, 1, 0]])
    res = mod.compare("perfect", y_a, y_b)
    assert res["raw_agreement"] == 1.0
    assert res["pooled_cohen_kappa"] == 1.0
    assert res["exact_match"] == 1.0
