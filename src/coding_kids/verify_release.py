"""Self-verification & privacy/masking release audit for the Data Availability package.

Checks:
1. All 6 split manifests match SPLIT_MANIFEST.json SHA-256 hashes and are disjoint.
2. Entity-masking dictionary loads cleanly and masks all bundled brand/location phrases
   with zero residual leaks on synthetic multilingual test sentences.
3. No prohibited raw review files, manuscripts, Turnitin outputs, or forbidden strings
   exist in the release tree.
4. End-to-end synthetic LOPO smoke run (TF-IDF + ML-ROS + bootstrap CI) passes without
   accessing any withheld Google Maps review texts.
"""
from __future__ import annotations

import json
import tempfile
from pathlib import Path
import numpy as np

from .core import duplicate_family_hash, sha256, write_jsonl
from .masking import audit_mask_coverage, compile_mask, load_entity_masks
from .run_b0_b1_b2 import run_benchmark
from .taxonomy import GROUP_LABELS, GROUP_MAP


REPO_ROOT = Path(__file__).resolve().parents[2]
FORBIDDEN_EXTENSIONS = {".tex", ".bib", ".bbl", ".pdf", ".docx", ".pptx", ".zip", ".npy", ".joblib", ".pt", ".pth"}


def verify_split_manifest(repo_root: Path = REPO_ROOT) -> dict:
    manifest = json.loads((repo_root / "splits" / "SPLIT_MANIFEST.json").read_text(encoding="utf-8-sig"))
    checked = []
    for entry in manifest["folds"]:
        fname = Path(entry["path"]).name
        fpath = repo_root / "splits" / fname
        actual = sha256(fpath)
        if actual != entry["sha256"]:
            raise AssertionError(f"SHA-256 mismatch for {fname}: {actual} != {entry['sha256']}")
        split = json.loads(fpath.read_text(encoding="utf-8-sig"))
        f_set, v_set, t_set = set(split["fit_ids"]), set(split["validation_ids"]), set(split["test_ids"])
        if (f_set & v_set) or (f_set & t_set) or (v_set & t_set):
            raise AssertionError(f"Overlapping IDs in {fname}")
        checked.append({"provider": entry["provider"], "counts": entry["counts"], "sha256_ok": True})
    return {"folds_verified": len(checked), "folds": checked}


def verify_masking(repo_root: Path = REPO_ROOT) -> dict:
    entries, meta = load_entity_masks(repo_root / "masking" / "entity_masks.json")
    synthetic_samples = [
        "Great instructors at Coding Bee Academy PIK Campus with clear robotics lessons.",
        "Ruang kelas nyaman di KodeKiddo Gading Serpong dan jadwal mudah diatur.",
        "Belajar game di Koding Next Bandung Mekarwangi sangat menyenangkan bagi anak.",
        "Timedoor Academy di Surabaya dan Koding Akademi Citraland Surabaya sangat rapi.",
        "CODERO BSD WEST VILLAGE - CODING ROBOTIC memiliki pengajar yang sabar.",
    ]
    report = audit_mask_coverage(synthetic_samples, entries)
    if report["n_residual_leaks"] != 0:
        raise AssertionError(f"Masking leaked phrases: {report['residual_hits']}")
    return {
        "mask_version": meta["version"],
        "n_rules": len(entries),
        "n_synthetic_checked": report["n_texts"],
        "n_residual_leaks": report["n_residual_leaks"],
    }


def verify_release_hygiene(repo_root: Path = REPO_ROOT) -> dict:
    bad_files = []
    bad_names = []
    for p in repo_root.rglob("*"):
        if ".git" in p.parts or "__pycache__" in p.parts or ".pytest_cache" in p.parts:
            continue
        if p.is_file():
            if p.suffix.lower() in FORBIDDEN_EXTENSIONS:
                bad_files.append(str(p.relative_to(repo_root)))
            if "codex" in p.name.lower():
                bad_names.append(str(p.relative_to(repo_root)))
    if bad_files:
        raise AssertionError(f"Prohibited artifact extensions found: {bad_files}")
    if bad_names:
        raise AssertionError(f"Prohibited filenames found: {bad_names}")
    return {"hygiene_passed": True}


def run_synthetic_smoke(repo_root: Path = REPO_ROOT) -> dict:
    """Run the full 6-group LOPO B0/B1 + ML-ROS + bootstrap pipeline on synthetic toy data."""
    entries, _ = load_entity_masks(repo_root / "masking" / "entity_masks.json")
    mask_fn = compile_mask(entries)
    rng = np.random.default_rng(7)
    providers = ["ProviderA", "ProviderB", "ProviderC"]
    cues = {
        "content_structure": "curriculum module coding project syllabus",
        "physical_environment": "clean comfortable classroom computer wifi",
        "general_experience": "overall awesome recommended course experience",
        "student_engagement": "child enjoys motivated excited learning",
        "admin_service_communication": "responsive admin schedule registration billing",
        "teacher_care": "patient friendly attentive teacher explanation",
    }
    rows = []
    idx = 0
    for prov in providers:
        for b in range(3):
            bkey = f"{prov}_branch_{b}"
            for _ in range(16):
                picked = rng.choice(list(cues.keys()), size=int(rng.integers(1, 4)), replace=False).tolist()
                raw_txt = f"Review {idx} at Koding Next Bandung: " + " ".join(cues[a] for a in picked)
                masked_txt = mask_fn(raw_txt)
                rows.append(
                    {
                        "review_id": f"syn_{idx}",
                        "provider": prov,
                        "branch_key": bkey,
                        "text_raw": raw_txt,
                        "text_model": raw_txt,
                        "text_entity_masked": masked_txt,
                        "duplicate_family": duplicate_family_hash(raw_txt),
                        "aspects_verified": sorted(picked),
                        "gold_status": "HUMAN_VERIFIED",
                        "supervised_evaluation_eligible": True,
                        "text_variant": "non_translated",
                    }
                )
                idx += 1

    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        data_p = tdir / "synthetic_reviews.jsonl"
        splits_p = tdir / "splits"
        out_p = tdir / "out"
        splits_p.mkdir()
        write_jsonl(data_p, rows)

        for prov in providers:
            test_ids = [r["review_id"] for r in rows if r["provider"] == prov]
            source = [r for r in rows if r["provider"] != prov]
            branches = sorted({r["branch_key"] for r in source})
            val_branches = {branches[0], branches[3]}
            val_ids = [r["review_id"] for r in source if r["branch_key"] in val_branches]
            fit_ids = [r["review_id"] for r in source if r["branch_key"] not in val_branches]
            (splits_p / f"outer_{prov.lower()}.json").write_text(
                json.dumps(
                    {
                        "schema_version": "1.0",
                        "provider": prov,
                        "seed": 42,
                        "fit_ids": fit_ids,
                        "validation_ids": val_ids,
                        "test_ids": test_ids,
                    }
                ),
                encoding="utf-8",
            )

        cfg = json.loads((repo_root / "configs" / "p1_6group.json").read_text(encoding="utf-8"))
        cfg["C_extended"] = [1.0, 10.0]
        cfg["ngram_ranges"] = [[1, 1]]
        cfg["min_df"] = [1]
        cfg["per_label_min_positive"] = 2
        cfg["per_label_min_negative"] = 2
        cfg["bootstrap_replicates"] = 50
        cfg_p = tdir / "smoke_cfg.json"
        cfg_p.write_text(json.dumps(cfg), encoding="utf-8")

        res = run_benchmark(data_p, splits_p, out_p, cfg_p)
        return {"synthetic_smoke_ok": True, **res}


def main():
    report = {
        "splits": verify_split_manifest(),
        "masking": verify_masking(),
        "hygiene": verify_release_hygiene(),
        "smoke_test": run_synthetic_smoke(),
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
