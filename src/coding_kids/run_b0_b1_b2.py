"""Portable CLI runner for 6-group LOPO baseline and TF-IDF (B0 & B1) experiments.

Requires a local canonical JSONL dataset matching `configs/canonical.schema.json`
(raw Google Maps review texts are withheld from public redistribution).
"""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from threadpoolctl import threadpool_limits

from .core import (
    BinaryHeads,
    checked_split,
    dump_json,
    get_texts,
    load_config,
    load_data,
    metrics,
    micro_f1,
    select_thresholds,
)
from .evaluate import contrast_bootstrap
from .taxonomy import GROUP_LABELS, build_6group_targets, mlros_resample_indices


def run_benchmark(
    data_path: Path,
    splits_dir: Path,
    out_dir: Path,
    config_path: Path,
) -> dict:
    cfg = load_config(config_path)
    repo_root = Path(__file__).resolve().parents[2]
    labels_path = repo_root / cfg["labels_21_path"]
    rows, orig_labels, index, y21 = load_data(data_path, labels_path)
    y6 = build_6group_targets(orig_labels, y21)
    by_id = {r["review_id"]: r for r in rows}

    out_dir.mkdir(parents=True, exist_ok=True)
    split_paths = sorted(splits_dir.glob("outer_*.json"))
    if not split_paths:
        raise FileNotFoundError(f"No outer_*.json split manifests found in {splits_dir}")

    preds_all: dict[str, dict[str, dict]] = {}
    per_provider_rows: list[dict] = []
    selection_logs: list[dict] = []

    with threadpool_limits(limits=cfg.get("threads", 1)):
        for sp in split_paths:
            split = json.loads(sp.read_text(encoding="utf-8-sig"))
            provider = split["provider"]
            fit, val, test = checked_split(split, rows, index)
            fit_ids = split["fit_ids"]
            mlros_local, _ = mlros_resample_indices(
                y6[fit],
                max_ratio=cfg.get("mlros_max_ratio", 0.50),
                seed=cfg.get("mlros_seed", 42),
            )
            fit_mlros = fit[mlros_local]
            fit_ids_mlros = [fit_ids[i] for i in mlros_local]

            def record(model_name: str, proba: np.ndarray, pred: np.ndarray):
                m = metrics(y6[test], pred, proba, GROUP_LABELS)
                per_provider_rows.append(
                    {
                        "model": model_name,
                        "provider": provider,
                        "n": m["n"],
                        "micro_f1": m["micro_f1"],
                        "macro_f1": m["macro_f1_supported"],
                        "exact_match": m["exact_match"],
                        "hamming_loss": m["hamming_loss"],
                    }
                )
                preds_all.setdefault(model_name, {})[provider] = {
                    rows[int(ix)]["review_id"]: {
                        "gold": y6[int(ix)].tolist(),
                        "predictions": q.astype(int).tolist(),
                    }
                    for ix, q in zip(test, pred)
                }

            # B0 label-prior baseline
            prior = y6[fit].mean(0)
            p_val = np.broadcast_to(prior, (len(val), len(GROUP_LABELS)))
            gt, _, _ = select_thresholds(y6[val], p_val, cfg)
            p_test = np.broadcast_to(prior, (len(test), len(GROUP_LABELS)))
            record("B0_label_prior", p_test, (p_test >= gt).astype(np.uint8))

            # B1 TF-IDF across raw/masked and unweighted/weighted/mlros
            for view in ("raw", "masked"):
                fit_txt = get_texts(rows, fit, view)
                val_txt = get_texts(rows, val, view)
                test_txt = get_texts(rows, test, view)
                fit_mlros_txt = get_texts(rows, fit_mlros, view)

                for strategy in ("unweighted", "weighted", "mlros"):
                    cur_txt = fit_mlros_txt if strategy == "mlros" else fit_txt
                    cur_y = y6[fit_mlros] if strategy == "mlros" else y6[fit]
                    cur_ids = fit_ids_mlros if strategy == "mlros" else fit_ids
                    best = None
                    for ngram, min_df, C in itertools.product(
                        cfg["ngram_ranges"], cfg["min_df"], cfg["C_extended"]
                    ):
                        vec = TfidfVectorizer(
                            ngram_range=tuple(ngram),
                            min_df=min_df,
                            max_features=cfg["max_features"],
                            sublinear_tf=True,
                        )
                        x_fit = vec.fit_transform(cur_txt)
                        x_val = vec.transform(val_txt)
                        heads = BinaryHeads(
                            C=C,
                            weighted=(strategy == "weighted"),
                            max_iter=cfg["max_iter"],
                            tol=cfg["tol"],
                        ).fit(x_fit, cur_y, cur_ids)
                        vp = heads.predict_proba(x_val)
                        g_thr, pl_thr, _ = select_thresholds(y6[val], vp, cfg)
                        score = micro_f1(y6[val], vp >= g_thr)
                        if best is None or score > best["val_micro_f1"]:
                            best = {
                                "val_micro_f1": score,
                                "C": C,
                                "ngram": ngram,
                                "min_df": min_df,
                                "g_thr": g_thr,
                                "pl_thr": pl_thr,
                                "vec": vec,
                                "heads": heads,
                            }
                    x_test = best["vec"].transform(test_txt)
                    tp = best["heads"].predict_proba(x_test)
                    base = f"B1_{view}_{strategy}"
                    record(f"{base}_global", tp, (tp >= best["g_thr"]).astype(np.uint8))
                    record(f"{base}_per_label", tp, (tp >= best["pl_thr"]).astype(np.uint8))
                    selection_logs.append(
                        {
                            "provider": provider,
                            "model": base,
                            "selected_C": best["C"],
                            "selected_ngram": best["ngram"],
                            "selected_min_df": best["min_df"],
                            "val_micro_f1": best["val_micro_f1"],
                        }
                    )

    df_pp = pd.DataFrame(per_provider_rows)
    df_pp.to_csv(out_dir / "per_provider_b0_b1.csv", index=False)
    df_sum = (
        df_pp.groupby("model", as_index=False)[["micro_f1", "macro_f1", "exact_match", "hamming_loss"]]
        .mean()
        .sort_values("micro_f1", ascending=False)
    )
    df_sum.to_csv(out_dir / "summary_b0_b1.csv", index=False)
    dump_json(out_dir / "selection_log.json", selection_logs)

    boot = contrast_bootstrap(
        preds_all,
        by_id,
        {
            "primary_contrast": cfg["primary_masking_contrast"],
            "bootstrap_replicates": cfg["bootstrap_replicates"],
            "bootstrap_seed": cfg["bootstrap_seed"],
        },
        unit="duplicate_family",
    )
    dump_json(out_dir / "masking_bootstrap.json", boot)
    return {"summary_rows": len(df_sum), "masking_point_estimate": boot["point_estimate"]}


def main():
    repo_root = Path(__file__).resolve().parents[2]
    ap = argparse.ArgumentParser(description="Run 6-group LOPO B0/B1 benchmark on local canonical JSONL data.")
    ap.add_argument("--data", type=Path, required=True, help="Path to local canonical reviews JSONL.")
    ap.add_argument("--splits-dir", type=Path, default=repo_root / "splits", help="Directory containing outer_*.json.")
    ap.add_argument("--out-dir", type=Path, default=repo_root / "local_outputs", help="Output directory.")
    ap.add_argument("--config", type=Path, default=repo_root / "configs" / "p1_6group.json")
    args = ap.parse_args()
    summary = run_benchmark(args.data, args.splits_dir, args.out_dir, args.config)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
