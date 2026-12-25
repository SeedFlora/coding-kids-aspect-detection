# Coding-Kids Multi-Label Aspect Detection — Data Availability & Reproducibility Package

Companion **Data Availability** repository for the leakage-controlled cross-provider multi-label aspect detection benchmark on Indonesian children's coding-course reviews (6 consolidated majority aspect groups across 6 leave-one-provider-out folds).

> **Privacy & Masking Guarantee:** Raw Google Maps review texts, reviewer identifiers, and manuscript files are **strictly withheld** from this repository. Included are the complete analysis code, frozen entity-masking dictionary (`masking/entity_masks.json`), SHA-256 verified LOPO split manifests (`splits/`), JSON schemas (`configs/`), aggregated evaluation results (`results/`), a blank blinded re-annotation template (`blind_reannotation/`), Python tests, and a reproducible `Dockerfile`. See [DATA_AVAILABILITY.md](DATA_AVAILABILITY.md) for full details.

## Repository Structure

```text
.
├── Dockerfile                         # Self-contained reproducible Python 3.11 verification container
├── DATA_AVAILABILITY.md               # Formal provenance, masking caveat, and withheld-data policy
├── pyproject.toml                     # Python package definition
├── requirements.txt                   # Core CPU dependencies (NumPy, pandas, scikit-learn, pytest)
├── requirements-transformers.txt      # Optional GPU/Transformer dependencies (PyTorch, Transformers)
├── configs/
│   ├── canonical.schema.json          # Schema for eligible canonical review records
│   ├── label_map_21.json              # Frozen 21 original codebook aspects
│   └── p1_6group.json                 # Benchmark hyperparameters (extended C grid, ML-ROS, bootstrap)
├── masking/
│   └── entity_masks.json              # Frozen provider/location redaction dictionary (metadata_literal_v1)
├── splits/
│   ├── SPLIT_MANIFEST.json            # SHA-256 manifest of all 6 outer LOPO folds
│   └── outer_*.json                   # Opaque IDs & branch-grouped fold assignments (no raw text)
├── blind_reannotation/
│   ├── codebook_6_groups.csv          # Operational definitions of the 6 consolidated aspect groups
│   ├── blind_reannotation_6group_template.csv  # Blank header-only template (no raw texts)
│   └── compute_6group_iaa.py          # Automated Cohen's kappa, PABAK, micro-F1 & exact match scorer
├── results/                           # Verified aggregated CSV/JSON metrics and bootstrap 95% CIs
├── src/coding_kids/                   # Portable Python package (masking, taxonomy, LOPO, B0/B1/B3)
└── tests/                             # Automated tests for masking, splits, ML-ROS, bootstrap & hygiene
```

## Quickstart with Python

```bash
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# Linux / macOS:      source .venv/bin/activate

pip install -r requirements.txt
pip install --no-deps -e .

# Run full release verification (split SHA-256, masking leak audit, synthetic LOPO smoke run)
python -m coding_kids.verify_release

# Run automated test suite
pytest -q
```

## Quickstart with Docker

```bash
docker build -t coding-kids-aspect-detection .
docker run --rm coding-kids-aspect-detection
```

The default container command runs `python -m coding_kids.verify_release && pytest -q` as a non-root user (`appuser`) without requiring any withheld raw review data.

## Re-Running Experiments on Local Authorized Data

If you hold an authorized local copy of the canonical review JSONL matching `configs/canonical.schema.json`:

```bash
# B0 label-prior + B1 TF-IDF (extended C grid, raw/masked, unweighted/weighted/ML-ROS)
python -m coding_kids.run_b0_b1_b2 \
  --data /path/to/reviews.jsonl \
  --splits-dir splits \
  --out-dir local_outputs

# Optional B3 fine-tuned Transformer (requires: pip install -r requirements-transformers.txt)
python -m coding_kids.run_b3_transformers \
  --data /path/to/reviews.jsonl \
  --splits-dir splits \
  --model-name indobenchmark/indobert-base-p1 \
  --pooling cls --view raw --strategy mlros \
  --out-dir local_outputs_b3
```

## Summary of Verified Aggregated Results (`results/`)

| Model (6 Groups, Global Threshold) | Equal-Provider Micro-F1 | Equal-Provider Macro-F1 | Pooled Macro-F1 | Exact Match | Hamming Loss |
|---|---:|---:|---:|---:|---:|
| `B0_label_prior` | 0.5576 | 0.3833 | 0.4268 | 0.022 | 0.4624 |
| `B2_new_raw_unweighted_global` (Frozen MiniLM) | 0.8260 | 0.7970 | 0.8080 | 0.445 | 0.1401 |
| `B2_historical_masked_unweighted_global` | 0.8429 | 0.8163 | 0.8237 | 0.460 | 0.1322 |
| `B1_raw_unweighted_global` (TF-IDF, extended C) | 0.8786 | 0.8710 | 0.8660 | 0.546 | 0.1031 |
| `B1_masked_unweighted_global` (TF-IDF, masked) | 0.8799 | 0.8750 | 0.8662 | 0.540 | 0.1033 |
| `B3_indobert_raw_unweighted_global` (Fine-tuned) | 0.9159 | 0.9131 | 0.9058 | 0.667 | 0.0707 |
| `B3_indobert_raw_mlros_global` (Fine-tuned + ML-ROS) | 0.9207 | 0.9184 | 0.9184 | 0.702 | 0.0630 |
| `B3_minilm_raw_mlros_global` (Fine-tuned + ML-ROS) | 0.9277 | 0.9230 | 0.9254 | 0.717 | 0.0591 |

See `results/bootstraps_cross_family.json`, `results/bootstraps_b0_b1_b2.json`, and `results/translation_stratified_*.csv` for paired duplicate-family 95% bootstrap confidence intervals and translation-stratum breakdowns.
