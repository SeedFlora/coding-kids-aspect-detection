# Data Availability & Privacy Policy

## Included Artifacts (Publicly Redistributable)

This repository packages all non-restricted materials required to audit and reproduce the cross-provider multi-label aspect detection study (*Beyond Five-Star Ratings: Cross-Provider Multi-Label Aspect Detection in Children's Coding-Course Reviews*):

1. **Analysis Code (`src/coding_kids/`)**: Leakage-controlled split verification (`checked_split`), 21-to-6 aspect consolidation (`taxonomy.py`), fit-only ML-ROS oversampling, deterministic L-BFGS binary heads, entity-masking engine (`masking.py`), paired duplicate-family/branch cluster bootstrap (`evaluate.py`), portable B0/B1 and fine-tuned Transformer (B3a IndoBERT / B3b MiniLM) runners, and automated release verification (`verify_release.py`).
2. **Entity-Masking Dictionary (`masking/entity_masks.json`)**: Frozen literal brand and branch-location lexicon (`metadata_literal_v1`) replacing provider aliases with `[PROVIDER]` and branch/district phrases with `[LOCATION]`.
   - **Important methodological caveat:** This lexicon was compiled from corpus provider and branch metadata (including held-out providers). It represents controlled preprocessing rather than prospective entity-blind redaction.
3. **Frozen LOPO Split Manifests (`splits/`)**: `SPLIT_MANIFEST.json` (with SHA-256 digests) and all six `outer_*.json` folds documenting `fit_ids`, `validation_ids`, `test_ids`, `purged_ids`, branch groupings, and duplicate-family precedence (`test > validation > fit`). Only opaque identifiers and integer counts are stored; no review texts or reviewer identifiers appear.
4. **Schemas & Configurations (`configs/`)**: `canonical.schema.json`, `label_map_21.json`, and `p1_6group.json`.
5. **Aggregated Experiment Results (`results/`)**: Verified summary CSVs, per-provider metrics, translation-stratified evaluations, regularization selection logs, ML-ROS counts, and 2,000-replicate bootstrap JSON files.
6. **Blinded Re-Annotation Protocol (`blind_reannotation/`)**: `codebook_6_groups.csv`, blank header-only `blind_reannotation_6group_template.csv`, and `compute_6group_iaa.py` (Cohen's kappa, PABAK, micro-F1, exact match).

## Withheld Materials (Kept Strictly Local)

- **Raw Google Maps review texts (`reviews.jsonl`, raw archives, clause segments, and filled 60-review sample CSV):** Withheld to comply with platform terms and copyright restrictions. No reviewer names, user URLs, or personal identifiers are stored or redistributed.
- **Unpublished manuscript sources, compiled PDFs, reviewer correspondence, and similarity-check outputs:** Maintained locally outside this code/data-availability repository.
- **Model weight checkpoints and per-review prediction files:** Excluded due to size and provenance scope; reproducible locally when authorized canonical review JSONL inputs are supplied.

## Verification Without Raw Reviews

Both local Python execution and the bundled `Dockerfile` run automated verification (`python -m coding_kids.verify_release && pytest -q`), checking:
- SHA-256 integrity and disjointness of all six LOPO split manifests,
- zero residual brand/location leakage under `masking/entity_masks.json`,
- absence of raw review JSONLs or manuscript files, and
- an end-to-end synthetic multi-provider LOPO smoke run covering TF-IDF, fit-only ML-ROS, entity masking, and paired duplicate-family bootstrap confidence intervals.
