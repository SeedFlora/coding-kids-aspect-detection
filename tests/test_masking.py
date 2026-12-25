from pathlib import Path
from coding_kids.masking import (
    DEFAULT_MASK_PATH,
    apply_entity_masking,
    audit_mask_coverage,
    compile_mask,
    load_entity_masks,
)


def test_entity_mask_dictionary_loads_cleanly():
    entries, meta = load_entity_masks(DEFAULT_MASK_PATH)
    assert meta["version"] == "metadata_literal_v1"
    assert len(entries) >= 50
    replacements = {r for _, r in entries}
    assert replacements == {"[PROVIDER]", "[LOCATION]"}


def test_masking_redacts_providers_and_locations_case_insensitively():
    sample = "Koding Next Bandung Mekarwangi and CODERO BSD WEST VILLAGE - CODING ROBOTIC have friendly mentors."
    masked = apply_entity_masking(sample)
    assert "Koding Next" not in masked
    assert "Bandung" not in masked
    assert "CODERO" not in masked
    assert "[LOCATION]" in masked or "[PROVIDER]" in masked


def test_masking_preserves_word_boundaries():
    mask_fn = compile_mask([("Codero", "[PROVIDER]"), ("Bandung", "[LOCATION]")])
    assert mask_fn("Codero in Bandung") == "[PROVIDER] in [LOCATION]"
    assert mask_fn("Coderobot stays untouched") == "Coderobot stays untouched"


def test_zero_residual_leaks_on_synthetic_reviews():
    entries, _ = load_entity_masks(DEFAULT_MASK_PATH)
    samples = [
        "Coding Bee Academy PIK Campus is clean and neat.",
        "KodeKiddo Gading Serpong teaches Python well.",
        "Timedoor Academy Surabaya and Koding Akademi Citraland Surabaya.",
    ]
    report = audit_mask_coverage(samples, entries)
    assert report["n_residual_leaks"] == 0
