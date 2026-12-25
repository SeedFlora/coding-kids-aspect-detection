"""Deterministic entity-masking utilities using the frozen metadata lexicon.

Note: The bundled `masking/entity_masks.json` dictionary was constructed from
corpus provider and branch metadata (including held-out providers) and therefore
represents controlled entity-masking preprocessing rather than prospective
entity-blind redaction.
"""
from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path
from typing import Callable, Iterable


DEFAULT_MASK_PATH = Path(__file__).resolve().parents[2] / "masking" / "entity_masks.json"


def normalize_whitespace(text: str) -> str:
    return " ".join(unicodedata.normalize("NFC", text).split())


def load_entity_masks(path: str | Path = DEFAULT_MASK_PATH) -> tuple[list[tuple[str, str]], dict]:
    """Load the frozen [phrase, replacement] pairs from entity_masks.json."""
    mask_path = Path(path)
    payload = json.loads(mask_path.read_text(encoding="utf-8-sig"))
    raw_pairs = payload.get("replacements", [])
    entries = [(str(phrase), str(repl)) for phrase, repl in raw_pairs if phrase]
    entries.sort(key=lambda pair: (-len(pair[0]), pair[0].casefold()))
    return entries, payload


def compile_mask(entries: Iterable[tuple[str, str]]) -> Callable[[str], str]:
    """Compile case-insensitive word-boundary literal regex replacement."""
    ordered = sorted(
        [(str(p), str(r)) for p, r in entries if p],
        key=lambda pair: (-len(pair[0]), pair[0].casefold()),
    )
    if not ordered:
        return lambda text: normalize_whitespace(text)
    lookup = {phrase.casefold(): replacement for phrase, replacement in ordered}
    pattern = re.compile(
        r"(?<!\w)(?:" + "|".join(re.escape(p) for p, _ in ordered) + r")(?!\w)",
        re.IGNORECASE,
    )
    return lambda text: pattern.sub(
        lambda match: lookup[match.group().casefold()],
        normalize_whitespace(text),
    )


def apply_entity_masking(text: str, mask_path: str | Path = DEFAULT_MASK_PATH) -> str:
    """Apply frozen provider/location masking to a single string."""
    entries, _ = load_entity_masks(mask_path)
    return compile_mask(entries)(text)


def audit_mask_coverage(
    texts: Iterable[str],
    entries: Iterable[tuple[str, str]],
) -> dict:
    """Verify that masked outputs contain zero residual literal phrases from entries."""
    ordered = list(entries)
    mask_fn = compile_mask(ordered)
    pattern = re.compile(
        r"(?<!\w)(?:" + "|".join(re.escape(p) for p, _ in ordered) + r")(?!\w)",
        re.IGNORECASE,
    )
    masked_texts = [mask_fn(t) for t in texts]
    residual_hits = [
        {"index": i, "matches": pattern.findall(mt)}
        for i, mt in enumerate(masked_texts)
        if pattern.search(mt)
    ]
    return {
        "n_texts": len(masked_texts),
        "n_residual_leaks": len(residual_hits),
        "residual_hits": residual_hits,
    }
