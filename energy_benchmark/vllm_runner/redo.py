"""Stdlib-only redo-key parsing, importable by the local Modal client."""
from __future__ import annotations

from collections.abc import Iterable


def parse_redo(redo: str, valid_keys: Iterable[str]) -> set[str]:
    """Split a comma-separated key list; raise ValueError naming unknown keys."""
    keys = {k.strip() for k in redo.split(",") if k.strip()}
    unknown = keys - set(valid_keys)
    if unknown:
        raise ValueError(f"unknown --redo config keys: {sorted(unknown)}")
    return keys
