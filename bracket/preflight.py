"""Component preflight — validate every file a preset names BEFORE launch.

P0 behaviour: a wrong or missing component path (DiT, VAE, text encoder,
tokenizer folder, adapter, …) must fail at session start, naming the field
and the file, instead of surfacing minutes later as a trainer stack trace —
or, worse, triggering a silent multi-GB download. Pairs with the
offline-by-default subprocess env in :mod:`bracket.trainer.base`.

Checks are deliberately generic (existence + safetensors header
parseability). Per-family architecture/quantisation expectations can build on
:func:`read_safetensors_header` later without re-reading files.
"""

from __future__ import annotations

import json
import logging
import re
import struct
from pathlib import Path
from typing import Any, Mapping, Sequence

logger = logging.getLogger("bracket.preflight")

# Field kinds that carry a filesystem path (see registry.FieldSpec.kind).
_PATH_KINDS = ("path", "filepath_optional", "dir")

# A HuggingFace repo id: exactly one forward slash, both segments plain repo
# characters, no drive letter / backslash / weight-file extension. Such values
# are NOT checked locally — the offline subprocess env makes a cold cache fail
# fast at launch instead of downloading.
_HF_ID_RE = re.compile(r"^[A-Za-z0-9][\w.-]*/[A-Za-z0-9][\w.-]*$")
_WEIGHT_EXTS = (".safetensors", ".sft", ".ckpt", ".pt", ".pth", ".gguf", ".bin")

# Safetensors headers are JSON and realistically a few MB at most; a length
# prefix beyond this means the file is not a safetensors file.
_MAX_HEADER_BYTES = 100 * 1024 * 1024


def read_safetensors_header(path: Path) -> dict[str, Any]:
    """Parse and return a .safetensors file's JSON header.

    Format: 8-byte little-endian header length, then that many bytes of JSON.
    Raises ``ValueError`` when the file is not a parseable safetensors file
    (wrong magic, truncated, or non-JSON header).
    """
    path = Path(path)
    try:
        with path.open("rb") as f:
            prefix = f.read(8)
            if len(prefix) != 8:
                raise ValueError("file shorter than the 8-byte length prefix")
            (header_len,) = struct.unpack("<Q", prefix)
            if not 0 < header_len <= _MAX_HEADER_BYTES:
                raise ValueError(f"implausible header length {header_len}")
            blob = f.read(header_len)
            if len(blob) != header_len:
                raise ValueError("truncated header")
            header = json.loads(blob)
    except (OSError, ValueError, json.JSONDecodeError) as e:
        raise ValueError(f"not a parseable safetensors file ({e}): {path}") from e
    if not isinstance(header, dict):
        raise ValueError(f"not a parseable safetensors file (header is not an object): {path}")
    return header


def _looks_like_hf_id(value: str) -> bool:
    return bool(_HF_ID_RE.match(value)) and not value.lower().endswith(_WEIGHT_EXTS)


def preflight_component_paths(
    fields: Sequence[Any],
    values: Mapping[str, str],
) -> list[str]:
    """Check every path-kind field value; return human-readable problems.

    ``fields`` are :class:`bracket.registry.FieldSpec` instances (duck-typed:
    only ``name``, ``label``, ``kind`` are read). An empty list means every
    named component resolved. Values that look like HuggingFace repo ids are
    skipped (see ``_HF_ID_RE``).
    """
    problems: list[str] = []
    for field in fields:
        if getattr(field, "kind", "string") not in _PATH_KINDS:
            continue
        raw = (values.get(field.name, "") or "").strip()
        if not raw:
            continue  # required-field emptiness is validated separately
        path = Path(raw)
        if not path.exists():
            if _looks_like_hf_id(raw):
                logger.info(
                    "preflight: treating %s=%r as a HuggingFace id "
                    "(not a local path)", field.name, raw,
                )
                continue
            problems.append(
                f"{field.name}: file not found: {raw} — every component must "
                f"exist locally before launch (downloads are opt-in via "
                f"BRACKET_ALLOW_DOWNLOADS)"
            )
            continue
        if field.kind == "dir" and not path.is_dir():
            problems.append(f"{field.name}: not a directory: {raw}")
            continue
        if path.is_file() and path.suffix.lower() in (".safetensors", ".sft"):
            try:
                read_safetensors_header(path)
            except ValueError as e:
                problems.append(f"{field.name}: {e}")
    return problems
