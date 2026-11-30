"""Component preflight (P0-4): every file a preset names must exist and, for
safetensors, carry a parseable header — BEFORE anything launches. A wrong
path must fail naming the field and file, never mid-run (or worse, trigger a
silent download)."""
from __future__ import annotations

import json
import struct
from pathlib import Path

import pytest

from bracket.preflight import (
    preflight_component_paths,
    read_safetensors_header,
)
from bracket.registry import FieldSpec


# ─────────────────────────── fixtures ───────────────────────────


def _write_safetensors(path: Path, tensors: dict[str, dict]) -> Path:
    """Minimal valid safetensors file: 8-byte LE header length + JSON header.
    Tensor data itself is irrelevant for header reads."""
    header = dict(tensors)
    blob = json.dumps(header).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(blob)) + blob)
    return path


_TENSOR = {"dtype": "BF16", "shape": [4, 4], "data_offsets": [0, 32]}


# ─────────────────────────── header reader ───────────────────────────


def test_read_safetensors_header_roundtrips(tmp_path: Path) -> None:
    p = _write_safetensors(tmp_path / "m.safetensors", {"w": _TENSOR})
    header = read_safetensors_header(p)
    assert header["w"]["dtype"] == "BF16"


def test_read_safetensors_header_rejects_garbage(tmp_path: Path) -> None:
    p = tmp_path / "junk.safetensors"
    p.write_bytes(b"\x89PNG not a safetensors file at all")
    with pytest.raises(ValueError, match="safetensors"):
        read_safetensors_header(p)


def test_read_safetensors_header_rejects_truncated(tmp_path: Path) -> None:
    p = tmp_path / "trunc.safetensors"
    p.write_bytes(struct.pack("<Q", 1000) + b"{")  # claims 1000-byte header
    with pytest.raises(ValueError, match="safetensors"):
        read_safetensors_header(p)


# ─────────────────────────── field preflight ───────────────────────────


def _field(name: str, kind: str, required: bool = True) -> FieldSpec:
    return FieldSpec(name=name, label=name, kind=kind, required=required)


def test_missing_path_is_reported_with_field_name(tmp_path: Path) -> None:
    problems = preflight_component_paths(
        [_field("dit_path", "path")],
        {"dit_path": str(tmp_path / "nope.safetensors")},
    )
    assert len(problems) == 1
    assert "dit_path" in problems[0]
    assert "nope.safetensors" in problems[0]


def test_existing_safetensors_passes(tmp_path: Path) -> None:
    p = _write_safetensors(tmp_path / "ok.safetensors", {"w": _TENSOR})
    problems = preflight_component_paths(
        [_field("dit_path", "path")], {"dit_path": str(p)},
    )
    assert problems == []


def test_corrupt_safetensors_is_reported(tmp_path: Path) -> None:
    p = tmp_path / "bad.safetensors"
    p.write_bytes(b"garbage")
    problems = preflight_component_paths(
        [_field("vae_path", "path")], {"vae_path": str(p)},
    )
    assert len(problems) == 1
    assert "vae_path" in problems[0]


def test_directory_value_for_path_kind_passes(tmp_path: Path) -> None:
    # Diffusers-layout components are directories; "path" accepts them.
    d = tmp_path / "model-dir"
    d.mkdir()
    problems = preflight_component_paths(
        [_field("pretrained_model", "path")], {"pretrained_model": str(d)},
    )
    assert problems == []


def test_dir_kind_requires_directory(tmp_path: Path) -> None:
    f = tmp_path / "a-file"
    f.write_text("x", encoding="utf-8")
    problems = preflight_component_paths(
        [_field("musubi_dir", "dir")], {"musubi_dir": str(f)},
    )
    assert len(problems) == 1
    assert "musubi_dir" in problems[0]


def test_hf_id_is_not_treated_as_local_path(tmp_path: Path) -> None:
    # No separators, no drive letter, doesn't exist locally → HF id; the
    # offline subprocess env makes a cold cache fail fast at launch instead.
    problems = preflight_component_paths(
        [_field("pretrained_model", "path")],
        {"pretrained_model": "stabilityai/stable-diffusion-xl-base-1.0"},
    )
    assert problems == []


def test_windows_style_missing_path_is_caught() -> None:
    problems = preflight_component_paths(
        [_field("dit_path", "path")],
        {"dit_path": r"Q:\definitely\missing\dit.safetensors"},
    )
    assert len(problems) == 1


def test_optional_empty_value_is_skipped(tmp_path: Path) -> None:
    problems = preflight_component_paths(
        [_field("video_vae_path", "filepath_optional", required=False)],
        {"video_vae_path": ""},
    )
    assert problems == []


def test_optional_nonempty_value_is_checked(tmp_path: Path) -> None:
    problems = preflight_component_paths(
        [_field("video_vae_path", "filepath_optional", required=False)],
        {"video_vae_path": str(tmp_path / "missing.safetensors")},
    )
    assert len(problems) == 1


def test_string_kind_is_never_path_checked() -> None:
    problems = preflight_component_paths(
        [_field("model_version", "string")], {"model_version": "klein-9b"},
    )
    assert problems == []


def test_multiple_problems_all_reported(tmp_path: Path) -> None:
    problems = preflight_component_paths(
        [_field("dit_path", "path"), _field("vae_path", "path")],
        {
            "dit_path": str(tmp_path / "no1.safetensors"),
            "vae_path": str(tmp_path / "no2.safetensors"),
        },
    )
    assert len(problems) == 2
