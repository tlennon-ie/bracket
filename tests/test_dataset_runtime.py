"""Tests for derive_run_toml — format conversion + batch_size injection."""
from __future__ import annotations

from pathlib import Path

import pytest
import toml

from bracket.dataset.runtime import derive_run_toml


def _write_nested(path: Path) -> None:
    """sd-scripts nested format — what build_subset emits."""
    path.write_text(toml.dumps({
        "general": {"caption_extension": ".txt"},
        "datasets": [{
            "resolution": [1024, 1024],
            "batch_size": 1,
            "enable_bucket": True,
            "subsets": [
                {"image_dir": "C:/imgs/a", "num_repeats": 4, "caption_extension": ".txt"},
                {"image_dir": "C:/imgs/b", "num_repeats": 16},
            ],
        }],
    }), encoding="utf-8")


def test_sd_scripts_format_passthrough_with_batch_override(tmp_path: Path):
    src = tmp_path / "src.toml"; _write_nested(src)
    out = derive_run_toml(src, tmp_path / "out.toml", batch_size=4)
    data = toml.load(out)
    # Still nested
    assert "subsets" in data["datasets"][0]
    # batch_size at [[datasets]] level
    assert data["datasets"][0]["batch_size"] == 4


def test_musubi_format_converts_subsets_to_flat(tmp_path: Path):
    src = tmp_path / "src.toml"; _write_nested(src)
    out = derive_run_toml(src, tmp_path / "out.toml", batch_size=2, target_format="musubi")
    data = toml.load(out)
    # No nested 'subsets' key
    assert all("subsets" not in ds for ds in data["datasets"])
    # Each [[datasets]] uses image_directory (musubi spelling)
    assert all("image_directory" in ds for ds in data["datasets"])
    assert all("image_dir" not in ds for ds in data["datasets"])
    # 2 datasets (one per source subset)
    assert len(data["datasets"]) == 2
    assert data["datasets"][0]["num_repeats"] == 4
    assert data["datasets"][1]["num_repeats"] == 16
    # batch_size hoisted to [general]
    assert data["general"]["batch_size"] == 2
    # Resolution + enable_bucket also hoisted
    assert data["general"]["resolution"] == [1024, 1024]
    assert data["general"]["enable_bucket"] is True


def test_musubi_format_without_batch_size_omits_general_override(tmp_path: Path):
    src = tmp_path / "src.toml"; _write_nested(src)
    out = derive_run_toml(src, tmp_path / "out.toml", target_format="musubi")
    data = toml.load(out)
    # Source-level batch_size=1 was hoisted into general
    assert data["general"]["batch_size"] == 1


def test_invalid_target_format_raises(tmp_path: Path):
    src = tmp_path / "src.toml"; _write_nested(src)
    with pytest.raises(ValueError, match="target_format"):
        derive_run_toml(src, tmp_path / "out.toml", target_format="exotic")


def test_already_flat_input_passes_through_for_musubi(tmp_path: Path):
    """If a user feeds a flat TOML directly, musubi conversion is idempotent."""
    src = tmp_path / "src.toml"
    src.write_text(toml.dumps({
        "general": {"caption_extension": ".txt", "resolution": [1024, 1024]},
        "datasets": [
            {"image_directory": "C:/x", "num_repeats": 4},
        ],
    }), encoding="utf-8")
    out = derive_run_toml(src, tmp_path / "out.toml", batch_size=8, target_format="musubi")
    data = toml.load(out)
    assert data["datasets"][0]["image_directory"] == "C:/x"
    assert data["general"]["batch_size"] == 8


# ─────────────────────── musubi schema fidelity (P0-5) ───────────────────────
# The target schema is musubi-tuner's ConfigSanitizer
# (src/musubi_tuner/dataset/config_utils.py). [general] accepts ONLY
# caption_extension / batch_size / num_repeats / resolution / enable_bucket /
# bucket_no_upscale; everything else there is REJECTED (strict voluptuous
# Schema). Per-dataset blocks additionally accept cache/control/jsonl and the
# video keys.


def test_musubi_general_never_carries_illegal_keys(tmp_path: Path):
    src = tmp_path / "src.toml"
    src.write_text(toml.dumps({
        "general": {
            "caption_extension": ".txt",
            "min_bucket_reso": 256, "max_bucket_reso": 2048,
            "bucket_reso_steps": 64, "network_multiplier": 1.0,
        },
        "datasets": [{
            "resolution": [512, 512], "min_bucket_reso": 256,
            "subsets": [{"image_dir": "C:/imgs/a", "num_repeats": 1}],
        }],
    }), encoding="utf-8")
    out = derive_run_toml(src, tmp_path / "out.toml", target_format="musubi")
    data = toml.load(out)
    for bad in ("min_bucket_reso", "max_bucket_reso", "bucket_reso_steps",
                "network_multiplier"):
        assert bad not in data["general"]
        assert all(bad not in ds for ds in data["datasets"])


def test_musubi_nested_subset_keeps_cache_and_control_dirs(tmp_path: Path):
    src = tmp_path / "src.toml"
    src.write_text(toml.dumps({
        "general": {"caption_extension": ".txt"},
        "datasets": [{
            "resolution": [512, 512],
            "subsets": [{
                "image_dir": "C:/imgs/a", "num_repeats": 2,
                "cache_directory": "C:/cache/a",
                "control_directory": "C:/ctrl/a",
            }],
        }],
    }), encoding="utf-8")
    out = derive_run_toml(src, tmp_path / "out.toml", target_format="musubi")
    ds = toml.load(out)["datasets"][0]
    assert ds["cache_directory"] == "C:/cache/a"
    assert ds["control_directory"] == "C:/ctrl/a"


def test_musubi_flat_video_dataset_passes_through_video_keys(tmp_path: Path):
    src = tmp_path / "src.toml"
    src.write_text(toml.dumps({
        "general": {"caption_extension": ".txt", "resolution": [512, 512]},
        "datasets": [{
            "video_directory": "C:/vids", "cache_directory": "C:/cache/v",
            "target_frames": [1, 25, 45], "frame_extraction": "head",
            "source_fps": 24.0, "num_repeats": 1,
        }],
    }), encoding="utf-8")
    out = derive_run_toml(src, tmp_path / "out.toml", target_format="musubi")
    ds = toml.load(out)["datasets"][0]
    assert ds["video_directory"] == "C:/vids"
    assert ds["target_frames"] == [1, 25, 45]
    assert ds["frame_extraction"] == "head"
    assert ds["source_fps"] == 24.0
    assert ds["cache_directory"] == "C:/cache/v"


def test_musubi_drops_sd_scripts_only_subset_keys(tmp_path: Path):
    src = tmp_path / "src.toml"
    src.write_text(toml.dumps({
        "general": {"caption_extension": ".txt"},
        "datasets": [{
            "resolution": [512, 512],
            "subsets": [{
                "image_dir": "C:/imgs/a", "num_repeats": 1,
                "shuffle_caption": True, "keep_tokens": 2, "flip_aug": True,
            }],
        }],
    }), encoding="utf-8")
    out = derive_run_toml(src, tmp_path / "out.toml", target_format="musubi")
    ds = toml.load(out)["datasets"][0]
    for bad in ("shuffle_caption", "keep_tokens", "flip_aug"):
        assert bad not in ds


@pytest.mark.vendored
def test_musubi_output_passes_vendored_sanitizer(tmp_path: Path):
    """Validate a derived image AND video TOML against the real musubi
    ConfigSanitizer at the pinned checkout, running inside the trainer venv
    (config_utils transitively imports torch, so the repo venv can't load
    it). Skips when BRACKET_MUSUBI_DIR / BRACKET_VENV_PYTHON are unset."""
    import os
    import subprocess

    musubi = os.environ.get("BRACKET_MUSUBI_DIR", "")
    venv_py = os.environ.get("BRACKET_VENV_PYTHON", "")
    if not musubi or not venv_py or not Path(venv_py).is_file():
        pytest.skip("BRACKET_MUSUBI_DIR / BRACKET_VENV_PYTHON not set")
    if not (Path(musubi) / "src" / "musubi_tuner" / "dataset" / "config_utils.py").is_file():
        pytest.skip("musubi checkout missing config_utils.py")

    def _sanitize(toml_path: Path) -> None:
        proc = subprocess.run(
            [venv_py, "-c",
             "import sys, toml\n"
             "from musubi_tuner.dataset.config_utils import ConfigSanitizer\n"
             "ConfigSanitizer().sanitize_user_config(toml.load(sys.argv[1]))\n"
             "print('OK')",
             str(toml_path)],
            capture_output=True, text=True, timeout=120,
        )
        assert proc.returncode == 0, (
            f"vendored sanitizer rejected {toml_path.name}:\n{proc.stderr[-2000:]}"
        )

    image_src = tmp_path / "img.toml"
    image_src.write_text(toml.dumps({
        "general": {"caption_extension": ".txt", "min_bucket_reso": 256},
        "datasets": [{
            "resolution": [512, 512], "batch_size": 1, "enable_bucket": True,
            "subsets": [{
                "image_dir": "C:/imgs/a", "num_repeats": 1,
                "cache_directory": "C:/cache/a",
            }],
        }],
    }), encoding="utf-8")
    out = derive_run_toml(image_src, tmp_path / "img_out.toml", batch_size=1,
                          target_format="musubi")
    _sanitize(out)

    video_src = tmp_path / "vid.toml"
    video_src.write_text(toml.dumps({
        "general": {"caption_extension": ".txt", "resolution": [512, 512]},
        "datasets": [{
            "video_directory": "C:/vids", "cache_directory": "C:/cache/v",
            "target_frames": [1, 25], "frame_extraction": "head",
            "num_repeats": 1,
        }],
    }), encoding="utf-8")
    out = derive_run_toml(video_src, tmp_path / "vid_out.toml", batch_size=1,
                          target_format="musubi")
    _sanitize(out)
