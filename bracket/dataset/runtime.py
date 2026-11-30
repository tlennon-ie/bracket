"""Per-run TOML derivation + format conversion.

Two dataset-config dialects in the wild:

  sd-scripts (nested):                 musubi-tuner (flat):
    [[datasets]]                          [[datasets]]
    resolution = [1024, 1024]             image_directory = "..."
    batch_size = 1                        cache_directory = "..."
      [[datasets.subsets]]                num_repeats = 1
      image_dir = "..."
      num_repeats = 1

`build_subset()` emits the nested form (sd-scripts-native). Musubi-tuner
scripts (zimage_cache_latents, flux_2_train_network, etc.) reject the nested
form with `extra keys not allowed @ data['datasets'][0]['subsets']`. So
musubi-using adapters call `derive_run_toml(..., target_format="musubi")`
which both injects `batch_size` AND converts the schema.

SDXL adapters use `target_format="sd-scripts"` (the default) which only
injects batch_size — the source is already in the right shape.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import toml

logger = logging.getLogger("bracket.dataset")

# The musubi-tuner dataset schema, transcribed from the pinned checkout's
# ConfigSanitizer (src/musubi_tuner/dataset/config_utils.py). musubi's
# validator is STRICT: an unknown key anywhere rejects the whole config, so
# the converter must emit exactly this vocabulary and nothing else.
#
# [general] accepts only the "ascendable" keys.
_MUSUBI_GENERAL_KEYS = frozenset({
    "caption_extension", "batch_size", "num_repeats", "resolution",
    "enable_bucket", "bucket_no_upscale",
})
# Per-[[datasets]] block: ascendable + image-distinct + video-distinct keys.
_MUSUBI_DATASET_KEYS = _MUSUBI_GENERAL_KEYS | frozenset({
    # image-distinct
    "image_directory", "image_jsonl_file", "cache_directory",
    "control_directory", "multiple_target", "fp_latent_window_size",
    "fp_1f_clean_indices", "fp_1f_target_index", "fp_1f_no_post",
    "no_resize_control", "control_resolution",
    # video-distinct
    "video_directory", "video_jsonl_file", "target_frames",
    "frame_extraction", "frame_stride", "frame_sample", "max_frames",
    "source_fps",
})


# ─────────────────────────────── conversion ───────────────────────────────


def _filter_musubi_keys(block: dict, allowed: frozenset, where: str) -> dict:
    """Keep only musubi-legal keys; log what gets dropped (never silent)."""
    kept = {k: v for k, v in block.items() if k in allowed}
    dropped = sorted(set(block) - set(kept))
    if dropped:
        logger.warning(
            "musubi conversion dropped keys not in musubi's %s schema: %s",
            where, ", ".join(dropped),
        )
    return kept


def _to_musubi_flat(data: dict) -> dict:
    """Transform sd-scripts-nested → musubi-flat.

    Each dataset+subset combination becomes one musubi `[[datasets]]` block
    with `image_directory` (note: NOT `image_dir`) and `num_repeats`.
    Shared dataset-level keys (resolution, bucket toggles) hoist into
    [general]; per-subset musubi keys (cache_directory, control_directory,
    JSONL references, the video keys) are carried through. Keys musubi's
    strict validator would reject (sd-scripts-only options, min/max bucket
    reso, network_multiplier, …) are dropped WITH a logged warning.
    """
    out_general = _filter_musubi_keys(
        dict(data.get("general", {})), _MUSUBI_GENERAL_KEYS, "[general]",
    )
    out_datasets: list[dict] = []
    for ds in data.get("datasets", []):
        # Promote shared dataset-level keys into general (first write wins).
        for hoist_key in ("resolution", "batch_size", "enable_bucket",
                          "bucket_no_upscale"):
            if hoist_key in ds:
                out_general.setdefault(hoist_key, ds[hoist_key])
        if "subsets" in ds:
            for sub in ds["subsets"]:
                if "image_dir" not in sub and "image_directory" not in sub:
                    continue
                flat = dict(sub)
                if "image_dir" in flat:
                    flat["image_directory"] = flat.pop("image_dir")
                flat["num_repeats"] = int(flat.get("num_repeats", 1))
                out_datasets.append(_filter_musubi_keys(
                    flat, _MUSUBI_DATASET_KEYS, "[[datasets]]",
                ))
        else:
            # Already flat; pass through (rename image_dir → image_directory
            # if present) keeping every musubi-legal key, incl. video keys.
            flat = dict(ds)
            if "image_dir" in flat and "image_directory" not in flat:
                flat["image_directory"] = flat.pop("image_dir")
            out_datasets.append(_filter_musubi_keys(
                flat, _MUSUBI_DATASET_KEYS, "[[datasets]]",
            ))
    return {"general": out_general, "datasets": out_datasets}


def _inject_batch_size_nested(data: dict, batch_size: int) -> None:
    """sd-scripts-nested: batch_size lives at the [[datasets]] level."""
    for ds in data.get("datasets", []):
        ds["batch_size"] = int(batch_size)


def _inject_batch_size_flat(data: dict, batch_size: int) -> None:
    """musubi-flat: batch_size lives in [general]."""
    data.setdefault("general", {})["batch_size"] = int(batch_size)


# ─────────────────────────────── public API ───────────────────────────────


def derive_run_toml(
    source_toml: Path,
    target_path: Path,
    *,
    batch_size: Optional[int] = None,
    target_format: str = "sd-scripts",
) -> Path:
    """Read source TOML, emit per-run TOML in the requested format.

    Args:
        source_toml: subset TOML produced by build_subset (sd-scripts-nested).
        target_path: where to write the derived TOML.
        batch_size: if given, override every dataset's batch_size.
        target_format:
            "sd-scripts" — pass-through (default), inject batch_size at [[datasets]]
            "musubi"     — convert to flat schema, inject batch_size in [general]
    """
    if target_format not in ("sd-scripts", "musubi"):
        raise ValueError(f"target_format must be 'sd-scripts' or 'musubi', got {target_format!r}")

    data = toml.load(Path(source_toml))
    if target_format == "musubi":
        data = _to_musubi_flat(data)
        if batch_size is not None:
            _inject_batch_size_flat(data, batch_size)
    else:
        if batch_size is not None:
            _inject_batch_size_nested(data, batch_size)

    target_path = Path(target_path)
    target_path.parent.mkdir(parents=True, exist_ok=True)
    with target_path.open("w", encoding="utf-8") as f:
        toml.dump(data, f)
    return target_path
