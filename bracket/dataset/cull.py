"""cull-dataset v1 — the shared export contract between cull and Bracket.

cull writes media, caption sidecars and a ``cull-dataset.json`` manifest;
Bracket renders every trainer config (musubi TOML + JSONL, sd-scripts nested
TOML, ai-toolkit dataset block) into its RUN directory and never edits the
export. Resolution, buckets, repeats, batch size, cache directories and
``target_frames`` are training choices and are NOT part of the export.

Validation is strict (contract rule 6): unknown version, incompatible kind,
missing or escaping files, empty captions and missing controls are all
REJECTED — no silent skipping and no empty derived dataset. ``speech``
exports have no Bracket consumer today and are rejected with a clear
message.

JSONL rendering follows contract rule 5: musubi JSONL rows carry ABSOLUTE
paths (``image_path``/``video_path``, ``caption``, ``control_path_0..N``) —
older musubi resolves relative paths against the working directory — and
JSONL datasets always get a ``cache_directory``. Field names match musubi's
``ImageJsonlDatasource``/``VideoJsonlDatasource`` at the pinned checkout.
Rule 2: video audio is muxed into the container, so no ``audio_path`` is
emitted and ai-toolkit video configs set ``do_audio``.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any, Optional

import toml

logger = logging.getLogger("bracket.dataset")

MANIFEST_FILENAME = "cull-dataset.json"

VALID_KINDS = ("image", "image_edit", "video", "video_ref", "music", "speech")
# Kinds Bracket can currently train from. speech is rejected outright.
CONSUMABLE_KINDS = ("image", "image_edit", "video", "video_ref", "music")
# Kinds whose controls are mandatory per item.
_CONTROL_REQUIRED_KINDS = ("image_edit",)

_ID_RE = re.compile(r"^[A-Za-z0-9_-]+$")


class CullManifestError(ValueError):
    """A cull-dataset export violates the v1 contract."""


@dataclass(frozen=True)
class CullItem:
    id: str
    split: str
    target: Path            # absolute, verified to exist
    caption_file: Path      # absolute, verified to exist
    caption: str            # the sidecar text (final; never add trigger_word)
    controls: tuple[Path, ...] = ()
    references: tuple[dict, ...] = ()
    extra: dict = field(default_factory=dict)


@dataclass(frozen=True)
class CullManifest:
    root: Path
    kind: str
    caption_profile: str
    trigger_word: str
    items: tuple[CullItem, ...]       # train split only
    val_items: tuple[CullItem, ...] = ()


def _resolve_relative(root: Path, rel: str, *, what: str, item_id: str) -> Path:
    """Contract: paths are POSIX, relative to the manifest, never escaping."""
    if not isinstance(rel, str) or not rel:
        raise CullManifestError(f"item {item_id}: {what} path missing")
    pp = PurePosixPath(rel)
    if pp.is_absolute() or (len(rel) > 1 and rel[1] == ":"):
        raise CullManifestError(
            f"item {item_id}: {what} must be a relative POSIX path, got {rel!r}"
        )
    resolved = (root / Path(*pp.parts)).resolve()
    try:
        resolved.relative_to(root.resolve())
    except ValueError:
        raise CullManifestError(
            f"item {item_id}: {what} escapes the export root: {rel!r}"
        ) from None
    if not resolved.is_file():
        raise CullManifestError(
            f"item {item_id}: {what} file not found: {rel!r} "
            f"(resolved: {resolved})"
        )
    return resolved


def load_cull_manifest(path: Path | str) -> CullManifest:
    """Load + validate a cull-dataset v1 export.

    ``path`` is the ``cull-dataset.json`` file or the export directory
    containing it. Every violation raises :class:`CullManifestError` naming
    the offending item — nothing is skipped silently.
    """
    path = Path(path)
    manifest_path = path / MANIFEST_FILENAME if path.is_dir() else path
    if not manifest_path.is_file():
        raise CullManifestError(f"manifest not found: {manifest_path}")
    root = manifest_path.parent.resolve()

    try:
        raw: dict[str, Any] = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as e:
        raise CullManifestError(f"manifest unreadable: {e}") from e

    if raw.get("format") != "cull-dataset":
        raise CullManifestError(
            f"not a cull-dataset manifest (format={raw.get('format')!r})"
        )
    if raw.get("version") != 1:
        raise CullManifestError(
            f"unsupported cull-dataset version {raw.get('version')!r}; "
            f"this Bracket build understands version 1"
        )
    kind = raw.get("kind")
    if kind not in VALID_KINDS:
        raise CullManifestError(f"unknown kind {kind!r}; valid: {VALID_KINDS}")
    if kind == "speech":
        raise CullManifestError(
            "speech exports have no Bracket consumer today — no preset trains "
            "from transcripts. Use a different kind or train elsewhere."
        )

    raw_items = raw.get("items")
    if not isinstance(raw_items, list) or not raw_items:
        raise CullManifestError("manifest has no items")

    seen_ids: set[str] = set()
    train: list[CullItem] = []
    val: list[CullItem] = []
    for entry in raw_items:
        iid = entry.get("id", "")
        if not isinstance(iid, str) or not _ID_RE.match(iid):
            raise CullManifestError(f"invalid item id {iid!r}")
        if iid in seen_ids:
            raise CullManifestError(f"item ids must be unique; duplicate {iid!r}")
        seen_ids.add(iid)
        split = entry.get("split", "train")
        if split not in ("train", "val"):
            raise CullManifestError(f"item {iid}: invalid split {split!r}")

        target = _resolve_relative(root, entry.get("target", ""),
                                   what="target", item_id=iid)
        caption_file = _resolve_relative(root, entry.get("caption_file", ""),
                                         what="caption_file", item_id=iid)
        caption = caption_file.read_text(encoding="utf-8")
        if not caption.strip():
            raise CullManifestError(f"item {iid}: caption file is empty")

        controls = tuple(
            _resolve_relative(root, c, what="control", item_id=iid)
            for c in (entry.get("controls") or [])
        )
        if kind in _CONTROL_REQUIRED_KINDS and not controls:
            raise CullManifestError(
                f"item {iid}: kind {kind!r} requires at least one control "
                f"image, found none"
            )
        references = tuple(dict(r) for r in (entry.get("references") or []))

        item = CullItem(
            id=iid, split=split, target=target, caption_file=caption_file,
            caption=caption, controls=controls, references=references,
            extra={k: v for k, v in entry.items()
                   if k not in ("id", "split", "target", "caption_file",
                                "controls", "references")},
        )
        (train if split == "train" else val).append(item)

    if not train:
        raise CullManifestError("no items with split='train'")

    return CullManifest(
        root=root,
        kind=kind,
        caption_profile=str(raw.get("caption_profile", "plain")),
        trigger_word=str(raw.get("trigger_word", "") or ""),
        items=tuple(train),
        val_items=tuple(val),
    )


def require_kind(manifest: CullManifest, allowed: tuple[str, ...], *, preset: str) -> None:
    """Contract rule 6: a kind incompatible with the preset is rejected."""
    if manifest.kind not in allowed:
        raise CullManifestError(
            f"dataset kind {manifest.kind!r} is incompatible with preset "
            f"{preset!r} (accepts: {', '.join(allowed)})"
        )


# ─────────────────────────────── musubi ───────────────────────────────


def render_musubi_toml(
    manifest: CullManifest,
    out_dir: Path,
    *,
    resolution: list[int],
    batch_size: int,
    num_repeats: int = 1,
    caption_extension: str = ".txt",
    target_frames: Optional[list[int]] = None,
    source_fps: Optional[float] = None,
) -> Path:
    """Render a musubi-flat dataset TOML + JSONL into ``out_dir``.

    Image/edit kinds emit ``image_jsonl_file``; video kinds emit
    ``video_jsonl_file`` (+ ``target_frames``/``source_fps`` when given).
    Music has no musubi consumer. Paths in the JSONL are ABSOLUTE and a
    ``cache_directory`` is always set (contract rule 5).
    """
    if manifest.kind == "music":
        raise CullManifestError(
            "kind 'music' has no musubi renderer — ACE-Step/YuE2 train via "
            "ai-toolkit (aitk_dataset_config)"
        )
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = out_dir / "cache"
    cache_dir.mkdir(exist_ok=True)
    jsonl_path = out_dir / "cull_dataset.jsonl"

    is_video = manifest.kind in ("video", "video_ref")
    path_key = "video_path" if is_video else "image_path"
    with jsonl_path.open("w", encoding="utf-8") as f:
        for item in manifest.items:
            row: dict[str, Any] = {
                path_key: str(item.target),
                "caption": item.caption,
            }
            for i, ctrl in enumerate(item.controls):
                row[f"control_path_{i}"] = str(ctrl)
            # Rule 2: audio is muxed into the video container — never emit a
            # separate audio_path.
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    ds_block: dict[str, Any] = {
        ("video_jsonl_file" if is_video else "image_jsonl_file"): str(jsonl_path),
        "cache_directory": str(cache_dir),
        "num_repeats": int(num_repeats),
    }
    if is_video:
        if target_frames:
            ds_block["target_frames"] = [int(x) for x in target_frames]
        if source_fps is not None:
            ds_block["source_fps"] = float(source_fps)

    document = {
        "general": {
            "resolution": [int(resolution[0]), int(resolution[1])],
            "caption_extension": caption_extension,
            "batch_size": int(batch_size),
            "enable_bucket": True,
            "bucket_no_upscale": False,
        },
        "datasets": [ds_block],
    }
    toml_path = out_dir / "dataset.toml"
    toml_path.write_text(toml.dumps(document), encoding="utf-8")
    logger.info("rendered musubi cull dataset: %s (%d items)",
                toml_path, len(manifest.items))
    return toml_path


# ─────────────────────────────── sd-scripts ───────────────────────────────


def render_sd_scripts_toml(
    manifest: CullManifest,
    out_path: Path,
    *,
    resolution: list[int],
    batch_size: int,
    num_repeats: int = 1,
) -> Path:
    """Render an sd-scripts nested TOML for an image export.

    The cull layout (``data/<id>.<ext>`` + ``data/<id>.txt``) is already the
    sidecar-caption folder sd-scripts expects, so the subset points straight
    at the export's ``data/`` directory.
    """
    if manifest.kind != "image":
        raise CullManifestError(
            f"sd-scripts renders only kind 'image'; got {manifest.kind!r}"
        )
    data_dir = manifest.root / "data"
    document = {
        "general": {"caption_extension": ".txt"},
        "datasets": [{
            "resolution": [int(resolution[0]), int(resolution[1])],
            "batch_size": int(batch_size),
            "enable_bucket": True,
            "bucket_no_upscale": False,
            "subsets": [{
                "image_dir": str(data_dir).replace("\\", "/"),
                "num_repeats": int(num_repeats),
                "caption_extension": ".txt",
            }],
        }],
    }
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(toml.dumps(document), encoding="utf-8")
    return out_path


# ─────────────────────────────── ai-toolkit ───────────────────────────────


_AITK_FOLDER_KINDS = ("music", "video")


def render_aitk_folder_toml(manifest: CullManifest, out_path: Path) -> Path:
    """Render a folder-pointer TOML for a music/video export (aitk presets).

    ai-toolkit's dataset block is a folder + caption extension; Bracket's
    aitk trainers extract both via ``image_dir_for()`` from an
    sd-scripts-shaped TOML, and the profile's ``dataset_extra`` supplies the
    video knobs (num_frames / fps / do_audio). The cull layout
    (``data/<id>.<ext>`` + ``data/<id>.txt``) is already sidecar form, so
    the subset points straight at the export's ``data/`` directory. Image
    exports go through :func:`render_sd_scripts_toml` instead so per-class
    caps still work; ``image_edit``/``video_ref`` need control/reference
    paths this bridge cannot carry and are rejected.
    """
    if manifest.kind not in _AITK_FOLDER_KINDS:
        raise CullManifestError(
            f"render_aitk_folder_toml renders kinds {_AITK_FOLDER_KINDS}; "
            f"got {manifest.kind!r} (image flows through "
            "render_sd_scripts_toml; image_edit/video_ref controls cannot "
            "ride the ai-toolkit folder bridge yet)"
        )
    data_dir = manifest.root / "data"
    document = {
        "general": {"caption_extension": ".txt"},
        "datasets": [{
            "subsets": [{
                "image_dir": str(data_dir).replace("\\", "/"),
                "caption_extension": ".txt",
            }],
        }],
    }
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(toml.dumps(document), encoding="utf-8")
    logger.info("rendered aitk folder dataset: %s (%d items)",
                out_path, len(manifest.items))
    return out_path


def aitk_dataset_config(manifest: CullManifest) -> dict[str, Any]:
    """The ai-toolkit dataset-block fields for a cull export.

    ai-toolkit reads sidecar captions as-is; cull already wrote the trigger
    word into every sidecar (contract rule 1), so ``trigger_word`` must stay
    unset in the job config. Controls map to ``control_path_1..3``; video
    kinds set ``do_audio`` because audio is muxed into the container.
    """
    cfg: dict[str, Any] = {
        "folder_path": str(manifest.root / "data"),
        "caption_ext": "txt",
    }
    n_controls = max((len(i.controls) for i in manifest.items), default=0)
    for c in range(1, min(n_controls, 3) + 1):
        cfg[f"control_path_{c}"] = str(manifest.root / f"control_{c}")
    if manifest.kind in ("video", "video_ref"):
        cfg["do_audio"] = True
    return cfg
