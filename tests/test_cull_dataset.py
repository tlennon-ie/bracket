"""cull-dataset v1 contract (P0-5): manifest loading, validation, and
per-trainer rendering. See the shared contract in the upgrade brief: Bracket
renders every trainer config into its run directory and never edits the
export; it must REJECT unknown versions, incompatible kinds, missing or
escaping files, empty captions and missing controls — no silent skipping and
no empty derived dataset."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
import toml

from bracket.dataset.cull import (
    CullManifestError,
    aitk_dataset_config,
    load_cull_manifest,
    render_musubi_toml,
    render_sd_scripts_toml,
)


# ─────────────────────────── fixture builder ───────────────────────────
# Tiny per-kind exports generated in-code (contract rule 7).


def make_export(
    root: Path,
    *,
    kind: str = "image",
    n: int = 2,
    caption: str = "a photo of a thing",
    controls: int = 0,
    version: int = 1,
    tweak=None,
) -> Path:
    data = root / "data"
    data.mkdir(parents=True)
    media_ext = {
        "image": ".png", "image_edit": ".png",
        "video": ".mp4", "video_ref": ".mp4",
        "music": ".wav", "speech": ".wav",
    }[kind]
    items = []
    for i in range(n):
        iid = f"item{i:03d}"
        (data / f"{iid}{media_ext}").write_bytes(b"\x00\x01")
        (data / f"{iid}.txt").write_text(caption, encoding="utf-8")
        item = {
            "id": iid, "split": "train",
            "target": f"data/{iid}{media_ext}",
            "caption_file": f"data/{iid}.txt",
            "controls": [], "references": [],
            "sha256": "0" * 64, "caption_source": "human", "reviewed": True,
        }
        for c in range(1, controls + 1):
            cdir = root / f"control_{c}"
            cdir.mkdir(exist_ok=True)
            (cdir / f"{iid}.png").write_bytes(b"\x00")
            item["controls"].append(f"control_{c}/{iid}.png")
        items.append(item)
    manifest = {
        "format": "cull-dataset", "version": version, "kind": kind,
        "caption_profile": "plain", "trigger_word": "", "items": items,
    }
    if tweak:
        tweak(manifest, root)
    (root / "cull-dataset.json").write_text(
        json.dumps(manifest), encoding="utf-8",
    )
    return root / "cull-dataset.json"


# ─────────────────────────── loading + validation ───────────────────────────


def test_load_valid_image_export(tmp_path: Path):
    mf = load_cull_manifest(make_export(tmp_path / "e", kind="image"))
    assert mf.kind == "image"
    assert len(mf.items) == 2
    assert mf.items[0].caption == "a photo of a thing"


def test_load_accepts_export_directory(tmp_path: Path):
    make_export(tmp_path / "e", kind="image")
    mf = load_cull_manifest(tmp_path / "e")
    assert len(mf.items) == 2


def test_unknown_version_rejected(tmp_path: Path):
    p = make_export(tmp_path / "e", version=2)
    with pytest.raises(CullManifestError, match="version"):
        load_cull_manifest(p)


def test_wrong_format_rejected(tmp_path: Path):
    p = make_export(tmp_path / "e",
                    tweak=lambda m, r: m.update(format="something-else"))
    with pytest.raises(CullManifestError, match="format"):
        load_cull_manifest(p)


def test_speech_kind_rejected_with_clear_message(tmp_path: Path):
    p = make_export(tmp_path / "e", kind="speech")
    with pytest.raises(CullManifestError, match="speech"):
        load_cull_manifest(p)


def test_missing_target_file_rejected(tmp_path: Path):
    def drop_file(m, root):
        (root / "data" / "item000.png").unlink()
    p = make_export(tmp_path / "e", tweak=drop_file)
    with pytest.raises(CullManifestError, match="item000"):
        load_cull_manifest(p)


def test_escaping_path_rejected(tmp_path: Path):
    def escape(m, root):
        m["items"][0]["target"] = "../outside.png"
    p = make_export(tmp_path / "e", tweak=escape)
    with pytest.raises(CullManifestError, match="escape"):
        load_cull_manifest(p)


def test_absolute_path_rejected(tmp_path: Path):
    def absolute(m, root):
        m["items"][0]["target"] = str(root / "data" / "item000.png")
    p = make_export(tmp_path / "e", tweak=absolute)
    with pytest.raises(CullManifestError, match="relative"):
        load_cull_manifest(p)


def test_empty_caption_rejected(tmp_path: Path):
    p = make_export(tmp_path / "e", caption="   \n")
    with pytest.raises(CullManifestError, match="caption"):
        load_cull_manifest(p)


def test_duplicate_ids_rejected(tmp_path: Path):
    def dupe(m, root):
        m["items"][1]["id"] = m["items"][0]["id"]
    p = make_export(tmp_path / "e", tweak=dupe)
    with pytest.raises(CullManifestError, match="unique"):
        load_cull_manifest(p)


def test_image_edit_requires_controls(tmp_path: Path):
    p = make_export(tmp_path / "e", kind="image_edit", controls=0)
    with pytest.raises(CullManifestError, match="control"):
        load_cull_manifest(p)


def test_no_train_items_rejected(tmp_path: Path):
    def all_val(m, root):
        for it in m["items"]:
            it["split"] = "val"
    p = make_export(tmp_path / "e", tweak=all_val)
    with pytest.raises(CullManifestError, match="train"):
        load_cull_manifest(p)


# ─────────────────────────── musubi rendering ───────────────────────────


def test_render_musubi_image_jsonl(tmp_path: Path):
    mf = load_cull_manifest(make_export(tmp_path / "e", kind="image"))
    out = render_musubi_toml(mf, tmp_path / "run", resolution=[512, 512],
                             batch_size=1)
    data = toml.load(out)
    ds = data["datasets"][0]
    assert "image_jsonl_file" in ds
    assert "cache_directory" in ds  # contract rule 5: JSONL needs a cache dir
    assert data["general"]["batch_size"] == 1
    rows = [json.loads(l) for l in
            Path(ds["image_jsonl_file"]).read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 2
    for r in rows:
        assert Path(r["image_path"]).is_absolute()  # rule 5
        assert Path(r["image_path"]).exists()
        assert r["caption"] == "a photo of a thing"


def test_render_musubi_edit_jsonl_has_controls(tmp_path: Path):
    mf = load_cull_manifest(
        make_export(tmp_path / "e", kind="image_edit", controls=2))
    out = render_musubi_toml(mf, tmp_path / "run", resolution=[512, 512],
                             batch_size=1)
    ds = toml.load(out)["datasets"][0]
    rows = [json.loads(l) for l in
            Path(ds["image_jsonl_file"]).read_text(encoding="utf-8").splitlines()]
    for r in rows:
        assert Path(r["control_path_0"]).is_absolute()
        assert Path(r["control_path_1"]).exists()


def test_render_musubi_video_jsonl(tmp_path: Path):
    mf = load_cull_manifest(make_export(tmp_path / "e", kind="video"))
    out = render_musubi_toml(mf, tmp_path / "run", resolution=[256, 256],
                             batch_size=1, target_frames=[1, 17])
    ds = toml.load(out)["datasets"][0]
    assert "video_jsonl_file" in ds
    assert ds["target_frames"] == [1, 17]
    rows = [json.loads(l) for l in
            Path(ds["video_jsonl_file"]).read_text(encoding="utf-8").splitlines()]
    assert all(Path(r["video_path"]).is_absolute() for r in rows)
    # Rule 2: audio is muxed into the video container; no audio_path emitted.
    assert all("audio_path" not in r for r in rows)


def test_render_musubi_rejects_music(tmp_path: Path):
    mf = load_cull_manifest(make_export(tmp_path / "e", kind="music"))
    with pytest.raises(CullManifestError, match="music"):
        render_musubi_toml(mf, tmp_path / "run", resolution=[512, 512],
                           batch_size=1)


# ─────────────────────────── sd-scripts rendering ───────────────────────────


def test_render_sd_scripts_image(tmp_path: Path):
    mf = load_cull_manifest(make_export(tmp_path / "e", kind="image"))
    out = render_sd_scripts_toml(mf, tmp_path / "run" / "ds.toml",
                                 resolution=[1024, 1024], batch_size=2)
    data = toml.load(out)
    ds = data["datasets"][0]
    assert ds["batch_size"] == 2
    sub = ds["subsets"][0]
    assert Path(sub["image_dir"]).name == "data"
    assert sub["caption_extension"] == ".txt"


def test_render_sd_scripts_rejects_non_image(tmp_path: Path):
    mf = load_cull_manifest(make_export(tmp_path / "e", kind="video"))
    with pytest.raises(CullManifestError, match="image"):
        render_sd_scripts_toml(mf, tmp_path / "ds.toml",
                               resolution=[512, 512], batch_size=1)


# ─────────────────────────── ai-toolkit rendering ───────────────────────────


def test_aitk_config_image(tmp_path: Path):
    mf = load_cull_manifest(make_export(tmp_path / "e", kind="image"))
    cfg = aitk_dataset_config(mf)
    assert Path(cfg["folder_path"]).name == "data"
    assert cfg["caption_ext"] == "txt"
    assert "control_path_1" not in cfg


def test_aitk_config_edit_has_control_paths(tmp_path: Path):
    mf = load_cull_manifest(
        make_export(tmp_path / "e", kind="image_edit", controls=2))
    cfg = aitk_dataset_config(mf)
    assert Path(cfg["control_path_1"]).name == "control_1"
    assert Path(cfg["control_path_2"]).name == "control_2"


def test_aitk_config_video_sets_do_audio(tmp_path: Path):
    mf = load_cull_manifest(make_export(tmp_path / "e", kind="video"))
    cfg = aitk_dataset_config(mf)
    assert cfg["do_audio"] is True  # rule 2: audio muxed in the container


def test_render_aitk_folder_toml_music(tmp_path: Path):
    """A music export renders a folder-pointer TOML that the aitk bridge
    (image_dir_for) resolves to the export's data/ dir + txt captions."""
    from bracket.dataset.aitk_dataset import image_dir_for
    from bracket.dataset.cull import render_aitk_folder_toml

    mf = load_cull_manifest(make_export(tmp_path / "e", kind="music"))
    out = render_aitk_folder_toml(mf, tmp_path / "run" / "cull_dataset.toml")
    folder, ext = image_dir_for(out)
    assert Path(folder) == (mf.root / "data").resolve()
    assert ext == "txt"


def test_render_aitk_folder_toml_video(tmp_path: Path):
    """Video exports ride the same folder bridge — aitk's dataloader reads
    clips from the sidecar folder; the profile supplies num_frames/fps."""
    from bracket.dataset.aitk_dataset import image_dir_for
    from bracket.dataset.cull import render_aitk_folder_toml

    mf = load_cull_manifest(make_export(tmp_path / "e", kind="video"))
    out = render_aitk_folder_toml(mf, tmp_path / "run" / "cull_dataset.toml")
    folder, ext = image_dir_for(out)
    assert Path(folder) == (mf.root / "data").resolve()
    assert ext == "txt"


def test_render_aitk_folder_toml_rejects_other_kinds(tmp_path: Path):
    from bracket.dataset.cull import render_aitk_folder_toml

    for kind, pat in (("image", "render_sd_scripts_toml"),
                      ("image_edit", "folder bridge"),
                      ("video_ref", "folder bridge")):
        controls = 1 if kind == "image_edit" else 0
        mf = load_cull_manifest(
            make_export(tmp_path / f"e-{kind}", kind=kind, controls=controls))
        with pytest.raises(CullManifestError, match=pat):
            render_aitk_folder_toml(mf, tmp_path / f"{kind}.toml")
