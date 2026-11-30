"""Tests for trainer subprocess environment construction.

Covers two runtime guarantees:
  - P0-1 offline-by-default: every LaunchSpec env carries HF offline flags
    unless the user explicitly opts into downloads via
    ``BRACKET_ALLOW_DOWNLOADS``.
  - P0-2 ai-toolkit launch: ai-toolkit must NOT inherit ``TQDM_DISABLE=1``
    (its ``toolkit/progress_bar.py`` calls ``self._time()`` after
    ``tqdm.__init__``, which returns early when tqdm is disabled — crashing
    every run before step 1). Its env must also pin an explicit
    ``MODELS_PATH`` so ai-toolkit's auto-download location is deterministic.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from bracket.trainer.base import make_subprocess_env

_OFFLINE_FLAGS = ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE")


# ─────────────────────────── offline by default ───────────────────────────


def test_offline_flags_set_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("BRACKET_ALLOW_DOWNLOADS", raising=False)
    env = make_subprocess_env()
    for flag in _OFFLINE_FLAGS:
        assert env[flag] == "1"


def test_offline_overrides_inherited_online_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("BRACKET_ALLOW_DOWNLOADS", raising=False)
    monkeypatch.setenv("HF_HUB_OFFLINE", "0")
    env = make_subprocess_env()
    assert env["HF_HUB_OFFLINE"] == "1"


@pytest.mark.parametrize("value", ["1", "true", "TRUE", "yes"])
def test_allow_downloads_opt_in(
    monkeypatch: pytest.MonkeyPatch, value: str,
) -> None:
    monkeypatch.setenv("BRACKET_ALLOW_DOWNLOADS", value)
    for flag in _OFFLINE_FLAGS:
        monkeypatch.delenv(flag, raising=False)
    env = make_subprocess_env()
    for flag in _OFFLINE_FLAGS:
        assert flag not in env


@pytest.mark.parametrize("value", ["0", "false", "no", ""])
def test_allow_downloads_falsey_stays_offline(
    monkeypatch: pytest.MonkeyPatch, value: str,
) -> None:
    monkeypatch.setenv("BRACKET_ALLOW_DOWNLOADS", value)
    env = make_subprocess_env()
    for flag in _OFFLINE_FLAGS:
        assert env[flag] == "1"


def test_extra_wins_over_offline_defaults(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("BRACKET_ALLOW_DOWNLOADS", raising=False)
    env = make_subprocess_env({"HF_HUB_OFFLINE": "0"})
    assert env["HF_HUB_OFFLINE"] == "0"


# ─────────────────────────── tqdm control ───────────────────────────


def test_tqdm_disabled_by_default() -> None:
    assert make_subprocess_env()["TQDM_DISABLE"] == "1"


def test_tqdm_enabled_when_requested(monkeypatch: pytest.MonkeyPatch) -> None:
    # Even an inherited TQDM_DISABLE from the parent shell must be stripped.
    monkeypatch.setenv("TQDM_DISABLE", "1")
    env = make_subprocess_env(disable_tqdm=False)
    assert "TQDM_DISABLE" not in env


# ─────────────────────────── ai-toolkit LaunchSpec env ───────────────────────────


@pytest.fixture
def fake_aitk_dir(tmp_path: Path) -> Path:
    d = tmp_path / "ai-toolkit"
    d.mkdir(parents=True)
    (d / "run.py").write_text("# placeholder\n", encoding="utf-8")
    return d


def _aitk_launch_spec(tmp_path: Path, aitk_dir: Path):
    from bracket.trainer.aitk_lora import AiToolkitLoRATrainer

    md = tmp_path / "images"
    md.mkdir()
    (md / "img1.png").write_bytes(b"\x00")
    (md / "img1.txt").write_text("a cat", encoding="utf-8")
    ds = tmp_path / "ds.toml"
    ds.write_text(
        "[general]\ncaption_extension=\".txt\"\n\n"
        "[[datasets]]\nresolution = [1024, 1024]\nbatch_size = 1\n"
        f"  [[datasets.subsets]]\n  image_dir = {str(md)!r}\n  num_repeats = 1\n",
        encoding="utf-8",
    )
    trainer = AiToolkitLoRATrainer(
        aitk_dir=aitk_dir,
        venv_python="C:/fake/aitk-venv/python.exe",
        model_name_or_path="lodestones/Chroma",
        model_id="chroma",
        model_extra={"arch": "chroma", "quantize": True},
        vram_gb=24.0,
    )
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    config = trainer.baseline_config()
    return trainer.prepare_run(
        run_dir=run_dir, config=config, dataset_toml=ds,
        max_steps=10, seed=42,
    )


def test_aitk_env_keeps_tqdm_enabled(
    tmp_path: Path, fake_aitk_dir: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TQDM_DISABLE", "1")
    spec = _aitk_launch_spec(tmp_path, fake_aitk_dir)
    assert "TQDM_DISABLE" not in spec.env


def test_aitk_env_sets_explicit_models_path(
    tmp_path: Path, fake_aitk_dir: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("BRACKET_AITK_MODELS_PATH", raising=False)
    monkeypatch.delenv("MODELS_PATH", raising=False)
    spec = _aitk_launch_spec(tmp_path, fake_aitk_dir)
    assert spec.env["MODELS_PATH"] == str(fake_aitk_dir / "models")


def test_aitk_models_path_env_override(
    tmp_path: Path, fake_aitk_dir: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    override = str(tmp_path / "shared-models")
    monkeypatch.setenv("BRACKET_AITK_MODELS_PATH", override)
    spec = _aitk_launch_spec(tmp_path, fake_aitk_dir)
    assert spec.env["MODELS_PATH"] == override


def test_aitk_env_is_offline_by_default(
    tmp_path: Path, fake_aitk_dir: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("BRACKET_ALLOW_DOWNLOADS", raising=False)
    spec = _aitk_launch_spec(tmp_path, fake_aitk_dir)
    assert spec.env["HF_HUB_OFFLINE"] == "1"
    assert spec.env["TRANSFORMERS_OFFLINE"] == "1"
