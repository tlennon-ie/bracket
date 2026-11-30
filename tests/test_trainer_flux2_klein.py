"""Flux-2-Klein adapter: --model_version must reach the train command AND
both pre-cache commands. musubi's flux_2 scripts default to ``dev`` (the 32B
flagship), so omitting the flag loads the wrong architecture for Klein
weights (vendor/musubi-tuner .../flux_2/flux2_utils.py:116-118).
"""
from __future__ import annotations

from pathlib import Path

import pytest

from bracket.trainer.flux2_klein_lora import (
    KLEIN_MODEL_VERSIONS, Flux2KleinLoRATrainer,
)


def _python(tmp: Path) -> Path:
    p = tmp / "python.exe"
    p.write_bytes(b"")
    return p


def _musubi(tmp: Path) -> Path:
    d = tmp / "musubi"
    (d / "src" / "musubi_tuner").mkdir(parents=True, exist_ok=True)
    (d / "src" / "musubi_tuner" / "flux_2_train_network.py").write_text(
        "# placeholder\n", encoding="utf-8",
    )
    return d


def _subset_toml(tmp: Path) -> Path:
    p = tmp / "ds.toml"
    p.write_text(
        "[general]\ncaption_extension=\".txt\"\n\n"
        "[[datasets]]\nresolution = [1024, 1024]\nbatch_size = 1\n"
        "  [[datasets.subsets]]\n  image_dir = \"C:/imgs/a\"\n  num_repeats = 1\n",
        encoding="utf-8",
    )
    return p


def _trainer(tmp: Path, **kw) -> Flux2KleinLoRATrainer:
    return Flux2KleinLoRATrainer(
        musubi_dir=_musubi(tmp), venv_python=_python(tmp),
        dit_path="C:/dit", vae_path="C:/vae", text_encoder_path="C:/te",
        vram_gb=32.0, **kw,
    )


def _flag_value(cmd: list[str], flag: str) -> str:
    assert flag in cmd, f"{flag} missing from {cmd}"
    return cmd[cmd.index(flag) + 1]


def test_train_cmd_carries_default_model_version(tmp_path: Path) -> None:
    t = _trainer(tmp_path)
    spec = t.prepare_run(
        run_dir=tmp_path / "run", config=t.baseline_config(),
        dataset_toml=_subset_toml(tmp_path), max_steps=10, seed=1,
    )
    assert _flag_value(spec.cmd, "--model_version") == "klein-9b"


def test_cache_cmds_carry_model_version(tmp_path: Path) -> None:
    t = _trainer(tmp_path, model_version="klein-base-4b")
    cmds = t.session_setup_commands(
        dataset_toml=_subset_toml(tmp_path), run_dir=tmp_path / "run",
    )
    assert len(cmds) == 2
    for c in cmds:
        assert _flag_value(c.cmd, "--model_version") == "klein-base-4b"


def test_explicit_model_version_in_train_cmd(tmp_path: Path) -> None:
    t = _trainer(tmp_path, model_version="klein-base-9b")
    spec = t.prepare_run(
        run_dir=tmp_path / "run", config=t.baseline_config(),
        dataset_toml=_subset_toml(tmp_path), max_steps=10, seed=1,
    )
    assert _flag_value(spec.cmd, "--model_version") == "klein-base-9b"


def test_invalid_model_version_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="model_version"):
        _trainer(tmp_path, model_version="dev")  # dev is NOT a Klein


def test_klein_versions_match_vendored_musubi() -> None:
    assert set(KLEIN_MODEL_VERSIONS) == {
        "klein-4b", "klein-base-4b", "klein-9b", "klein-base-9b",
    }
