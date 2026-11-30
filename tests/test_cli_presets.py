"""P3: the CLI must cover every registry preset, not a hardcoded four.

``--preset <id>`` selects any ModelPreset; ``--field name=value`` supplies
its FieldSpec values (with ``--venv-python`` feeding the shared venv_python
field when not overridden). Unknown/missing fields fail with a message
naming the valid ones.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from bracket.cli.orchestrate import build_trainer_from_preset, make_parser
from bracket.registry import PRESETS


def test_parser_offers_every_registry_preset():
    parser = make_parser()
    preset_action = next(a for a in parser._actions if a.dest == "preset")
    assert set(preset_action.choices) == {p.id for p in PRESETS}


def _sdxl_stub(tmp_path: Path) -> tuple[Path, Path]:
    sd = tmp_path / "sd-scripts"
    sd.mkdir()
    (sd / "sdxl_train_network.py").write_text("# stub\n", encoding="utf-8")
    py = tmp_path / "python.exe"
    py.write_bytes(b"")
    return sd, py


def test_build_trainer_from_preset_sdxl(tmp_path: Path):
    sd, py = _sdxl_stub(tmp_path)
    trainer = build_trainer_from_preset(
        "sdxl-lora",
        [f"pretrained_model=stabilityai/stable-diffusion-xl-base-1.0",
         f"sd_scripts_dir={sd}"],
        venv_python=py, vram_gb=32.0,
    )
    assert trainer.name == "sdxl-sd-scripts"


def test_build_trainer_unknown_field_rejected(tmp_path: Path):
    sd, py = _sdxl_stub(tmp_path)
    with pytest.raises(SystemExit, match="not_a_field"):
        build_trainer_from_preset(
            "sdxl-lora",
            [f"sd_scripts_dir={sd}", "not_a_field=x"],
            venv_python=py, vram_gb=32.0,
        )


def test_build_trainer_missing_required_field_named(tmp_path: Path):
    """A required field with no default (pretrained_model when
    BRACKET_SDXL_PRETRAINED is unset at import) is named in the error.
    Fields with env/vendor defaults (sd_scripts_dir) fill themselves."""
    sd, py = _sdxl_stub(tmp_path)
    from bracket.registry import PRESETS
    preset = next(p for p in PRESETS if p.id == "sdxl-lora")
    pm_default = next(
        f.default for f in preset.fields if f.name == "pretrained_model"
    )
    if pm_default:
        pytest.skip("BRACKET_SDXL_PRETRAINED was set when registry imported")
    with pytest.raises(SystemExit, match="pretrained_model"):
        build_trainer_from_preset(
            "sdxl-lora", [f"sd_scripts_dir={sd}"],
            venv_python=py, vram_gb=32.0,
        )


def test_build_trainer_bad_field_syntax_rejected(tmp_path: Path):
    _sd, py = _sdxl_stub(tmp_path)
    with pytest.raises(SystemExit, match="NAME=VALUE"):
        build_trainer_from_preset(
            "sdxl-lora", ["justastring"], venv_python=py, vram_gb=32.0,
        )


def test_build_trainer_unknown_preset_rejected(tmp_path: Path):
    _sd, py = _sdxl_stub(tmp_path)
    with pytest.raises(SystemExit, match="unknown preset"):
        build_trainer_from_preset("nope-lora", [], venv_python=py, vram_gb=32.0)
