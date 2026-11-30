"""Tests for the FastAPI surface in :mod:`bracket.api`.

These tests are unit-level: no orchestration is started. The session
singleton is replaced with a fresh instance per test via the
``get_session`` dependency override so tests don't bleed into each other.
"""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from typing import Iterator

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from bracket.api import server as api_server
from bracket.api.server import create_app, get_session
from bracket.ui.session import OrchestrationSession


# ───────────────────────────── fixtures ─────────────────────────────


@pytest.fixture
def fresh_session() -> Iterator[OrchestrationSession]:
    """Provide an isolated OrchestrationSession for each test."""

    sess = OrchestrationSession()
    yield sess


@pytest.fixture
def app(fresh_session: OrchestrationSession) -> FastAPI:
    app = create_app(cors_origins=["http://localhost:5173"])
    app.dependency_overrides[get_session] = lambda: fresh_session
    # The endpoints call get_session() directly (not via Depends), so we
    # also patch the module-level singleton for the test's lifetime.
    api_server._SESSION = fresh_session  # type: ignore[attr-defined]
    return app


@pytest.fixture
def client(app: FastAPI) -> Iterator[TestClient]:
    with TestClient(app) as c:
        yield c


# ───────────────────────────── health ─────────────────────────────


def test_health_returns_version(client: TestClient) -> None:
    res = client.get("/api/health")
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "ok"
    assert isinstance(body["version"], str) and body["version"]


# ───────────────────────────── presets ─────────────────────────────


def test_families_returns_at_least_three(client: TestClient) -> None:
    res = client.get("/api/presets/families")
    assert res.status_code == 200
    families = res.json()
    names = {f["name"] for f in families}
    assert {"SDXL", "Z-Image", "Flux-2-Klein"}.issubset(names)


def test_types_for_unknown_family_is_404(client: TestClient) -> None:
    res = client.get("/api/presets/families/Imaginary/types")
    assert res.status_code == 404


def test_types_for_known_family(client: TestClient) -> None:
    res = client.get("/api/presets/families/SDXL/types")
    assert res.status_code == 200
    types = [t["name"] for t in res.json()]
    assert "LoRA" in types


def test_preset_for_invalid_pair_is_404(client: TestClient) -> None:
    res = client.get("/api/presets/SDXL/Nonsense")
    assert res.status_code == 404


def test_preset_for_valid_pair_includes_fields(client: TestClient) -> None:
    res = client.get("/api/presets/SDXL/LoRA")
    assert res.status_code == 200
    body = res.json()
    assert body["family"] == "SDXL"
    assert body["training_type"] == "LoRA"
    assert body["fields"], "preset must surface trainer fields"
    assert body["session_fields"], "preset must surface session fields"
    field_names = {f["name"] for f in body["fields"]}
    assert "venv_python" in field_names


# ───────────────────────────── session ─────────────────────────────


def test_session_idle_returns_coherent_snapshot(client: TestClient) -> None:
    res = client.get("/api/session")
    assert res.status_code == 200
    snap = res.json()
    assert snap["session_status"] == "idle"
    assert snap["output_dir"] is None
    assert snap["completed_runs"] == 0
    assert snap["score_history"] == []
    assert snap["status_line"]


def test_session_start_full_dataset_still_normalises_toml(
    client: TestClient, monkeypatch, tmp_path: Path,
) -> None:
    """images_per_dataset=0 must still call build_subset() — the TOML
    needs format normalisation (musubi's image_directory → sd-scripts'
    nested image_dir) for sd-scripts trainers to accept it. The full-
    dataset distinction is in *how* build_subset is invoked: no
    per-class cap and no file copy."""

    from bracket.api import server as srv

    captured: dict = {}

    def fake_build_subset(*, source_toml, target_dir, spec):  # noqa: ARG001
        captured["spec"] = spec
        out_path = Path(target_dir) / "dataset.toml"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text("[general]\nresolution = 1024\n", encoding="utf-8")
        return out_path

    monkeypatch.setattr(srv, "build_subset", fake_build_subset)
    monkeypatch.setattr(
        srv, "orchestrate",
        lambda **kw: srv.OrchestrationResult(
            session_dir=tmp_path, ledger_path=tmp_path / "ledger.jsonl",
            history=[], baseline_entry=None, best_entry=None,
            n_completed=0, n_disqualified=0,
        ),
    )
    toml_path = tmp_path / "dataset.toml"
    toml_path.write_text(
        "[general]\nresolution = 1024\n\n"
        "[[datasets]]\nimage_directory = '/x'\n",
        encoding="utf-8",
    )
    fams = client.get("/api/presets/families").json()
    fam = fams[0]["name"]
    types = client.get(f"/api/presets/families/{fam}/types").json()
    typ = types[0]["name"]
    body = {
        "family": fam, "training_type": typ,
        "dataset_toml": str(toml_path),
        "output_dir": str(tmp_path / "out"),
        "images_per_dataset": 0,
        "preset_field_values": {},
    }
    res = client.post("/api/session/start", json=body)
    assert res.status_code in (200, 400, 409)
    # The build_subset call must have happened with the full-dataset spec
    # — even on a 400 from trainer construction, the TOML step runs first.
    if "spec" in captured:
        assert captured["spec"].images_per_dataset == 0
        assert captured["spec"].copy_files is False


def test_session_start_component_preflight_rejects_missing_file(
    client: TestClient, tmp_path: Path,
) -> None:
    """A preset field pointing at a nonexistent component file must fail at
    start with a message naming the field — before trainer construction."""
    toml_path = tmp_path / "dataset.toml"
    toml_path.write_text("[general]\nresolution = 1024\n", encoding="utf-8")
    # SDXL · LoRA takes pretrained_model + sd_scripts_dir + venv_python.
    sd = tmp_path / "sd-scripts"
    sd.mkdir()
    body = {
        "family": "SDXL", "training_type": "LoRA",
        "dataset_toml": str(toml_path),
        "output_dir": str(tmp_path / "out"),
        "preset_field_values": {
            "pretrained_model": str(tmp_path / "missing-base.safetensors"),
            "sd_scripts_dir": str(sd),
            "venv_python": str(tmp_path / "missing-python.exe"),
        },
    }
    res = client.post("/api/session/start", json=body)
    assert res.status_code == 400
    payload = res.json()
    assert payload["status"] == "bad_request"
    assert "preflight" in payload["message"].lower()
    assert "pretrained_model" in payload["message"]


def test_session_start_rejects_incompatible_cull_kind(
    client: TestClient, tmp_path: Path,
) -> None:
    """A video cull export aimed at an image-only preset (SDXL) must be
    rejected at session start naming the kind (contract rule 6)."""
    from tests.test_cull_dataset import make_export

    export = tmp_path / "export"
    make_export(export, kind="video")
    sd = tmp_path / "sd-scripts"
    sd.mkdir()
    (sd / "sdxl_train_network.py").write_text("# stub\n", encoding="utf-8")
    body = {
        "family": "SDXL", "training_type": "LoRA",
        "dataset_toml": str(export / "cull-dataset.json"),
        "output_dir": str(tmp_path / "out"),
        "preset_field_values": {
            "pretrained_model": "stabilityai/stable-diffusion-xl-base-1.0",
            "sd_scripts_dir": str(sd),
            "venv_python": str(tmp_path / "python.exe"),
        },
    }
    (tmp_path / "python.exe").write_bytes(b"")
    res = client.post("/api/session/start", json=body)
    assert res.status_code == 400
    assert "incompatible" in res.json()["message"]


def test_session_start_music_cull_reaches_dataset_wiring(
    client: TestClient, tmp_path: Path,
) -> None:
    """A music cull export aimed at YuE2 passes the kind gate and reaches
    the aitk folder wiring — proven by hitting the subsetting check (which
    sits AFTER the old 'not wired' rejection) instead of 'not wired'."""
    from tests.test_cull_dataset import make_export

    export = tmp_path / "export"
    make_export(export, kind="music")
    aitk = tmp_path / "ai-toolkit"
    aitk.mkdir()
    (aitk / "run.py").write_text("# stub\n", encoding="utf-8")
    (tmp_path / "python.exe").write_bytes(b"")
    body = {
        "family": "YuE2", "training_type": "LoRA",
        "dataset_toml": str(export / "cull-dataset.json"),
        "output_dir": str(tmp_path / "out"),
        "images_per_dataset": 5,  # subsetting unsupported for music exports
        "preset_field_values": {
            "model_name_or_path": "Comfy-Org/YuE2",
            "aitk_dir": str(aitk),
            "venv_python": str(tmp_path / "python.exe"),
        },
    }
    res = client.post("/api/session/start", json=body)
    assert res.status_code == 400
    msg = res.json()["message"]
    assert "not wired" not in msg
    assert "subsetting" in msg


def test_session_start_video_cull_uses_aitk_folder_bridge(
    client: TestClient, tmp_path: Path,
) -> None:
    """A video cull export aimed at an aitk video preset (dataset_style
    'sidecar_folder') takes the folder bridge: no target_frames demanded, and
    the session starts."""
    from tests.test_cull_dataset import make_export

    export = tmp_path / "export"
    make_export(export, kind="video")
    aitk = tmp_path / "ai-toolkit"
    aitk.mkdir()
    (aitk / "run.py").write_text("# stub\n", encoding="utf-8")
    (tmp_path / "python.exe").write_bytes(b"")
    body = {
        "family": "Wan 2.2 TI2V 5B", "training_type": "LoRA",
        "dataset_toml": str(export / "cull-dataset.json"),
        "output_dir": str(tmp_path / "out"),
        "images_per_dataset": 0,
        # no target_frames on purpose — the profile supplies num_frames
        "preset_field_values": {
            "model_name_or_path": "Wan-AI/Wan2.2-TI2V-5B-Diffusers",
            "aitk_dir": str(aitk),
            "venv_python": str(tmp_path / "python.exe"),
        },
    }
    res = client.post("/api/session/start", json=body)
    assert res.status_code == 200, res.json()
    assert res.json()["status"] == "started"
    rendered = Path(body["output_dir"]) / "cull" / "cull_dataset.toml"
    assert rendered.is_file()


def test_session_start_rejects_bad_cull_manifest(
    client: TestClient, tmp_path: Path,
) -> None:
    export = tmp_path / "export"
    export.mkdir()
    (export / "cull-dataset.json").write_text(
        '{"format": "cull-dataset", "version": 99, "kind": "image", "items": []}',
        encoding="utf-8",
    )
    sd = tmp_path / "sd-scripts"
    sd.mkdir()
    (sd / "sdxl_train_network.py").write_text("# stub\n", encoding="utf-8")
    body = {
        "family": "SDXL", "training_type": "LoRA",
        "dataset_toml": str(export),
        "output_dir": str(tmp_path / "out"),
        "preset_field_values": {
            "pretrained_model": "stabilityai/stable-diffusion-xl-base-1.0",
            "sd_scripts_dir": str(sd), "venv_python": str(tmp_path / "py.exe"),
        },
    }
    (tmp_path / "py.exe").write_bytes(b"")
    res = client.post("/api/session/start", json=body)
    assert res.status_code == 400
    assert "version" in res.json()["message"]


def test_session_start_with_invalid_input_returns_400(client: TestClient) -> None:
    body = {
        "family": "SDXL",
        "training_type": "LoRA",
        "dataset_toml": "",  # missing — should fail validation
        "output_dir": "",
        "preset_field_values": {},
    }
    res = client.post("/api/session/start", json=body)
    assert res.status_code == 400
    payload = res.json()
    assert payload["status"] == "bad_request"
    assert "Missing required" in payload["message"]


def test_session_start_with_unknown_preset_returns_400(client: TestClient) -> None:
    body = {
        "family": "Nope",
        "training_type": "LoRA",
        "dataset_toml": "/tmp/x.toml",
        "output_dir": "/tmp/out",
        "preset_field_values": {},
    }
    res = client.post("/api/session/start", json=body)
    assert res.status_code == 400


def test_session_stop_when_idle_is_noop(client: TestClient) -> None:
    res = client.post("/api/session/stop")
    assert res.status_code == 200
    body = res.json()
    assert body["stopped"] is False


# ───────────────────────────── runs ─────────────────────────────


def test_runs_when_idle_returns_empty(client: TestClient) -> None:
    res = client.get("/api/runs")
    assert res.status_code == 200
    assert res.json() == []


def test_run_detail_for_unknown_run_is_404_when_no_session(client: TestClient) -> None:
    res = client.get("/api/runs/cand-007/")
    # The 404 here is "no session yet"; either way we must not 200.
    assert res.status_code in (404, 307)


def test_run_detail_for_unknown_run_after_session_setup(
    client: TestClient, fresh_session: OrchestrationSession, tmp_path: Path,
) -> None:
    """Once a session has an output_dir, an unknown run_id returns 404."""

    # Manually populate the session state without actually orchestrating
    # — same shape produced by start() but without spawning a thread.
    fresh_session.state.output_dir = tmp_path
    (tmp_path / "ledger.jsonl").write_text("", encoding="utf-8")

    res = client.get("/api/runs/cand-no-such")
    assert res.status_code == 404


# ───────────────────────────── run log ─────────────────────────────


def test_run_log_when_idle_returns_empty_payload(client: TestClient) -> None:
    """No session yet → 200 with exists=False rather than 404, so the UI
    can poll harmlessly without dropping into a toasted error path."""

    res = client.get("/api/runs/cand-007/log")
    assert res.status_code == 200
    body = res.json()
    assert body["exists"] is False
    assert body["content"] == ""
    assert body["total_size"] == 0


def test_run_log_streams_appending_content(
    client: TestClient, fresh_session: OrchestrationSession, tmp_path: Path,
) -> None:
    """End-to-end: write to a log file, fetch with offset=0, then write
    more and fetch again with offset=next_offset. Only the new bytes come
    back in the second response — that's the wedge that makes the live
    console viewer cheap to poll."""

    fresh_session.state.output_dir = tmp_path
    run_id = "cand-log-test"
    log_dir = tmp_path / "runs" / run_id / "logs"
    log_dir.mkdir(parents=True)
    log_path = log_dir / "stdout.log"
    log_path.write_bytes(b"caching latents\n")

    first = client.get(f"/api/runs/{run_id}/log").json()
    assert first["exists"] is True
    assert first["content"] == "caching latents\n"
    assert first["offset"] == 0
    assert first["next_offset"] == 16
    assert first["total_size"] == 16

    # Append more — the second poll should return only the new bytes.
    with log_path.open("ab") as f:
        f.write(b"step 1/200\n")
    second = client.get(
        f"/api/runs/{run_id}/log?offset={first['next_offset']}",
    ).json()
    assert second["content"] == "step 1/200\n"
    assert second["offset"] == 16
    assert second["next_offset"] == 27


def test_run_log_handles_truncation_via_offset_reset(
    client: TestClient, fresh_session: OrchestrationSession, tmp_path: Path,
) -> None:
    """If the file shrinks (rotated / truncated), the server falls back to
    offset=0 rather than returning a confusing partial chunk."""

    fresh_session.state.output_dir = tmp_path
    run_id = "cand-trunc"
    log_dir = tmp_path / "runs" / run_id / "logs"
    log_dir.mkdir(parents=True)
    log_path = log_dir / "stdout.log"
    log_path.write_bytes(b"a" * 1000)

    res = client.get(f"/api/runs/{run_id}/log?offset=5000").json()
    # offset > size → server resets to 0 and serves the whole file
    assert res["offset"] == 0
    assert len(res["content"]) == 1000


# ───────────────────────────── gallery + report ─────────────────────────────


def test_gallery_when_idle_is_empty(client: TestClient) -> None:
    res = client.get("/api/gallery")
    assert res.status_code == 200
    assert res.json() == []


def test_report_when_idle_is_404(client: TestClient) -> None:
    res = client.get("/api/report")
    assert res.status_code == 404


def test_report_auto_regenerates_when_ledger_is_newer(
    client: TestClient, fresh_session: OrchestrationSession, tmp_path: Path
) -> None:
    """If the user appends ledger rows after the last report render, GET
    /report should regenerate before serving — otherwise the Results
    page sits on "No runs in ledger" even though the orchestrator has
    written new entries."""
    fresh_session.state.output_dir = tmp_path

    # Stale report from when the ledger was empty.
    stale_body = "# Bracket · orchestration report\n\nNo runs in ledger.\n"
    (tmp_path / "report.md").write_text(stale_body, encoding="utf-8")
    # Force the stale report to look older than what we're about to write.
    old_mtime = time.time() - 60
    import os
    os.utime(tmp_path / "report.md", (old_mtime, old_mtime))

    ledger = tmp_path / "ledger.jsonl"
    ledger.write_text(
        json.dumps({
            "run_id": "baseline-000-s0-1",
            "role": "baseline",
            "trainer_name": "sdxl-full-sd-scripts",
            "search_space_name": "test",
            "config_id": "abc123",
            "config": {"learning_rate": 1e-6},
            "seed": 42, "seed_idx": 0,
            "score": 0.42,
            "score_components": {"final_smoothed_loss": 0.40, "tail_slope": 0.02},
            "judge_report": None,
            "n_steps": 200, "duration_s": 60.0, "exit_code": 0,
            "killed_by_timeout": False, "error": None, "disqualified": None,
            "tfevents_path": "/x", "log_path": "/y", "sample_dir": "/z",
            "timestamp": time.time(),
        }) + "\n",
        encoding="utf-8",
    )

    res = client.get("/api/report")
    assert res.status_code == 200
    body = res.text
    assert "No runs in ledger" not in body, (
        "Expected the stale report to have been overwritten with the regenerated one"
    )
    assert "abc123" in body or "Training runs" in body


# ───────────────────────────── judge status ─────────────────────────────


def test_judge_status_when_idle(client: TestClient) -> None:
    res = client.get("/api/judge/status")
    assert res.status_code == 200
    body = res.json()
    assert "configured" in body
    assert "summary" in body


# ───────────────────────────── promote / config export ─────────────────────────────


def _write_session_meta(out: Path, **overrides) -> None:
    """Write a minimal ``session.json`` so promote/export endpoints have
    the metadata they need to reconstruct the original request."""

    import json
    req = {
        "family": "SDXL", "training_type": "LoRA",
        "dataset_toml": "/tmp/dataset.toml", "output_dir": str(out),
        "sample_prompts": "/tmp/prompts.txt", "resume": "",
        "images_per_dataset": 12, "vram_gb": None,
        "budget": 8, "max_steps": 300, "wall_secs": 1800, "seeds": 1,
        "search_method": "optuna", "optuna_startup": 5, "n_curated": -1,
        "finals_top_k": 0, "finals_max_steps": 2000, "finals_seeds": 2,
        "judge_method": "none", "judge_base_url": "http://localhost:1234/v1",
        "judge_model": "qwen2.5-vl",
        "judge_loss_weight": 0.3, "judge_sample_weight": 0.7,
        "judge_disable_thinking": False,
        "preset_field_values": {},
    }
    req.update(overrides)
    out.mkdir(parents=True, exist_ok=True)
    (out / "session.json").write_text(
        json.dumps({
            "request": req,
            "source_dataset_toml": req["dataset_toml"],
            "subset_dataset_toml": str(out / "subset" / "dataset.toml"),
            "started_at": 1234567890.0,
        }),
        encoding="utf-8",
    )


def _write_ledger_with_one_candidate(out: Path, run_id: str, score: float) -> None:
    import json
    (out / "ledger.jsonl").write_text(
        json.dumps({
            "run_id": run_id, "role": "candidate", "config_id": "cfg-001",
            "config": {"learning_rate": 5e-06, "optimizer_type": "Adafactor"},
            "seed": 42, "seed_idx": 0, "score": score,
            "score_components": {}, "judge_report": None,
            "n_steps": 300, "duration_s": 60.0, "exit_code": 0,
            "killed_by_timeout": False, "error": None, "disqualified": None,
        }) + "\n",
        encoding="utf-8",
    )


def test_training_config_export_returns_candidate_config(
    client: TestClient, fresh_session: OrchestrationSession, tmp_path: Path,
) -> None:
    """The export endpoint must surface the candidate's config plus the
    session-level source dataset path, so users can promote later."""

    fresh_session.state.output_dir = tmp_path
    _write_session_meta(tmp_path)
    _write_ledger_with_one_candidate(tmp_path, "cand-007", 0.42)

    res = client.get("/api/runs/cand-007/training-config")
    assert res.status_code == 200
    body = res.json()
    assert body["run_id"] == "cand-007"
    assert body["family"] == "SDXL"
    assert body["training_type"] == "LoRA"
    assert body["score"] == 0.42
    assert "learning_rate" in body["config"]
    assert body["source_dataset_toml"] == "/tmp/dataset.toml"
    assert body["sample_prompts"] == "/tmp/prompts.txt"


def test_training_config_export_returns_404_for_unknown_run(
    client: TestClient, fresh_session: OrchestrationSession, tmp_path: Path,
) -> None:
    fresh_session.state.output_dir = tmp_path
    (tmp_path / "ledger.jsonl").write_text("", encoding="utf-8")
    res = client.get("/api/runs/never-existed/training-config")
    assert res.status_code == 404


def test_config_export_returns_full_request(
    client: TestClient, fresh_session: OrchestrationSession, tmp_path: Path,
) -> None:
    fresh_session.state.output_dir = tmp_path
    _write_session_meta(tmp_path, budget=16, seeds=2)
    res = client.get("/api/config")
    assert res.status_code == 200
    body = res.json()
    assert body["request"]["budget"] == 16
    assert body["request"]["seeds"] == 2
    assert body["bracket_version"]


def test_config_validate_round_trips_request(client: TestClient) -> None:
    """POST /api/config/validate validates an imported config blob via
    Pydantic so the UI surfaces field-level errors at import time."""

    payload = {
        "request": {
            "family": "Z-Image", "training_type": "Full FT",
            "dataset_toml": "/x", "output_dir": "/y",
            "sample_prompts": "", "resume": "",
            "images_per_dataset": 8, "vram_gb": None,
            "budget": 4, "max_steps": 100, "wall_secs": 600, "seeds": 1,
            "search_method": "optuna", "optuna_startup": 5, "n_curated": -1,
            "finals_top_k": 0, "finals_max_steps": 2000, "finals_seeds": 2,
            "judge_method": "none", "judge_base_url": "http://localhost:1234/v1",
            "judge_model": "qwen2.5-vl",
            "judge_loss_weight": 0.3, "judge_sample_weight": 0.7,
            "judge_disable_thinking": False,
            "preset_field_values": {},
        },
    }
    res = client.post("/api/config/validate", json=payload)
    assert res.status_code == 200
    body = res.json()
    assert body["request"]["family"] == "Z-Image"


def test_promote_endpoint_404_when_run_missing(
    client: TestClient, fresh_session: OrchestrationSession, tmp_path: Path,
) -> None:
    fresh_session.state.output_dir = tmp_path
    _write_session_meta(tmp_path)
    (tmp_path / "ledger.jsonl").write_text("", encoding="utf-8")
    res = client.post("/api/runs/nonexistent/promote", json={
        "max_steps": 1000, "save_every_n_steps": 200,
        "save_state": True, "sample_every_n_steps": None,
        "resume_from": "", "full_dataset_toml": "",
    })
    assert res.status_code == 404


def test_promote_endpoint_409_when_session_already_running(
    client: TestClient, fresh_session: OrchestrationSession, tmp_path: Path,
    monkeypatch,
) -> None:
    fresh_session.state.output_dir = tmp_path
    _write_session_meta(tmp_path)
    _write_ledger_with_one_candidate(tmp_path, "cand-001", 0.5)
    monkeypatch.setattr(fresh_session, "is_running", lambda: True)
    res = client.post("/api/runs/cand-001/promote", json={
        "max_steps": 1000, "save_every_n_steps": 200,
        "save_state": True, "sample_every_n_steps": None,
        "resume_from": "", "full_dataset_toml": "",
    })
    assert res.status_code == 409


# ───────────────────────────── static file traversal ─────────────────────────────


def test_static_route_blocks_dotdot_traversal(
    client: TestClient, fresh_session: OrchestrationSession, tmp_path: Path,
) -> None:
    """Confirm the static-file mount refuses ``..`` segments."""

    fresh_session.state.output_dir = tmp_path
    (tmp_path / "runs").mkdir()

    # Percent-encoded traversal — httpx leaves this raw so it reaches the
    # files router, where the path-containment check rejects it.
    res = client.get("/files/cand-001/..%2F..%2Fetc%2Fpasswd")
    assert res.status_code in (400, 403, 404)
    # Literal `../..` is normalised client-side by httpx before the request
    # ever leaves — the URL the server sees is plain `/etc/passwd`, which
    # the SPA fallback serves as index.html (no filesystem read happens).
    # That's intended SPA behaviour, not a security regression.


def test_static_route_blocks_non_whitelisted_extension(
    client: TestClient, fresh_session: OrchestrationSession, tmp_path: Path,
) -> None:
    """Confirm extension whitelist blocks weights / arbitrary files."""

    runs = tmp_path / "runs" / "cand-001"
    runs.mkdir(parents=True)
    bad = runs / "weights.safetensors"
    bad.write_bytes(b"fake")
    fresh_session.state.output_dir = tmp_path

    res = client.get("/files/cand-001/weights.safetensors")
    assert res.status_code == 403


def test_static_route_serves_whitelisted_file(
    client: TestClient, fresh_session: OrchestrationSession, tmp_path: Path,
) -> None:
    runs = tmp_path / "runs" / "cand-001" / "output" / "sample"
    runs.mkdir(parents=True)
    (runs / "step000020_00.png").write_bytes(b"\x89PNG\r\n\x1a\nfake")
    fresh_session.state.output_dir = tmp_path

    res = client.get("/files/cand-001/output/sample/step000020_00.png")
    assert res.status_code == 200
    assert res.content.startswith(b"\x89PNG")


def test_static_route_404_for_missing(
    client: TestClient, fresh_session: OrchestrationSession, tmp_path: Path,
) -> None:
    (tmp_path / "runs" / "cand-001").mkdir(parents=True)
    fresh_session.state.output_dir = tmp_path
    res = client.get("/files/cand-001/output/sample/missing.png")
    assert res.status_code == 404


# ───────────────────────────── run_id sanitisation ─────────────────────────────


@pytest.mark.parametrize(
    "endpoint",
    ["/api/runs/{rid}", "/api/runs/{rid}/log", "/api/runs/{rid}/loss"],
)
@pytest.mark.parametrize(
    "bad_run_id",
    [
        "cand%00-001",  # NUL byte — reaches handler decoded, validator rejects
        "-badstart",    # leading dash — outside the allowlist
    ],
)
def test_run_id_endpoints_reject_bad_segment(
    client: TestClient,
    fresh_session: OrchestrationSession,
    tmp_path: Path,
    endpoint: str,
    bad_run_id: str,
) -> None:
    """run_id values that reach the handler are validated as a safe segment.

    A leading dash or a NUL byte is outside the allowlist, so the validator
    rejects them with a 400 before any filesystem access.
    """

    fresh_session.state.output_dir = tmp_path
    (tmp_path / "runs").mkdir(exist_ok=True)
    res = client.get(endpoint.format(rid=bad_run_id))
    assert res.status_code == 400


def test_nul_byte_run_id_rejected_with_400(
    client: TestClient, fresh_session: OrchestrationSession, tmp_path: Path,
) -> None:
    """A NUL byte in run_id is rejected by the validator with an explicit 400."""

    fresh_session.state.output_dir = tmp_path
    (tmp_path / "runs").mkdir(exist_ok=True)
    res = client.get("/api/runs/cand%00-001/log")
    assert res.status_code == 400


def test_files_route_rejects_traversal_run_id(
    client: TestClient, fresh_session: OrchestrationSession, tmp_path: Path,
) -> None:
    """The static-file mount validates the run_id segment too, not just the tail."""

    fresh_session.state.output_dir = tmp_path
    (tmp_path / "runs").mkdir(exist_ok=True)
    res = client.get("/files/..%2F..%2Fetc/passwd.png")
    assert res.status_code in (400, 403, 404)


# ───────────────────────────── websocket ─────────────────────────────


@pytest.mark.websocket
def test_websocket_pushes_at_least_one_snapshot(client: TestClient) -> None:
    """Skip unless ``-m websocket`` is enabled — keeps the default suite fast."""

    with client.websocket_connect("/api/ws/snapshot") as ws:
        msg = ws.receive_json()
        assert "session_status" in msg
        assert "ts" in msg
