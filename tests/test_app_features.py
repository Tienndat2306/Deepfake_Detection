"""Tests for Fast/Deep Scan multi-clip logic and Archive session management APIs."""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from app import create_app
from app.inference import DeepfakeInferenceService


def test_build_clips_fast_and_deep_modes() -> None:
    crops_30 = [np.full((8, 8, 3), i, dtype=np.uint8) for i in range(30)]

    fast_clips = DeepfakeInferenceService._build_clips(crops_30, num_frames=10, num_clips=1)
    assert len(fast_clips) == 1
    assert len(fast_clips[0]) == 10
    assert int(fast_clips[0][0][0, 0, 0]) == 0
    assert int(fast_clips[0][-1][0, 0, 0]) == 29

    deep_clips = DeepfakeInferenceService._build_clips(crops_30, num_frames=10, num_clips=3)
    assert len(deep_clips) == 3
    assert all(len(clip) == 10 for clip in deep_clips)
    # Start, middle, and end windows
    assert int(deep_clips[0][0][0, 0, 0]) == 0
    assert int(deep_clips[1][0][0, 0, 0]) == 10
    assert int(deep_clips[2][0][0, 0, 0]) == 20

    # Short video fallback (< num_frames) tiles cleanly without crashing
    crops_4 = [np.full((8, 8, 3), i, dtype=np.uint8) for i in range(4)]
    deep_short = DeepfakeInferenceService._build_clips(crops_4, num_frames=10, num_clips=3)
    assert len(deep_short) == 3
    assert all(len(clip) == 10 for clip in deep_short)


def test_normalize_scan_mode() -> None:
    assert DeepfakeInferenceService.normalize_scan_mode(None) == "fast"
    assert DeepfakeInferenceService.normalize_scan_mode("FAST") == "fast"
    assert DeepfakeInferenceService.normalize_scan_mode("deep") == "deep"
    with pytest.raises(ValueError):
        DeepfakeInferenceService.normalize_scan_mode("ultra")


def _seed_session(
    upload_dir: Path,
    session_id: str,
    filename: str,
    verdict: str,
    fake_prob: float,
    scan_mode: str = "fast",
    created_at: str | None = "2026-12-20T10:00:00",
) -> None:
    session_dir = upload_dir / session_id
    session_dir.mkdir(parents=True, exist_ok=True)
    video_file = upload_dir / f"{session_id}_{filename}"
    video_file.write_bytes(b"dummy-video")

    payload: dict[str, Any] = {
        "session_id": session_id,
        "verdict": verdict,
        "fake_probability": fake_prob,
        "real_probability": round(1.0 - fake_prob, 6),
        "confidence": fake_prob if verdict == "Fake" else round(1.0 - fake_prob, 6),
        "threshold": 0.5,
        "video_url": f"/static/uploads/{video_file.name}",
        "keyframes": [
            {
                "id": 1,
                "frame_number": 0,
                "thumbnail_url": f"/static/uploads/{session_id}/frame_001_000000.jpg",
                "confidence": 96.5,
                "has_artifact": verdict == "Fake",
            }
        ],
        "metadata": {
            "filename": video_file.name,
            "total_frames": 120,
            "fps": 30.0,
            "width": 1280,
            "height": 720,
            "duration_seconds": 4.0,
            "elapsed_seconds": 1.25,
            "device": "cpu",
        },
    }
    if created_at is not None:
        payload["created_at"] = created_at
        payload["scan_mode"] = scan_mode
        payload["num_clips"] = 3 if scan_mode == "deep" else 1
        payload["clip_probabilities"] = (
            [fake_prob, fake_prob, fake_prob] if scan_mode == "deep" else [fake_prob]
        )
        payload["metadata"]["original_filename"] = filename
        payload["metadata"]["scan_mode"] = scan_mode
        payload["metadata"]["num_clips"] = payload["num_clips"]

    with (session_dir / "result.json").open("w", encoding="utf-8") as f:
        json.dump(payload, f)


def test_pages_and_archive_crud_lifecycle(tmp_path: Path) -> None:
    upload_dir = tmp_path / "uploads"
    upload_dir.mkdir()
    (upload_dir / ".gitkeep").write_text("", encoding="utf-8")

    # Seed one deep-scan Fake session and one legacy (no created_at/scan_mode) Real session
    _seed_session(
        upload_dir,
        session_id="aaaa11112222",
        filename="suspect_clip.mp4",
        verdict="Fake",
        fake_prob=0.91,
        scan_mode="deep",
        created_at="2026-12-20T12:00:00",
    )
    _seed_session(
        upload_dir,
        session_id="bbbb33334444",
        filename="authentic_talk.mp4",
        verdict="Real",
        fake_prob=0.08,
        scan_mode="fast",
        created_at=None,
    )

    flask_app = create_app()
    flask_app.config.update(TESTING=True, UPLOAD_FOLDER=str(upload_dir))
    client = flask_app.test_client()

    # Pages render with expected modes and upgraded UI controls
    dash = client.get("/dashboard")
    assert dash.status_code == 200
    assert b'data-default-mode="fast"' in dash.data
    assert b'id="dropzone-empty"' in dash.data
    assert b'id="export-json-button"' in dash.data
    assert b'id="frame-modal-jump"' in dash.data
    assert b'id="heatmap-toggle"' in dash.data
    assert b'id="meta-elapsed"' in dash.data
    assert b'id="meta-fps"' in dash.data

    # Topnav has only Dashboard and Archive (no redundant Deep Scan tab)
    assert b'href="/deepscan"' not in dash.data
    assert b'href="/archive"' in dash.data

    # /deepscan redirects cleanly to /dashboard?mode=deep
    deep_redirect = client.get("/deepscan")
    assert deep_redirect.status_code == 302
    assert "/dashboard?mode=deep" in deep_redirect.headers["Location"]

    deep = client.get("/dashboard?mode=deep")
    assert deep.status_code == 200
    assert b'data-default-mode="deep"' in deep.data

    arch = client.get("/archive")
    assert arch.status_code == 200
    assert b"Analysis Archive" in arch.data

    # List all sessions + stats (including storage stats)
    res = client.get("/api/sessions")
    assert res.status_code == 200
    data = res.get_json()
    assert data["ok"] is True
    assert data["stats"]["total"] == 2
    assert data["stats"]["fake_count"] == 1
    assert data["stats"]["real_count"] == 1
    assert data["stats"]["filtered_count"] == 2
    assert data["stats"]["total_bytes"] > 0
    assert data["stats"]["max_sessions"] == 30
    assert data["stats"]["max_bytes"] == 500 * 1024 * 1024
    assert len(data["sessions"]) == 2
    assert all(s["size_bytes"] > 0 for s in data["sessions"])

    # Filters: verdict, mode, search query
    res_fake = client.get("/api/sessions?verdict=Fake&mode=deep")
    assert len(res_fake.get_json()["sessions"]) == 1
    assert res_fake.get_json()["sessions"][0]["session_id"] == "aaaa11112222"

    res_search = client.get("/api/sessions?q=authentic")
    assert len(res_search.get_json()["sessions"]) == 1
    assert res_search.get_json()["sessions"][0]["session_id"] == "bbbb33334444"
    assert res_search.get_json()["sessions"][0]["filename"] == "authentic_talk.mp4"

    # Retrieve single legacy session (normalized)
    res_one = client.get("/api/session/bbbb33334444")
    assert res_one.status_code == 200
    one = res_one.get_json()["result"]
    assert one["scan_mode"] == "fast"
    assert one["num_clips"] == 1
    assert one["metadata"]["original_filename"] == "authentic_talk.mp4"

    # Reject invalid session ID
    assert client.get("/api/session/..bad").status_code == 400
    assert client.delete("/api/session/..bad").status_code == 400

    # Delete single session removes folder & video file, preserves .gitkeep
    res_del = client.delete("/api/session/aaaa11112222")
    assert res_del.status_code == 200
    assert not (upload_dir / "aaaa11112222").exists()
    assert not (upload_dir / "aaaa11112222_suspect_clip.mp4").exists()
    assert (upload_dir / ".gitkeep").exists()

    # Clear remaining sessions
    res_clear = client.delete("/api/sessions")
    assert res_clear.status_code == 200
    assert res_clear.get_json()["deleted_count"] == 1
    assert (upload_dir / ".gitkeep").exists()
    assert client.get("/api/sessions").get_json()["stats"]["total"] == 0


def test_analyze_endpoint_forwards_scan_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import app.routes as routes_mod

    upload_dir = tmp_path / "uploads"
    upload_dir.mkdir()
    captured: dict[str, Any] = {}

    class StubService:
        device = "cpu"
        config_path = Path("configs/train_config.yaml")
        model = None

        def analyze_video(
            self,
            video_path: Path,
            output_dir: Path,
            scan_mode: str = "fast",
            original_filename: str | None = None,
        ) -> dict[str, Any]:
            captured["scan_mode"] = scan_mode
            captured["original_filename"] = original_filename
            output_dir.mkdir(parents=True, exist_ok=True)
            return {
                "session_id": output_dir.name,
                "created_at": "2026-12-20T12:30:00",
                "scan_mode": scan_mode,
                "scan_mode_label": "Deep Scan" if scan_mode == "deep" else "Fast Scan",
                "num_clips": 3 if scan_mode == "deep" else 1,
                "clip_probabilities": [0.81, 0.85, 0.79] if scan_mode == "deep" else [0.82],
                "verdict": "Fake",
                "fake_probability": 0.816667,
                "real_probability": 0.183333,
                "confidence": 0.816667,
                "threshold": 0.5,
                "video_url": "",
                "keyframes": [],
                "metadata": {
                    "original_filename": original_filename or video_path.name,
                    "filename": video_path.name,
                    "scan_mode": scan_mode,
                    "num_clips": 3 if scan_mode == "deep" else 1,
                },
            }

    monkeypatch.setattr(routes_mod, "_get_service", lambda: StubService())

    flask_app = create_app()
    flask_app.config.update(TESTING=True, UPLOAD_FOLDER=str(upload_dir))
    client = flask_app.test_client()

    # Invalid scan_mode is rejected cleanly
    bad = client.post(
        "/api/analyze",
        data={"video": (io.BytesIO(b"fakebytes"), "demo.mp4"), "scan_mode": "invalid"},
        content_type="multipart/form-data",
    )
    assert bad.status_code == 400

    # Deep scan succeeds and persists into Archive
    ok = client.post(
        "/api/analyze",
        data={"video": (io.BytesIO(b"fakebytes"), "demo.mp4"), "scan_mode": "deep"},
        content_type="multipart/form-data",
    )
    assert ok.status_code == 200
    payload = ok.get_json()
    assert payload["ok"] is True
    assert captured["scan_mode"] == "deep"
    assert payload["result"]["num_clips"] == 3
    assert len(payload["result"]["clip_probabilities"]) == 3

    listed = client.get("/api/sessions").get_json()
    assert listed["stats"]["total"] == 1
    assert listed["sessions"][0]["scan_mode"] == "deep"


def test_archive_auto_cleanup_by_count_and_storage_quota(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import app.routes as routes_mod

    upload_dir = tmp_path / "uploads"
    upload_dir.mkdir()
    (upload_dir / ".gitkeep").write_text("", encoding="utf-8")

    # Seed 2 older sessions with distinct timestamps
    _seed_session(
        upload_dir,
        session_id="old000000001",
        filename="oldest.mp4",
        verdict="Real",
        fake_prob=0.1,
        created_at="2026-12-20T09:00:00",
    )
    _seed_session(
        upload_dir,
        session_id="mid000000002",
        filename="middle.mp4",
        verdict="Fake",
        fake_prob=0.9,
        created_at="2026-12-20T10:00:00",
    )

    class StubService:
        device = "cpu"
        config_path = Path("configs/train_config.yaml")
        model = None

        def analyze_video(
            self,
            video_path: Path,
            output_dir: Path,
            scan_mode: str = "fast",
            original_filename: str | None = None,
        ) -> dict[str, Any]:
            output_dir.mkdir(parents=True, exist_ok=True)
            return {
                "session_id": output_dir.name,
                "created_at": "2026-12-20T12:00:00",
                "scan_mode": scan_mode,
                "scan_mode_label": "Fast Scan",
                "num_clips": 1,
                "clip_probabilities": [0.2],
                "verdict": "Real",
                "fake_probability": 0.2,
                "real_probability": 0.8,
                "confidence": 0.8,
                "threshold": 0.5,
                "video_url": "",
                "keyframes": [],
                "metadata": {
                    "original_filename": original_filename or video_path.name,
                    "filename": video_path.name,
                    "scan_mode": scan_mode,
                    "num_clips": 1,
                },
            }

    monkeypatch.setattr(routes_mod, "_get_service", lambda: StubService())

    # 1) Count limit = 2: analyzing a 3rd video prunes the oldest session
    flask_app = create_app()
    flask_app.config.update(
        TESTING=True,
        UPLOAD_FOLDER=str(upload_dir),
        ARCHIVE_MAX_SESSIONS=2,
        ARCHIVE_MAX_BYTES=500 * 1024 * 1024,
    )
    client = flask_app.test_client()

    res = client.post(
        "/api/analyze",
        data={"video": (io.BytesIO(b"x" * 2048), "newest.mp4"), "scan_mode": "fast"},
        content_type="multipart/form-data",
    )
    assert res.status_code == 200
    newest_id = res.get_json()["result"]["session_id"]

    remaining_ids = {s["session_id"] for s in client.get("/api/sessions").get_json()["sessions"]}
    assert remaining_ids == {"mid000000002", newest_id}
    assert not (upload_dir / "old000000001").exists()
    assert not (upload_dir / "old000000001_oldest.mp4").exists()
    assert (upload_dir / ".gitkeep").exists()

    # 2) Byte quota limit: tiny max_bytes prunes older sessions while keeping the newly uploaded one
    flask_app.config.update(ARCHIVE_MAX_SESSIONS=30, ARCHIVE_MAX_BYTES=4000)
    res2 = client.post(
        "/api/analyze",
        data={"video": (io.BytesIO(b"y" * 3500), "large_new.mp4"), "scan_mode": "fast"},
        content_type="multipart/form-data",
    )
    assert res2.status_code == 200
    newest_id_2 = res2.get_json()["result"]["session_id"]

    after = client.get("/api/sessions").get_json()
    assert [s["session_id"] for s in after["sessions"]] == [newest_id_2]
    assert (upload_dir / ".gitkeep").exists()


def test_gradcam_generation_and_overlay_cpu() -> None:
    import torch
    from inference.gradcam import compute_clip_gradcam, render_gradcam_overlay
    from models.deepfake_model import DeepfakeDetector

    model = DeepfakeDetector(
        feat_dim=1792,
        d_model=128,
        nhead=4,
        num_layers=1,
        dropout=0.1,
        num_frames=4,
        pretrained_backbone=False,
    )
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    clip = torch.randn(1, 3, 3, 64, 64)
    cams_fake = compute_clip_gradcam(model, clip, target_class="fake")
    cams_real = compute_clip_gradcam(model, clip, target_class="real")

    assert len(cams_fake) == 3
    assert len(cams_real) == 3
    for cam in cams_fake + cams_real:
        assert cam.ndim == 2
        assert np.isfinite(cam).all()
        assert float(cam.min()) >= 0.0
        assert float(cam.max()) <= 1.0 + 1e-6

    dummy_face = np.full((128, 128, 3), 120, dtype=np.uint8)
    overlay = render_gradcam_overlay(dummy_face, cams_fake[0])
    assert overlay.shape == dummy_face.shape
    assert overlay.dtype == np.uint8


def test_app_env_configuration_and_threshold(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DECISION_THRESHOLD", "0.61")
    monkeypatch.setenv("ARCHIVE_MAX_SESSIONS", "15")
    monkeypatch.setenv("ARCHIVE_MAX_MB", "250")

    flask_app = create_app()
    assert flask_app.config["DECISION_THRESHOLD"] == pytest.approx(0.61)
    assert flask_app.config["ARCHIVE_MAX_SESSIONS"] == 15
    assert flask_app.config["ARCHIVE_MAX_BYTES"] == 250 * 1024 * 1024

    client = flask_app.test_client()
    health = client.get("/api/health").get_json()
    assert health["ok"] is True
    assert health["threshold"] == pytest.approx(0.61)
