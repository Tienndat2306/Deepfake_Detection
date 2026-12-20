"""HTTP routes for the deepfake detector web app."""

from __future__ import annotations

import json
import re
import shutil
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

from flask import Blueprint, current_app, jsonify, redirect, render_template, request, url_for
from werkzeug.utils import secure_filename

bp = Blueprint("web", __name__)

ROOT_DIR = Path(__file__).resolve().parents[1]
ALLOWED_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".mp4v"}
VALID_SCAN_MODES = {"fast", "deep"}
SESSION_ID_RE = re.compile(r"^[A-Za-z0-9_-]{6,64}$")
_service = None


def _get_service():
    global _service
    if _service is None:
        from .inference import DeepfakeInferenceService

        ckpt_cfg = current_app.config.get("CHECKPOINT_PATH")
        device_cfg = current_app.config.get("DEVICE")
        threshold_cfg = float(current_app.config.get("DECISION_THRESHOLD", 0.527))
        _service = DeepfakeInferenceService(
            root_dir=ROOT_DIR,
            checkpoint_path=Path(ckpt_cfg) if ckpt_cfg else None,
            device=device_cfg,
            threshold=threshold_cfg,
        )
    return _service


def _upload_dir() -> Path:
    return Path(current_app.config["UPLOAD_FOLDER"]).resolve()


def _validate_session_id(session_id: str) -> str | None:
    if not session_id or not SESSION_ID_RE.fullmatch(session_id):
        return None
    return session_id


def _safe_session_dir(upload_dir: Path, session_id: str) -> Path | None:
    safe_id = _validate_session_id(session_id)
    if safe_id is None:
        return None
    candidate = (upload_dir / safe_id).resolve()
    if candidate.parent != upload_dir:
        return None
    return candidate


def _extract_display_filename(session_id: str, meta: dict[str, Any]) -> str:
    original = str(meta.get("original_filename") or "").strip()
    if original:
        return original
    stored = str(meta.get("filename") or "").strip()
    prefix = f"{session_id}_"
    if stored.startswith(prefix) and len(stored) > len(prefix):
        return stored[len(prefix) :]
    return stored or session_id


def _normalize_session_payload(result_path: Path, raw: dict[str, Any]) -> dict[str, Any]:
    """Ensure legacy and new result.json files expose a consistent schema."""
    session_id = str(raw.get("session_id") or result_path.parent.name)
    meta = dict(raw.get("metadata") or {})
    scan_mode = str(raw.get("scan_mode") or meta.get("scan_mode") or "fast").lower()
    if scan_mode not in VALID_SCAN_MODES:
        scan_mode = "fast"

    clip_probs = raw.get("clip_probabilities")
    if not isinstance(clip_probs, list) or not clip_probs:
        clip_probs = [round(float(raw.get("fake_probability", 0.0)), 6)]
    num_clips = int(raw.get("num_clips") or meta.get("num_clips") or len(clip_probs))

    created_at = raw.get("created_at")
    if not created_at:
        created_at = datetime.fromtimestamp(result_path.stat().st_mtime).isoformat(
            timespec="seconds"
        )

    display_name = _extract_display_filename(session_id, meta)
    meta.setdefault("original_filename", display_name)
    meta.setdefault("scan_mode", scan_mode)
    meta.setdefault("num_clips", num_clips)

    normalized = dict(raw)
    normalized["session_id"] = session_id
    normalized["created_at"] = created_at
    normalized["scan_mode"] = scan_mode
    normalized["scan_mode_label"] = "Deep Scan" if scan_mode == "deep" else "Fast Scan"
    normalized["num_clips"] = num_clips
    normalized["clip_probabilities"] = clip_probs
    normalized["metadata"] = meta
    return normalized


def _session_size_bytes(upload_dir: Path, session_id: str) -> int:
    """Calculate total disk usage (video + keyframes + metadata) for one session."""
    total = 0
    session_dir = _safe_session_dir(upload_dir, session_id)
    if session_dir is not None and session_dir.is_dir():
        for child in session_dir.rglob("*"):
            if child.is_file():
                try:
                    total += child.stat().st_size
                except OSError:
                    continue

    prefix = f"{session_id}_"
    if upload_dir.exists():
        for entry in upload_dir.iterdir():
            if entry.is_file() and entry.name.startswith(prefix):
                try:
                    total += entry.stat().st_size
                except OSError:
                    continue
    return total


def _session_summary(payload: dict[str, Any], size_bytes: int = 0) -> dict[str, Any]:
    meta = payload.get("metadata") or {}
    keyframes = payload.get("keyframes") or []
    thumbnail_url = keyframes[0].get("thumbnail_url", "") if keyframes else ""
    return {
        "session_id": payload["session_id"],
        "created_at": payload["created_at"],
        "filename": meta.get("original_filename") or meta.get("filename") or payload["session_id"],
        "verdict": payload.get("verdict", "Unknown"),
        "fake_probability": float(payload.get("fake_probability", 0.0)),
        "real_probability": float(payload.get("real_probability", 0.0)),
        "confidence": float(payload.get("confidence", 0.0)),
        "scan_mode": payload["scan_mode"],
        "scan_mode_label": payload["scan_mode_label"],
        "num_clips": payload["num_clips"],
        "clip_probabilities": payload["clip_probabilities"],
        "thumbnail_url": thumbnail_url,
        "video_url": payload.get("video_url", ""),
        "duration_seconds": float(meta.get("duration_seconds", 0.0)),
        "width": int(meta.get("width", 0)),
        "height": int(meta.get("height", 0)),
        "elapsed_seconds": meta.get("elapsed_seconds"),
        "device": meta.get("device", ""),
        "keyframe_count": len(keyframes),
        "size_bytes": int(size_bytes),
    }


def _list_all_sessions(upload_dir: Path) -> list[dict[str, Any]]:
    if not upload_dir.exists():
        return []
    items: list[tuple[float, dict[str, Any]]] = []
    for entry in upload_dir.iterdir():
        if not entry.is_dir():
            continue
        if _validate_session_id(entry.name) is None:
            continue
        result_path = entry / "result.json"
        if not result_path.is_file():
            continue
        try:
            with result_path.open("r", encoding="utf-8") as f:
                raw = json.load(f)
            if not isinstance(raw, dict):
                continue
            payload = _normalize_session_payload(result_path, raw)
            size_bytes = _session_size_bytes(upload_dir, payload["session_id"])
            summary = _session_summary(payload, size_bytes=size_bytes)
            try:
                sort_ts = datetime.fromisoformat(summary["created_at"]).timestamp()
            except ValueError:
                sort_ts = result_path.stat().st_mtime
            items.append((sort_ts, summary))
        except (OSError, json.JSONDecodeError, ValueError):
            continue

    items.sort(key=lambda pair: pair[0], reverse=True)
    return [summary for _ts, summary in items]


def _enforce_archive_limits(
    upload_dir: Path,
    max_sessions: int,
    max_bytes: int,
    keep_session_id: str | None = None,
) -> int:
    """Prune oldest sessions when count or total storage exceeds configured limits."""
    sessions = _list_all_sessions(upload_dir)
    if not sessions:
        return 0

    # Always evaluate the protected session first so its slot & size are reserved.
    if keep_session_id:
        pinned = [s for s in sessions if s["session_id"] == keep_session_id]
        others = [s for s in sessions if s["session_id"] != keep_session_id]
        ordered = pinned + others
    else:
        ordered = sessions

    kept: list[dict[str, Any]] = []
    to_delete: list[dict[str, Any]] = []
    running_bytes = 0

    for item in ordered:
        sid = item["session_id"]
        item_size = int(item.get("size_bytes", 0))
        if keep_session_id and sid == keep_session_id:
            kept.append(item)
            running_bytes += item_size
            continue

        exceeds_count = max_sessions > 0 and len(kept) >= max_sessions
        exceeds_bytes = max_bytes > 0 and (running_bytes + item_size) > max_bytes
        if exceeds_count or exceeds_bytes:
            to_delete.append(item)
        else:
            kept.append(item)
            running_bytes += item_size

    pruned = 0
    for item in to_delete:
        if _delete_session_files(upload_dir, item["session_id"]):
            pruned += 1
    return pruned


def _delete_session_files(upload_dir: Path, session_id: str) -> bool:
    session_dir = _safe_session_dir(upload_dir, session_id)
    if session_dir is None:
        return False

    deleted = False
    if session_dir.exists() and session_dir.is_dir():
        shutil.rmtree(session_dir)
        deleted = True

    prefix = f"{session_id}_"
    if upload_dir.exists():
        for entry in upload_dir.iterdir():
            if entry.is_file() and entry.name.startswith(prefix):
                entry.unlink(missing_ok=True)
                deleted = True
    return deleted


def _default_context(active_page: str = "dashboard", default_scan_mode: str = "fast") -> dict:
    return {
        "active_page": active_page,
        "default_scan_mode": default_scan_mode,
        "session_id": "ready",
        "analysis_status": "READY",
        "engine_status": "IDLE",
        "current_frame": 0,
        "video_url": "",
        "video_thumbnail": "",
        "keyframes": [],
    }


@bp.route("/")
@bp.route("/dashboard")
def dashboard():
    requested_mode = (request.args.get("mode") or "fast").strip().lower()
    mode = requested_mode if requested_mode in VALID_SCAN_MODES else "fast"
    return render_template("index.html", **_default_context("dashboard", mode))


@bp.route("/deepscan")
def deepscan():
    return redirect(url_for("web.dashboard", mode="deep"))


@bp.route("/archive")
def archive():
    return render_template("archive.html", active_page="archive")


@bp.route("/forensics")
@bp.route("/network")
def legacy_redirect():
    return redirect(url_for("web.dashboard"))


@bp.route("/api/health")
def health():
    service = _get_service()
    return jsonify(
        {
            "ok": True,
            "device": str(service.device),
            "config": str(service.config_path),
            "model_loaded": service.model is not None,
            "threshold": round(float(current_app.config.get("DECISION_THRESHOLD", 0.527)), 6),
            "scan_modes": sorted(VALID_SCAN_MODES),
        }
    )


@bp.route("/api/analyze", methods=["POST"])
def analyze():
    uploaded = request.files.get("video")
    if uploaded is None or uploaded.filename == "":
        return jsonify({"ok": False, "error": "Please select a video file."}), 400

    scan_mode = (request.form.get("scan_mode") or "fast").strip().lower()
    if scan_mode not in VALID_SCAN_MODES:
        return (
            jsonify(
                {
                    "ok": False,
                    "error": f"Invalid scan_mode '{scan_mode}'. Use 'fast' or 'deep'.",
                }
            ),
            400,
        )

    original_name = secure_filename(uploaded.filename)
    suffix = Path(original_name).suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        return jsonify({"ok": False, "error": f"File format {suffix} is not supported."}), 400

    upload_dir = _upload_dir()
    upload_dir.mkdir(parents=True, exist_ok=True)
    session_id = uuid.uuid4().hex[:12]
    stored_name = f"{session_id}_{original_name}"
    video_path = upload_dir / stored_name
    session_dir = upload_dir / session_id
    uploaded.save(video_path)

    try:
        result = _get_service().analyze_video(
            video_path=video_path,
            output_dir=session_dir,
            scan_mode=scan_mode,
            original_filename=original_name,
        )
    except Exception as exc:
        video_path.unlink(missing_ok=True)
        if session_dir.exists():
            shutil.rmtree(session_dir, ignore_errors=True)
        return jsonify({"ok": False, "error": str(exc)}), 500

    result["video_url"] = f"/static/uploads/{stored_name}"
    with (session_dir / "result.json").open("w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    max_sessions = int(current_app.config.get("ARCHIVE_MAX_SESSIONS", 30))
    max_bytes = int(current_app.config.get("ARCHIVE_MAX_BYTES", 500 * 1024 * 1024))
    _enforce_archive_limits(
        upload_dir=upload_dir,
        max_sessions=max_sessions,
        max_bytes=max_bytes,
        keep_session_id=session_id,
    )
    return jsonify({"ok": True, "result": result})


@bp.route("/api/sessions", methods=["GET"])
def list_sessions():
    upload_dir = _upload_dir()
    all_sessions = _list_all_sessions(upload_dir)

    verdict_filter = (request.args.get("verdict") or "").strip().lower()
    mode_filter = (request.args.get("mode") or "").strip().lower()
    query = (request.args.get("q") or "").strip().lower()

    filtered = all_sessions
    if verdict_filter in {"fake", "real"}:
        filtered = [s for s in filtered if s["verdict"].lower() == verdict_filter]
    if mode_filter in VALID_SCAN_MODES:
        filtered = [s for s in filtered if s["scan_mode"] == mode_filter]
    if query:
        filtered = [
            s
            for s in filtered
            if query in s["filename"].lower() or query in s["session_id"].lower()
        ]

    fake_count = sum(1 for s in all_sessions if s["verdict"].lower() == "fake")
    real_count = sum(1 for s in all_sessions if s["verdict"].lower() == "real")
    total_bytes = sum(int(s.get("size_bytes", 0)) for s in all_sessions)
    max_sessions = int(current_app.config.get("ARCHIVE_MAX_SESSIONS", 30))
    max_bytes = int(current_app.config.get("ARCHIVE_MAX_BYTES", 500 * 1024 * 1024))
    return jsonify(
        {
            "ok": True,
            "stats": {
                "total": len(all_sessions),
                "fake_count": fake_count,
                "real_count": real_count,
                "filtered_count": len(filtered),
                "total_bytes": total_bytes,
                "max_bytes": max_bytes,
                "max_sessions": max_sessions,
            },
            "sessions": filtered,
        }
    )


@bp.route("/api/sessions", methods=["DELETE"])
def clear_sessions():
    upload_dir = _upload_dir()
    sessions = _list_all_sessions(upload_dir)
    deleted_count = 0
    for item in sessions:
        if _delete_session_files(upload_dir, item["session_id"]):
            deleted_count += 1
    return jsonify({"ok": True, "deleted_count": deleted_count})


@bp.route("/api/session/<session_id>", methods=["GET"])
def session_result(session_id: str):
    upload_dir = _upload_dir()
    session_dir = _safe_session_dir(upload_dir, session_id)
    if session_dir is None:
        return jsonify({"ok": False, "error": "Invalid session ID."}), 400

    result_path = session_dir / "result.json"
    if not result_path.is_file():
        return jsonify({"ok": False, "error": "Session not found."}), 404

    with result_path.open("r", encoding="utf-8") as f:
        raw = json.load(f)
    payload = _normalize_session_payload(result_path, raw)
    return jsonify({"ok": True, "result": payload})


@bp.route("/api/session/<session_id>", methods=["DELETE"])
def delete_session(session_id: str):
    upload_dir = _upload_dir()
    if _validate_session_id(session_id) is None:
        return jsonify({"ok": False, "error": "Invalid session ID."}), 400
    deleted = _delete_session_files(upload_dir, session_id)
    if not deleted:
        return jsonify({"ok": False, "error": "Session not found."}), 404
    return jsonify({"ok": True, "deleted": session_id})
