"""Flask app factory for the deepfake detector web UI."""

from __future__ import annotations

import os

from flask import Flask


def _env_int(name: str, default: int, minimum: int = 1) -> int:
    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        return max(minimum, int(raw))
    except ValueError:
        return default


def _env_float(name: str, default: float, minimum: float = 0.01, maximum: float = 0.99) -> float:
    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        val = float(raw)
        if minimum <= val <= maximum:
            return val
        return default
    except ValueError:
        return default


def create_app() -> Flask:
    app = Flask(__name__, template_folder="templates", static_folder="static")
    max_sessions = _env_int("ARCHIVE_MAX_SESSIONS", 30, minimum=1)
    max_mb = _env_int("ARCHIVE_MAX_MB", 500, minimum=10)
    threshold = _env_float("DECISION_THRESHOLD", 0.527, minimum=0.05, maximum=0.95)
    checkpoint_path = (os.environ.get("CHECKPOINT_PATH") or "").strip() or None
    device = (os.environ.get("DEVICE") or "").strip() or None

    app.config.update(
        MAX_CONTENT_LENGTH=512 * 1024 * 1024,
        UPLOAD_FOLDER=str(app.root_path + "/static/uploads"),
        ARCHIVE_MAX_SESSIONS=max_sessions,
        ARCHIVE_MAX_BYTES=max_mb * 1024 * 1024,
        DECISION_THRESHOLD=threshold,
        CHECKPOINT_PATH=checkpoint_path,
        DEVICE=device,
    )

    from .routes import bp

    app.register_blueprint(bp)
    return app
