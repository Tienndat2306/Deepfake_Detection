"""Flask application entrypoint for local development and WSGI servers (gunicorn)."""

from __future__ import annotations

import os

from app import create_app

app = create_app()


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


if __name__ == "__main__":
    host = os.environ.get("HOST", "127.0.0.1")
    port = int(os.environ.get("PORT", "5000"))
    debug = _env_bool("FLASK_DEBUG", default=False)
    app.run(host=host, port=port, debug=debug)
