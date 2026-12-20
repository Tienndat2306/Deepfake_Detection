"""Smoke tests for configs, evaluation metrics, model forward pass, and Flask web app."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import yaml

ROOT_DIR = Path(__file__).resolve().parents[1]


def test_config_files_exist_and_use_relative_paths() -> None:
    for name in ("train_config.yaml", "model_config.yaml", "aug_config.yaml"):
        cfg_path = ROOT_DIR / "configs" / name
        assert cfg_path.exists(), f"Missing config file: {cfg_path}"
        with cfg_path.open("r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
        assert isinstance(data, dict) and data

    with (ROOT_DIR / "configs" / "train_config.yaml").open("r", encoding="utf-8") as f:
        train_cfg = yaml.safe_load(f)

    for key in ("train_dir", "val_dir", "test_dir"):
        val = str(train_cfg["data"][key])
        assert not val.startswith("/root/"), f"Hardcoded server path found in data.{key}: {val}"
    assert not str(train_cfg["checkpoint"]["save_dir"]).startswith("/root/")


def test_compute_metrics_and_threshold() -> None:
    from evaluation.metrics import compute_metrics, find_optimal_threshold

    y_true = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    y_score = np.array([0.05, 0.15, 0.25, 0.40, 0.60, 0.75, 0.85, 0.95])

    metrics = compute_metrics(y_true, y_score)
    assert metrics["auc_roc"] == pytest.approx(1.0)
    assert metrics["ap"] == pytest.approx(1.0)
    assert metrics["accuracy"] == pytest.approx(1.0)
    assert metrics["precision"] == pytest.approx(1.0)
    assert metrics["recall"] == pytest.approx(1.0)
    assert metrics["f1"] == pytest.approx(1.0)
    assert metrics["eer"] == pytest.approx(0.0, abs=1e-6)

    threshold, best_f1 = find_optimal_threshold(y_true, y_score)
    assert 0.4 <= threshold <= 0.6
    assert best_f1 == pytest.approx(1.0)


def test_model_forward_pass_cpu() -> None:
    import torch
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
    dummy = torch.randn(2, 4, 3, 64, 64)
    with torch.no_grad():
        logits = model(dummy)
    assert logits.shape == (2,)
    assert torch.isfinite(logits).all()


def test_flask_app_routes_and_health() -> None:
    from app import create_app

    flask_app = create_app()
    flask_app.config["TESTING"] = True
    client = flask_app.test_client()

    res_index = client.get("/")
    assert res_index.status_code == 200

    res_health = client.get("/api/health")
    assert res_health.status_code == 200
    payload = res_health.get_json()
    assert payload["ok"] is True
    assert "device" in payload
