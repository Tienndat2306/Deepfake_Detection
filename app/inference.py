"""Single-video inference service used by the Flask app."""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np
import torch
import yaml

from data.augmentation import get_val_clip_transform
from evaluation.evaluate import infer_feat_dim, resolve_checkpoint_path
from inference.gradcam import compute_clip_gradcam, render_gradcam_overlay
from models.deepfake_model import DeepfakeDetector
from preprocess.face_detector import FaceDetector
from preprocess.video_utils import get_video_info, read_frames_by_indices, sample_frame_indices

SCAN_MODES: dict[str, dict[str, Any]] = {
    "fast": {
        "label": "Fast Scan",
        "num_clips": 1,
        "candidate_multiplier": 2,
        "min_candidates": 20,
    },
    "deep": {
        "label": "Deep Scan",
        "num_clips": 3,
        "candidate_multiplier": 2,
        "min_candidates": 45,
    },
}


@dataclass(frozen=True)
class AppPaths:
    root: Path
    upload_dir: Path
    keyframe_dir: Path


class DeepfakeInferenceService:
    """Lazy-loaded model and face detector for web inference."""

    def __init__(
        self,
        root_dir: Path,
        config_path: Path | None = None,
        checkpoint_path: Path | None = None,
        device: str | None = None,
        threshold: float = 0.527,
    ) -> None:
        self.root_dir = root_dir.resolve()
        self.config_path = config_path or (self.root_dir / "configs" / "train_config.yaml")
        self.checkpoint_arg = str(checkpoint_path) if checkpoint_path else None
        self.device = self._resolve_device(device)
        self.threshold = float(threshold)
        self.config = self._load_config(self.config_path)
        self.model: DeepfakeDetector | None = None
        self.face_detector: FaceDetector | None = None
        self.checkpoint_path: Path | None = None
        self.checkpoint_meta: dict[str, Any] = {}

    @staticmethod
    def normalize_scan_mode(scan_mode: str | None) -> str:
        mode = (scan_mode or "fast").strip().lower()
        if mode not in SCAN_MODES:
            allowed = ", ".join(sorted(SCAN_MODES))
            raise ValueError(f"Unsupported scan_mode '{scan_mode}'. Choose one of: {allowed}.")
        return mode

    @staticmethod
    def _tile_items(items: Sequence[Any], target_len: int) -> list[Any]:
        n = len(items)
        if n == 0:
            raise ValueError("Cannot tile empty sequence.")
        if n >= target_len:
            return list(items)
        return [items[i % n] for i in range(target_len)]

    @classmethod
    def _build_clips(
        cls,
        crops: Sequence[np.ndarray],
        num_frames: int,
        num_clips: int,
    ) -> list[list[np.ndarray]]:
        """Build 1 uniform clip (Fast) or N temporal start/mid/end clips (Deep)."""
        total = len(crops)
        if total == 0:
            raise ValueError("No face crops available to build clips.")

        if num_clips <= 1:
            if total <= num_frames:
                return [cls._tile_items(crops, num_frames)]
            indices = np.linspace(0, total - 1, num=num_frames)
            indices = np.clip(np.rint(indices).astype(np.int64), 0, total - 1)
            return [[crops[int(idx)] for idx in indices.tolist()]]

        if total < num_frames:
            tiled = cls._tile_items(crops, num_frames)
            return [list(tiled) for _ in range(num_clips)]

        max_start = total - num_frames
        starts = np.linspace(0, max_start, num=num_clips)
        clips: list[list[np.ndarray]] = []
        for raw_start in starts:
            start = int(round(float(raw_start)))
            clips.append(list(crops[start : start + num_frames]))
        return clips

    @staticmethod
    def _select_representative_indices(total: int, max_items: int) -> list[int]:
        if total <= max_items:
            return list(range(total))
        indices = np.linspace(0, total - 1, num=max_items)
        return sorted({int(np.clip(round(float(i)), 0, total - 1)) for i in indices})

    def _resolve_device(self, requested: str | None) -> torch.device:
        if requested and requested.startswith("cuda") and torch.cuda.is_available():
            return torch.device(requested)
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")

    def _load_config(self, path: Path) -> dict[str, Any]:
        if not path.exists():
            raise FileNotFoundError(f"Khong tim thay config: {path}")
        with path.open("r", encoding="utf-8") as f:
            config = yaml.safe_load(f) or {}
        if "model" not in config:
            model_config_path = path.parent / "model_config.yaml"
            if model_config_path.exists():
                with model_config_path.open("r", encoding="utf-8") as f:
                    model_config = yaml.safe_load(f) or {}
                if "model" in model_config:
                    config["model"] = model_config["model"]
        checkpoint_cfg = config.setdefault("checkpoint", {})
        save_dir = Path(str(checkpoint_cfg.get("save_dir", "checkpoints")))
        if not save_dir.exists() and (self.root_dir / "checkpoints").exists():
            checkpoint_cfg["save_dir"] = str(self.root_dir / "checkpoints")
        return config

    def _load_model(self) -> DeepfakeDetector:
        if self.model is not None:
            return self.model

        model_cfg = self.config.get("model", {})
        input_cfg = model_cfg.get("input", {})
        eff_cfg = model_cfg.get("efficientnet", {})
        transformer_cfg = model_cfg.get("transformer", {})
        dropout = float(eff_cfg.get("dropout", transformer_cfg.get("dropout", 0.3)))

        model = DeepfakeDetector(
            feat_dim=infer_feat_dim(model_cfg),
            d_model=int(transformer_cfg.get("d_model", 512)),
            nhead=int(transformer_cfg.get("nhead", 8)),
            num_layers=int(transformer_cfg.get("num_layers", 4)),
            dropout=dropout,
            num_frames=int(input_cfg.get("num_frames", model_cfg.get("num_frames", 10))),
            pretrained_backbone=False,
        )

        self.checkpoint_path = resolve_checkpoint_path(self.checkpoint_arg, self.config)
        self.checkpoint_meta = model.load_checkpoint(str(self.checkpoint_path))
        model.to(self.device)
        model.eval()
        self.model = model
        return model

    def _load_face_detector(self) -> FaceDetector:
        if self.face_detector is not None:
            return self.face_detector
        aug_path = self.root_dir / "configs" / "aug_config.yaml"
        with aug_path.open("r", encoding="utf-8") as f:
            aug_cfg = yaml.safe_load(f) or {}
        preprocess_cfg = aug_cfg.get("preprocess", {})
        self.face_detector = FaceDetector(
            model_path=self.root_dir / "preprocess" / "models" / "blaze_face_short_range.tflite",
            min_detection_confidence=float(preprocess_cfg.get("min_face_confidence", 0.6)),
            min_face_ratio=float(preprocess_cfg.get("min_face_size_ratio", 0.05)),
        )
        return self.face_detector

    def analyze_video(
        self,
        video_path: Path,
        output_dir: Path,
        scan_mode: str = "fast",
        original_filename: str | None = None,
        threshold: float | None = None,
    ) -> dict[str, Any]:
        started = time.time()
        mode = self.normalize_scan_mode(scan_mode)
        mode_cfg = SCAN_MODES[mode]
        num_clips = int(mode_cfg["num_clips"])
        effective_threshold = self.threshold if threshold is None else float(threshold)
        output_dir.mkdir(parents=True, exist_ok=True)

        model = self._load_model()
        detector = self._load_face_detector()
        model_cfg = self.config.get("model", {})
        input_cfg = model_cfg.get("input", {})
        num_frames = int(input_cfg.get("num_frames", model_cfg.get("num_frames", 10)))
        img_size = int(input_cfg.get("img_size", model_cfg.get("image_size", 256)))

        video_info = get_video_info(video_path)
        total_frames = int(video_info.get("total_frames", 0))
        if total_frames <= 0:
            raise RuntimeError("Video khong doc duoc frame hop le.")

        desired_candidates = max(
            num_frames * num_clips * int(mode_cfg["candidate_multiplier"]),
            int(mode_cfg["min_candidates"]),
        )
        candidate_count = min(total_frames, desired_candidates)
        frame_indices = sample_frame_indices(total_frames, candidate_count, mode="uniform")
        sampled = read_frames_by_indices(video_path, frame_indices)

        detected_records: list[dict[str, Any]] = []
        for frame_idx, frame_bgr in sampled:
            rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            detection = detector.detect(rgb)
            if detection is None:
                continue
            crop = detector.align_and_crop(
                bgr_frame=frame_bgr,
                detection=detection,
                target_size=(img_size, img_size),
                crop_margin=0.3,
            )
            if crop is None:
                continue
            detected_records.append(
                {
                    "frame_number": int(frame_idx),
                    "crop": crop,
                    "confidence": round(detector.get_detection_score(detection) * 100, 1),
                }
            )

        if not detected_records:
            raise RuntimeError("Khong detect duoc khuon mat nao trong video.")

        all_crops = [rec["crop"] for rec in detected_records]
        clips = self._build_clips(all_crops, num_frames=num_frames, num_clips=num_clips)

        transform = get_val_clip_transform(img_size=img_size)
        clip_batch = torch.stack([transform(clip_crops) for clip_crops in clips], dim=0)
        clip_batch = clip_batch.to(self.device, non_blocking=True)

        with torch.no_grad():
            with torch.amp.autocast(
                device_type=self.device.type,
                enabled=self.device.type == "cuda",
            ):
                logits = model(clip_batch).view(-1)
            clip_probs = [
                round(float(p), 6)
                for p in torch.sigmoid(logits.float()).cpu().tolist()
            ]

        fake_probability = float(np.mean(clip_probs))
        verdict = "Fake" if fake_probability >= effective_threshold else "Real"
        confidence = fake_probability if verdict == "Fake" else 1.0 - fake_probability

        # Save up to 10 representative face thumbnails + Grad-CAM focus overlays
        keyframe_indices = self._select_representative_indices(len(detected_records), max_items=10)
        selected_records = [detected_records[rec_idx] for rec_idx in keyframe_indices]

        gradcam_maps: list[np.ndarray] | None = None
        try:
            keyframe_crops = [rec["crop"] for rec in selected_records]
            keyframe_clip = transform(keyframe_crops).unsqueeze(0).to(self.device, non_blocking=True)
            gradcam_maps = compute_clip_gradcam(
                model=model,
                clip_tensor=keyframe_clip,
                target_class="fake" if verdict == "Fake" else "real",
            )
        except Exception:
            gradcam_maps = None

        keyframes: list[dict[str, Any]] = []
        for idx_pos, rec in enumerate(selected_records, start=1):
            thumb_name = f"frame_{idx_pos:03d}_{rec['frame_number']:06d}.jpg"
            thumb_path = output_dir / thumb_name
            cv2.imwrite(str(thumb_path), rec["crop"])

            heatmap_url = ""
            if gradcam_maps is not None and (idx_pos - 1) < len(gradcam_maps):
                overlay = render_gradcam_overlay(rec["crop"], gradcam_maps[idx_pos - 1])
                heatmap_name = f"heatmap_{idx_pos:03d}_{rec['frame_number']:06d}.jpg"
                cv2.imwrite(str(output_dir / heatmap_name), overlay)
                heatmap_url = f"/static/uploads/{output_dir.name}/{heatmap_name}"

            keyframes.append(
                {
                    "id": idx_pos,
                    "frame_number": rec["frame_number"],
                    "thumbnail_url": f"/static/uploads/{output_dir.name}/{thumb_name}",
                    "heatmap_url": heatmap_url,
                    "confidence": rec["confidence"],
                    "has_artifact": verdict == "Fake" and fake_probability >= 0.65,
                }
            )

        file_hash = self._sha256(video_path)
        created_at = datetime.now().isoformat(timespec="seconds")
        display_name = original_filename or video_path.name
        result = {
            "session_id": output_dir.name,
            "created_at": created_at,
            "scan_mode": mode,
            "scan_mode_label": mode_cfg["label"],
            "num_clips": len(clip_probs),
            "clip_probabilities": clip_probs,
            "verdict": verdict,
            "fake_probability": round(fake_probability, 6),
            "real_probability": round(1.0 - fake_probability, 6),
            "confidence": round(confidence, 6),
            "threshold": round(effective_threshold, 6),
            "video_url": "",
            "keyframes": keyframes,
            "metadata": {
                "sha256": file_hash,
                "original_filename": display_name,
                "filename": video_path.name,
                "total_frames": total_frames,
                "fps": float(video_info.get("fps", 0.0)),
                "width": int(video_info.get("width", 0)),
                "height": int(video_info.get("height", 0)),
                "duration_seconds": float(video_info.get("duration_seconds", 0.0)),
                "scan_mode": mode,
                "num_clips": len(clip_probs),
                "faces_detected": len(detected_records),
                "faces_used": num_frames * len(clip_probs),
                "device": str(self.device),
                "checkpoint": str(self.checkpoint_path),
                "checkpoint_epoch": self.checkpoint_meta.get("epoch"),
                "checkpoint_val_auc": self.checkpoint_meta.get("val_auc"),
                "elapsed_seconds": round(time.time() - started, 3),
            },
        }
        with (output_dir / "result.json").open("w", encoding="utf-8") as f:
            json.dump(result, f, indent=2, ensure_ascii=False)
        return result

    @staticmethod
    def _sha256(path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()
