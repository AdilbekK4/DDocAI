from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict


DEFAULT_MODEL_DIR = Path(os.getenv("MODEL_DIR", "models"))


@dataclass
class YoloModelConfig:
    name: str
    weights: Path
    score_threshold: float = 0.25
    iou_threshold: float = 0.6  # Increased to preserve overlapping objects


@dataclass
class PipelineConfig:
    qr_detector_enabled: bool = True
    paddle_table_enabled: bool = True
    yolo_models: Dict[str, YoloModelConfig] = field(default_factory=dict)

    @staticmethod
    def default() -> "PipelineConfig":
        """
        Provide sensible defaults while allowing the user to drop their own weights
        under the models directory. Missing weights are skipped gracefully.
        """

        def model_path(name: str) -> Path:
            return DEFAULT_MODEL_DIR / f"{name}.pt"

        yolo_models = {}
        
        # Check for custom models
        custom_models = {
            "table": YoloModelConfig(name="table", weights=model_path("yolo_tables")),
            "stamp": YoloModelConfig(name="stamp", weights=model_path("yolo_stamps")),
            "signature": YoloModelConfig(name="signature", weights=model_path("yolo_signatures")),
        }
        
        for name, model_cfg in custom_models.items():
            if model_cfg.weights.exists():
                yolo_models[name] = model_cfg
                # Configure thresholds for specialized models (lowered for maximum coverage)
                if name == "signature":
                    yolo_models[name].score_threshold = 0.05   # Minimum threshold to find all signatures
                elif name == "stamp":
                    yolo_models[name].score_threshold = 0.15  # Lowered to find all stamps
                elif name == "table":
                    yolo_models[name].score_threshold = 0.15  # Lowered for tables
        
        # Check for universal trained model
        universal_model = model_path("yolo_universal")
        if universal_model.exists():
            yolo_models["universal"] = YoloModelConfig(
                name="universal",
                weights=universal_model,
                score_threshold=0.2,  # Optimal threshold for trained model
            )
        
        # If no custom models, use pretrained YOLO for general detection
        if not yolo_models:
            # Use pretrained YOLOv8 or YOLOv11 model
            # Ultralytics will automatically download the model on first use
            yolo_models["general"] = YoloModelConfig(
                name="general",
                weights=Path("yolov8n.pt"),  # Pretrained model (auto-downloaded)
                score_threshold=0.15,  # Lowered to find all objects
            )

        return PipelineConfig(
            qr_detector_enabled=True,
            paddle_table_enabled=True,
            yolo_models=yolo_models,
        )

