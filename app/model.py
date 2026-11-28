"""Load the exported ONNX model and turn one image into a prediction with a heatmap.

The model has two outputs: the logit for "no hard hat", and a 7x7 class activation map (the linear
head applied at every position of VGG16's last feature maps). The logit is the map's mean plus a
bias, so the heatmap shows exactly where the evidence came from.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort

from app.features import LABELS

ARTIFACT_DIR = Path(__file__).parent / "model_artifacts"
MODEL_PATH = ARTIFACT_DIR / "model.onnx"
MANIFEST_PATH = ARTIFACT_DIR / "manifest.json"
SAMPLES_PATH = ARTIFACT_DIR / "samples.json"


@dataclass(frozen=True)
class HelmetModel:
    session: ort.InferenceSession
    version: str
    threshold: float

    def run(self, batch: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        logit, cam = (np.asarray(o) for o in self.session.run(None, {"image": batch}))
        return 1.0 / (1.0 + np.exp(-logit)), cam

    def predict(self, array: np.ndarray) -> dict[str, Any]:
        prob, cam = self.run(array[None, ...])
        score = float(prob[0])
        positive = score >= self.threshold
        return {
            "task": "classification",
            "score": round(score, 4),
            "score_label": "Chance of no hard hat",
            "threshold": self.threshold,
            "positive": positive,
            "positive_label": "no hard hat",
            "positive_is_bad": True,  # a flagged worker is the warning case
            "outcome": LABELS[1] if positive else LABELS[0],
            "explanation": {
                "kind": "heatmap",
                "title": "Show where the model looked",
                "value_label": (
                    "Each square's colour shows how strongly that part of the image pushed the "
                    "answer, and which way."
                ),
                "steps": [],
                "grid": [[round(float(v), 3) for v in row] for row in cam[0]],
                "legend": {"positive": "toward no hard hat", "negative": "toward hard hat"},
            },
            "model_version": self.version,
        }


def load(path: Path = MODEL_PATH, manifest_path: Path = MANIFEST_PATH) -> HelmetModel:
    manifest = json.loads(manifest_path.read_text())
    data = path.read_bytes()
    # The model ships as a release asset; refuse anything that isn't the file we trained.
    if hashlib.sha256(data).hexdigest() != manifest["onnx_sha256"]:
        raise RuntimeError("model.onnx does not match manifest.json (run scripts/fetch_model.py)")
    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    session = ort.InferenceSession(data, options, providers=["CPUExecutionProvider"])
    return HelmetModel(session, manifest["model_version"], float(manifest["threshold"]))


@lru_cache(maxsize=1)
def get_model() -> HelmetModel:
    return load()


@lru_cache(maxsize=1)
def get_samples() -> list[dict[str, Any]]:
    return json.loads(SAMPLES_PATH.read_text())
