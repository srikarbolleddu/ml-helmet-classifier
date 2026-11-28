"""The shipped model must reproduce the probabilities recorded at training time."""

import json
from pathlib import Path

import pytest

from app.features import preprocess_upload
from app.model import get_model

GOLDEN = json.loads((Path(__file__).resolve().parents[1] / "reports" / "golden.json").read_text())


@pytest.mark.parametrize("case", GOLDEN, ids=lambda c: f"p={c['probability']}")
def test_golden_predictions(case):
    _, array = preprocess_upload(case["image"], 1_000_000)

    score = get_model().predict(array)["score"]

    assert score == pytest.approx(case["probability"], abs=1e-3)


def test_heatmap_is_7x7_and_finite():
    import numpy as np

    _, array = preprocess_upload(GOLDEN[0]["image"], 1_000_000)
    _, cam = get_model().run(array[None, ...])

    assert cam.shape == (1, 7, 7) and np.isfinite(cam).all()
