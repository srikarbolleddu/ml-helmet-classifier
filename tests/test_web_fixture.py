"""The demo page's offline fallback (web/src/fixture.json) must match what the API returns now.
If this fails after retraining, run: uv run python scripts/export_web_fixture.py"""

import json
from pathlib import Path

import pytest

FIXTURE = Path(__file__).resolve().parents[1] / "web" / "src" / "fixture.json"


def test_web_fixture_matches_api(client):
    fixture = json.loads(FIXTURE.read_text())

    assert fixture["schema"] == client.get("/api/v1/schema").json()
    assert fixture["samples"] == client.get("/api/v1/samples").json()
    assert fixture["explore"] == client.get("/api/v1/explore").json()
    for sample, recorded in zip(fixture["samples"], fixture["predictions"], strict=True):
        live = client.post("/api/v1/predict", json=sample["inputs"]).json()
        # ONNX Runtime builds differ in the last float digits across platforms (Mac vs Linux).
        assert live["outcome"] == recorded["outcome"]
        assert live["score"] == pytest.approx(recorded["score"], abs=1e-3)
        live_grid = [v for row in live["explanation"]["grid"] for v in row]
        recorded_grid = [v for row in recorded["explanation"]["grid"] for v in row]
        assert live_grid == pytest.approx(recorded_grid, abs=0.01)
