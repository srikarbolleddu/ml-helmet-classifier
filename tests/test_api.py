import base64
import io

from PIL import Image

from app.core.config import settings


def _png(size: tuple[int, int] = (200, 150), color: tuple[int, int, int] = (200, 120, 40)) -> str:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def test_health(client):
    assert client.get("/api/v1/health").json() == {"status": "ok"}


def test_schema_describes_an_image_task(client):
    body = client.get("/api/v1/schema").json()

    assert body["contract"] == "ml-demo-kit/v1"
    assert body["task"] == "image"
    assert body["fields"] == []
    assert body["image"]["size"] == 112
    assert 0 < body["threshold"] < 1


def test_samples_cover_both_outcomes(client):
    samples = client.get("/api/v1/samples").json()

    assert {s["actual"] for s in samples} == {"Hard hat", "No hard hat"}
    assert all(s["inputs"]["image"].startswith("data:image/jpeg;base64,") for s in samples)


def test_explore_has_chart_data(client):
    body = client.get("/api/v1/explore").json()

    kinds = {chart["kind"] for chart in body["charts"]}
    assert kinds == {"bar", "table", "threshold"}
    assert all(chart["title"] and chart["caption"] for chart in body["charts"])
    assert len(body["headline"]) == 4


def test_predict_returns_probability_and_7x7_heatmap(client, sample_inputs):
    body = client.post("/api/v1/predict", json=sample_inputs).json()

    assert 0 <= body["score"] <= 1
    assert body["positive"] == (body["score"] >= body["threshold"])
    assert body["outcome"] in {"Hard hat", "No hard hat"}
    grid = body["explanation"]["grid"]
    assert len(grid) == 7 and all(len(row) == 7 for row in grid)


def test_predict_accepts_any_photo_shape(client):
    response = client.post("/api/v1/predict", json={"image": _png((640, 360))})

    assert response.status_code == 200


def test_predict_rejects_non_images(client):
    not_image = "data:image/png;base64," + base64.b64encode(b"hello").decode()

    for value in ("hello", "data:text/html;base64,PGI+", not_image):
        assert client.post("/api/v1/predict", json={"image": value}).status_code == 422


def test_predict_rejects_tiny_and_huge_dimensions(client):
    assert client.post("/api/v1/predict", json={"image": _png((8, 8))}).status_code == 422
    assert client.post("/api/v1/predict", json={"image": _png((5000, 20))}).status_code == 422


def test_predict_rejects_extra_fields(client, sample_inputs):
    sample_inputs["label"] = "Hard hat"

    assert client.post("/api/v1/predict", json=sample_inputs).status_code == 422


def test_oversized_body_is_rejected_before_parsing(client):
    response = client.post(
        "/api/v1/predict",
        content=b"x" * (settings.MAX_BODY_BYTES + 1),
        headers={"content-type": "application/json"},
    )

    assert response.status_code == 413


def test_rate_limit_returns_429(client, sample_inputs, monkeypatch):
    monkeypatch.setattr(settings, "RATE_LIMIT_PER_MINUTE", 2)

    codes = [client.post("/api/v1/predict", json=sample_inputs).status_code for _ in range(3)]

    assert codes == [200, 200, 429]


def test_cors_allows_portfolio_origin_only(client):
    allowed = client.get("/api/v1/health", headers={"Origin": "https://srikarbolleddu.com"})
    other = client.get("/api/v1/health", headers={"Origin": "https://evil.example"})

    assert allowed.headers["access-control-allow-origin"] == "https://srikarbolleddu.com"
    assert "access-control-allow-origin" not in other.headers
