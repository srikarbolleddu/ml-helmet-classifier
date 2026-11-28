# ml-helmet-classifier

Hard-hat detection on construction-site photos: VGG16 transfer learning on head crops from the
Hard Hat Workers dataset (CC0, via Voxel51 on Hugging Face), exported to ONNX and served as a public
demo API plus a standalone demo UI in `web/`. Rebuilt from a UT Austin PGP-AIML project (HelmNet) on
open data -- never commit course datasets or notebooks. Splits must stay grouped by photo.

## Layout
- `app/features.py` -- cropping, resizing, normalisation, upload decoding; used by training AND serving.
- `app/model.py` -- ONNX Runtime session (sha256-checked against `manifest.json`), prediction + 7x7 CAM heatmap.
- `app/api/main.py` -- `/schema`, `/samples`, `/explore`, `/predict`; `app/main.py` -- body cap, rate limit, CORS.
- `training/train.py` -- reproducible training (PyTorch 2.2, training-only); regenerates `app/model_artifacts/` and `reports/`.
- `scripts/fetch_model.py` -- downloads `model.onnx` (a GitHub Release asset named after `model_version`), checks sha256.
- `web/` -- Vite + React demo UI (GitHub Pages).

## Commands
- `uv sync` · `uv run python scripts/fetch_model.py` · `uv run python training/train.py` · `uv run fastapi dev app/main.py`
- Checks: `uv run ruff check . && uv run ruff format --check . && uv run ty check && uv run coverage run -m pytest && uv run coverage report && uv run bandit -q -r app training && uv run pip-audit --skip-editable`
- Lambda image: `docker build -f Dockerfile.lambda -t demo . && docker run -p 9000:8080 demo` then `python3 scripts/smoke_lambda.py http://localhost:9000`

## Rules
- Numbers quoted anywhere (README, portfolio, blog) come from `reports/metrics.json` only.
- Retraining changes the model: bump `MODEL_VERSION`, upload the new `model.onnx` as a release with that tag, commit artifacts + reports together; golden tests must pass.
- Public demo: no secrets in code; abuse limits are API Gateway throttling + reserved concurrency (`infra/`) + body cap + rate limit.
- Infra changes go through the `terraform-aws-deploy` skill and `infra-reviewer` before `apply`.
