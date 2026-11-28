# Hard-Hat Classifier

Is this construction worker wearing a hard hat? A **VGG16 transfer-learning** model trained on
24,494 labelled heads from 5,000 real site photos, exported to **ONNX** and served as a **live demo
API** with an interactive UI. Pick a real example or upload a photo, and see the answer plus a
heatmap of the parts of the image that drove it.

- **Live demo:** [srikarbolleddu.github.io/ml-helmet-classifier](https://srikarbolleddu.github.io/ml-helmet-classifier/)
  (standalone, from `web/`), also embedded in the
  [case study on srikarbolleddu.com](https://srikarbolleddu.com/projects/image-classification)
- **Stack:** PyTorch (training only) · ONNX Runtime · FastAPI · AWS Lambda (container) · API
  Gateway · React (Vite)

> Project from the UT Austin Post-Graduate Program in AI & Machine Learning (HelmNet), rebuilt from
> scratch on an openly licensed dataset. The course's notebooks and data are not used or included.

## Results (held-out photos: 3,647 heads from 750 photos never seen in training)

| Model | PR-AUC | Workers without a hard hat caught (recall) | Alerts that are real (precision) |
|---|---|---|---|
| **VGG16 transfer + augmentation** | **0.932** | **90.5%** | **79.3%** |
| VGG16 transfer | 0.930 | 91.0% | 77.9% |
| Small CNN trained from scratch | 0.927 | 86.9% | 81.7% |
| Always answer "hard hat" | – | 0% | – |

Each model's threshold was set on validation photos to catch at least 90% of workers without a hard
hat (the shipped model's threshold is 31%). All numbers come from
[`reports/metrics.json`](reports/metrics.json), which `training/train.py` writes.

**The honest headline:** with 17,000 training crops, transfer learning and a small CNN trained from
scratch are about even. On validation the small CNN was in fact slightly ahead (PR-AUC 0.952 vs
0.951); on the test photos VGG16 is slightly ahead (0.932 vs 0.927). Pretrained features matter
most when data is scarce: the course version had 631 images. The VGG16 model ships because the
plan, fixed before training, was to choose among the VGG16 variants (with the small CNN as the
baseline to beat), and its linear head makes the heatmap exact (below).

### Why accuracy is the wrong number here

Only 23% of heads lack a hard hat, so a "model" that always answers "hard hat" scores **78%
accuracy** while catching nobody at risk. The course notebook reported recall with
`average="weighted"`, which weights each class by its size and is mathematically **equal to
accuracy**: 92.8% for this model too. The number that matters is recall on the minority class:
**90.5%** of workers without a hard hat are flagged.

### The threshold is a safety decision

At the default 50% threshold the model catches 82% of workers without a hard hat with 88%
precision. Lowering it to 31% catches 90.5% at 79% precision. A missed worker is a safety risk;
a false alarm costs a supervisor a glance. The demo's Explore panel lets you move the threshold
and watch the confusion matrix change.

### Where it looked

VGG16's convolutional layers produce a 7x7 grid of features; the classifier is a single linear
layer on their average. Applying that layer to each grid cell gives a **class activation map**
whose average *is* the model's score (plus a bias), so the heatmap shows exactly where the
evidence came from, in one forward pass, with no gradients needed at serving time.

## Data preparation

`app/features.py` is shared by training and the live API:

- Each labelled `head` (no hard hat) or `helmet` box is cropped as a square with 25% extra margin,
  then resized to 112x112. Boxes under 12 pixels are skipped.
- Images are normalised with ImageNet statistics, as VGG16 expects.
- **Splits are by photo** (70/15/15), so crops of the same scene never appear in both training
  and testing.
- Uploads are center-cropped to a square and resized the same way, in the browser and again on the
  server.

## Using the API

| Endpoint | Purpose |
|---|---|
| `GET /api/v1/schema` | Input spec: square image, size, accepted types |
| `GET /api/v1/samples` | Eight held-out heads, including a miss and a false alarm |
| `GET /api/v1/explore` | Chart specs: the accuracy trap, model comparison, threshold, head size |
| `POST /api/v1/predict` | `{image: "data:image/jpeg;base64,..."}` → probability, verdict, 7x7 heatmap |
| `GET /api/v1/docs` | Interactive OpenAPI docs |

## Run locally

```bash
uv sync
uv run python scripts/fetch_model.py    # the trained model (release asset, sha256-checked)
uv run fastapi dev app/main.py          # API on http://localhost:8000/api/v1/docs
uv run python training/train.py         # optional: retrain (~1.3 GB download, ~1 h on a laptop CPU)
```

Training uses PyTorch 2.2 (the last release with Intel-Mac builds) in a separate `train`
dependency group that never ships in the Lambda image or runs in CI.

Demo page: `cd web && pnpm install && VITE_DEMO_API_URL=http://localhost:8000/api/v1 pnpm dev`
(without the variable it uses recorded responses in `web/src/fixture.json`; refresh them with
`uv run python scripts/export_web_fixture.py`, which a test enforces).

## Security and abuse limits (public demo)

- No secrets, and nothing visitors upload is stored. Images are resized in the browser first, so
  only a ~5 KB JPEG is sent.
- Uploads are validated before decoding: data-URL format, JPEG/PNG only, byte limit, and image
  dimensions read from the header (decompression bombs are refused).
- The model file is checked against the sha256 in `manifest.json` before it is loaded.
- Throttling: an API Gateway stage limit, reserved concurrency of 3, and a per-client rate limit.
- Deploys use GitHub OIDC (no stored AWS keys). The deploy role trusts only this repo's
  approval-gated `production` environment.

## Data and licences

- **Dataset:** Hard Hat Workers (Northeastern University China), as published by Voxel51 on
  Hugging Face ([Voxel51/hard-hat-detection](https://huggingface.co/datasets/Voxel51/hard-hat-detection)),
  CC0 1.0. Downloaded at training time at a pinned revision, not redistributed.
- **Pretrained weights:** torchvision's VGG16 ImageNet weights.
- **Code:** see [LICENSE](LICENSE).
