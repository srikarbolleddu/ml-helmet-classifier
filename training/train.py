"""Reproducible training for the hard-hat classifier.

    uv run python training/train.py

1. Download the pinned revision of the Hard Hat Workers dataset (CC0) from Hugging Face.
2. Crop every labelled head ("no hard hat") and helmet ("hard hat") with app/features.py.
3. Split by *photo*, so crops of the same scene never sit on both sides of the split.
4. Compare a small CNN trained from scratch with VGG16 transfer learning (with and without
   augmentation), choosing on validation only.
5. Pick the decision threshold on validation: the highest one that still catches 90% of workers
   without a hard hat.
6. Export the chosen model to ONNX (one file, no PyTorch needed at serving time) with a class
   activation map output, and write reports/ + app/model_artifacts/.
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.preprocessing import StandardScaler
from torch import nn
from torchvision.models import VGG16_Weights, vgg16

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.features import (  # noqa: E402
    IMAGE_SIZE,
    LABELS,
    MIN_BOX_PX,
    Box,
    crop_head,
    to_array,
)

DATASET = "Voxel51/hard-hat-detection"
REVISION = "d11e7d6b69ba1a22422db3230c0415d39a699d7c"
SAMPLES_SHA256 = "da9777e7dfede3906cd51a81b6520bc284e05335c39d5e2e82f7223f3be624e3"
DATA = ROOT / ".data"
RAW = DATA / "hard-hat-detection"
REPORTS = ROOT / "reports"
ARTIFACTS = ROOT / "app" / "model_artifacts"
SEED = 42
RECALL_TARGET = 0.90
MODEL_VERSION = "helmet-vgg16-cam-v1"


def log(msg: str) -> None:
    print(msg, flush=True)


# ---------------------------------------------------------------------------------------- data
def download() -> Path:
    from huggingface_hub import snapshot_download

    snapshot_download(
        DATASET,
        repo_type="dataset",
        revision=REVISION,
        local_dir=RAW,
        allow_patterns=["data/*", "samples.json", "README.md"],
        max_workers=8,
    )
    return RAW


def verify(raw: Path) -> list[dict]:
    digest = hashlib.sha256((raw / "samples.json").read_bytes()).hexdigest()
    if digest != SAMPLES_SHA256:
        raise SystemExit(f"samples.json checksum mismatch: {digest}")
    samples = json.loads((raw / "samples.json").read_text())["samples"]
    missing = [s["filepath"] for s in samples if not (raw / s["filepath"]).exists()]
    if missing:
        raise SystemExit(f"{len(missing)} images missing, e.g. {missing[:3]}")
    return samples


def build_crops(raw: Path, samples: list[dict]) -> dict[str, np.ndarray]:
    cache = DATA / "crops.npz"
    if cache.exists():
        return dict(np.load(cache))
    images, labels, photo, box_px = [], [], [], []
    for index, sample in enumerate(samples):
        with Image.open(raw / sample["filepath"]) as img:
            img.load()
            for det in sample["ground_truth"]["detections"]:
                if det["label"] not in ("helmet", "head"):
                    continue
                box = Box(*det["bounding_box"])
                side = max(box.w * img.width, box.h * img.height)
                if side < MIN_BOX_PX:
                    continue
                images.append(np.asarray(crop_head(img, box), dtype=np.uint8))
                labels.append(1 if det["label"] == "head" else 0)
                photo.append(index)
                box_px.append(side)
    crops = {
        "images": np.stack(images),
        "labels": np.array(labels, dtype=np.int64),
        "photo": np.array(photo, dtype=np.int64),
        "box_px": np.array(box_px, dtype=np.float32),
    }
    np.savez(cache, **crops)
    return crops


def split_by_photo(photo: np.ndarray) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(SEED)
    ids = rng.permutation(np.unique(photo))
    n = len(ids)
    parts = {"train": ids[: int(0.7 * n)], "val": ids[int(0.7 * n) : int(0.85 * n)]}
    parts["test"] = ids[int(0.85 * n) :]
    return {name: np.isin(photo, members) for name, members in parts.items()}


# ------------------------------------------------------------------------------------ features
def to_batch(images: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(np.stack([to_array(Image.fromarray(im)) for im in images]))


def augment(images: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """A mirrored copy with jittered brightness and contrast, like phone photos on a site."""
    out = images[:, :, ::-1, :].astype(np.float32)
    brightness = rng.uniform(0.7, 1.3, size=(len(out), 1, 1, 1))
    contrast = rng.uniform(0.7, 1.3, size=(len(out), 1, 1, 1))
    mean = out.mean(axis=(1, 2, 3), keepdims=True)
    out = (out - mean) * contrast + mean * brightness
    return np.clip(out, 0, 255).astype(np.uint8)


class Backbone(nn.Module):
    """VGG16's convolutional layers without the last max-pool: 512 maps of 7x7 at 112px input."""

    def __init__(self) -> None:
        super().__init__()
        self.features = vgg16(weights=VGG16_Weights.IMAGENET1K_V1).features[:-1].eval()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.features(x)


@torch.no_grad()
def extract(backbone: Backbone, images: np.ndarray, name: str) -> np.ndarray:
    cache = DATA / f"features_{name}.npy"
    if cache.exists():
        return np.load(cache)
    out, start = [], time.time()
    for i in range(0, len(images), 64):
        maps = backbone(to_batch(images[i : i + 64]))
        out.append(maps.mean(dim=(2, 3)).numpy())
        if i % 3200 == 0:
            log(f"    {name}: {i:,}/{len(images):,} ({time.time() - start:.0f}s)")
    feats = np.concatenate(out)
    np.save(cache, feats)
    return feats


# ------------------------------------------------------------------------------------- scratch
class SmallCNN(nn.Module):
    """A from-scratch baseline in the spirit of the course notebook's first model."""

    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(128, 128, 3, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(128, 1),
        )  # fmt: skip

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(1)


def train_scratch(train_x: np.ndarray, train_y: np.ndarray, val_x: np.ndarray, val_y: np.ndarray):
    cache = DATA / "scratch_cnn.pt"
    if cache.exists():  # deterministic (seeded), so a cached run is the same model
        saved = torch.load(cache, weights_only=True)  # tensors and plain data only
        model = SmallCNN()
        model.load_state_dict(saved["state"])
        return model.eval(), saved["history"]
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    model = SmallCNN()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.BCEWithLogitsLoss()
    val_batch = to_batch(val_x)
    best, best_state, history = -1.0, None, []
    for epoch in range(8):
        model.train()
        order = rng.permutation(len(train_x))
        for i in range(0, len(order), 128):
            idx = order[i : i + 128]
            imgs = train_x[idx]
            flip = rng.random(len(imgs)) < 0.5
            imgs = np.where(flip[:, None, None, None], imgs[:, :, ::-1, :], imgs)
            opt.zero_grad()
            loss = loss_fn(model(to_batch(imgs)), torch.from_numpy(train_y[idx]).float())
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            p = torch.sigmoid(
                torch.cat([model(val_batch[j : j + 256]) for j in range(0, len(val_batch), 256)])
            ).numpy()
        ap = average_precision_score(val_y, p)
        history.append({"epoch": epoch + 1, "val_pr_auc": round(float(ap), 4)})
        log(f"    scratch epoch {epoch + 1}: val PR-AUC {ap:.4f}")
        if ap > best:
            best, best_state = ap, {k: v.clone() for k, v in model.state_dict().items()}
    if best_state is None:
        raise RuntimeError("no epoch improved on the starting score")
    model.load_state_dict(best_state)
    model.eval()
    torch.save({"state": best_state, "history": history}, cache)
    return model, history


@torch.no_grad()
def scratch_proba(model: SmallCNN, images: np.ndarray) -> np.ndarray:
    return np.concatenate(
        [
            torch.sigmoid(model(to_batch(images[i : i + 256]))).numpy()
            for i in range(0, len(images), 256)
        ]
    )


# ----------------------------------------------------------------------------------- evaluate
def metrics_at(y: np.ndarray, p: np.ndarray, threshold: float) -> dict[str, float]:
    pred = (p >= threshold).astype(int)
    return {
        "accuracy": accuracy_score(y, pred),
        "recall": recall_score(y, pred, zero_division=0),
        "precision": precision_score(y, pred, zero_division=0),
        "f1": f1_score(y, pred, zero_division=0),
        # The course notebook's metric: recall averaged over both classes, weighted by their size.
        "weighted_recall": recall_score(y, pred, average="weighted", zero_division=0),
        "pr_auc": average_precision_score(y, p),
        "roc_auc": roc_auc_score(y, p),
    }


def threshold_for_recall(y: np.ndarray, p: np.ndarray, target: float) -> float:
    """Highest threshold (to 0.01) that still flags `target` of the positives."""
    for t in np.round(np.arange(0.99, 0.0, -0.01), 2):
        if recall_score(y, p >= t) >= target:
            return float(t)
    return 0.01


def sweep(y: np.ndarray, p: np.ndarray) -> list[dict[str, float]]:
    out = []
    for t in np.round(np.arange(0.02, 1.0, 0.02), 2):
        pred = p >= t
        out.append({
            "threshold": float(t),
            "tn": int(((~pred) & (y == 0)).sum()),
            "fp": int((pred & (y == 0)).sum()),
            "fn": int(((~pred) & (y == 1)).sum()),
            "tp": int((pred & (y == 1)).sum()),
        })  # fmt: skip
    return out


def rounded(d: dict[str, float], n: int = 4) -> dict[str, float]:
    return {k: round(float(v), n) for k, v in d.items()}


# ------------------------------------------------------------------------------------- export
class CamModel(nn.Module):
    """Backbone + linear head on average-pooled maps, rewritten so it also returns the class
    activation map: the head applied at each of the 7x7 positions. The logit is exactly the mean
    of that map plus the bias, so the heatmap *is* the model's reasoning, not an approximation."""

    def __init__(self, backbone: Backbone, weight: np.ndarray, bias: float) -> None:
        super().__init__()
        self.backbone = backbone
        self.register_buffer("w", torch.from_numpy(weight.astype(np.float32)))
        self.register_buffer("b", torch.tensor(bias, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        maps = self.backbone(x)
        cam = torch.einsum("nkhw,k->nhw", maps, self.w)
        return cam.mean(dim=(1, 2)) + self.b, cam


def fold_scaler(clf: LogisticRegression, scaler: StandardScaler) -> tuple[np.ndarray, float]:
    """Logistic regression on standardised features == one linear layer on raw features."""
    w = clf.coef_[0] / scaler.scale_
    b = float(clf.intercept_[0] - np.sum(clf.coef_[0] * scaler.mean_ / scaler.scale_))
    return w, b


def export_onnx(model: CamModel, path: Path) -> None:
    dummy = torch.zeros(1, 3, IMAGE_SIZE, IMAGE_SIZE)
    torch.onnx.export(
        model,
        dummy,
        str(path),
        input_names=["image"],
        output_names=["logit", "cam"],
        dynamic_axes={"image": {0: "n"}, "logit": {0: "n"}, "cam": {0: "n"}},
        opset_version=17,
    )


def data_url(image: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(image).save(buf, format="JPEG", quality=90)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def golden_cases(session, demo_samples: list[dict]) -> list[dict]:
    """Expected probabilities for the demo samples, computed exactly as the API will: decode the
    JPEG data URL, preprocess with app/features.py, run the exported ONNX model."""
    from app.features import preprocess_upload

    cases = []
    for s in demo_samples:
        _, array = preprocess_upload(s["inputs"]["image"], 1_000_000)
        logit, _ = session.run(None, {"image": array[None, ...]})
        prob = 1 / (1 + np.exp(-logit[0]))
        cases.append({"image": s["inputs"]["image"], "probability": round(float(prob), 5)})
    return cases


# ---------------------------------------------------------------------------------------- main
def main() -> None:  # noqa: PLR0915 - one linear, readable pipeline
    torch.set_num_threads(max(1, torch.get_num_threads()))
    raw = download()
    samples = verify(raw)
    crops = build_crops(raw, samples)
    images, y, photo = crops["images"], crops["labels"], crops["photo"]
    split = split_by_photo(photo)
    log(
        f"crops: {len(y):,} from {len(samples):,} photos "
        f"({y.mean():.1%} no hard hat); " + ", ".join(f"{k}={m.sum():,}" for k, m in split.items())
    )
    tr, va, te = split["train"], split["val"], split["test"]

    log("small CNN from scratch")
    scratch, scratch_history = train_scratch(images[tr], y[tr], images[va], y[va])
    p_val = {"Small CNN (from scratch)": scratch_proba(scratch, images[va])}
    p_test = {"Small CNN (from scratch)": scratch_proba(scratch, images[te])}

    log("VGG16 features")
    backbone = Backbone()
    f_tr = extract(backbone, images[tr], "train")
    f_va = extract(backbone, images[va], "val")
    f_te = extract(backbone, images[te], "test")
    f_aug = extract(backbone, augment(images[tr], np.random.default_rng(SEED)), "train_aug")

    heads: dict[str, tuple[LogisticRegression, StandardScaler]] = {}
    for name, (fx, fy) in {
        "VGG16 transfer": (f_tr, y[tr]),
        "VGG16 transfer + augmentation": (np.vstack([f_tr, f_aug]), np.concatenate([y[tr], y[tr]])),
    }.items():
        best = None
        for c in (0.01, 0.1, 1.0):
            scaler = StandardScaler().fit(fx)
            clf = LogisticRegression(C=c, max_iter=3000).fit(scaler.transform(fx), fy)
            ap = average_precision_score(y[va], clf.predict_proba(scaler.transform(f_va))[:, 1])
            log(f"    {name} C={c}: val PR-AUC {ap:.4f}")
            if best is None or ap > best[0]:
                best = (ap, c, clf, scaler)
        _, c, clf, scaler = best
        heads[name] = (clf, scaler)
        p_val[name] = clf.predict_proba(scaler.transform(f_va))[:, 1]
        p_test[name] = clf.predict_proba(scaler.transform(f_te))[:, 1]

    val_ap = {name: average_precision_score(y[va], p) for name, p in p_val.items()}
    chosen = max(heads, key=lambda n: val_ap[n])  # only CAM-capable heads can ship
    threshold = threshold_for_recall(y[va], p_val[chosen], RECALL_TARGET)
    log(f"chosen: {chosen} (val PR-AUC {val_ap[chosen]:.4f}), threshold {threshold}")

    comparison = {}
    for name, p in p_test.items():
        t = threshold_for_recall(y[va], p_val[name], RECALL_TARGET)
        comparison[name] = {
            "val_pr_auc": round(float(val_ap[name]), 4),
            "threshold": t,
            **rounded(metrics_at(y[te], p, t)),
        }
    test = rounded(metrics_at(y[te], p_test[chosen], threshold))
    at_half = rounded(metrics_at(y[te], p_test[chosen], 0.5))
    always_helmet = rounded(
        {
            "accuracy": accuracy_score(y[te], np.zeros_like(y[te])),
            "weighted_recall": recall_score(y[te], np.zeros_like(y[te]), average="weighted"),
            "recall": 0.0,
        }
    )

    # By head size: small, distant heads are where a safety camera would struggle most.
    box_px = crops["box_px"][te]
    pred = p_test[chosen] >= threshold
    size_bins = [(12, 24, "12–24 px"), (24, 48, "24–48 px"), (48, 10_000, "48+ px")]
    by_size = []
    for lo, hi, label in size_bins:
        m = (box_px >= lo) & (box_px < hi) & (y[te] == 1)
        if m.sum():
            by_size.append(
                {"label": label, "value": round(float(pred[m].mean()), 4), "n": int(m.sum())}
            )

    # ---- export the chosen model and check ONNX matches PyTorch
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)
    clf, scaler = heads[chosen]
    weight, bias = fold_scaler(clf, scaler)
    cam_model = CamModel(backbone, weight, bias).eval()
    onnx_path = DATA / "model.onnx"
    export_onnx(cam_model, onnx_path)

    import onnxruntime as ort

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    check = to_batch(images[te][:32])
    logit_onnx, cam_onnx = session.run(None, {"image": check.numpy()})
    p_onnx = 1 / (1 + np.exp(-logit_onnx))
    diff = float(np.abs(p_onnx - p_test[chosen][:32]).max())
    log(f"ONNX vs sklearn head max |Δp| = {diff:.2e}")
    if diff > 1e-3:
        raise SystemExit("exported model disagrees with the trained one")

    # ---- demo samples: confident and borderline examples from both classes, plus honest misses
    pt, yt, imt = p_test[chosen], y[te], images[te]
    big = crops["box_px"][te] >= 32  # readable thumbnails
    picks: list[tuple[int, str]] = []

    def pick(mask: np.ndarray, order: np.ndarray, title: str, k: int = 1) -> None:
        for i in order:
            if mask[i] and big[i] and all(i != j for j, _ in picks):
                picks.append((int(i), title))
                k -= 1
                if k == 0:
                    return

    rng = np.random.default_rng(SEED)
    shuffled = rng.permutation(len(yt))
    pick((yt == 0) & (pt < 0.05), shuffled, "Hard hat", 3)
    pick((yt == 1) & (pt > 0.9), shuffled, "No hard hat", 3)
    pick((yt == 1) & (pt < threshold), np.argsort(pt), "Missed: no hard hat")
    pick((yt == 0) & (pt >= threshold), np.argsort(-pt), "False alarm: hard hat")
    # Human-written descriptions (written by looking at each crop), keyed by image hash so a
    # retrain that picks different crops falls back to generic titles instead of wrong ones.
    titles_path = ROOT / "training" / "sample_titles.json"
    described = json.loads(titles_path.read_text()) if titles_path.exists() else {}

    def describe(url: str, fallback: str) -> str:
        return described.get(hashlib.sha256(url.encode()).hexdigest()[:16], fallback)

    demo_samples = [
        {
            "title": describe(data_url(imt[i]), f"{title} · example {n + 1}"),
            "inputs": {"image": data_url(imt[i])},
            "actual": LABELS[int(yt[i])],
            "_probability": round(float(pt[i]), 4),
        }
        for n, (i, title) in enumerate(picks)
    ]

    onnx_bytes = onnx_path.read_bytes()
    manifest = {
        "model_version": MODEL_VERSION,
        "onnx_sha256": hashlib.sha256(onnx_bytes).hexdigest(),
        "onnx_bytes": len(onnx_bytes),
        "threshold": threshold,
        "image_size": IMAGE_SIZE,
        "labels": list(LABELS),
        "chosen": chosen,
    }
    metrics = {
        "model_version": MODEL_VERSION,
        "dataset": {
            "name": "Hard Hat Workers (Voxel51/hard-hat-detection)",
            "revision": REVISION,
            "license": "CC0 1.0",
            "photos": len(samples),
            "crops": int(len(y)),
            "no_hard_hat_share": round(float(y.mean()), 4),
            "splits": {k: int(m.sum()) for k, m in split.items()},
            "split_photos": {k: int(len(np.unique(photo[m]))) for k, m in split.items()},
        },
        "chosen": chosen,
        "threshold": threshold,
        "recall_target": RECALL_TARGET,
        "test": test,
        "test_at_0_5": at_half,
        "always_hard_hat": always_helmet,
        "comparison": comparison,
        "recall_by_head_size": by_size,
        "scratch_history": scratch_history,
        "onnx_max_abs_diff": diff,
    }
    explore = {
        "threshold_sweep": sweep(yt, pt),
        "class_counts": [
            {"label": LABELS[0], "value": int((y == 0).sum())},
            {"label": LABELS[1], "value": int((y == 1).sum())},
        ],
    }
    for s in demo_samples:
        del s["_probability"]
    golden = golden_cases(session, demo_samples)

    def write(path: Path, obj: object) -> None:
        path.write_text(json.dumps(obj, indent=2) + "\n")

    write(REPORTS / "metrics.json", metrics)
    write(REPORTS / "explore.json", explore)
    write(REPORTS / "golden.json", golden)
    write(ARTIFACTS / "metrics.json", metrics)
    write(ARTIFACTS / "explore.json", explore)
    write(ARTIFACTS / "samples.json", demo_samples)
    write(ARTIFACTS / "manifest.json", manifest)
    (ARTIFACTS / "model.onnx").write_bytes(onnx_bytes)
    log(json.dumps({"test": test, "comparison": comparison}, indent=2))


if __name__ == "__main__":
    main()
