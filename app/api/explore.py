"""Turn the training reports into the ml-demo-kit/v1 `/explore` payload: generic chart specs that
the shared ExplorePanel renders. Captions pull their numbers from the reports, so they can never
disagree with the charts."""

from __future__ import annotations

from typing import Any


def build_explore(explore: dict[str, Any], metrics: dict[str, Any]) -> dict[str, Any]:
    test = metrics["test"]
    naive = metrics["always_hard_hat"]
    chosen = metrics["chosen"]
    comparison = metrics["comparison"]
    dataset = metrics["dataset"]
    sizes = metrics["recall_by_head_size"]
    scratch = comparison["Small CNN (from scratch)"]
    test_crops = dataset["splits"]["test"]

    return {
        "contract": "ml-demo-kit/v1",
        "headline": [
            {
                "label": "Workers without a hard hat caught",
                "value": test["recall"],
                "format": "percent",
                "hint": "recall on held-out photos",
            },
            {
                "label": "Alerts that are real",
                "value": test["precision"],
                "format": "percent",
                "hint": "precision at the chosen threshold",
            },
            {
                "label": "PR-AUC",
                "value": test["pr_auc"],
                "format": "number",
                "hint": f"vs {scratch['pr_auc']:.3f} for a CNN trained from scratch",
            },
            {
                "label": "Test crops",
                "value": test_crops,
                "format": "integer",
                "hint": f"from {dataset['split_photos']['test']:,} photos never seen in training",
            },
        ],
        "charts": [
            {
                "id": "accuracy-trap",
                "kind": "table",
                "title": "Why accuracy (and weighted recall) can't be trusted here",
                "caption": (
                    f"Only {dataset['no_hard_hat_share']:.0%} of heads lack a hard hat, so a "
                    f"'model' that always answers 'hard hat' scores {naive['accuracy']:.0%} "
                    "accuracy and the same weighted recall, while catching none of the workers "
                    "at risk. Weighted recall, the course notebook's metric, is mathematically "
                    "equal to accuracy. Recall on the minority class is the honest number."
                ),
                "columns": [
                    {"key": "model", "label": "Model"},
                    {"key": "accuracy", "label": "Accuracy", "format": "percent"},
                    {"key": "weighted_recall", "label": "Weighted recall", "format": "percent"},
                    {"key": "recall", "label": "No-hard-hat recall", "format": "percent"},
                ],
                "rows": [
                    {"model": "Always say 'hard hat'", **_pick(naive)},
                    {"model": chosen, **_pick(test)},
                ],
                "highlight": {"key": "model", "value": chosen},
            },
            {
                "id": "models",
                "kind": "table",
                "title": "Transfer learning vs training from scratch",
                "caption": (
                    "Each model's threshold was set on validation photos to catch at least "
                    f"{metrics['recall_target']:.0%} of workers without a hard hat; these are "
                    f"the results on {test_crops:,} test crops. With this much data, training "
                    "from scratch comes close: on validation the small CNN was even slightly "
                    f"ahead ({scratch['val_pr_auc']:.3f} vs "
                    f"{comparison[chosen]['val_pr_auc']:.3f}). The shipped model was picked "
                    "among the VGG16 variants, as planned before training, because its linear "
                    "head makes the heatmap exact."
                ),
                "columns": [
                    {"key": "model", "label": "Model"},
                    {"key": "pr_auc", "label": "PR-AUC", "format": "number"},
                    {"key": "recall", "label": "Recall", "format": "percent"},
                    {"key": "precision", "label": "Precision", "format": "percent"},
                    {"key": "threshold", "label": "Threshold", "format": "percent"},
                ],
                "rows": [{"model": name, **row} for name, row in comparison.items()],
                "highlight": {"key": "model", "value": chosen},
            },
            {
                "id": "threshold",
                "kind": "threshold",
                "title": "Choose the alert threshold",
                "caption": (
                    "Lower the threshold and more workers without a hard hat are caught, at the "
                    "cost of false alarms. A missed worker is a safety risk; a false alarm costs "
                    "a supervisor a glance. Counts are test crops."
                ),
                "positive_label": "No hard hat",
                "negative_label": "Hard hat",
                "selected": metrics["threshold"],
                "selected_label": (
                    f"chosen on validation for ≥{metrics['recall_target']:.0%} recall"
                ),
                "sweep": explore["threshold_sweep"],
            },
            {
                "id": "head-size",
                "kind": "bar",
                "title": "Recall by head size in the original photo",
                "caption": (
                    "Distant workers are a few pixels tall. "
                    + (
                        f"The model catches {sizes[0]['value']:.0%} of the smallest heads without "
                        f"a hard hat vs {sizes[-1]['value']:.0%} of the largest, so a real "
                        "deployment needs cameras close enough to resolve faces."
                        if len(sizes) > 1 and sizes[-1]["value"] - sizes[0]["value"] >= 0.05
                        else "Recall holds up across head sizes: "
                        + ", ".join(f"{s['value']:.0%} for {s['label']}" for s in sizes)
                        + "."
                    )
                ),
                "format": "percent",
                "items": [
                    {"label": f"{s['label']} ({s['n']:,})", "value": s["value"]} for s in sizes
                ],
            },
            {
                "id": "classes",
                "kind": "bar",
                "title": "Heads in the dataset",
                "caption": (
                    f"{dataset['crops']:,} labelled heads cropped from {dataset['photos']:,} "
                    "construction-site photos. Splits are by photo, so crops of one scene never "
                    "appear in both training and testing."
                ),
                "format": "integer",
                "items": explore["class_counts"],
            },
        ],
    }


def _pick(row: dict[str, Any]) -> dict[str, Any]:
    return {k: row[k] for k in ("accuracy", "weighted_recall", "recall")}
