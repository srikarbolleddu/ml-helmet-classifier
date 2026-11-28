"""Request/response models for the shared ml-demo-kit/v1 contract (image variant).
See https://github.com/srikarbolleddu/ml-demo-kit#api-contract."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from app.core.config import settings


class PredictionInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    image: str = Field(
        description="A JPEG or PNG as a data URL (data:image/jpeg;base64,...). The demo UI sends "
        "a 112x112 center crop; larger photos are center-cropped and resized the same way.",
        max_length=settings.MAX_IMAGE_BYTES * 4 // 3 + 64,
    )


class Explanation(BaseModel):
    kind: Literal["heatmap"]
    title: str
    value_label: str
    steps: list[dict[str, Any]]
    grid: list[list[float]] = Field(
        description="7x7 class activation map, top row first. Positive cells push toward 'no "
        "hard hat'; the logit is their mean plus a bias."
    )
    legend: dict[str, str]


class PredictionOutput(BaseModel):
    task: Literal["classification"]
    score: float = Field(description="Probability that the worker is not wearing a hard hat.")
    score_label: str
    threshold: float
    positive: bool
    positive_label: str
    positive_is_bad: bool
    outcome: str
    explanation: Explanation
    model_version: str


class Sample(BaseModel):
    title: str
    inputs: dict[str, str]
    actual: str


class ImageSpec(BaseModel):
    size: int
    max_upload_bytes: int
    accept: list[str]
    hint: str


class SchemaResponse(BaseModel):
    contract: str
    title: str
    description: str
    task: Literal["image"]
    target: str
    groups: list[dict[str, str]]
    fields: list[dict[str, Any]]
    model_version: str
    threshold: float
    image: ImageSpec
