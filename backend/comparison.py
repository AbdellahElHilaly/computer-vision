"""Schema shared by the comparison command and its read-only API."""

from pydantic import BaseModel


class ModelMetrics(BaseModel):
    seconds: float
    updates: int
    mean_confidence: float
    digit_counts: list[int]
    previews: list[str]


class ModelComparison(BaseModel):
    samples: int
    batch_size: int
    seed: int
    threads: int
    ddpm_steps: int
    confidence_threshold: float
    classifier_test_accuracy: float
    classifier_test_samples: int
    ddpm: ModelMetrics
    gan: ModelMetrics
