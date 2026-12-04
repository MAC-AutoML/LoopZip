"""Compression settings and average visual-query accounting."""

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class LoopZipConfig:
    pruning_ratio: float = 0.875
    dominant_fraction: float = 0.85
    max_queries: int = 8
    ridge: float = 1e-4

    def __post_init__(self):
        if not 0 <= self.pruning_ratio < 1:
            raise ValueError("pruning_ratio must be in [0, 1)")
        if not 0 <= self.dominant_fraction <= 1:
            raise ValueError("dominant_fraction must be in [0, 1]")
        if type(self.max_queries) is not int or self.max_queries < 1:
            raise ValueError("max_queries must be a positive integer")
        if not math.isfinite(self.ridge) or self.ridge <= 0:
            raise ValueError("ridge must be finite and positive")

    @property
    def retention(self) -> float:
        return 1 - self.pruning_ratio


def schedule(
    n: int, retention: float, calls: int, before_compaction: int
) -> tuple[int, int, int]:
    """Return the rounded target, candidate count and final visual-token count."""
    if n < 1 or not 0 < retention <= 1 or not 0 < before_compaction < calls:
        raise ValueError("Invalid visual budget or execution schedule")
    target = max(1, min(n, math.floor(n * retention + 0.5)))
    extra = min(16, max(1, target // 16), n - target)
    candidates = target + extra
    kept = (calls * target - before_compaction * candidates) // (
        calls - before_compaction
    )
    if extra and 1 <= kept < candidates:
        return target, candidates, kept
    return target, target, target
