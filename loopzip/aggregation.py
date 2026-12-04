"""Build the encoder-side candidate pool used by LoopZip."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass
class VisualContext:
    features: torch.Tensor  # [N, Cv] vision-encoder output (before the projector)
    emb: torch.Tensor  # [N, D] projected visual embeddings
    grid_h: int
    grid_w: int
    text_emb: torch.Tensor  # [T, D] instruction token embeddings (unscaled)
    projector: torch.nn.Module
    enc_attn: torch.Tensor | None = (
        None  # [N] attention received in the last encoder layer
    )
    generator: torch.Generator | None = None

    @property
    def n(self) -> int:
        return int(self.emb.shape[0])

    def full(self) -> "VisualSet":
        return VisualSet(
            emb=self.emb, vidx=torch.arange(self.n, device=self.emb.device)
        )


@dataclass
class VisualSet:
    emb: torch.Tensor  # [N', D] embeddings entering the backbone (raster order)
    vidx: torch.Tensor  # [N'] original raster index of every token / representative
    assign: torch.Tensor | None = None  # [N] original token -> representative / cell
    pos: torch.Tensor | None = (
        None  # [N', 2] (row, col) grid coordinates; default from vidx
    )


def _cos_matrix(x: torch.Tensor, y: torch.Tensor | None = None) -> torch.Tensor:
    x = F.normalize(x.float(), dim=-1)
    y = x if y is None else F.normalize(y.float(), dim=-1)
    return x @ y.T


def _sorted(idx: torch.Tensor) -> torch.Tensor:
    return torch.unique(idx.long())


def _merge_into(
    features: torch.Tensor,
    keep: torch.Tensor,
    others: torch.Tensor,
    targets: torch.Tensor,
) -> torch.Tensor:
    """Average every ``others[i]`` into ``targets[i]`` (indices into ``keep``); returns merged features."""
    merged = features[keep].float().clone()
    counts = torch.ones(keep.numel(), device=features.device)
    if others.numel():
        merged.index_add_(0, targets, features[others].float())
        counts.index_add_(
            0, targets, torch.ones(others.numel(), device=features.device)
        )
    return merged / counts[:, None]


def aggregate(ctx: VisualContext, k: int, dominant_fraction: float) -> VisualSet:
    """Keep dominant features and merge the rest in encoder-feature space."""
    if k == ctx.n:
        return ctx.full()
    if ctx.enc_attn is None or not 1 <= k < ctx.n:
        raise ValueError("Candidate pool requires valid encoder attention and budget")
    k_dom = min(k, max(1, int(round(k * dominant_fraction))))
    k_ctx = k - k_dom
    dominant = ctx.enc_attn.topk(k_dom).indices
    rest_mask = torch.ones(ctx.n, dtype=torch.bool, device=ctx.emb.device)
    rest_mask[dominant] = False
    rest = rest_mask.nonzero().flatten()
    if k_ctx <= 0 or rest.numel() == 0:
        keep = _sorted(dominant)
        return VisualSet(ctx.emb[keep], keep)
    step = max(1, rest.numel() // k_ctx)
    targets_local = torch.arange(0, rest.numel(), step, device=rest.device)[:k_ctx]
    targets = rest[targets_local]
    others_mask = torch.ones(rest.numel(), dtype=torch.bool, device=rest.device)
    others_mask[targets_local] = False
    others = rest[others_mask]
    assign = _cos_matrix(ctx.features[others], ctx.features[targets]).argmax(dim=-1)
    merged = _merge_into(ctx.features, targets, others, assign)
    ctx_emb = ctx.projector(merged.to(ctx.features.dtype))
    vidx = torch.cat([dominant, targets])
    emb = torch.cat([ctx.emb[dominant], ctx_emb.to(ctx.emb.dtype)])
    order = vidx.argsort()
    return VisualSet(emb[order], vidx[order])
