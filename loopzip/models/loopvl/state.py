"""Per-token recurrent state of one LoopVL sequence (batch size 1).

A looped VLM carries more than one state per token. Every re-indexing must be
applied consistently to the high-level state z_H, the low-level state z_L, the
running stack state, the re-injection anchors, the 2D RoPE coordinates and the
token-type (PrefixLM) layout. ``SeqState.gather`` is the single place where
this happens.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import torch


@dataclass
class SeqState:
    z_H: torch.Tensor  # [1, S, D]
    z_L: torch.Tensor  # [1, S, D]
    token_type: torch.Tensor  # [1, S]  1 = bidirectional prefix, 0 = response
    rope_pos: torch.Tensor  # [2, 1, S] row / column RoPE coordinates
    vis: torch.Tensor  # [S] bool, visual positions
    ins: torch.Tensor  # [S] bool, instruction positions
    anchor: torch.Tensor  # [S, D] re-injection anchor (zeros at non-visual rows)
    vidx: (
        torch.Tensor
    )  # [S] long, original raster index of a visual token (-1 for text)
    h_run: torch.Tensor | None = (
        None  # [1, S, D] running hidden state inside an invocation
    )

    @property
    def length(self) -> int:
        return int(self.z_H.shape[1])

    @property
    def num_visual(self) -> int:
        return int(self.vis.sum())

    def visual_positions(self) -> torch.Tensor:
        return self.vis.nonzero(as_tuple=False).flatten()

    def instruction_positions(self) -> torch.Tensor:
        return self.ins.nonzero(as_tuple=False).flatten()

    def prefix_positions(self) -> torch.Tensor:
        return (self.token_type[0] == 1).nonzero(as_tuple=False).flatten()

    def last_prefix_position(self) -> int:
        return int(self.prefix_positions()[-1])

    def gather(self, index: torch.Tensor) -> "SeqState":
        """Select (and possibly duplicate) sequence rows; ``index`` is a 1-D long tensor."""
        index = index.to(self.z_H.device, torch.long)
        return SeqState(
            z_H=self.z_H.index_select(1, index),
            z_L=self.z_L.index_select(1, index),
            token_type=self.token_type.index_select(1, index),
            rope_pos=self.rope_pos.index_select(2, index),
            vis=self.vis.index_select(0, index),
            ins=self.ins.index_select(0, index),
            anchor=self.anchor.index_select(0, index),
            vidx=self.vidx.index_select(0, index),
            h_run=None if self.h_run is None else self.h_run.index_select(1, index),
        )

    def keep_index(self, keep_local: torch.Tensor) -> torch.Tensor:
        """Row index that keeps all non-visual rows and the visual rows ``visual_positions()[keep_local]``."""
        positions = self.visual_positions()
        keep_local = torch.unique(keep_local.to(positions.device, torch.long))  # sorted
        keep = torch.zeros(self.length, dtype=torch.bool, device=positions.device)
        keep[~self.vis] = True
        keep[positions[keep_local]] = True
        return keep.nonzero(as_tuple=False).flatten()

    def keep_visual(self, keep_local: torch.Tensor) -> "SeqState":
        return self.gather(self.keep_index(keep_local))

    def copy(self) -> "SeqState":
        return replace(self)
