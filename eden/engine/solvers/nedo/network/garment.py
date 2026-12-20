# SPDX-License-Identifier: Apache-2.0
# Adapted for Eden garment inference from zhojyu/nedo 7fdfb8c. See _warp/LICENSE.
import math
from dataclasses import dataclass

import torch
from torch import nn


@dataclass
class History:
    last_gradient: torch.Tensor
    last_update: torch.Tensor
    log_scale: torch.Tensor

    @classmethod
    def zeros(cls, like: torch.Tensor, initial_scale: float = 1e-4) -> "History":
        return cls(
            torch.zeros_like(like),
            torch.zeros_like(like),
            like.new_full((*like.shape[:-2], 1, 3), math.log(initial_scale)),
        )

    def detach(self) -> "History":
        return History(self.last_gradient.detach(), self.last_update.detach(), self.log_scale.detach())

    def clone(self) -> "History":
        return History(self.last_gradient.clone(), self.last_update.clone(), self.log_scale.clone())


@dataclass(frozen=True)
class MeshGraph:
    neighbors: torch.Tensor
    row_ptr: torch.Tensor

    @classmethod
    def build(cls, edges: torch.Tensor, vertices: int) -> "MeshGraph":
        """CSR neighbors from undirected (E, 2) mesh edges, including one self-loop per vertex."""
        loops = torch.arange(vertices, device=edges.device).expand(2, -1)
        sources, destinations = torch.cat((edges.T, edges.T.flip(0), loops), dim=1)
        neighbors = sources[destinations.argsort(stable=True)]
        counts = torch.bincount(destinations, minlength=vertices)
        row_ptr = torch.cat((counts.new_zeros(1), counts.cumsum(0)))
        return cls(neighbors, row_ptr)


class MeanGraphBlock(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.norm1 = nn.LayerNorm(width)
        self.projection = nn.Linear(width, width)
        self.norm2 = nn.LayerNorm(width)
        self.mlp = nn.Sequential(nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width))


class LearnedOptimizer(nn.Module):
    """Graph neural optimizer predicting per-vertex updates and adaptive log step scales."""

    def __init__(self, width: int = 96, depth: int = 1, initial_scale: float = 1e-4):
        super().__init__()
        self.width = width
        self.depth = depth
        self.initial_scale = initial_scale
        self.input_encoder = nn.Sequential(nn.Linear(9, width), nn.SiLU(), nn.Linear(width, width))
        self.blocks = nn.ModuleList(MeanGraphBlock(width) for _ in range(depth))
        self.output_norm = nn.LayerNorm(width)
        self.direction_head = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 3))
        self.scale_head = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 3))
        nn.init.zeros_(self.direction_head[-1].weight)
        nn.init.zeros_(self.direction_head[-1].bias)
        nn.init.zeros_(self.scale_head[-1].weight)
        nn.init.constant_(self.scale_head[-1].bias, math.log(3.0))

    def initial_history(self, positions):
        return History.zeros(positions, self.initial_scale)
