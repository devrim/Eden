# SPDX-License-Identifier: Apache-2.0
# Adapted for Eden garment inference from zhojyu/nedo 7fdfb8c. See _warp/LICENSE.
import torch

from eden.engine.solvers.nedo.garment import kernels as garment
from eden.engine.solvers.nedo.garment.compat import launch_qd


class StitchEnergy:
    def __init__(self, base, indices, ratios, stiffness, attachment_ids, attachment_stiffness):
        self.base = base
        self.indices = indices.contiguous()
        self.ratios = ratios.contiguous()
        self.stiffness = stiffness
        self.attachment_ids = attachment_ids.contiguous()
        self.attachment_stiffness = attachment_stiffness
        self.targets = None
        self.empty_values = ratios.new_empty(0)
        self.empty_vectors = ratios.new_empty((0, 3))

    def _constraints(self, candidate, values, gradient):
        if len(self.attachment_ids) and self.targets is None:
            raise ValueError("body attachment targets must be set before evaluation")
        count = max(len(self.indices), len(self.attachment_ids))
        if count:
            targets = self.empty_vectors if self.targets is None else self.targets
            launch_qd(
                garment.stitch,
                count,
                [
                    candidate,
                    self.indices,
                    self.ratios,
                    self.stiffness,
                    self.attachment_ids,
                    targets,
                    self.attachment_stiffness,
                    values,
                    gradient,
                ],
            )

    @torch.no_grad()
    def evaluate(self, candidate, *args, **kwargs):
        value, terms = self.base.evaluate(candidate, *args, **kwargs)
        values = candidate.new_zeros(2)
        self._constraints(candidate, values, self.empty_vectors)
        terms["stitch"] = values[0]
        if len(self.attachment_ids):
            terms["attachment"] = values[1]
        return value + values.sum(), terms

    @torch.no_grad()
    def gradient(self, candidate, *args, **kwargs):
        gradient = self.base.gradient(candidate, *args, **kwargs)
        self._constraints(candidate, self.empty_values, gradient)
        return gradient
