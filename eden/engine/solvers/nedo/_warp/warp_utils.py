# SPDX-License-Identifier: Apache-2.0
# Adapted for Eden garment inference from zhojyu/nedo 7fdfb8c. See _warp/LICENSE.
from functools import lru_cache

import torch
import warp as wp


@lru_cache(maxsize=32)
def stream_from_torch(stream):
    return wp.stream_from_torch(stream)


@lru_cache(maxsize=16)
def device_from_torch(device):
    return wp.device_from_torch(device)


def warp_stream(device):
    if device.type != "cuda":
        return None
    return stream_from_torch(torch.cuda.current_stream(device))


def from_torch(tensor, *, dtype=None):
    return wp.from_torch(tensor, dtype=dtype, requires_grad=False)
