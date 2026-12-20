"""Counterfactual CUDA experiment for Quadrants 1.5.0. No production dependency."""

import ctypes as ct
import os
from contextlib import contextmanager
from pathlib import Path

import quadrants as qd
import torch
from genesis.engine.state_change import untracked_launches
from quadrants.lang import impl
from quadrants.lang.stream import Stream

from eden.engine.solvers.nedo.launch import _CapturingProgram


@contextmanager
def retain():
    rt = impl.get_runtime()
    original = rt.prog
    proxy = _CapturingProgram(original)
    rt._prog = proxy
    try:
        yield proxy
    finally:
        rt._prog = original


ptr = ct.c_void_p


class Bindings:
    """Keep each packed argument list alive for the entire captured rollout.

    Only the addresses are frozen. Tensor contents can change on each step.
    Use in a single isolated process with no concurrent Quadrants calls.
    """

    def __init__(self):
        if qd.__version__ != (1, 5, 0):
            raise RuntimeError("This experiment is pinned to Quadrants 1.5.0")
        self.lib = ct.CDLL(str(Path(os.environ["QD_BOUND_LIB"]).resolve()))
        self.lib.bind_one.argtypes = [ptr, ptr, ptr, ct.c_int, ct.POINTER(ptr)]
        self.lib.replay.argtypes = [ptr, ptr]
        self.lib.release.argtypes = [ptr]
        self.lib.release.restype = None
        self.st = torch.cuda.Stream()
        self.host = torch.zeros((512, 4096), dtype=torch.uint8, pin_memory=True)
        self.device = torch.empty_like(self.host, device="cuda")
        self.ops = []
        self.cache = {}

    def bind(self, fn, args):
        key = (fn, tuple((t.data_ptr(), t.shape, t.dtype) if isinstance(t, torch.Tensor) else t for t in args))
        if key in self.cache:
            return self.cache[key]
        slot = len(self.ops)
        if slot >= len(self.device):
            raise RuntimeError("Too many unique bindings")
        driver = ct.CDLL("libcuda.so.1")
        g = ptr()
        st = ptr(self.st.cuda_stream)
        # Capture only the already compiled Quadrants call on a distinct stream.
        with retain(), untracked_launches(), torch.cuda.stream(self.st):
            if driver.cuStreamBeginCapture_v2(st, 2):
                raise RuntimeError("Cannot start binding")
            try:
                fn(*args, qd_stream=Stream(self.st.cuda_stream))
            finally:
                if driver.cuStreamEndCapture(st, ct.byref(g)):
                    raise RuntimeError("Cannot end binding")
            op = ptr()
            try:
                rc = self.lib.bind_one(g, self.device[slot].data_ptr(), self.host[slot].data_ptr(), 4096, ct.byref(op))
            finally:
                driver.cuGraphDestroy(g)
            if rc:
                raise RuntimeError(f"Unsupported CUDA launch layout ({rc})")
        self.ops.append(op)
        self.cache[key] = op
        return op

    def upload(self):
        self.device[: len(self.ops)].copy_(self.host[: len(self.ops)], non_blocking=True)

    def launch(self, op):
        rc = self.lib.replay(op, torch.cuda.current_stream().cuda_stream)
        if rc:
            raise RuntimeError(f"Bound launch failed ({rc})")

    def close(self):
        for op in self.ops:
            self.lib.release(op)
        self.ops.clear()
        self.cache.clear()
