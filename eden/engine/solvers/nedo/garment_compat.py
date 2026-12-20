"""Allocation-free external CUDA capture for Quadrants 1.5.0.

Explicit-stream argument allocation is illegal in conditional bodies and
ordinary replay can outlive the launch context (Quadrants #1271 and #1272).
Keep runtime internals here until the library offers prepared launches.
The regular Quadrants solver never imports or builds this adapter.
"""

import ctypes as ct
import os
import shutil
import subprocess
import sysconfig
import tempfile
from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache
from pathlib import Path
from threading import RLock

import quadrants as qd
import torch
import warp as wp
from genesis.engine.state_change import untracked_launches
from quadrants.lang import impl
from quadrants.lang.stream import Stream

from eden.engine.solvers.nedo.launch import _CapturingProgram


@contextmanager
def _retain_contexts():
    rt = impl.get_runtime()
    original = rt.prog
    proxy = _CapturingProgram(original)
    rt._prog = proxy
    try:
        yield proxy
    finally:
        rt._prog = original


ptr = ct.c_void_p


_capture = ContextVar("nedo_garment_bindings", default=None)
_lock = RLock()


@lru_cache(maxsize=1)
def _load_adapter():
    compiler = shutil.which("g++") or shutil.which("clang++")
    if not compiler:
        raise RuntimeError("Install a C++17 compiler (g++ or clang++) for warp_contacts=True.")
    includes = [
        Path(sysconfig.get_path("purelib")) / "nvidia/cu13/include",
        Path(os.environ.get("CUDA_HOME", "/usr/local/cuda")) / "include",
        Path("/usr/include"),
    ]
    header = next((p for p in includes if (p / "cuda.h").is_file()), None)
    if header is None:
        raise RuntimeError(
            "Set CUDA_HOME to a CUDA 13 toolkit or install nvidia-cuda-runtime>=13 for warp_contacts=True."
        )
    # A private, short-lived build directory avoids loading stale or shared binaries.
    with tempfile.TemporaryDirectory(prefix="eden-qd-") as tmp:
        out = Path(tmp) / "binding.so"
        cmd = [
            compiler,
            "-std=c++17",
            "-O2",
            "-shared",
            "-fPIC",
            f"-I{header}",
            str(Path(__file__).with_suffix(".cpp")),
            "-l:libcuda.so.1",
            "-o",
            str(out),
        ]
        subprocess.run(cmd, check=True)
        return ct.CDLL(str(out))


class _Bindings:
    """Keep each packed argument list alive for the entire captured rollout.

    Only the addresses are frozen. Tensor contents can change on each step.
    The owner keeps this object alive for the lifetime of the CUDA graph.
    """

    def __init__(self):
        if qd.__version__ != (1, 5, 0):
            raise RuntimeError(
                "warp_contacts=True requires Quadrants 1.5.0 for CUDA graph capture. Use warp_contacts=False for the native solver."
            )
        self.lib = _load_adapter()
        self.lib.bind_one.argtypes = [ptr, ptr, ptr, ct.c_int, ct.POINTER(ptr)]
        self.lib.replay.argtypes = [ptr, ptr]
        self.lib.release.argtypes = [ptr]
        self.lib.release.restype = None
        self.st = torch.cuda.Stream()
        self.host = torch.zeros((512, 4096), dtype=torch.uint8, pin_memory=True)
        self.device = torch.empty_like(self.host, device="cuda")
        self.references = []
        self.ops = []
        self.cache = {}

    def bind(self, fn, args):
        key = (
            fn,
            tuple((t.data_ptr(), t.shape, t.stride(), t.dtype) if isinstance(t, torch.Tensor) else t for t in args),
        )
        if key in self.cache:
            return self.cache[key]
        slot = len(self.ops)
        if slot >= len(self.device):
            raise RuntimeError(
                "NeDO garment graph exceeds the 512 argument slots. Reduce solver iterations or disable warp_contacts."
            )
        driver = ct.CDLL("libcuda.so.1")
        g = ptr()
        st = ptr(self.st.cuda_stream)
        # Capture only the already compiled Quadrants call on a distinct stream.
        with _lock, _retain_contexts(), untracked_launches(), torch.cuda.stream(self.st):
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
        self.references.append(args)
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


@contextmanager
def capture_bindings():
    """Wrap one outer graph capture. Caller owns the resulting device storage."""
    bindings = _Bindings()
    token = _capture.set(bindings)
    try:
        yield bindings
        bindings.upload()
    finally:
        _capture.reset(token)
        # CUDA has copied the parameters into the graph by this point.
        bindings.close()


def _view(arg):
    if isinstance(arg, tuple):
        return arg[0]  # (Torch tensor, Warp dtype)
    if not isinstance(arg, wp.array):
        return arg
    if arg.size:
        return wp.to_torch(arg)
    # Empty Warp arrays may have null storage. Preserve rank and dtype.
    shape = (*arg.shape, 3) if arg.dtype == wp.vec3 else arg.shape
    dtype = {wp.int32: torch.int32, wp.int64: torch.int64, wp.vec3: torch.float32, wp.float32: torch.float32}[arg.dtype]
    return torch.empty(shape, dtype=dtype, device=str(arg.device))


def launch_qd(kernel, count, inputs):
    """Launch on the current Torch stream, binding only inside a garment graph."""
    args = (count, *map(_view, inputs))
    bindings = _capture.get()
    if bindings is not None:
        bindings.launch(bindings.bind(kernel, args))
    else:
        with untracked_launches():
            kernel(*args, qd_stream=Stream(torch.cuda.current_stream().cuda_stream))
