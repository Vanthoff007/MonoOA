"""Minimal TensorRT engine runner on the CUDA driver API (cuda-bindings), no PyTorch.

Each engine gets its own CUDA stream, pinned host buffers and device buffers, so two engines
can run at the same time on the GPU.
"""
import ctypes
from pathlib import Path

import numpy as np
import tensorrt as trt
from cuda.bindings import driver as cu

_LOGGER = trt.Logger(trt.Logger.WARNING)


def check(result):
    """Unpack a cuda-bindings result tuple and raise on any CUDA error."""
    err, *rest = result if isinstance(result, tuple) else (result,)
    if err != cu.CUresult.CUDA_SUCCESS:
        _, msg = cu.cuGetErrorString(err)
        raise RuntimeError(f"CUDA error {err}: {msg.decode() if msg else ''}")
    return rest[0] if len(rest) == 1 else (tuple(rest) if rest else None)


def init_cuda(device: int = 0):
    """Make the device's primary context current. Returns the context."""
    check(cu.cuInit(0))
    dev = check(cu.cuDeviceGet(device))
    ctx = check(cu.cuDevicePrimaryCtxRetain(dev))
    check(cu.cuCtxSetCurrent(ctx))
    return ctx


def gpu_memory_used_mb() -> float:
    free, total = check(cu.cuMemGetInfo())
    return (total - free) / 2**20


def _pinned(shape, dtype) -> tuple[int, np.ndarray]:
    nbytes = int(np.prod(shape)) * np.dtype(dtype).itemsize
    ptr = check(cu.cuMemHostAlloc(nbytes, 0))
    buf = (ctypes.c_byte * nbytes).from_address(int(ptr))
    return int(ptr), np.frombuffer(buf, dtype=dtype).reshape(shape)


class TrtEngine:
    """One engine with static shapes: copy in, run, copy out, all on its own stream."""

    def __init__(self, path: Path, copy_out: tuple[str, ...] | None = None):
        """copy_out: output names copied back to the host after each launch (default: all)."""
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(f"TensorRT engine not found: {path}")
        self.runtime = trt.Runtime(_LOGGER)
        self.engine = self.runtime.deserialize_cuda_engine(path.read_bytes())
        if self.engine is None:
            raise RuntimeError(f"could not load engine {path} (built with another TensorRT version?)")
        self.context = self.engine.create_execution_context()
        self.stream = check(cu.cuStreamCreate(cu.CUstream_flags.CU_STREAM_NON_BLOCKING))
        self.start, self.end = check(cu.cuEventCreate(0)), check(cu.cuEventCreate(0))
        self.inputs, self.outputs = {}, {}
        self._host_ptrs, self._dev_ptrs = [], []
        for i in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(i)
            shape = tuple(self.engine.get_tensor_shape(name))
            if any(d < 0 for d in shape):
                raise ValueError(f"{path.name}: tensor {name} has a dynamic shape {shape}")
            dtype = np.dtype(trt.nptype(self.engine.get_tensor_dtype(name)))
            host_ptr, host = _pinned(shape, dtype)
            dev = int(check(cu.cuMemAlloc(host.nbytes)))
            self.context.set_tensor_address(name, dev)
            self._host_ptrs.append(host_ptr)
            self._dev_ptrs.append(dev)
            entry = (host_ptr, host, dev)
            if self.engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
                self.inputs[name] = entry
            else:
                self.outputs[name] = entry
        missing = set(copy_out or ()) - set(self.outputs)
        if missing:
            raise ValueError(f"{path.name}: no output named {sorted(missing)}")
        self._copy_out = [self.outputs[n] for n in (copy_out or self.outputs)]

    def input(self, name: str = "input") -> np.ndarray:
        """Pinned host array to write the next input into."""
        return self.inputs[name][1]

    def output(self, name: str) -> np.ndarray:
        """Pinned host array holding the last output (valid after sync())."""
        return self.outputs[name][1]

    def launch(self) -> None:
        """Queue copy-in, inference and copy-out on this engine's stream; returns at once."""
        check(cu.cuEventRecord(self.start, self.stream))
        for host_ptr, host, dev in self.inputs.values():
            check(cu.cuMemcpyHtoDAsync(dev, host_ptr, host.nbytes, self.stream))
        if not self.context.execute_async_v3(int(self.stream)):
            raise RuntimeError("TensorRT execute_async_v3 failed")
        for host_ptr, host, dev in self._copy_out:
            check(cu.cuMemcpyDtoHAsync(host_ptr, dev, host.nbytes, self.stream))
        check(cu.cuEventRecord(self.end, self.stream))

    def sync(self) -> float:
        """Wait for the last launch. Returns its GPU time in ms (copies + inference)."""
        check(cu.cuStreamSynchronize(self.stream))
        return float(check(cu.cuEventElapsedTime(self.start, self.end)))

    def close(self) -> None:
        for dev in self._dev_ptrs:
            check(cu.cuMemFree(dev))
        for ptr in self._host_ptrs:
            check(cu.cuMemFreeHost(ptr))
        check(cu.cuStreamDestroy(self.stream))
        self._dev_ptrs, self._host_ptrs = [], []
        self.context = self.engine = None
