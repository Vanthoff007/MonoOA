"""Streaming Metric Video Depth Anything: one frame in, metric depth out, with temporal memory.

Two engines from export_vda.py: "single" (first frame, no memory) and "stream" (a frame plus the
memory of 31 earlier frames). Each frame's memory stays on the GPU in a slot; before each frame
the chosen 31 slots are copied (device to device) into the stream engine's cache inputs. Which
slots: the same rule as upstream's streaming mode (video_depth_stream.py): the first two entries
of the window plus the newest 29; the window starts as 32 copies of the first frame and, from
frame 11 on, drops its second entry each frame, so it holds 42 entries.

Exposes input() / launch() / sync() / output("depth") like TrtEngine, so the pipeline can use it
in place of a single-frame depth engine.
"""
from pathlib import Path

import numpy as np
from cuda.bindings import driver as cu

from realtime.sizes import VDA_WINDOW
from realtime.trt_runtime import TrtEngine, check

_OVERLAP, _INTERP = 10, 8                                           # upstream constants
_GAP = (VDA_WINDOW - _OVERLAP) * 2 - 1 - (_OVERLAP - _INTERP)       # 41, as upstream asserts


class VdaWindow:
    """Bookkeeping only (no GPU): which memory slots feed the next frame, which can be freed."""

    def __init__(self):
        self.entries: list[int] = []     # slot id per window entry (a slot may repeat)
        self.frame = -1

    def start(self, slot: int) -> None:
        self.entries = [slot] * VDA_WINDOW
        self.frame = 0

    def inputs(self) -> list[int]:
        """Slots for the next frame's 31 cache entries, oldest first."""
        return self.entries[0:2] + self.entries[-VDA_WINDOW + 3:]

    def push(self, slot: int) -> list[int]:
        """Add the new frame's slot; returns slots no longer referenced (free to reuse)."""
        self.frame += 1
        self.entries.append(slot)
        dropped = []
        if self.frame + VDA_WINDOW > _GAP + 1:
            dropped.append(self.entries.pop(1))
        return [s for s in dropped if s not in self.entries]


class VdaStream:
    def __init__(self, single_path: Path, stream_path: Path):
        self.single = TrtEngine(single_path, copy_out=("depth",))
        self.stream = TrtEngine(stream_path, copy_out=("depth",))
        self.k = sum(1 for n in self.stream.outputs if n.startswith("hidden"))
        if self.k == 0:
            raise ValueError(f"{Path(stream_path).name}: no hidden outputs (not a streaming export)")
        self.slot_bytes = [self.stream.outputs[f"hidden{i}"][1].nbytes for i in range(self.k)]
        for i, nb in enumerate(self.slot_bytes):
            cache = self.stream.inputs[f"cache{i}"][1]
            if cache.nbytes != nb * (VDA_WINDOW - 1):
                raise ValueError(f"cache{i} holds {cache.nbytes} bytes, expected {VDA_WINDOW - 1} frames")
            if self.single.outputs[f"hidden{i}"][1].nbytes != nb:
                raise ValueError(f"hidden{i} differs between the single and stream engines")
        self.slots: dict[int, list[int]] = {}
        self.free: list[int] = []
        self.window = VdaWindow()
        self.started = False
        self.memory_mb = 0.0

    # --- same interface as TrtEngine -------------------------------------------------------
    def input(self, name: str = "input") -> np.ndarray:
        return self.stream.input(name)

    def output(self, name: str) -> np.ndarray:
        return self.stream.output(name)

    def launch(self) -> None:
        if not self.started:
            self._first_frame()
            return
        s = self.stream
        for i in range(self.k):
            dst = s.inputs[f"cache{i}"][2]
            for j, slot in enumerate(self.window.inputs()):
                check(cu.cuMemcpyDtoDAsync(dst + j * self.slot_bytes[i], self.slots[slot][i],
                                           self.slot_bytes[i], s.stream))
        check(cu.cuEventRecord(s.start, s.stream))
        host_ptr, host, dev = s.inputs["input"]
        check(cu.cuMemcpyHtoDAsync(dev, host_ptr, host.nbytes, s.stream))
        if not s.context.execute_async_v3(int(s.stream)):
            raise RuntimeError("TensorRT execute_async_v3 failed")
        host_ptr, host, dev = s.outputs["depth"]
        check(cu.cuMemcpyDtoHAsync(host_ptr, dev, host.nbytes, s.stream))
        check(cu.cuEventRecord(s.end, s.stream))
        slot = self._new_slot()
        self._save_hidden(s, slot, s.stream)
        for old in self.window.push(slot):
            self.free.append(old)

    def sync(self) -> float:
        return self.stream.sync()

    def close(self) -> None:
        for ptrs in self.slots.values():
            for p in ptrs:
                check(cu.cuMemFree(p))
        self.slots, self.free = {}, []
        self.single.close()
        self.stream.close()

    # --- internals ---------------------------------------------------------------------------
    def _first_frame(self) -> None:
        """Upstream's first step: no memory; its output memory fills the whole window."""
        np.copyto(self.single.input("input"), self.stream.input("input"))
        self.single.launch()
        self.single.sync()
        slot = self._new_slot()
        self._save_hidden(self.single, slot, self.single.stream)
        check(cu.cuStreamSynchronize(self.single.stream))
        np.copyto(self.stream.output("depth"), self.single.output("depth"))
        # time the stream engine's events around nothing, so sync() returns at once
        check(cu.cuEventRecord(self.stream.start, self.stream.stream))
        check(cu.cuEventRecord(self.stream.end, self.stream.stream))
        self.window.start(slot)
        self.started = True

    def _new_slot(self) -> int:
        if self.free:
            return self.free.pop()
        slot = len(self.slots)
        self.slots[slot] = [int(check(cu.cuMemAlloc(nb))) for nb in self.slot_bytes]
        self.memory_mb += sum(self.slot_bytes) / 2**20
        return slot

    def _save_hidden(self, engine: TrtEngine, slot: int, stream) -> None:
        for i in range(self.k):
            check(cu.cuMemcpyDtoDAsync(self.slots[slot][i], engine.outputs[f"hidden{i}"][2],
                                       self.slot_bytes[i], stream))
