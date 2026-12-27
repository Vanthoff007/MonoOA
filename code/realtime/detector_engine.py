"""One detector behind one interface: prepare a frame, run the engine, turn its output into boxes."""
from pathlib import Path

import numpy as np

from realtime.post import Box, rfdetr_decode, yolox_decode, yolox_grids
from realtime.prep import rfdetr_input, yolox_input
from realtime.sizes import DETECTORS, RFDETR_DETECTORS, detector_size, onnx_name


class DetectorEngine:
    def __init__(self, name: str, engine):
        if name not in DETECTORS:
            raise ValueError(f"detector must be one of {DETECTORS}, got {name}")
        self.engine, self.size = engine, detector_size(name)
        self.is_rfdetr = name in RFDETR_DETECTORS
        if not self.is_rfdetr:
            self.grids, self.strides = yolox_grids(self.size)

    def prepare(self, frame: np.ndarray):
        """Write the frame into the engine's input; returns what decode() needs to undo the resize."""
        if self.is_rfdetr:
            rfdetr_input(frame, self.size, out=self.engine.input())
            return None                    # its boxes are fractions of the frame
        return yolox_input(frame, self.size, out=self.engine.input())[1]

    def launch(self) -> None:
        self.engine.launch()

    def sync(self) -> float:
        return self.engine.sync()

    def raw(self) -> tuple:
        """Copies of the last outputs (the engine reuses its buffers for the next frame)."""
        names = ("dets", "labels") if self.is_rfdetr else ("raw",)
        return tuple(self.engine.output(n)[0].copy() for n in names)

    def decode(self, raw: tuple, ratio, frame_hw: tuple[int, int], conf: float, nms: float,
               keep_ids=None) -> list[Box]:
        if self.is_rfdetr:                 # gives one box per object by design: no NMS
            return rfdetr_decode(*raw, frame_hw, conf, keep_ids)
        return yolox_decode(raw[0], self.grids, self.strides, ratio, frame_hw, conf, nms, keep_ids)

    def close(self) -> None:
        self.engine.close()


def open_detector(name: str, onnx_dir: Path, eng_dir: Path, precision: str) -> DetectorEngine:
    from realtime.build_engines import engine_path
    from realtime.trt_runtime import TrtEngine
    return DetectorEngine(name, TrtEngine(engine_path(onnx_dir / onnx_name(name), eng_dir, precision)))
