"""Decode a video in a background thread so decoding overlaps inference."""
import queue
import threading
import time

import cv2
import numpy as np

_END = object()


class VideoSource:
    """Iterate (frame, decode_ms) pairs from a video file; decoding runs in its own thread."""

    def __init__(self, path: str, max_frames: int = 0, buffer: int = 4):
        self.cap = cv2.VideoCapture(path)
        if not self.cap.isOpened():
            raise FileNotFoundError(f"could not open video: {path}")
        self.fps = float(self.cap.get(cv2.CAP_PROP_FPS)) or 25.0
        self.size = (int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                     int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        self.max_frames = max_frames
        self._q: queue.Queue = queue.Queue(maxsize=buffer)
        self._stop = threading.Event()
        self._error = None
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        n = 0
        try:
            while not self._stop.is_set() and (not self.max_frames or n < self.max_frames):
                t0 = time.perf_counter()
                ok, frame = self.cap.read()
                if not ok:
                    break
                self._q.put((frame, (time.perf_counter() - t0) * 1e3))
                n += 1
        except Exception as exc:  # surfaced to the reader in __iter__
            self._error = exc
        finally:
            self._q.put(_END)

    def __iter__(self):
        while True:
            item = self._q.get()
            if item is _END:
                if self._error is not None:
                    raise RuntimeError("video decoding failed") from self._error
                return
            yield item

    def close(self) -> None:
        self._stop.set()
        while self._thread.is_alive():
            try:
                self._q.get_nowait()
            except queue.Empty:
                self._thread.join(timeout=0.05)
        self.cap.release()


def frame_ok(frame: np.ndarray, size: tuple[int, int]) -> bool:
    return frame is not None and frame.ndim == 3 and (frame.shape[1], frame.shape[0]) == size
