"""Open the depth engine for a model name: one TensorRT engine, or the streaming pair for "vda"."""
from pathlib import Path

from realtime.build_engines import engine_path
from realtime.sizes import onnx_name

DEPTH_MODELS = ["dav2", "metric3d", "vda", "vda1"]
# default since 2026-12-22: fewest unsafe commands measured (docs/depth_comparison.md)
DEFAULT_DEPTH_MODEL = "vda1"
DEPTH_MODEL_HELP = ("depth engine: dav2 = Depth Anything V2 metric (faster: 62 vs 50 FPS), metric3d = Metric3D v2 "
                    "ViT-S, vda = Metric Video Depth Anything Small (streaming, temporal memory), "
                    "vda1 = the same model one frame at a time (default)")


def open_depth_engine(model: str, size_key: str, onnx_dir: Path, eng_dir: Path, precision: str):
    from realtime.trt_runtime import TrtEngine
    if model == "vda":
        from realtime.vda_stream import VdaStream
        return VdaStream(engine_path(onnx_dir / onnx_name("vda1", size_key), eng_dir, precision),
                         engine_path(onnx_dir / onnx_name("vda", size_key), eng_dir, precision))
    # vda1 also outputs its temporal memory and pinned attention tensors: copy back depth only
    copy_out = ("depth",) if model == "vda1" else None
    return TrtEngine(engine_path(onnx_dir / onnx_name(model, size_key), eng_dir, precision), copy_out)
