"""Model names and input sizes shared by the export, engine build and pipeline scripts."""

YOLOX_SIZE = 416                      # YOLOX-Nano and YOLOX-Tiny test size
DETECTORS = ["yolox_tiny", "yolox", "rfdetr_large"]   # default first; "yolox" is YOLOX-Nano
RFDETR_DETECTORS = ("rfdetr_large",)  # for a good GPU only, see modes.py
RFDETR_SIZE = 896                     # best of the sizes tried (docs/best_accuracy.md)
# MiDaS v2.1 Small: relative depth only, metres come from the flight height (height_scale.py).
MIDAS_SIZES = {"256": (256, 256)}
# Depth Anything V2 static sizes (height, width): multiples of 14 close to 4:3 (frames are 640 x 480).
DAV2_SIZES = {"518": (392, 518), "392": (294, 392)}
DAV2_UPSTREAM_INPUT = 518             # upstream default; on 640 x 480 gives 518 x 686 (reference only)
# Metric3D v2 ViT-S static sizes (height, width): multiples of 28 (its config requires it), exactly 4:3.
# "616" is the upstream height (frames resized 640 x 480 -> 821 x 616, then padded); 812 is the
# nearest multiple of 28 in width, so the image is stretched about 1% horizontally, no padding.
METRIC3D_SIZES = {"560": (420, 560), "448": (336, 448), "616": (616, 812)}
METRIC3D_CANONICAL_FOCAL = 1000.0     # Metric3D predicts depth for a camera with this focal length (px)
# Metric Video Depth Anything Small: same backbone and pre-processing as Depth Anything V2.
VDA_SIZES = {"518": (392, 518)}
VDA_WINDOW = 32                       # frames the temporal layers attend over (upstream INFER_LEN)
ONNX_OPSET = 17                       # standard ops only, no custom ops, to keep SNPE/QNN conversion possible


def onnx_name(model: str, size_key: str = "") -> str:
    if model == "yolox":
        return f"yolox_nano_{YOLOX_SIZE}.onnx"
    if model == "yolox_tiny":
        return f"yolox_tiny_{YOLOX_SIZE}.onnx"
    if model == "rfdetr_large":
        return f"rfdetr_large_{RFDETR_SIZE}.onnx"
    if model == "midas":
        return "midas_v21_small_256.onnx"
    if model == "metric3d":
        h, w = METRIC3D_SIZES[size_key]
        return f"metric3d_vits_{h}x{w}.onnx"
    if model in ("vda", "vda1"):
        # vda1: one frame, no memory (also gives the first frame's memory for vda).
        # vda: streaming, with the last frames' temporal memory as extra inputs.
        h, w = VDA_SIZES[size_key]
        return f"vda_vits_metric_{h}x{w}_{'single' if model == 'vda1' else 'stream'}.onnx"
    h, w = DAV2_SIZES[size_key]
    return f"dav2_vits_metric_{h}x{w}.onnx"


def detector_size(name: str) -> int:
    return RFDETR_SIZE if name in RFDETR_DETECTORS else YOLOX_SIZE


def depth_sizes(model: str) -> dict:
    if model == "midas":
        return MIDAS_SIZES
    if model in ("vda", "vda1"):
        return VDA_SIZES
    return METRIC3D_SIZES if model == "metric3d" else DAV2_SIZES


def depth_scale(model: str, input_w: int, hfov_deg: float) -> float:
    """Factor that turns the engine's depth output into metres.

    Depth Anything V2 metric outputs metres directly (1.0). Metric3D outputs depth for a camera
    with focal 1000 px, so multiply by the real focal length at the engine's input width.
    """
    if model != "metric3d":
        return 1.0
    import math
    if not 10.0 < hfov_deg < 170.0:
        raise ValueError(f"horizontal field of view must be 10-170 degrees, got {hfov_deg}")
    fx = (input_w / 2.0) / math.tan(math.radians(hfov_deg) / 2.0)
    return fx / METRIC3D_CANONICAL_FOCAL


def pick_depth_size(model: str, size_key=None) -> tuple:
    """(size key, (height, width)) for a depth model; its first listed size if no key is given."""
    sizes = depth_sizes(model)
    key = size_key or next(iter(sizes))
    if key not in sizes:
        raise ValueError(f"{model} sizes are {sorted(sizes)}, got {key}")
    return key, sizes[key]
