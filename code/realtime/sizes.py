"""Model input sizes shared by the export, engine build and pipeline scripts."""

YOLOX_SIZE = 416                      # YOLOX-Nano test size
# Depth Anything V2 static sizes (height, width): multiples of 14 close to 4:3 (frames are 640 x 480).
DAV2_SIZES = {"518": (392, 518), "392": (294, 392)}
DAV2_UPSTREAM_INPUT = 518             # upstream default; on 640 x 480 gives 518 x 686 (reference only)
ONNX_OPSET = 17                       # standard ops only, no custom ops, to keep SNPE/QNN conversion possible


def onnx_name(model: str, size_key: str = "") -> str:
    if model == "yolox":
        return f"yolox_nano_{YOLOX_SIZE}.onnx"
    h, w = DAV2_SIZES[size_key]
    return f"dav2_vits_metric_{h}x{w}.onnx"
