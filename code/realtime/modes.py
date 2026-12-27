"""Ready-made model pairs: "edge" for small boards (default), "gpu" for a machine with a good GPU."""

# mode: (detector, depth model). Numbers behind the choice: docs/rb5_ablation.md, docs/best_accuracy.md
MODES = {"edge": ("yolox_tiny", "midas"), "gpu": ("rfdetr_large", "vda1")}
DEFAULT_MODE = "edge"
MODE_HELP = ("model pair: edge = YOLOX-Tiny + MiDaS Small (default, small and fast), "
             "gpu = RF-DETR Large + Video Depth Anything Small (more accurate, needs a good GPU); "
             "--detector and --depth-model override it")


def apply_mode(mode: str, detector: str | None, depth_model: str | None) -> tuple[str, str]:
    """(detector, depth model) of a mode; a model given explicitly wins over the mode's own."""
    if mode not in MODES:
        raise ValueError(f"mode must be one of {sorted(MODES)}, got {mode}")
    mode_detector, mode_depth = MODES[mode]
    return detector or mode_detector, depth_model or mode_depth
