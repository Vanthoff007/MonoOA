"""Monocular depth: Depth Anything V2 metric (metres) or MiDaS (relative inverse depth)."""
import numpy as np
import torch
import torch.nn.functional as F

from .config import require_file, resolve
from .third_party import add_to_path
from .types import DepthResult

# Encoder settings from the Depth Anything V2 repo.
_DAV2_ENCODERS = {
    "vits": {"features": 64, "out_channels": [48, 96, 192, 384]},
    "vitb": {"features": 128, "out_channels": [96, 192, 384, 768]},
    "vitl": {"features": 256, "out_channels": [256, 512, 1024, 1024]},
}


class DepthAnythingV2Metric:
    kind = "metric"

    def __init__(self, cfg: dict):
        add_to_path(cfg, "depth_anything_v2")
        from depth_anything_v2.dpt import DepthAnythingV2

        d = cfg["depth"]["depth_anything_v2"]
        if d["encoder"] not in _DAV2_ENCODERS:
            raise ValueError(f"unknown Depth Anything V2 encoder: {d['encoder']}")
        self.device = torch.device(cfg["device"])
        self.input_size = int(d["input_size"])
        model = DepthAnythingV2(encoder=d["encoder"], max_depth=float(d["max_depth"]),
                                **_DAV2_ENCODERS[d["encoder"]])
        weights = require_file(resolve(d["weights"][d["encoder"]]), "Depth Anything V2 weights")
        model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
        self.model = model.to(self.device).eval()

    @torch.no_grad()
    def __call__(self, image_bgr: np.ndarray) -> DepthResult:
        x, (h, w) = self.model.image2tensor(image_bgr, self.input_size)
        pred = self.model(x.to(self.device))
        pred = F.interpolate(pred[:, None], (h, w), mode="bilinear", align_corners=True)[0, 0]
        return DepthResult(depth=pred.cpu().numpy(), kind=self.kind)


class MidasRelative:
    kind = "inverse_relative"

    def __init__(self, cfg: dict):
        add_to_path(cfg, "midas")
        from midas.model_loader import load_model

        d = cfg["depth"]["midas"]
        if d["model_type"].startswith("openvino"):
            raise ValueError("OpenVINO MiDaS models are not used in this project")
        self.device = torch.device(cfg["device"])
        weights = require_file(resolve(d["weights"]), "MiDaS weights")
        self.model, self.transform, _, _ = load_model(
            self.device, str(weights), d["model_type"], optimize=False)

    @torch.no_grad()
    def __call__(self, image_bgr: np.ndarray) -> DepthResult:
        rgb = image_bgr[:, :, ::-1].astype(np.float32) / 255.0
        x = torch.from_numpy(self.transform({"image": rgb})["image"]).unsqueeze(0).to(self.device)
        pred = self.model(x)
        h, w = image_bgr.shape[:2]
        pred = F.interpolate(pred[:, None], (h, w), mode="bicubic", align_corners=False)[0, 0]
        return DepthResult(depth=pred.cpu().numpy(), kind=self.kind)


def build_depth(cfg: dict):
    kind = cfg["depth"]["kind"]
    return DepthAnythingV2Metric(cfg) if kind == "depth_anything_v2" else MidasRelative(cfg)
