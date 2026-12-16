"""Box-prompted masks with MobileSAM or SAM 2.1 (upstream code from third_party/)."""
import cv2
import numpy as np
import torch

from .config import require_file, resolve
from .third_party import add_to_path
from .types import Detection


class _BoxPromptSegmenter:
    """Shared loop: encode the image once, then decode one mask per box."""

    predictor = None

    @torch.no_grad()
    def __call__(self, image_bgr: np.ndarray, dets: list[Detection]) -> list[Detection]:
        if not dets:
            return dets
        self.predictor.set_image(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB))
        out = []
        for det in dets:
            masks, _, _ = self.predictor.predict(box=np.array(det.box_xyxy, dtype=np.float32),
                                                 multimask_output=False)
            out.append(det.with_mask(np.asarray(masks[0]).astype(bool)))
        return out


class MobileSamSegmenter(_BoxPromptSegmenter):
    def __init__(self, cfg: dict):
        add_to_path(cfg, "mobile_sam")
        from mobile_sam import SamPredictor, sam_model_registry

        weights = require_file(resolve(cfg["segmenter"]["mobile_sam"]["weights"]),
                               "MobileSAM weights")
        sam = sam_model_registry["vit_t"](checkpoint=str(weights))
        self.predictor = SamPredictor(sam.to(torch.device(cfg["device"])).eval())


class Sam2Segmenter(_BoxPromptSegmenter):
    def __init__(self, cfg: dict):
        add_to_path(cfg, "sam2")
        from sam2.build_sam import build_sam2
        from sam2.sam2_image_predictor import SAM2ImagePredictor

        s = cfg["segmenter"]["sam2"]
        weights = require_file(resolve(s["weights"]), "SAM 2.1 weights")
        model = build_sam2(s["config"], str(weights), device=cfg["device"])
        self.predictor = SAM2ImagePredictor(model)


_SEGMENTERS = {"mobile_sam": MobileSamSegmenter, "sam2": Sam2Segmenter}


def build_segmenter(cfg: dict):
    s = cfg["segmenter"]
    if not s.get("enabled", False):
        return None
    if s.get("kind") not in _SEGMENTERS:
        raise ValueError(f"segmenter.kind must be one of {sorted(_SEGMENTERS)}")
    return _SEGMENTERS[s["kind"]](cfg)
