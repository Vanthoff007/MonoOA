"""YOLOX detector (upstream code from third_party/YOLOX)."""
import numpy as np
import torch
import torch.nn as nn

from .coco_classes import COCO_CLASSES
from .config import require_file, resolve
from .preprocess import letterbox
from .third_party import add_to_path
from .types import Detection


class YoloxDetector:
    def __init__(self, cfg: dict):
        add_to_path(cfg, "yolox")
        from yolox.models import YOLOPAFPN, YOLOX, YOLOXHead
        from yolox.utils import postprocess

        d = cfg["detector"]
        self._postprocess = postprocess
        self.device = torch.device(cfg["device"])
        self.input_size = int(d["input_size"])
        self.num_classes = int(d["num_classes"])
        self.conf = float(d["conf_threshold"])
        self.nms = float(d["nms_threshold"])
        self.keep = set(d.get("keep_classes") or [])
        unknown = self.keep - set(COCO_CLASSES)
        if unknown:
            raise ValueError(f"detector.keep_classes has unknown names: {sorted(unknown)}")

        in_channels = [256, 512, 1024]
        depthwise = bool(d.get("depthwise", True))   # True for Nano, False for Tiny
        backbone = YOLOPAFPN(d["depth_mult"], d["width_mult"], in_channels=in_channels,
                             act="silu", depthwise=depthwise)
        head = YOLOXHead(self.num_classes, d["width_mult"], in_channels=in_channels,
                         act="silu", depthwise=depthwise)
        model = YOLOX(backbone, head)
        for m in model.modules():  # same BatchNorm settings the weights were trained with
            if isinstance(m, nn.BatchNorm2d):
                m.eps, m.momentum = 1e-3, 0.03
        weights = require_file(resolve(d["weights"]), "YOLOX weights")
        ckpt = torch.load(weights, map_location="cpu", weights_only=True)
        model.load_state_dict(ckpt["model"] if "model" in ckpt else ckpt)
        self.model = model.to(self.device).eval()

    @torch.no_grad()
    def __call__(self, image_bgr: np.ndarray) -> list[Detection]:
        data, ratio = letterbox(image_bgr, self.input_size)
        x = torch.from_numpy(data).unsqueeze(0).to(self.device)
        out = self._postprocess(self.model(x), self.num_classes, self.conf, self.nms)[0]
        if out is None:
            return []
        h, w = image_bgr.shape[:2]
        dets = []
        for row in out.cpu().numpy():
            x1, y1, x2, y2 = (row[:4] / ratio).tolist()
            cls = int(row[6])
            label = COCO_CLASSES[cls]
            if self.keep and label not in self.keep:
                continue
            box = (max(0.0, x1), max(0.0, y1), min(float(w), x2), min(float(h), y2))
            dets.append(Detection(box_xyxy=box, score=float(row[4] * row[5]),
                                  class_id=cls, label=label))
        return dets
