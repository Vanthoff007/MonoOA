"""YOLOX experiment for the 3-class top-down set (person, tree, building).

Used with the upstream trainer, run from the project root:
  AERIAL_DATA_DIR=<data>/aerial AERIAL_MODEL=nano \
  python third_party/YOLOX/tools/train.py -f code/aerial/yolox_aerial.py \
      -d 1 -b 16 --fp16 -c models/yolox/yolox_nano.pth

Environment settings (no paths are stored in the repo):
  AERIAL_DATA_DIR  folder written by build_dataset.py (required)
  AERIAL_MODEL     nano (default) or tiny
  AERIAL_INPUT     square training/test size, multiple of 32 (default 416)
  AERIAL_EPOCHS    default 100

Starting from the COCO weights: the class layers have a different shape (80 -> 3 classes),
so the upstream loader skips them and they are trained from scratch; the rest is reused.
"""
import os

import torch.nn as nn
from yolox.exp import Exp as BaseExp

# depth, width, depthwise: same values as upstream exps/default/yolox_{nano,tiny}.py
_SIZES = {"nano": (0.33, 0.25, True), "tiny": (0.33, 0.375, False)}


class Exp(BaseExp):
    def __init__(self):
        super().__init__()
        model = os.environ.get("AERIAL_MODEL", "nano").lower()
        if model not in _SIZES:
            raise ValueError(f"AERIAL_MODEL must be one of {sorted(_SIZES)}, got '{model}'")
        data_dir = os.environ.get("AERIAL_DATA_DIR")
        if not data_dir or not os.path.isdir(data_dir):
            raise FileNotFoundError("set AERIAL_DATA_DIR to the folder made by build_dataset.py")
        size = int(os.environ.get("AERIAL_INPUT", "416"))
        if size % 32:
            raise ValueError("AERIAL_INPUT must be a multiple of 32")

        self.depth, self.width, self.depthwise = _SIZES[model]
        self.num_classes = 3
        self.data_dir = data_dir
        self.train_ann = "instances_train2017.json"
        self.val_ann = "instances_val2017.json"
        self.input_size = (size, size)
        self.test_size = (size, size)
        self.random_size = (size // 32 - 3, size // 32 + 3)
        self.mosaic_scale = (0.5, 1.5)   # upstream nano/tiny setting
        self.enable_mixup = False        # upstream nano/tiny setting
        self.max_epoch = int(os.environ.get("AERIAL_EPOCHS", "100"))
        self.no_aug_epochs = 15
        self.eval_interval = 5
        self.exp_name = f"yolox_aerial_{model}_{size}"

    def get_model(self, sublinear=False):
        def init_yolo(m):
            for mod in m.modules():
                if isinstance(mod, nn.BatchNorm2d):
                    mod.eps = 1e-3
                    mod.momentum = 0.03

        if "model" not in self.__dict__:
            from yolox.models import YOLOPAFPN, YOLOX, YOLOXHead
            in_ch = [256, 512, 1024]
            backbone = YOLOPAFPN(self.depth, self.width, in_channels=in_ch, depthwise=self.depthwise)
            head = YOLOXHead(self.num_classes, self.width, in_channels=in_ch,
                             depthwise=self.depthwise)
            self.model = YOLOX(backbone, head)
        self.model.apply(init_yolo)
        self.model.head.initialize_biases(1e-2)
        return self.model
