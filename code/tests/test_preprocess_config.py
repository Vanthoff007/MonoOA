import copy

import numpy as np
import pytest

from obstacle.config import ConfigError, load_config, validate
from obstacle.preprocess import letterbox


def test_letterbox_shape_ratio_and_padding():
    img = np.zeros((200, 400, 3), dtype=np.uint8)
    data, ratio = letterbox(img, 416)
    assert data.shape == (3, 416, 416) and data.dtype == np.float32
    assert ratio == pytest.approx(416 / 400)
    assert data[0, 300, 10] == 114  # bottom area is padding
    assert data[0, 10, 10] == 0     # top-left holds the image


def test_letterbox_rejects_grey_image():
    with pytest.raises(ValueError):
        letterbox(np.zeros((10, 10), dtype=np.uint8), 32)


def test_default_config_is_valid():
    cfg = load_config()
    assert cfg["depth"]["kind"] in ("depth_anything_v2", "midas")


@pytest.mark.parametrize("path,value", [
    (("depth", "kind"), "openvino"),
    (("distance", "percentile"), 150),
    (("distance", "box_shrink"), 0.5),
])
def test_validate_rejects_bad_values(path, value):
    cfg = copy.deepcopy(load_config())
    cfg[path[0]][path[1]] = value
    with pytest.raises(ConfigError):
        validate(cfg)
