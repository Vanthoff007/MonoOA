"""Export Metric3D v2 ViT-S (BSD-2-Clause) to static-shape ONNX for the real-time pipeline.

Runs the upstream model code (third_party/Metric3D, pinned commit), so it is run by hand, on the CPU
build of PyTorch. From the project root:
    .venv/bin/python code/realtime/export_metric3d.py
Writes models/onnx/metric3d_vits_<H>x<W>.onnx (input "input": 1x3xHxW ImageNet-normalised RGB,
same pre-processing as Depth Anything V2; output "depth": 1xHxW depth for Metric3D's canonical
camera, focal 1000 px). The pipeline turns it into metres with focal_px_at_input / 1000.

No mmcv / mmengine needed: the upstream config files are plain Python dicts with `_base_` lists,
read by the small loader below. Weights are loaded from a local file, never downloaded here.
"""
import argparse
import importlib
import math
import sys
import types
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from obstacle.config import resolve  # noqa: E402
from realtime.export_onnx import export  # noqa: E402
from realtime.sizes import METRIC3D_SIZES, onnx_name  # noqa: E402

CFG = "mono/configs/HourglassDecoder/vit.raft5.small.py"


class AttrDict(dict):
    """dict with attribute access, as the upstream code expects from its config."""

    def __getattr__(self, k):
        try:
            return self[k]
        except KeyError as e:
            raise AttributeError(k) from e

    def __setattr__(self, k, v):
        self[k] = v


def _merge(base: dict, new: dict) -> dict:
    out = dict(base)
    for k, v in new.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def _attr(x):
    if isinstance(x, dict):
        return AttrDict({k: _attr(v) for k, v in x.items()})
    if isinstance(x, list):
        return [_attr(v) for v in x]
    return x


def load_py_config(path: Path) -> dict:
    """Read an upstream config file: run it, merge its `_base_` files first (later files win)."""
    ns: dict = {}
    exec(compile(path.read_text(), str(path), "exec"), ns)  # upstream config: plain dict literals
    merged: dict = {}
    bases = ns.get("_base_", [])
    for b in [bases] if isinstance(bases, str) else bases:
        merged = _merge(merged, load_py_config((path.parent / b).resolve()))
    own = {k: v for k, v in ns.items()
           if not k.startswith("_") and not callable(v) and not hasattr(v, "__spec__")}
    return _merge(merged, own)


class Metric3DExport(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        pred_depth, _confidence, _ = self.model.inference({"input": x})
        if pred_depth.shape[-2:] != x.shape[-2:]:  # static shapes: decided once, at export
            pred_depth = torch.nn.functional.interpolate(pred_depth, size=x.shape[-2:],
                                                         mode="bilinear", align_corners=False)
        return pred_depth[:, 0]          # 1 x H x W, canonical-camera depth


def _get_func(func_name: str):
    """Same lookup as upstream mono.utils.comm.get_func ('package.module.name' -> object)."""
    if not func_name:
        return None
    module_name, _, attr = func_name.rpartition(".")
    try:
        return getattr(importlib.import_module(module_name), attr)
    except (ImportError, AttributeError) as e:
        raise RuntimeError(f"failed to find function: {func_name}") from e


def _stub_upstream_utils() -> None:
    """The model code imports only get_func from mono.utils.comm, but that module also imports
    matplotlib (plotting) and mmcv (training logs). Register a small stand-in instead of
    installing them; nothing else in the model's import chain needs them."""
    stub = types.ModuleType("mono.utils.comm")
    stub.get_func = _get_func
    sys.modules["mono.utils.comm"] = stub


def _cpu_get_bins(self, bins_num):
    """Upstream get_bins with device="cuda" removed: same log-spaced depth bins, on the CPU."""
    return torch.exp(torch.linspace(math.log(self.min_val), math.log(self.max_val), bins_num))


def _make_cpu_safe(model: torch.nn.Module) -> int:
    """The decoder builds its depth bins on "cuda" (hard-coded) the first time it runs, which fails
    on the CPU build of PyTorch. Replace that method and register the bins now (batch 1), so the
    traced graph holds them as a constant. Returns how many modules were patched."""
    patched = 0
    for m in model.modules():
        if hasattr(m, "get_bins") and hasattr(m, "num_depth_regressor_anchor"):
            m.get_bins = types.MethodType(_cpu_get_bins, m)
            m.register_depth_expectation_anchor(m.num_depth_regressor_anchor, 1)
            patched += 1
    if patched == 0:
        raise RuntimeError("depth-bin module not found: upstream code differs from the pinned commit")
    return patched


def build_model(repo: Path, weights: Path) -> torch.nn.Module:
    sys.path.insert(0, str(repo))
    _stub_upstream_utils()
    from mono.model.monodepth_model import get_configured_monodepth_model  # upstream code
    cfg = _attr(load_py_config(repo / CFG))
    model = get_configured_monodepth_model(cfg)
    ckpt = torch.load(weights, map_location="cpu", weights_only=False)
    state = ckpt.get("model_state_dict", ckpt)
    missing, unexpected = model.load_state_dict(state, strict=False)
    print(f"weights: {len(state)} tensors, {len(missing)} missing, {len(unexpected)} unexpected")
    if missing:
        print("  missing (first 10):", missing[:10])
        if len(missing) > 5:
            raise RuntimeError("too many missing weights: wrong file or config")
    print(f"patched {_make_cpu_safe(model)} decoder(s) to build depth bins on the CPU")
    return model.eval()


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--repo", default="third_party/Metric3D")
    p.add_argument("--weights", default="models/metric3d/metric_depth_vit_small_800k.pth")
    p.add_argument("--out", default="models/onnx")
    p.add_argument("--sizes", nargs="+", default=list(METRIC3D_SIZES), choices=list(METRIC3D_SIZES))
    a = p.parse_args(argv)
    repo, weights = resolve(a.repo), resolve(a.weights)
    if not weights.is_file():
        raise FileNotFoundError(f"weights not found: {weights}")
    model = Metric3DExport(build_model(repo, weights))
    with torch.no_grad():
        for key in a.sizes:
            h, w = METRIC3D_SIZES[key]
            export(model, (1, 3, h, w), resolve(a.out) / onnx_name("metric3d", key), "depth")
    return 0


if __name__ == "__main__":
    sys.exit(main())
