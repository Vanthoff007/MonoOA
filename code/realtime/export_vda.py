"""Export Metric Video Depth Anything Small (Apache-2.0) to two static-shape ONNX graphs.

Runs the upstream model code (third_party/Video-Depth-Anything, pinned commit), so it is run by
hand, on the CPU build of PyTorch. From the project root:
    .venv/bin/python code/realtime/export_vda.py
Writes, in models/onnx/:
  vda_vits_metric_<H>x<W>_single.onnx  one frame, no temporal memory.
      input "input" 1x3xHxW (ImageNet-normalised RGB, as Depth Anything V2)
      outputs "depth" 1xHxW (metres) and "hidden0".."hidden7" (1 x tokens x channels)
  vda_vits_metric_<H>x<W>_stream.onnx  one frame plus the temporal memory of 31 earlier frames
      inputs "input" and "cache0".."cache7" (31 x tokens x channels, oldest first)
      outputs "depth" and "hidden0".."hidden7" (this frame's memory, to keep for later frames)
The streaming graph is upstream's streaming mode (video_depth_stream.py) cut at the model: the
choice of which 31 earlier frames to feed is done by the pipeline (realtime/vda_stream.py), the
same way upstream does it. Frame-axis-first caches make each frame's memory one contiguous block.

`easydict` (a tiny attribute-dict package) is replaced by a stand-in; `einops` is needed.
"""
import argparse
import sys
import types
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from obstacle.config import resolve  # noqa: E402
from realtime.export_onnx import export  # noqa: E402
from realtime.sizes import VDA_SIZES, VDA_WINDOW, onnx_name  # noqa: E402

VITS_CONFIG = {"encoder": "vits", "features": 64, "out_channels": [48, 96, 192, 384]}


class _EasyDict(dict):
    """Enough of easydict.EasyDict for the upstream code (flat keyword dicts)."""

    def __getattr__(self, k):
        try:
            return self[k]
        except KeyError as e:
            raise AttributeError(k) from e


def _stub_easydict() -> None:
    mod = types.ModuleType("easydict")
    mod.EasyDict = _EasyDict
    sys.modules.setdefault("easydict", mod)


def build_model(repo: Path, weights: Path) -> torch.nn.Module:
    sys.path.insert(0, str(repo))
    _stub_easydict()
    from video_depth_anything.video_depth_stream import VideoDepthAnything  # upstream code
    model = VideoDepthAnything(**VITS_CONFIG, num_frames=VDA_WINDOW)
    state = torch.load(weights, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    return model.eval()


class Single(torch.nn.Module):
    """One frame (T = 1), no memory: upstream's first-frame step."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        x5 = x.unsqueeze(1)                                       # B x T x C x H x W, T = 1
        depth, hidden = self.model.forward_depth(self.model.forward_features(x5), x5.shape)
        return (depth[:, 0],) + tuple(h.permute(1, 0, 2) for h in hidden)


class Stream(torch.nn.Module):
    """One frame plus 31 earlier frames' memory: upstream's streaming step."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x, *caches):
        x5 = x.unsqueeze(1)
        cache = [c.permute(1, 0, 2) for c in caches]               # -> tokens x frames x channels
        depth, hidden = self.model.forward_depth(self.model.forward_features(x5), x5.shape,
                                                 cached_hidden_state_list=cache)
        return (depth[:, 0],) + tuple(h.permute(1, 0, 2) for h in hidden)


def export_multi(model: torch.nn.Module, inputs: tuple, in_names: list, out_names: list,
                 out: Path) -> None:
    """Like export_onnx.export, for graphs with several inputs and outputs."""
    import onnx
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(model, inputs, str(out), dynamo=False, opset_version=17,
                      input_names=in_names, output_names=out_names, do_constant_folding=True)
    m = onnx.load(str(out))
    onnx.checker.check_model(m)
    domains = {n.domain for n in m.graph.node} - {"", "ai.onnx"}
    if domains:
        raise RuntimeError(f"{out.name} uses custom op domains {domains}")
    print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB, {len(m.graph.node)} nodes)")
    print(f"  ops: {', '.join(sorted({n.op_type for n in m.graph.node}))}")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--repo", default="third_party/Video-Depth-Anything")
    p.add_argument("--weights", default="models/video_depth_anything/metric_video_depth_anything_vits.pth")
    p.add_argument("--out", default="models/onnx")
    p.add_argument("--size", default="518", choices=list(VDA_SIZES))
    a = p.parse_args(argv)
    weights = resolve(a.weights)
    if not weights.is_file():
        raise FileNotFoundError(f"weights not found: {weights}")
    model = build_model(resolve(a.repo), weights)
    h, w = VDA_SIZES[a.size]
    x = torch.zeros(1, 3, h, w)
    with torch.no_grad():
        first = Single(model)(x)
        hidden = first[1:]
        print("memory per frame:", ", ".join(f"{tuple(t.shape)}" for t in hidden),
              f"= {sum(t.numel() for t in hidden) * 4 / 1e6:.1f} MB (float32)")
        out_names = ["depth"] + [f"hidden{i}" for i in range(len(hidden))]
        export_multi(Single(model), (x,), ["input"], out_names,
                     resolve(a.out) / onnx_name("vda1", a.size))
        caches = tuple(t.expand(VDA_WINDOW - 1, -1, -1).contiguous() for t in hidden)
        export_multi(Stream(model), (x,) + caches,
                     ["input"] + [f"cache{i}" for i in range(len(caches))], out_names,
                     resolve(a.out) / onnx_name("vda", a.size))
    return 0


if __name__ == "__main__":
    sys.exit(main())
