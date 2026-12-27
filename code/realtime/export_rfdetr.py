"""Export RF-DETR Large (Apache-2.0) to static-shape ONNX for the "gpu" mode.

Needs the `rfdetr` package, which is not in requirements.txt: use a separate environment, only for
this step. Running the exported model needs nothing new. From the project root:
    uv venv outputs/rfdetr_env --python 3.12
    uv pip install -p outputs/rfdetr_env "rfdetr[onnx]==1.14.1"
    outputs/rfdetr_env/bin/python code/realtime/export_rfdetr.py --weights models/rfdetr/rf-detr-large-2026.pth
Writes models/onnx/rfdetr_large_896.onnx (inputs "input"; outputs "dets" and "labels").
"""
import argparse
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from realtime.sizes import RFDETR_SIZE, onnx_name  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--weights", type=Path, default=ROOT / "models/rfdetr/rf-detr-large-2026.pth")
    p.add_argument("--out", type=Path, default=ROOT / "models/onnx")
    a = p.parse_args(argv)
    if not a.weights.is_file():
        p.error(f"weights not found: {a.weights} (see models/README.md)")
    from rfdetr import RFDETRLarge
    out = a.out / onnx_name("rfdetr_large")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        RFDETRLarge(pretrain_weights=str(a.weights), resolution=RFDETR_SIZE).export(output_dir=tmp)
        found = list(Path(tmp).glob("*.onnx"))
        if len(found) != 1:
            raise RuntimeError(f"expected one ONNX file from the export, got {[f.name for f in found]}")
        shutil.move(str(found[0]), str(out))
    print(f"wrote {out.name} ({out.stat().st_size / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
