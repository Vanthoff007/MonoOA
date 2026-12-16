# MEMORY

## Setup
- Project name MonoOA; code on github.com/Vanthoff007/MonoOA (branch main). Repo licence is MIT (set by the person in the repo's first commit), not Apache-2.0 as noted earlier.
- Only code, docs, notes and checksums are pushed; .gitignore keeps out .venv, data/, outputs/, weights and third_party clones.
- Target: UAV obstacle avoidance on Qualcomm RB5 (QRB5165), monocular camera, classes trees/buildings/people, 5 m/s max, tight spaces.
- Folders: `code/` (pipeline, `code/tools/`), `docs/` (architecture.md/.pdf, datasets.md), `models/` (weights + SHA256SUMS), `third_party/` (upstream repos at pinned commits), `data/diode/` and `data/coco/` (test sets). Only `code/`, `docs/`, notes and `requirements.txt` are meant for git (see .gitignore).
- Python env: `.venv` made with `uv` (system python has no ensurepip). PyTorch is the CPU build. Upstream code is imported via sys.path from paths in `code/configs/default.yaml`.

## Decisions
- Detector: YOLOX-Nano (Apache-2.0). Ultralytics YOLO not used: AGPL-3.0.
- Segmentation in the prototype: MobileSAM, box-prompted. SAM 2.1 Tiny weights kept for offline labelling (no code wired yet).
- Depth: Depth Anything V2 metric (outdoor/VKITTI, metres) is the default; MiDaS v3.1 Swin2-Tiny-256 as a relative-depth option. No OpenVINO (person's choice).
- MiDaS v2.1 Small not used: its code pulls a backbone through torch.hub (downloads and runs remote code at load time).
- timm pinned to 0.6.13 (MiDaS v3.1 Swin2 needs 0.6.x; 0.6.12 breaks on Python 3.12) and torch pinned to 2.15.0 (2.16 removed torch.jit.script, used by timm 0.6.x).
- Object distance = 10th percentile of metric depth inside the mask (inner 60% of the box without a mask): nearest-surface estimate.

- Parameter counts in docs are summed from weight-file float tensors (no running stats); they match upstream where upstream gives a number.

- Docs PDF: Mermaid rendered by the `mmdc` already installed on the dev machine; Markdown via the small `markdown` package. Re-run `code/tools/md_to_pdf.py` after editing the .md.

- Ablation design (2026-12-17): depth = DA-V2 ViT-S / ViT-B / MiDaS (MiDaS aligned to GT per image = upper bound); region = inner box / MobileSAM / SAM 2.1; DIODE outdoor for depth + per-object distance (GT capped at 80 m, the model's max); COCO val2017 for box AP (all 5,000 at conf 0.01) and mask AP (572-image street subset at conf 0.35). Benchmarks: 4 CPU threads, one process per model.
- The assistant cannot run the upstream model code here (blocked by its safety mode); the person runs the commands and shares output.

## Guesses
- 2026-12-17: "yolo" read as YOLOX-Nano, not Ultralytics, because of licensing.
- 2026-12-17: Picked MiDaS Swin2-Tiny-256 (MiDaS README's embedded pick) over LeViT-224.

## Corrections from the person
- Do not use OpenVINO.
