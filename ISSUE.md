# ISSUE

| # | Item | Status | Date |
|---|---|---|---|
| 1 | Which test dataset to use. | fixed 2026-12-17: DIODE validation set chosen and downloaded | 2026-12-17 |
| 2 | Depth Anything V2 ViT-B licence: the Hugging Face card says Apache-2.0, but the project README lists Base/Large as CC BY-NC 4.0 (only Small is Apache-2.0). ViT-B is also 390 MB, heavy for RB5. Consider the Small (ViT-S) metric model. Update: the upstream README states Base/Large/Giant are CC BY-NC 4.0, so ViT-B cannot be used commercially; the Hugging Face tag is wrong. ViT-S metric (Apache-2.0, 99 MB) downloaded and added to the ablation. | being looked at | 2026-12-17 |
| 3 | YOLOX-Nano is trained on COCO: has "person" but no "tree" or "building". Needs fine-tuning or another source. | open | 2026-12-17 |
| 4 | MiDaS output is relative inverse depth, so it cannot give distances in metres without a scale reference. | open | 2026-12-17 |
| 5 | The metric depth model is trained on outdoor driving scenes (VKITTI, max 80 m); accuracy from a drone viewpoint is unknown. | open | 2026-12-17 |
| 6 | End-to-end run not yet tested: the coding assistant's safety mode blocked running code from the downloaded upstream repos. The person needs to run it once (command in README.md). Unit tests pass. | open | 2026-12-17 |
| 7 | Upstream repos are imported straight from `third_party/` via sys.path, pulling extra YOLOX deps (loguru, tabulate, psutil). Could vendor the few needed files later. | open | 2026-12-17 |
| 8 | Pipeline crashed on import: torch 2.16 removed `torch.jit.script`, which timm 0.6.12 uses; timm 0.6.12 also fails on Python 3.12 (dataclass error). | fixed 2026-12-17: pinned torch 2.15.0 and timm 0.6.13; timm imports and builds the SwinV2-Tiny backbone. torch.jit.script is deprecated, so moving off timm 0.6.x is a later task. | 2026-12-17 |
| 9 | End-to-end pipeline and ablation not yet run by the assistant (its safety mode blocks running the upstream model code). Scripts are ready in `code/evaluation/`; the person runs them. | open | 2026-12-17 |
| 10 | DIODE outdoor scenes are mostly buildings and plants; COCO classes (people, cars) are rare there, so per-object distance results may rest on few objects. Quick run: 0 objects in 5 images, all from one building-facade scan; not a bug (the same detector finds objects on COCO). DIODE val outdoor has only 3 scenes; a sample of its frames shows cars and bicycles but few or no people. Quick mode now samples across scenes and the report counts detections. | being looked at | 2026-12-17 |
