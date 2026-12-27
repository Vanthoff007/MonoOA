# Model weights

Weights are not committed to git. Checksums are in `SHA256SUMS`.

| File | Model | Size | Licence | Source |
|---|---|---|---|---|
| `yolox/yolox_nano.pth` | YOLOX-Nano (COCO, 0.91M params) | 7.7 MB | Apache-2.0 | github.com/Megvii-BaseDetection/YOLOX release 0.1.1rc0 |
| `yolox/yolox_tiny.pth` | YOLOX-Tiny (COCO, 5.06M params), default detector | 40.8 MB | Apache-2.0 | github.com/Megvii-BaseDetection/YOLOX release 0.1.1rc0 |
| `sam/mobile_sam.pt` | MobileSAM (TinyViT encoder) | 40.7 MB | Apache-2.0 | github.com/ChaoningZhang/MobileSAM `weights/` |
| `sam/sam2.1_hiera_tiny.pt` | SAM 2.1 Hiera-Tiny | 156 MB | Apache-2.0 | huggingface.co/facebook/sam2.1-hiera-tiny |
| `rfdetr/rf-detr-large-2026.pth` | RF-DETR Large (COCO), detector of the optional GPU mode | 136 MB | Apache-2.0 | github.com/roboflow/rf-detr (weights published by Roboflow) |
| `midas/midas_v21_small_256.onnx` | MiDaS v2.1 Small 256 (relative depth), default depth model | 66.8 MB | MIT | github.com/isl-org/MiDaS release v2_1, file `model-small.onnx` |
| `midas/dpt_swin2_tiny_256.pt` | MiDaS v3.1 Swin2-Tiny 256 (relative depth, 42M params) | 172 MB | MIT | github.com/isl-org/MiDaS release v3_1 |
| `depth_anything/depth_anything_v2_metric_vkitti_vits.pth` | Depth Anything V2 metric, outdoor (VKITTI 2), ViT-S | 99.2 MB | Apache-2.0 | huggingface.co/depth-anything/Depth-Anything-V2-Metric-VKITTI-Small |
| `depth_anything/depth_anything_v2_metric_vkitti_vitb.pth` | Depth Anything V2 metric, outdoor (VKITTI 2), ViT-B | 390 MB | CC BY-NC 4.0 (per upstream README) | github.com/DepthAnything/Depth-Anything-V2 (metric_depth) |

Load checkpoints with `torch.load(..., weights_only=True)`.
SAM models are for offline mask labelling and for this prototype, not the final on-drone pipeline.
