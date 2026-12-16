# Third-party code

Upstream repos are cloned here (not committed). The pipeline imports their model code.

| Folder | Repo | Commit | Licence |
|---|---|---|---|
| YOLOX | github.com/Megvii-BaseDetection/YOLOX | 6ddff4824372906469a7fae2dc3206c7aa4bbaee | Apache-2.0 |
| MobileSAM | github.com/ChaoningZhang/MobileSAM | f706ad9c4eb7f219c00d9050e46328518ffb65d2 | Apache-2.0 |
| MiDaS | github.com/isl-org/MiDaS | 454597711a62eabcbf7d1e89f3fb9f569051ac9b | MIT |
| Depth-Anything-V2 | github.com/DepthAnything/Depth-Anything-V2 | a561b849ebae10a6f5ef49e26c83cbbcd36c71bf | Apache-2.0 (code) |
| sam2 | github.com/facebookresearch/sam2 | 2b90b9f5ceec907a1c18123530e92e794ad901a4 | Apache-2.0 |

To recreate:

    git clone https://github.com/Megvii-BaseDetection/YOLOX.git && git -C YOLOX checkout 6ddff48
    git clone https://github.com/ChaoningZhang/MobileSAM.git && git -C MobileSAM checkout f706ad9
    git clone https://github.com/isl-org/MiDaS.git && git -C MiDaS checkout 4545977
    git clone https://github.com/DepthAnything/Depth-Anything-V2.git && git -C Depth-Anything-V2 checkout a561b84
    git clone https://github.com/facebookresearch/sam2.git && git -C sam2 checkout 2b90b9f
