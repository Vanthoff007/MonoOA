# Test datasets

Datasets live in `data/` and are not committed. Checksums of the downloaded archives are in
each dataset folder (`SHA256SUMS`). The archives can be deleted after unpacking, and depth files can be
compressed without loss with `code/tools/compress_depth.py` (DIODE: 6.0 GB unpacked, about 2.6 GB after).

| Folder | Dataset | Size | Content | Ground truth | Licence |
|---|---|---|---|---|---|
| `data/diode/val` | DIODE validation | 2.8 GB archive, 6.0 GB extracted | 771 images: 446 outdoor, 325 indoor | dense laser depth | MIT |
| `data/coco/val2017` + `data/coco/annotations` | COCO 2017 validation | 1.07 GB archives, 788 MB images | 5,000 photos; 2,693 contain people; 572 contain people plus street objects (car, bus, bicycle, motorcycle or traffic light) | boxes, instance masks, person keypoints for 80 classes; no depth | labels CC BY 4.0; each image keeps its own Flickr licence (listed per image in the labels) |

Notes:
- COCO image licences vary: 3,475 of the 5,000 images are under non-commercial Creative
  Commons licences. Fine for local testing; do not republish the images.
- YOLOX-Nano was trained on COCO train2017. val2017 is a separate split, but scores there
  will look better than on drone footage.
- Only the val2017 label files were extracted (`instances_val2017.json`,
  `person_keypoints_val2017.json`); the archive also holds the large train2017 labels.

Sources: diode-dataset.org, cocodataset.org.
