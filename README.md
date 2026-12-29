# MonoOA: monocular obstacle avoidance

Can a small drone avoid obstacles with **one ordinary camera**: no lidar, no stereo pair? MonoOA is a proof of concept
that explores this question with object detection and monocular depth models, first on a laptop GPU and then on a small
drone computer, the Qualcomm RB5.

## Summary

**The idea.** A depth model estimates how far away everything in the picture is. A detector finds people and other known
objects. The program removes the ground, looks at what is left in the flight path, and suggests one command per frame:
FORWARD, SLOW, LEFT, RIGHT, UP or STOP.

**The result.** It works on simulated flights, and the light version is fast enough for a drone computer.

| | Edge mode (default) | GPU mode |
|---|---|---|
| Built for | small boards such as the RB5 | a computer with a good NVIDIA GPU |
| Detector + depth model | YOLOX-Tiny + MiDaS v2.1 Small | RF-DETR Large + Video Depth Anything Small |
| Same command as with true depth | 69 to 70% | 78 to 83% |
| Unsafe commands (says go when the way is blocked) | 2.5 to 3.6% | 0.4 to 1.8% |
| Person detection (AP50, 200 COCO photos) | 68.8 | 90.4 |
| Speed on the RB5 | 10 FPS for 15 minutes | not meant for it |
| Speed on an RTX A500 laptop GPU | 171 FPS | 19 FPS |
| GPU memory on the laptop | 102 MB | 268 MB |
| Needs the flight height | yes | no |

Commands were scored on 756 simulated AirSim frames from two sets of flights, on the laptop; the ranges show the two sets.

**What we learned**

- The depth model decides how good the commands are. The detector mainly decides how far away people are found.
- Knowing the flight height helps distances more than a much bigger depth model does.
- On the small board, heat is the limit, not only speed.

**Status: research prototype.** It runs on recorded video and simulated flights and only gives advice. Nothing is sent to
a drone, and it has not been tested in real flight. Do not rely on it for safety.

## The idea in more detail

One picture does not contain real distances, but a neural network can learn to estimate them from things like size,
perspective and texture. That makes a single camera interesting for small drones, where weight, power and cost matter.

Two kinds of model work together:

- **Depth** covers everything in view, including trees, walls and buildings.
- **Detection** knows the 80 COCO classes, such as people and cars. It lets the program keep a larger distance from
  people. Trees and buildings are not among those classes, so they are avoided through the depth map only.

Some depth models give metres directly. Lighter ones, such as MiDaS, only say what is nearer and what is farther. For
those, the flight height works as a ruler: the distance to flat ground is known from the height and the camera angle, so
the ground in the picture sets the scale for everything else.

## Architecture

```mermaid
flowchart LR
    CAM["Camera frame<br/>(recorded video)"] --> DET["Detector<br/>YOLOX-Tiny"]
    CAM --> DEP["Depth model<br/>MiDaS v2.1 Small"]
    TEL["Flight height, pitch<br/>(typed in or file)"] --> MET["Metres and<br/>ground removal"]
    DEP --> MET
    DET -->|"boxes"| DIST["Distance<br/>per object"]
    MET --> DIST
    DET -->|"people"| ADV["Advisor<br/>3 x 3 grid,<br/>hold filter"]
    MET --> ADV
    ADV --> CMD["FORWARD, SLOW,<br/>LEFT, RIGHT,<br/>UP or STOP"]
    CMD -.-> FC["Flight controller<br/>(not built yet)"]
    classDef todo stroke-dasharray: 5 5
    class FC todo
```

The diagram shows edge mode. The dashed box is not built yet, and neither are live camera and height input.

1. **Two models at once.** The detector and the depth model run at the same time on each frame.
2. **Metres.** In edge mode the flight height turns MiDaS output into metres. In GPU mode the depth model gives metres itself.
3. **Ground removal.** The ground is found and ignored, so a road or a lawn does not count as an obstacle.
4. **Advisor.** The picture is split into a 3 x 3 grid. The centre is the flight path: an obstacle closer than 20 m gives
   SLOW, and closer than 10 m gives a turn to a free side, UP or STOP. A person counts as blocking closer than 15 m. A
   safety margin of 1.5 is applied to all these limits.
5. **Hold filter.** A new command must repeat for 3 frames before it is shown. STOP acts at once.

If the height is missing or no ground is found in edge mode, the command is STOP.

| Part | What is used |
|---|---|
| Laptop | Python 3.12, NVIDIA TensorRT, 16-bit models |
| RB5 | C++14, Qualcomm SNPE: depth on the GPU in 16-bit, detector on the DSP in 8-bit |
| Models | exchanged as ONNX files |

Each model is explained in [docs/architecture.md](docs/architecture.md).

## Experiments

Commands were scored on AirSim flights with exact true depth, almost all at about 2.7 m height. Each score compares the
command from the estimated depth with the command from the true depth:

- **Same:** both give the same command.
- **Unsafe:** the estimate says go when the way is blocked.
- **Too careful:** the estimate says blocked when the way is free.

The experiments use different numbers of frames, so compare rows within a table, not between tables.

### 1. Which depth model gives the best commands?

2,187 AirSim frames, safety margin 1.5. Speed is for the whole program with YOLOX-Nano on the laptop.

| Depth model | Same | Unsafe | Too careful | Speed |
|---|---|---|---|---|
| **Video Depth Anything Small, one frame at a time** | 78% | 2.1% | 5.4% | 49.9 FPS |
| Depth Anything V2 Small | 70% | 6.3% | 4.9% | 61.7 FPS |
| Video Depth Anything Small, streaming | 69% | 5.8% | 5.1% | 14.0 FPS |
| Metric3D v2 Small, 616 x 812 | 28% | 2.6% | 26.6% | 13.1 FPS |

Video Depth Anything gave the best commands. The streaming result is unconfirmed: it scored worse than expected, and our
version was not checked against the original PyTorch code. Details: [docs/depth_comparison.md](docs/depth_comparison.md).

### 2. What runs at 10 FPS on a small board?

Video Depth Anything at full size takes 875 ms per frame on the RB5, far too slow. Smaller inputs and lighter models were
tried, each pair running at a fixed rate:

| Depth model + YOLOX-Tiny | Depth / detector rate | Result on the RB5 |
|---|---|---|
| **MiDaS v2.1 Small, 256 x 256** | 10 / 10 FPS | full 15 minutes, 83 C at most |
| Depth Anything V2 Small, 210 x 280 | 5 / 10 FPS | reached the 85 C stop limit after 3.5 minutes |
| Video Depth Anything Small, 210 x 280 | 5 / 10 FPS | reached the 85 C stop limit after 2.4 minutes |

MiDaS with YOLOX-Tiny was the only tested pair with usable commands that held 10 FPS for both models, so it became the
default. Details: [docs/rb5_ablation.md](docs/rb5_ablation.md).

### 3. How much does the flight height matter?

It helps a lot. Rescaling with the known height cut the distance error between 1 and 20 m:

| Depth model | As it comes | With the flight height |
|---|---|---|
| Video Depth Anything Small | 62 to 70% (reads too far) | 8% |
| Depth Anything 3 Metric Large | 46 to 48% (reads too near) | 7 to 8% |

MiDaS cannot give metres without it. On the newer flights, using its output from the RB5, a height that is 0.5 m wrong
changed little: 75 to 76% same command, against 79%. Camera tilt matters more: 3 degrees of uncorrected tilt in the worse
direction dropped it from 78% to 47%.

### 4. How good can it get with a real GPU?

756 AirSim frames, older flights / newer flights:

| Detector + depth model | Same | Unsafe | Too careful | Person AP50 | Time per frame |
|---|---|---|---|---|---|
| YOLOX-Tiny + MiDaS Small (edge mode) | 70.3 / 69.2% | 3.6 / 2.5% | 7.2 / 3.5% | 68.8 | 6.4 ms |
| RF-DETR Medium 576 + Video Depth Anything Small | 77.9 / 83.3% | 1.8 / 0.4% | 5.8 / 0.6% | 86.5 | 32.8 ms |
| **RF-DETR Large 896 + Video Depth Anything Small (GPU mode)** | 77.9 / 83.3% | 1.8 / 0.4% | 5.8 / 0.6% | 90.4 | 51.4 ms |
| RF-DETR Large 896 + Depth Anything 3 Metric Large | 73.6 / 85.6% | 1.4 / 0.6% | 6.9 / 2.3% | 90.4 | 214.1 ms |

Times cover image preparation, both models and the command, but not reading the picture; the 171 FPS above
comes from a separate run of the whole program on a video. Commands were scored from depth
only, so a better detector does not change them here. Its gain is range: between 20 and 45 m, RF-DETR Large found 43 of 60
people and YOLOX-Tiny found 1. Depth Anything 3 is about 12 times bigger but did not clearly improve the commands.
Details: [docs/best_accuracy.md](docs/best_accuracy.md).

## Results

### On the RB5

The complete edge pipeline ran on the board with 640 x 480 recorded frames at 10 per second:

| Measurement | Result |
|---|---|
| Speed | 10.0 FPS for the full 15 minutes: 9,000 frames, 1 late |
| Frame to command | 84 ms median, 103 ms worst |
| Program memory / GPU memory | 247 / 101 MB |
| Highest temperature | 83.8 C, still creeping up at the end |
| Commands on 480 newer frames | 77% same, 0.6% unsafe, 5.4% too careful |

### On the laptop

GPU mode gives clearly better commands and finds far more people, for about 9 times less speed (19 against 171 FPS). It
needs no flight height.

### Limits

- **Simulation only.** All command scores come from simulated flights with an exact height. Real flight is not tested.
- **Height source.** A real barometer drifts and measures height above take-off, not above the ground below.
- **Flat ground.** Edge mode needs fairly flat ground in view. Slopes and hidden ground are not tested.
- **Uneven results.** On the weakest flight, edge mode matched the true-depth command in only 14% of frames.
- **Heat.** The RB5 was still warming up slowly after 15 minutes, so longer flights are not proven.

### Not built yet

- Live camera capture.
- Live height and pitch from the drone. The camera is assumed fixed to the drone, so pitch is needed for every frame.
- The link to a flight controller.
- Tests on real flights.

## Documentation

| Document | What is in it |
|---|---|
| [docs/setup.md](docs/setup.md) | installation, tests and repository layout |
| [docs/usage.md](docs/usage.md) | how to run everything |
| [docs/architecture.md](docs/architecture.md) | the pipeline and each model |
| [docs/depth_comparison.md](docs/depth_comparison.md) | comparison of depth models |
| [docs/rb5_ablation.md](docs/rb5_ablation.md) | experiments on the RB5 |
| [docs/best_accuracy.md](docs/best_accuracy.md) | best accuracy on a laptop GPU |
| [docs/yoloe_test.md](docs/yoloe_test.md) | a test of another detector, YOLOE-26n |
| [docs/rb5_test.md](docs/rb5_test.md) | preparing and running the models on the RB5 |
| [docs/datasets.md](docs/datasets.md) | test data: AirSim, TartanAir, DIODE and COCO |
| [docs/airsim_recording.md](docs/airsim_recording.md) | how the simulated flights were recorded |

## Licence

The code in this repository is under the Apache License 2.0 (see [LICENSE](LICENSE)).
Model weights, upstream code and datasets are not included and keep their own licences:
see [models/README.md](models/README.md), [third_party/README.md](third_party/README.md) and
[docs/datasets.md](docs/datasets.md). In particular, Depth Anything V2 ViT-B weights are CC BY-NC 4.0 (non-commercial),
and many COCO images are under non-commercial Flickr licences.
