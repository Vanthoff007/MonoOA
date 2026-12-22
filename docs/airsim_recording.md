# Recording forward-view test flights in AirSim (round 2: 2.5 to 3 m)

This guide stands on its own: it needs only the simulator, Python with numpy (for the height
check) and, optionally, ffmpeg. It does not use any code from the obstacle-avoidance project.
The recordings are copied over to that project afterwards, where they are scored.

It works with **Project AirSim** (used for the first round) and with classic **AirSim**. Where the
two differ, both are given.

**Goal:** the same 8 flights as round 1, at **2.5 to 3 m above the ground**, with a camera that
looks straight ahead. For every frame, record the colour image **and** the true depth. These runs
become the fixed test set that is re-scored after every change, so the height must be measured,
steady, and written down.

**Why a second round:** in round 1 the drone flew at 0.4 to 1.5 m, not the 2 to 3 m planned.
Take-off ended about 1.5 m above the ground (not 3 m as assumed), the script then descended
further, and recording began before the descent had finished. Keep the round-1 runs as they are
(a separate low-height set); this round does not replace them.

## 1. Camera and output (same as round 1; do not change)

| Setting | Value | Why |
|---|---|---|
| Image size | 640 x 480 | Same size as the videos the pipeline is tested on |
| Horizontal field of view | 90 degrees | Gives focal length fx = fy = 320 px, centre cx = 320, cy = 240 |
| Camera | `front_center`, level (no pitch or roll) | Looks straight ahead |
| Image type 0 | colour PNG | What the pipeline sees |
| Image type 1 | `DepthPlanar`, float32 metres (`.pfm`) | True depth, for scoring |
| Frame rate | as high as the PC allows (25 asked) | 11 to 16 fps was fine in round 1 |

Output layout per run folder (same as round 1):

- `images/img_front_center_0_<time>.png`: colour
- `images/img_front_center_1_<time>.pfm`: true depth, same `<time>` as its colour frame
- `airsim_rec.txt`: one row per frame: time, position x y z (NED, metres), orientation quaternion
  w x y z, colour file name

**Project AirSim:** keep the round-1 robot config (camera `front_center`, 640 x 480, FOV 90,
colour + DepthPlanar float, gimbal holding roll and pitch) and the round-1 recorder that writes
the layout above. Only the height handling changes (section 2).

**Classic AirSim:** put this in `settings.json` (`~/Documents/AirSim/`, the executable's folder,
or the path given with `-settings`; merge into an existing file):

```json
{
  "SettingsVersion": 1.2,
  "SimMode": "Multirotor",
  "CameraDefaults": {
    "CaptureSettings": [
      { "ImageType": 0, "Width": 640, "Height": 480, "FOV_Degrees": 90 },
      { "ImageType": 1, "Width": 640, "Height": 480, "FOV_Degrees": 90 }
    ]
  },
  "Recording": {
    "RecordOnMove": false,
    "RecordInterval": 0.04,
    "Cameras": [
      { "CameraName": "front_center", "ImageType": 0, "PixelsAsFloat": false, "Compress": true },
      { "CameraName": "front_center", "ImageType": 1, "PixelsAsFloat": true, "Compress": false }
    ]
  }
}
```

## 2. Height: set it from a measurement, then check it

Do not assume where take-off ends; it differs between simulators and maps. Instead:

1. Take off and hover over open, flat road at the start point.
2. **Measure** the height above the ground, either:
   - from one true-depth frame, with the check in section 3 (works in both simulators), or
   - from the z difference to the drone standing on the ground at that spot
     (height = z on the ground minus z in the air; z points down).
3. **Move** to the target height. In NED, up is negative z:
   `z_target = z_now + (measured_height - target_height)`. Use a target of 2.75 m (the middle of
   2.5 to 3 m).
4. **Settle:** wait until z changes by less than 5 cm over 1 s, then measure again. Start
   recording only when the measured height is 2.5 to 3.0 m.
5. Fly at constant z (a velocity command that holds z), so the height stays the same for the
   whole run.

**Project AirSim:** after `takeoff_async`, read `get_ground_truth_pose()["translation"]["z"]`,
measure the height (section 3 on a captured depth frame), compute `z_target` as above,
`move_to_position_async` to it, run the settle loop, then start recording and fly with
`move_by_velocity_z_async` at that z. Do not use a fixed "take-off ends at 3 m" offset.

**Classic AirSim**, with its Python client (a sketch, not run; check against your version):

```python
import time
import airsim

TARGET_M, SPEED_MS, SECONDS = 2.75, 3.0, 25.0

c = airsim.MultirotorClient()
c.confirmConnection(); c.enableApiControl(True); c.armDisarm(True)

def z_now():
    return c.getMultirotorState().kinematics_estimated.position.z_val

z_ground = z_now()                      # standing on the ground at the start point
c.takeoffAsync().join()
c.moveToZAsync(z_ground - TARGET_M, 1.0).join()
for _ in range(20):                     # settle: z steady within 5 cm over 1 s
    z0 = z_now(); time.sleep(1.0)
    if abs(z_now() - z0) < 0.05:
        break
print(f"height above the start point: {z_ground - z_now():.2f} m")
z_fly = z_now()
c.startRecording()
c.moveByVelocityZBodyFrameAsync(SPEED_MS, 0, z_fly, SECONDS).join()   # straight, constant z
c.stopRecording()
c.hoverAsync().join(); c.landAsync().join()
c.armDisarm(False); c.enableApiControl(False)
```

## 3. Height check from the true depth

With a level camera over flat road, a pixel in row `v` below the image centre sees the road at
depth `d`, and the camera height is `h = d * (v - 240) / 320`. This script reads the `.pfm` files
of a run and prints the height per frame, from the bottom rows of the centre third of the image
(where the road is, as long as no obstacle is in the way). Save it as `height_check.py`:

```python
"""Camera height above the road from DepthPlanar .pfm frames (640 x 480, 90 deg FOV, level).
Usage: python height_check.py <run folder>   (reads <run>/images/*_1_*.pfm)"""
import sys
from pathlib import Path
import numpy as np

FY, CY = 320.0, 240.0              # 90 degree horizontal FOV at 640 x 480

def read_pfm(path):
    with open(path, "rb") as f:
        if f.readline().strip() != b"Pf":
            raise ValueError(f"{path}: not a single-channel PFM")
        w, h = map(int, f.readline().split())
        scale = float(f.readline())
        data = np.fromfile(f, "<f4" if scale < 0 else ">f4", w * h)
    return np.flipud(data.reshape(h, w))

def height(depth):
    rows = np.arange(400, 480)                       # bottom 80 rows
    d = depth[rows, 213:427]                         # centre third of the width
    h = d * ((rows[:, None] + 0.5 - CY) / FY)
    h = h[(d > 0) & (d < 50)]
    return float(np.median(h)) if h.size else float("nan")

frames = sorted(Path(sys.argv[1]).glob("images/*_1_*.pfm"),
                key=lambda p: int(p.stem.rsplit("_", 1)[1]))
hs = [height(read_pfm(p)) for p in frames]
for i, h in enumerate(hs[:25]):
    print(f"frame {i:3d}: {h:.2f} m")
print(f"first 25 frames: min {np.nanmin(hs[:25]):.2f}, median {np.nanmedian(hs[:25]):.2f}, "
      f"max {np.nanmax(hs[:25]):.2f} m ({len(hs)} frames in the run)")
```

Late frames of an approach show the obstacle in the bottom rows, so trust the first part of the
run (open road ahead). If the road is not flat or not visible there, measure on a nearby flat
spot instead and write that in the notes.

## 4. Do one test run first

Record **`nb_extra_clear_street`** first (Neighborhood, clear street, same start as round 1),
then run the height check on it. Go ahead with the other runs only if:

- the first 25 frames all read 2.5 to 3.0 m (no drift at the start: the descent or climb has
  finished before recording), and
- the colour frames look level (horizon straight, in the middle of the image on open ground).

## 5. Runs to record (same routes as round 1)

Use the same maps, start positions, headings and speeds as round 1 (copy them from the round-1
`notes.txt` files), so height is the only thing that changes. 20 to 40 s each, or until 2 s after
touching the obstacle.

| Folder name | Map | Run | What a good avoidance system should do |
|---|---|---|---|
| `ce_run1_wall` | CityEnviron | Straight at a building wall | Keep going, slow near 20 m, turn, climb or stop near 10 m |
| `ce_run2_street` | CityEnviron | Down a clear street | Keep going most of the time |
| `ce_run3_lamp_post` | CityEnviron | Toward a street lamp post in the path | Slow down, then turn: thin object |
| `nb_run4_tree` | Neighborhood | Toward a single tree, open on one side | Turn toward the open side |
| `nb_run5_conifer_row` | Neighborhood | Toward a row of conifers | Turn through a gap, climb or stop |
| `nb_run5b_house_row` | Neighborhood | Toward houses behind a wall and hedge, no gap | Climb or stop |
| `nb_run6_fence` | Neighborhood | Toward the low picket fence | See below |
| `nb_extra_clear_street` | Neighborhood | 120 m down a clear street | Keep going |

**Low obstacles at the new height.** At 2.5 to 3 m the camera can be above a low fence or
hedge, and the drone flies over it. Check the first frame: an obstacle that blocks the drone must
reach above the middle row of the image (the camera's own height in level flight).

- If it does not (likely for the picket fence): still record the run as it is and write
  "drone passes over" in its notes; the right command there is to keep going. Then record one
  extra run, `nb_run6b_tall_hedge`, toward something about 3 to 5 m tall with open sky above it
  (a tall hedge, garden wall or shed), where the right command is to climb.
- Do the same check for the conifers, the house row and the lamp post. If one no longer blocks
  the path, note it and pick a start where it does.

## 6. What to hand over

For each run, keep the folder **as it is** (`images/`, `airsim_rec.txt`) with the folder name
from the table, and add `notes.txt` with:

- map, run name, start position x y (NED m) and heading (degrees), speed
- **measured height**: min, median and max over the first 25 frames from section 3, and how the
  target z was set
- frames and duration, frame rate
- start distance to the obstacle, and what it hit (if anything)
- anything unusual (drone passes over the obstacle, drifted, camera tilted, crash)

Then zip **all run folders** (not just videos: the scoring needs the depth and poses) into one
file under a new name, for example `MonoOA-airsim-3m.zip`, so it does not overwrite the round-1
zip. If the zip has to be split, say that the parts must be joined.

Optional, to watch a run (inside the run folder):

```bash
ffmpeg -framerate 13 -pattern_type glob -i 'images/img_front_center_0_*.png' -c:v libx264 -pix_fmt yuv420p run.mp4
```

## Checklist

- [ ] Camera as in section 1 (640 x 480, 90 degrees, level, colour + float depth, `front_center`)
- [ ] Height set from a measurement, settle check passed before each recording
- [ ] Test run `nb_extra_clear_street` reads 2.5 to 3.0 m from the first frame
- [ ] All 8 runs, same routes and speeds as round 1 (plus `nb_run6b_tall_hedge` if the fence is passed over)
- [ ] Each run folder named as in the table, with `notes.txt` including the measured height
- [ ] Equal numbers of `.png` and `.pfm` files in each `images/`
- [ ] Everything zipped as `MonoOA-airsim-3m.zip` (round-1 zip kept)
