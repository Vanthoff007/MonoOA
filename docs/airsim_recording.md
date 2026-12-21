# Recording forward-view test flights in AirSim

This guide stands on its own: it needs only AirSim (and ffmpeg for the optional video step).
It does not use any code from the obstacle-avoidance project. The recordings are copied over
to that project afterwards, where they are turned into a video and scored.

**Goal:** short flights with a camera that looks straight ahead, in the CityEnviron and
Neighborhood maps. For every frame, record the normal colour image **and** the true depth, so
the obstacle-avoidance pipeline can be checked against the truth later.

## 1. Camera and recording settings

Put this in AirSim's `settings.json`. On Linux AirSim looks for it in `~/Documents/AirSim/`, in
the folder of the AirSim executable, or at the path given with `-settings`. If a
`settings.json` already exists, merge these keys into it.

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

What these settings mean (please do not change them; the pipeline expects them):

| Setting | Value | Why |
|---|---|---|
| Image size | 640 x 480 | Same size as the videos the pipeline is tested on |
| Horizontal field of view | 90 degrees | Gives focal length fx = fy = 320 px, centre cx = 320, cy = 240 |
| Camera | `front_center` | Looks straight ahead |
| Image type 0 | colour PNG | What the pipeline sees |
| Image type 1 | `DepthPlanar`, float (`.pfm`) | True depth in metres, for scoring |
| `RecordInterval` | 0.04 s | Asks for 25 frames per second; the real rate depends on the PC |

## 2. How to fly

- Camera level: no tilt up or down.
- Speed 3 to 5 m/s, steady.
- Height 2 to 5 m above the ground (low, like a car camera: the depth model was trained on road
  scenes).
- One recording per run, 20 to 40 seconds each. Start recording with the **Record** button
  (or the `R` key) and stop it at the end of the run.
- Do not stop or turn just before an obstacle: the point is to see what the system would have
  told the drone to do. Pause the flight or let it touch if needed; the recording is what matters.

## 3. Runs to record

| # | Map | Run | What a good avoidance system should do |
|---|---|---|---|
| 1 | CityEnviron | Straight at a building wall from about 60 m away | Keep going, slow down near 20 m, turn or climb or stop near 10 m |
| 2 | CityEnviron | Down the middle of a clear street | Keep going most of the time |
| 3 | CityEnviron | Toward a street lamp or sign post in the path | Slow down, then turn: tests thin objects |
| 4 | Neighborhood | Toward a single tree with open space on one side | Turn toward the open side |
| 5 | Neighborhood | Toward a row of trees or houses with no gap | Climb or stop |
| 6 | Neighborhood | Toward a low fence or hedge with open sky above | Climb |

The AirSim maps usually have no people, so person detection is not tested by these runs.

## 4. Optional: scripted flights (repeatable)

Flying by hand is fine. For runs that are exactly the same every time, AirSim's Python client
can fly them. This needs the `airsim` Python package in the AirSim environment. It is a sketch
and has not been run; check it against your AirSim version.

```python
import time
import airsim

HEIGHT_M, SPEED_MS, SECONDS = 3.0, 4.0, 15.0

c = airsim.MultirotorClient()
c.confirmConnection()
c.enableApiControl(True)
c.armDisarm(True)
c.takeoffAsync().join()
c.moveToZAsync(-HEIGHT_M, 1.0).join()      # AirSim z points down: negative is up
time.sleep(2)                               # let the drone settle so the camera is level
c.startRecording()
c.moveByVelocityBodyFrameAsync(SPEED_MS, 0, 0, SECONDS).join()   # straight ahead
c.stopRecording()
c.hoverAsync().join()
c.landAsync().join()
c.armDisarm(False)
c.enableApiControl(False)
```

Place the drone facing the obstacle (for example with the `PlayerStart` position in the map, or
`c.simSetVehiclePose(...)`) before running it.

## 5. What to hand over

AirSim saves each recording in its own folder, `~/Documents/AirSim/<date-time>/`, containing:

- `images/img_front_center_0_<time>.png`: colour frames
- `images/img_front_center_1_<time>.pfm`: true depth frames
- `airsim_rec.txt`: the drone's position and orientation per frame

Hand over each run folder **as it is** (do not rename or delete files inside it). Rename only
the folder itself, for example `run1_cityenviron_wall`, and add a short `notes.txt` with:

- map, run number from the table above
- start distance to the obstacle (rough), speed, height
- anything unusual (camera tilted, drone stopped, crash)

Optional, if you want to watch the run: make a video from the colour frames with ffmpeg,
inside the run folder:

```bash
ffmpeg -framerate 25 -pattern_type glob -i 'images/img_front_center_0_*.png' -c:v libx264 -pix_fmt yuv420p run.mp4
```

## Checklist

- [ ] `settings.json` as in step 1 (640 x 480, 90 degrees, colour + float depth, `front_center`)
- [ ] Six runs from step 3, 20 to 40 s each, camera level, 3 to 5 m/s, 2 to 5 m high
- [ ] Each run folder renamed and given a `notes.txt`
- [ ] Each folder has both `.png` and `.pfm` files, in equal numbers
