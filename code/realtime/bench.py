"""Repeatable speed benchmark: run run_video.py several times on the same video and report the
spread, plus everything needed to reproduce the run.

From the project root:
    .venv/bin/python code/realtime/bench.py --video <video> --height 2.7 --repeats 5 --out outputs/realtime/bench.md
Each repeat is a fresh process (same as a real start). With --advise the per-frame command logs of
all repeats are compared: they must be byte-identical. Speed is never exactly the same run to run
(clocks, temperature, other programs); the report gives median, min and max FPS and the machine
state (power source, CPU governor, GPU clocks) so two reports can be compared fairly.
"""
import argparse
import hashlib
import re
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from realtime.depth_engine import DEPTH_MODELS, RELATIVE_MODELS  # noqa: E402
from realtime.modes import DEFAULT_MODE, MODE_HELP, MODES, apply_mode  # noqa: E402
from realtime.sizes import DETECTORS  # noqa: E402

RUNNER = Path(__file__).resolve().parent / "run_video.py"
FPS_RE = re.compile(r"end-to-end: ([0-9.]+) FPS")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _read(path: str) -> str:
    try:
        return Path(path).read_text().strip()
    except OSError:
        return "unknown"


def machine_state() -> dict:
    """Facts that change the speed; 'unknown' where the machine does not report them."""
    state = {"python": sys.version.split()[0],
             "cpu_governor": _read("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor")}
    ac = sorted(Path("/sys/class/power_supply").glob("A*/online"))
    state["on_mains_power"] = _read(str(ac[0])) == "1" if ac else "unknown"
    try:
        q = "name,driver_version,clocks.sm,clocks.max.sm,temperature.gpu,power.draw"
        out = subprocess.run(["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=10, check=True).stdout.strip()
        state["gpu"] = out
    except (OSError, subprocess.SubprocessError):
        state["gpu"] = "unknown"
    try:
        import tensorrt
        state["tensorrt"] = tensorrt.__version__
    except ImportError:
        state["tensorrt"] = "not installed"
    return state


def run_once(args, log: Path) -> tuple:
    cmd = [sys.executable, str(RUNNER), "--video", str(args.video), "--depth-model", args.depth_model,
           "--detector", args.detector, "--precision", args.precision, "--frames", str(args.frames)]
    for flag, value in (("--depth-size", args.depth_size), ("--height", args.height)):
        if value is not None:
            cmd += [flag, str(value)]
    if args.advise:
        cmd += ["--advise", "--log", str(log)]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0:
        raise RuntimeError(f"run_video failed:\n{res.stderr[-2000:]}")
    m = FPS_RE.search(res.stdout)
    if not m:
        raise RuntimeError(f"no FPS line in run_video output:\n{res.stdout[-2000:]}")
    return float(m.group(1)), res.stdout


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--video", type=Path, required=True)
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--frames", type=int, default=0, help="0 = whole video")
    p.add_argument("--mode", default=DEFAULT_MODE, choices=list(MODES), help=MODE_HELP)
    p.add_argument("--depth-model", choices=DEPTH_MODELS)
    p.add_argument("--detector", choices=DETECTORS)
    p.add_argument("--depth-size", default=None, help="default: the first size of the depth model")
    p.add_argument("--height", type=float, help="flight height in metres (needed by midas)")
    p.add_argument("--precision", default="fp16", choices=["fp16", "fp16all", "fp32"])
    p.add_argument("--no-advise", dest="advise", action="store_false",
                   help="benchmark detection + depth only, without the command step")
    p.add_argument("--engines", default="models/trt")
    p.add_argument("--config", default="code/configs/default.yaml")
    p.add_argument("--out", type=Path, help="write a markdown report here")
    a = p.parse_args(argv)
    a.detector, a.depth_model = apply_mode(a.mode, a.detector, a.depth_model)
    if a.depth_model in RELATIVE_MODELS and a.height is None:
        p.error(f"--depth-model {a.depth_model} needs --height")
    if a.repeats < 1:
        p.error("--repeats must be at least 1")
    if not a.video.is_file():
        p.error(f"video not found: {a.video}")

    fps, logs, last = [], [], ""
    with tempfile.TemporaryDirectory() as tmp:
        for i in range(a.repeats):
            f, last = run_once(a, Path(tmp) / f"run{i}.csv")
            fps.append(f)
            if a.advise:
                logs.append(sha256(Path(tmp) / f"run{i}.csv"))
            print(f"repeat {i + 1}/{a.repeats}: {f:.1f} FPS")

    eng = sorted(Path(a.engines).glob(f"*{a.precision}.engine"))
    lines = [f"# Benchmark: {a.video.name}, {a.detector} + {a.depth_model}, {a.repeats} repeats", "",
             f"- FPS median {statistics.median(fps):.1f}, min {min(fps):.1f}, max {max(fps):.1f} "
             f"(all: {', '.join(f'{x:.1f}' for x in fps)})"]
    if a.advise:
        same = len(set(logs)) == 1
        lines.append(f"- Command logs identical across repeats: {'yes' if same else 'NO'} "
                     f"(sha256 {logs[0][:16]})")
    lines += ["", "## Inputs", f"- video sha256 {sha256(a.video)}",
              f"- config sha256 {sha256(Path(a.config))}"]
    lines += [f"- {e.name} sha256 {sha256(e)}" for e in eng]
    lines += ["", "## Machine state"] + [f"- {k}: {v}" for k, v in machine_state().items()]
    lines += ["", "## Last repeat, per stage", "```", last.strip(), "```"]
    text = "\n".join(lines)
    print(text)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(text + "\n")
    return 0 if not a.advise or len(set(logs)) == 1 else 1


if __name__ == "__main__":
    sys.exit(main())
