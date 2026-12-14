"""Quilt dynamic temporal acceptance: projection oracle, reset policy, PT means.

Run with a Python environment containing numpy/OpenEXR. Mogwai is always reaped.
Results are retained in a fresh directory; no existing benchmark data is removed.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import numpy as np
import OpenEXR

ROOT = Path(__file__).resolve().parents[2]
EXE = ROOT / "build/windows-ninja-msvc/bin/Release/Mogwai.exe"


def render(out, name, **config):
    directory = out / name
    directory.mkdir()
    env = {k: v for k, v in os.environ.items() if not k.startswith("LF_")}
    env.update({"LF_" + key: str(value) for key, value in config.items()})
    env["LF_OUTPUT"] = str(directory)
    with (directory / "process.log").open("w") as log:
        completed = subprocess.run([str(EXE), "--headless", "--device-type", "d3d12", "--script",
            str(ROOT / "tests/light_field/render_quilt_motion.py")], cwd=ROOT, env=env,
            stdout=log, stderr=subprocess.STDOUT, timeout=1800)
    assert completed.returncode == 0, directory / "process.log"
    assert "QUILT_MOTION_COMPLETE" in (directory / "process.log").read_text()
    return directory


def basis(camera):
    position = np.array(camera["position"])
    forward = np.array(camera["target"]) - position
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, camera["up"])
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    return position, right, up, forward, camera["frameHeight"] / (2 * camera["focalLength"])


def check_plane(directory, reverse=False, dynamic=True):
    frames = json.loads((directory / "frames.json").read_text())
    errors = []
    for index, frame in enumerate(frames):
        width, height = frame["size"]
        tx, ty = width // 11, height // 6
        yy, xx = np.mgrid[:height, :width]
        view = (5 - yy // ty) * 11 + xx // tx
        baseline = (view - 32.5) * (-.018 if reverse else .018)
        uv = np.stack(((xx % tx + .5) / tx, (yy % ty + .5) / ty), -1)
        position, right, up, forward, scale = basis(frame["camera"])
        origin = position + baseline[..., None] * right
        direction = ((uv[..., 0] * 2 - 1) * scale * tx / ty - baseline / 1.2)[..., None] * right
        direction += (1 - 2 * uv[..., 1])[..., None] * scale * up + forward
        time = frame["time"]
        point = origin + direction * ((.3 * time - origin[..., 1]) / direction[..., 1])[..., None]
        previous = frames[max(0, index - 1)]
        point += (previous["time"] - time) * np.array([.4, .3, .2])
        p, r, u, f, s = basis(previous["camera"])
        displacement = point - p - baseline[..., None] * r
        depth = displacement @ f
        expected_uv = np.stack((.5 + .5 * ((displacement @ r) / depth + baseline / 1.2) / (s * tx / ty),
            .5 - .5 * (displacement @ u) / depth / s), -1)
        motion = np.fromfile(directory / f"motion-{frame['frame']}.f32", dtype="<f4").reshape(height, width, 2)
        error_px = np.abs((motion - (expected_uv - uv)) * [tx, ty])
        assert np.isfinite(motion).all()
        error = float(error_px.max())
        assert error < .002, (index, error)  # Independent world/projection arithmetic, <1/500 pixel.
        errors.append(error)
        stats = frame["statistics"]
        assert stats["quiltMotionVectorFormat"] == "RG32Float"
        assert stats["quiltMotionVectorBytes"] == width * height * 8
        expected_reuse = index not in (0, 5, 7) and dynamic
        if expected_reuse:
            assert stats["temporalDomains"] > .8 * width * height, (index, stats["temporalDomains"])
            assert stats["temporalForwardShifts"] > 0 and stats["temporalReverseShifts"] > 0
        elif index in (0, 5, 7) or not dynamic:
            # The hold after motion still updates animation buffers. Static
            # mode must reset whenever Falcor reports GeometryMoved.
            assert stats["temporalDomains"] == 0, (index, stats["temporalDomains"])
    return {"maxMotionErrorPixels": max(errors), "motionErrorPixelsPerFrame": errors,
        "temporalDomains": [f["statistics"]["temporalDomains"] for f in frames]}


def image(path):
    return next(iter(OpenEXR.File(str(path)).channels().values())).pixels[..., :3].astype(np.float64)


def compare_reference(reference, restir, runs):
    def regions(directory):
        values = []
        for run in range(runs):
            im = image(next(directory.glob(f"run-{run}-frame-5.*PathTracer.color*.exr")))
            assert np.isfinite(im).all() and (im >= 0).all() and im.max() > 0
            # Match corresponding local-view regions across all 66 views.
            tile = im.reshape(6, 12, 11, 16, 3).transpose(0, 2, 1, 3, 4).reshape(66, 12, 16, 3)
            values.append([tile[:, y:y+6, x:x+8].mean(axis=(0, 1, 2)) for y in (0, 6) for x in (0, 8)])
        return np.array(values)
    a, b = regions(reference), regions(restir)
    difference = b.mean(axis=0) - a.mean(axis=0)
    se = np.sqrt(a.var(axis=0, ddof=1) / runs + b.var(axis=0, ddof=1) / runs)
    z = np.abs(difference) / np.maximum(se, 1e-8)
    result = {"independentRuns": runs, "maxZ": float(z.max()), "meanReference": a.mean(axis=(0, 1)).tolist(),
        "meanReSTIR": b.mean(axis=(0, 1)).tolist(), "passed": bool((z < 5).all())}
    frames = json.loads((restir / "frames.json").read_text())
    assert all(f["statistics"]["temporalForwardShifts"] > 0 for f in frames if f["frame"] > 0)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--runs", type=int, default=32)
    args = parser.parse_args()
    assert args.runs >= 8
    out = args.output.resolve()
    out.mkdir(parents=True)
    report = {}
    for name, reverse, dynamic in (("plane", False, True), ("plane-reversed", True, True), ("plane-static-policy", False, False)):
        directory = render(out, name, REVERSE=int(reverse), DYNAMIC=int(dynamic))
        report[name] = check_plane(directory, reverse, dynamic)
        (out / "report.json").write_text(json.dumps(report, indent=2))
        print(name, report[name], flush=True)
    resets = render(out, "resets", SEQUENCE="resets")
    frames = json.loads((resets / "frames.json").read_text())
    domains = [f["statistics"]["temporalDomains"] for f in frames]
    assert all(domains[i] == 0 for i in (0, 2, 3, 4)) and domains[1] > 0 and domains[5] > 0, domains
    assert all(f["statistics"]["quiltMotionVectorBytes"] == f["size"][0] * f["size"][1] * 8 for f in frames)
    report["resets"] = {"temporalDomains": domains, "passed": True}
    (out / "report.json").write_text(json.dumps(report, indent=2))
    reference = render(out, "reference", RESTIR=0, QUILT_MOTION_SCENE="occlusion", SEQUENCE="transport", RUNS=args.runs)
    for shift in ("Hybrid", "Reconnection"):
        directory = render(out, shift, QUILT_MOTION_SCENE="occlusion", SEQUENCE="transport", RUNS=args.runs, SHIFT=shift)
        report[shift] = compare_reference(reference, directory, args.runs)
        (out / "report.json").write_text(json.dumps(report, indent=2))
        print(shift, report[shift], flush=True)
        assert report[shift]["passed"], report[shift]


if __name__ == "__main__":
    main()
