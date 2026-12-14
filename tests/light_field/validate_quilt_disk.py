"""Focused quilt EPI-disk render/selection checks; requires numpy and OpenEXR.

Use --interlaced-reference with a pre-change run_validation.py transport capture
of CombinedSpatioAngular, DirectInterlaced-Point-motion and
DirectInterlaced-Gaussian-emitter to also verify exact interlaced preservation.
"""
from pathlib import Path
import argparse
import json
import os
import subprocess

import numpy as np
import OpenEXR

ROOT = Path(__file__).resolve().parents[2]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--device-type", choices=("d3d12", "vulkan"), default="d3d12")
parser.add_argument("--interlaced-reference", type=Path)
args = parser.parse_args()
out = args.output.resolve()
out.mkdir(parents=True, exist_ok=False)
exe = ROOT / "build/windows-ninja-msvc/bin/Release/Mogwai.exe"
base_env = {k: v for k, v in os.environ.items() if not k.startswith("LF_")}
report = []


def image(directory):
    path = next(directory.glob("*PathTracer.color*.exr"))
    return next(iter(OpenEXR.File(str(path)).channels().values())).pixels[..., :3]


def render(name, **overrides):
    directory = out / name
    directory.mkdir()
    config = dict(REPRESENTATION="Quilt", RESTIR=1, NEIGHBORS="QuiltEPIDisk",
                  WIDTH=352, HEIGHT=192, SPATIAL_RADIUS=4, QUILT_VIEW_COUNT=0,
                  SHIFT="Reconnection", FILTER="Point", TEMPORAL=0,
                  ADVANCE_SEED=1, FRAMES=3, VALIDATE_TRANSPORT=0,
                  NEIGHBOR_DIAGNOSTIC_SAMPLES=2048, REUSE_SCHEDULE="Direct",
                  OUTPUT=str(directory))
    config.update(overrides)
    env = dict(base_env, **{"LF_" + k: str(v) for k, v in config.items()})
    with (directory / "process.log").open("w") as log:
        process = subprocess.run([str(exe), "--headless", "--device-type", args.device_type,
                                  "--script", str(ROOT / "tests/light_field/render_validation.py")],
                                 cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=1200)
    assert process.returncode == 0, directory / "process.log"
    hdr = image(directory)
    assert hdr.shape == (int(config["HEIGHT"]), int(config["WIDTH"]), 3)
    assert np.isfinite(hdr).all() and np.all(hdr >= 0) and np.any(hdr > 0)
    if config.get("SCENE_KIND") == "emitter":
        # Known radiance oracle, including invalid slots at disk/tile boundaries.
        assert np.all(hdr[..., [0, 2]] == 0)
        assert np.allclose(hdr[..., 1], 1.0, rtol=1e-5, atol=1e-5)
    meta = json.loads((directory / "neighbors.json").read_text())
    assert meta["slots"] == 6 and meta["rounds"] == 1, meta
    selected = np.fromfile(directory / "neighbors.u32", dtype="<u4").reshape(meta["sampleCount"], 6)
    valid = selected != meta["invalidId"]
    assert valid.any() and np.all(selected[valid] < int(config["WIDTH"]) * int(config["HEIGHT"]))
    width, height = int(config["WIDTH"]), int(config["HEIGHT"])
    tw, th = width // 11, height // 6
    targets = np.arange(meta["sampleCount"]) * meta["sampleStride"]
    own = (5 - (targets // width) // th) * 11 + (targets % width) // tw
    source = np.where(valid, selected, 0)
    views = (5 - (source // width) // th) * 11 + (source % width) // tw
    effective = json.loads((directory / "effective-properties.json").read_text())["lightFieldOptions"]
    count = int(effective["quiltViewCount"]) or 66
    first = np.clip(own.astype(np.int64) - count // 2, 0, 66 - count)
    inside = (views >= first[:, None]) & (views < first[:, None] + count)
    assert np.all(inside[valid]), name
    if count == 66:
        # Six view strata, including both endpoint views, remain addressable.
        assert {0, 65}.issubset(set(views[valid].tolist())), name
        for row, mask in zip(views, valid):
            assert len(set((row[mask] // 11).tolist())) == int(mask.sum()), name
    if count == 1:
        assert np.all((views == own[:, None])[valid]), name
    stats = json.loads((directory / "frame-statistics.json").read_text())
    assert stats[-1]["reuseForwardShifts"] > 0 and stats[-1]["reuseReverseShifts"] > 0
    if config["TEMPORAL"]:
        assert stats[-1]["temporalDomains"] > 0
    row = dict(case=name, passed=True, strictTransport=bool(config["VALIDATE_TRANSPORT"]), validProposals=int(valid.sum()),
               invalidProposals=int((~valid).sum()), sourceViews=sorted(set(views[valid].tolist())))
    report.append(row)
    (out / "report.json").write_text(json.dumps(report, indent=2))
    print(name, "PASS", flush=True)


render("point-all66")
render("gaussian-all66-temporal", FILTER="Gaussian", SHIFT="Hybrid", TEMPORAL=1, CAMERA_STEP=.00025)
render("same-view", QUILT_VIEW_COUNT=1, REUSE_SCHEDULE="Compact")
profile = json.loads((ROOT / "data/light_field/looking_glass_go.json").read_text())
profile["optics"]["reverseViews"] = not profile["optics"]["reverseViews"]
reverse_profile = out / "reverse-profile.json"
reverse_profile.write_text(json.dumps(profile))
render("box-seven-reversed", FILTER="Box", QUILT_VIEW_COUNT=7, CALIBRATION_PROFILE=str(reverse_profile), REUSE_SCHEDULE="Fused")
render("pixel2d-reset-views", FILTER="Gaussian", QUILT_FILTER="Pixel2D", TEMPORAL=1, FRAMES=4, RESET_CASE="quilt-views")
render("reset-radius", TEMPORAL=1, FRAMES=4, RESET_CASE="quilt-radius")
render("emitter-point", SCENE="light_field/validation_transport.pyscene", SCENE_KIND="emitter", VALIDATE_TRANSPORT=1)
render("emitter-gaussian", FILTER="Gaussian", TEMPORAL=1,
       SCENE="light_field/validation_transport.pyscene", SCENE_KIND="emitter", VALIDATE_TRANSPORT=1)

if args.interlaced_reference:
    import sys
    names = ["CombinedSpatioAngular", "DirectInterlaced-Point-motion", "DirectInterlaced-Gaussian-emitter"]
    regression = out / "interlaced"
    subprocess.run([sys.executable, str(ROOT / "tests/light_field/run_validation.py"), "transport",
                    "--device-type", args.device_type, "--case", "^(" + "|".join(names) + ")$",
                    "--output", str(regression)], cwd=ROOT, env=base_env, check=True)
    for name in names:
        before, after = args.interlaced_reference.resolve() / name, regression / name
        assert np.array_equal(image(before), image(after)), name
        old = json.loads((before / "frame-statistics.json").read_text())
        new = json.loads((after / "frame-statistics.json").read_text())
        assert old == new, name
        report.append(dict(case=name, passed=True, exactHDR=True, exactFrameStatistics=True))
    (out / "report.json").write_text(json.dumps(report, indent=2))
    print("INTERLACED_EXACT_MATCH", flush=True)
print("QUILT_DISK_VALIDATION_PASS", out, flush=True)
