"""Focused DiscreteNominal integration checks; requires numpy and OpenEXR.

Runs small, sequential D3D12 probes. --baseline may point to a pre-change
render_validation.py capture with the default Gaussian/EPI settings below.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import time

import numpy as np
import OpenEXR

ROOT = Path(__file__).resolve().parents[2]


def image(directory):
    files = list(directory.glob("raw.PathTracer.color.*.exr"))
    assert len(files) == 1, files
    return next(iter(OpenEXR.File(str(files[0])).channels().values())).pixels[..., :3]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="Fresh output directory")
    parser.add_argument("--baseline", type=Path)
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    base = dict(RESTIR="1", REPURPOSE="0", FILTER="Gaussian", NEIGHBORS="JointSpatioAngular",
                JOINT_BUILDER="EPI", JOINT_SELECTION="Weighted", SHIFT="Reconnection",
                VALIDATE_TRANSPORT="1", WIDTH="64", HEIGHT="32", FRAMES="2")
    cases = [
        ("continuous", dict(INTERLACED_VIEW_MODE="Continuous")),
        ("discrete-gaussian", {}),
        ("discrete-indexed", dict(EPI_LOOKUP="Indexed")),
        ("discrete-point", dict(FILTER="Point")),
        ("discrete-box", dict(FILTER="Box")),
        ("discrete-temporal", dict(TEMPORAL="1", CAMERA_STEP="0.001", FRAMES="4")),
        ("mode-switch", dict(INTERLACED_VIEW_MODE="Continuous", TEMPORAL="1", RESET_CASE="view-mode", FRAMES="4")),
        ("discrete-pt", dict(RESTIR="0")),
    ]
    records = []
    for name, overrides in cases:
        folder = out / name
        settings = dict(base, INTERLACED_VIEW_MODE="DiscreteNominal", OUTPUT=str(folder))
        settings.update(overrides)
        env = {k: v for k, v in os.environ.items() if not k.startswith("LF_")}
        env.update({"LF_" + k: v for k, v in settings.items()})
        start = time.monotonic()
        with (out / (name + ".log")).open("w") as log:
            completed = subprocess.run(
                [str(ROOT / "build/windows-ninja-msvc/bin/Release/Mogwai.exe"),
                 "--headless", "--device-type", "d3d12", "--script", "tests/light_field/render_validation.py"],
                cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=300)
        assert completed.returncode == 0, (name, completed.returncode)
        assert "LF_VALIDATION_RENDER_COMPLETE" in (out / (name + ".log")).read_text(), name
        pixels = image(folder)
        assert np.isfinite(pixels).all() and (pixels >= 0).all() and pixels.max() > 0, name
        properties = json.loads((folder / "effective-properties.json").read_text())
        expected_mode = "DiscreteNominal" if name == "mode-switch" else settings["INTERLACED_VIEW_MODE"]
        assert properties["lightFieldOptions"]["interlacedViewMode"] == expected_mode, name
        record = dict(case=name, seconds=time.monotonic() - start, finite=True, nonblank=True,
                      mode=expected_mode, settings=settings)
        if name == "continuous" and args.baseline:
            assert np.array_equal(pixels, image(args.baseline.resolve())), "Continuous changed from baseline"
            record["bitExactBaseline"] = True
        if name == "discrete-indexed":
            assert np.array_equal(pixels, image(out / "discrete-gaussian")), "EPI lookup images differ"
            record["bitExactArithmetic"] = True
        if name == "discrete-gaussian":
            assert not np.array_equal(pixels, image(out / "continuous")), "Mode did not change rendered rays"
        records.append(record)
        (out / "results.json").write_text(json.dumps(records, indent=2))
        print("PASS", name, flush=True)


if __name__ == "__main__":
    main()
