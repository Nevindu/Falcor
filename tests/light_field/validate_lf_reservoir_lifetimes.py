"""Check saved LF reservoir lifetime ablations without launching a renderer.

Usage: python validate_lf_reservoir_lifetimes.py <run directory>
Each arm must have a quality-0 and a profile-0 job in <run directory>/jobs.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def validate(root):
    arms = {"Baseline": (False, False), "ColorOnly": (True, False),
            "FusedInit": (False, True), "Both": (True, True)}
    baseline = root / "jobs" / "Baseline-quality-0"
    scores = read(baseline / "scores.json")
    assert scores and len({s["seed"] for s in scores}) == len(scores)
    expected = read(baseline / "effective-properties.json")
    assert not expected["reSTIRPathTracingOptions"]["useTemporalResampling"]
    assert expected["lightFieldOptions"]["interlacedReuseTarget"] == "LuminanceRGB"
    original_bytes = read(baseline / "stats.json")["reservoirBankBytes"]
    image = np.load(baseline / "final-linear.npy")
    assert image.dtype == np.float32 and image.ndim == 3 and image.shape[-1] == 3
    assert np.isfinite(image).all()
    for mode, (color, fuse) in arms.items():
        for role in ("quality", "profile"):
            job = root / "jobs" / f"{mode}-{role}-0"
            done = read(job / "completion.json")
            assert done["complete"] and done[role] and not done["temporal"], job
            assert read(job / "scene-state.json") == read(baseline / "scene-state.json"), job
            assert read(job / "device.json") == read(baseline / "device.json"), job
            expected["lightFieldOptions"].update(
                colorOnlyFinalGather=color, fusePointInitialization=fuse, profileReuseStages=(role == "profile")
            )
            assert read(job / "effective-properties.json") == expected, job
            stats = read(job / "stats.json")
            assert stats["conditionalPhysicalChannelShading"] and stats["temporalDispatchesThisFrame"] == 0, job
            assert (stats["colorOnlyFinalGather"], stats["fusePointInitialization"]) == (color, fuse), job
            assert stats["reservoirBankBytes"] * 4 == original_bytes * (3 if fuse else 4), job
            assert read(job / "repeat.json")["sha256"] == scores[-1]["sha256"], job
            if role == "profile":
                events = read(job / "profiler.json")["events"]
                assert any(k.endswith("/LF reservoir gather/gpu_time") for k in events), job
                assert any(k.endswith("/LF initialize targets/gpu_time") for k in events) == (not fuse), job
            else:
                actual = read(job / "scores.json")
                assert done["frames"] == len(scores) == len(actual), job
                for a, b in zip(scores, actual):
                    for key in ("seed", "sha256", "forward", "reverse"):
                        assert a[key] == b[key], (job, a["seed"], key)
                frame = np.load(job / "final-linear.npy")
                assert frame.dtype == image.dtype and frame.shape == image.shape, job
                assert hashlib.sha256(frame.tobytes()).hexdigest() == actual[-1]["sha256"], job
                np.testing.assert_array_equal(frame.view(np.uint32), image.view(np.uint32))
        print(f"{mode} passed {len(scores)} paired seeds, retained RGB bits, bank size and dispatch checks")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    validate(parser.parse_args().run)
