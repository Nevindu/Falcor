"""Short native shift-cost ablations; approximations are diagnostic, never accepted renders.

Run with no other renderer using this deployment. Only deployed shader files are
temporarily changed, with byte-for-byte restoration in finally. Source is untouched.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

import numpy as np
import OpenEXR

ROOT = Path(__file__).resolve().parents[2]
DEPLOY = ROOT / "build/windows-ninja-msvc/bin/Release"
parser = argparse.ArgumentParser()
parser.add_argument("cases", nargs="+",
    choices=["baseline", "ray-fp32", "geometry-fp32", "no-validation-code"])
args = parser.parse_args()
out = ROOT / "build/lf-shift-probes" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
out.mkdir(parents=True, exist_ok=False)
print("SHIFT_PROBE_DIRECTORY", out, flush=True)
files = {name: DEPLOY / "shaders/ReSTIRPathTracing" / name for name in
    ["LightField.slang", "LFGeometry.slang", "LFReuse.cs.slang"]}
backups = {name: path.read_bytes() for name, path in files.items()}
for name, contents in backups.items():
    assert contents == (ROOT / "Source/Modules/ReSTIRPathTracing" / name).read_bytes(), name
    (out / (name + ".original")).write_bytes(contents)
template = (ROOT / "tests/light_field/render_benchmark.py").read_text()
# A probe deliberately uses different deployed shader bytes. Keep both hashes
# in provenance, and retain the exact experimental shader beside each result.
template = template.replace("assert destination.exists() and sha(source) == sha(destination), source",
    "assert destination.exists(), source")
report = []
baseline_rgb = None
try:
    for case in args.cases:
        for name, contents in backups.items(): files[name].write_bytes(contents)
        if case == "ray-fp32":
            name = "LightField.slang"
            original = backups[name].decode()
            start = original.index("    Ray rayAt(")
            end = original.index("    // Invert the continuous ray model", start)
            files[name].write_text(original[:start] + original[start:end].replace("double", "float") + original[end:])
        elif case == "geometry-fp32":
            files["LFGeometry.slang"].write_text(backups["LFGeometry.slang"].decode().replace("double", "float"))
        elif case == "no-validation-code":
            original = backups["LFReuse.cs.slang"].decode()
            assert original.count("if (gValidateTransport && J > 0.f)") == 1
            files["LFReuse.cs.slang"].write_text(original.replace("if (gValidateTransport && J > 0.f)",
                "if (false && gValidateTransport && J > 0.f)"))
        directory = out / case
        directory.mkdir()
        for name, path in files.items(): (directory / name).write_bytes(path.read_bytes())
        script = directory / "render.py"
        script.write_text(template)
        env = {k: v for k,v in os.environ.items() if not k.startswith("LF_")}
        env.update(LF_BENCH_OUTPUT=str(directory), LF_BENCH_WORKLOAD="legacy", LF_BENCH_STAGES="1",
            LF_BENCH_CACHE="1", LF_BENCH_WARMUP="2", LF_BENCH_FRAMES="3")
        start = time.perf_counter()
        with (directory / "process.log").open("w") as log:
            result = subprocess.run([str(DEPLOY / "Mogwai.exe"), "--headless", "--device-type", "vulkan",
                "--script", str(script)], cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=240)
        (directory / "process-result.json").write_text(json.dumps(dict(exitCode=result.returncode,
            processReaped=True, seconds=time.perf_counter()-start)))
        assert result.returncode == 0, directory / "process.log"
        rows = json.loads((directory / "frame-times.json").read_text())
        times = [r["wallMilliseconds"] for r in rows if r["phase"] == "measured"]
        profiler = json.loads((directory / "profiler.json").read_text())
        events = {k: float(np.mean(v["records"])) for k,v in profiler["events"].items() if k.endswith("/gpu_time")}
        rgb = next(iter(OpenEXR.File(str(next(directory.glob("native-raw.*.exr")))).channels().values())).pixels[..., :3]
        assert rgb.shape == (2560,1440,3) and np.isfinite(rgb).all() and np.any(rgb > 0)
        if case == "baseline": baseline_rgb = rgb.copy()
        row = dict(case=case, diagnosticOnly=case != "baseline", wallMeanMs=float(np.mean(times)),
            wallSamplesMs=times, gpuEvents=events,
            statistics=json.loads((directory / "statistics.json").read_text()),
            exactHDR=None if baseline_rgb is None else bool(np.array_equal(rgb, baseline_rgb)),
            processReaped=True)
        report.append(row)
        (out / "report.json").write_text(json.dumps(report, indent=2))
        print(case, json.dumps({"wallMs": row["wallMeanMs"], "exactHDR": row["exactHDR"],
            "stages": {k.split('/')[-2]: v for k,v in events.items() if "LF spatial angular reuse/" in k}}), flush=True)
finally:
    for name, contents in backups.items(): files[name].write_bytes(contents)
    restored = all(files[name].read_bytes() == data for name,data in backups.items())
    (out / "restoration.json").write_text(json.dumps({"restored": restored,
        "sha256": {name: hashlib.sha256(data).hexdigest() for name,data in backups.items()}}, indent=2))
    assert restored
