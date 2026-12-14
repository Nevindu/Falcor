"""Run the existing PT/ReSTIR/AreaReSTIR render-script tests against HEAD shaders.

Temporarily substitute only deployed shaders, restore them in finally, then
run the working sources. Repository files and the LF reference checkout are
never changed. Run only when no other renderer is using this deployment.
"""
from pathlib import Path
from datetime import datetime, timezone
import json
import subprocess
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
DEPLOY = ROOT / "build/windows-ninja-msvc/bin/Release"
OUT = ROOT / "build/lf-validation" / ("regression-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"))
OUT.mkdir(parents=True, exist_ok=False)
print("REGRESSION_DIRECTORY", OUT, flush=True)
TESTS = ("test_PathTracer.py", "test_PathTracerReSTIRPT.py", "test_PathTracerAreaReSTIR.py")
changed = subprocess.check_output(["git", "diff", "--name-only", "--", "*.slang"], cwd=ROOT, text=True).splitlines()
backups = {}
originals = {}
for name in changed:
    if name.startswith("Source/Modules/ReSTIRPathTracing/"):
        target = DEPLOY / "shaders/ReSTIRPathTracing" / Path(name).name
    elif name.startswith("Source/RenderPasses/PathTracer/"):
        target = DEPLOY / "shaders/RenderPasses/PathTracer" / Path(name).name
    elif name.startswith("Source/Falcor/"):
        target = DEPLOY / "shaders" / name[len("Source/Falcor/"):]
    else:
        continue
    backups[target] = target.read_bytes()
    originals[target] = subprocess.check_output(["git", "show", "HEAD:" + name], cwd=ROOT)


def render(version, test):
    out = OUT / version / Path(test).stem
    out.mkdir(parents=True, exist_ok=True)
    wrapper = out / "run.py"
    wrapper.write_text(f"m.frameCapture.outputDir = {str(out)!r}\nexec(open({test!r}).read())\n")
    with (out / "process.log").open("w") as log:
        result = subprocess.run([str(DEPLOY / "Mogwai.exe"), "--headless", "--device-type", "vulkan", "--script", str(wrapper)],
            cwd=ROOT / "tests/image_tests/renderscripts", stdout=log, stderr=subprocess.STDOUT, timeout=900)
    assert result.returncode == 0, out / "process.log"
    print(version, test, "rendered", flush=True)


try:
    for target, contents in originals.items():
        target.write_bytes(contents)
    for test in TESTS:
        render("HEAD", test)
finally:
    for target, contents in backups.items():
        target.write_bytes(contents)
for test in TESTS:
    render("working", test)

results = []
for test in TESTS:
    baseline = OUT / "HEAD" / Path(test).stem
    files = list(baseline.glob("*.png"))
    assert files, baseline
    for source in files:
        destination = OUT / "working" / Path(test).stem / source.name
        a = np.array(Image.open(source)).astype(np.float64) / 255
        b = np.array(Image.open(destination)).astype(np.float64) / 255
        mse = float(np.mean((a - b) ** 2))
        # tests/testing/core/config.py DEFAULT_TOLERANCE is exactly zero.
        results.append(dict(test=test, image=source.name, mse=mse, tolerance=0, passed=mse == 0))
(OUT / "report.json").write_text(json.dumps(results, indent=2))
assert all(item["passed"] for item in results), results
print("NON_LF_REGRESSION_PASS", flush=True)
