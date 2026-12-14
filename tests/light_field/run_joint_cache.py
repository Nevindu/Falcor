"""Runs the native renderer, then compares cached/uncached HDR realizations."""
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json
import os
import subprocess
import numpy as np
import OpenEXR

root = Path(__file__).resolve().parents[2]
out = root / "build/lf-validation" / ("joint-cache-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"))
out.mkdir(parents=True, exist_ok=False)
print("OUTPUT", out, flush=True)
env = {k: v for k,v in os.environ.items() if not k.startswith("LF_")}
env["LF_CACHE_OUTPUT"] = str(out)
sources = list((root / "Source/Modules/ReSTIRPathTracing").glob("*.slang"))
for p in sources:
    deployed = root / "build/windows-ninja-msvc/bin/Release/shaders/ReSTIRPathTracing" / p.name
    assert p.read_bytes() == deployed.read_bytes(), p
(out / "source-hashes.json").write_text(json.dumps({str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}, indent=2))
with (out / "process.log").open("w") as log:
    result = subprocess.run([str(root / "build/windows-ninja-msvc/bin/Release/Mogwai.exe"), "--headless",
        "--device-type", "vulkan", "--script", str(root / "tests/light_field/render_joint_cache.py")],
        cwd=root, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=1800)
assert result.returncode == 0, out / "process.log"
records = json.loads((out / "records.json").read_text())
pairs, previous = [], {}
for r in records:
    path = next(out.glob(r['name'] + ".*PathTracer.color*.exr"))
    image = next(iter(OpenEXR.File(str(path)).channels().values())).pixels[..., :3]
    assert np.isfinite(image).all() and np.all(image >= 0) and np.any(image > 0), path
    key = (r['case'], r['frame'])
    if not r['cached']: previous[key] = image
    else:
        reference = previous.pop(key)
        # Changing a geometry cache must not change samples or transport.
        assert np.array_equal(reference, image), (r['name'], float(np.max(np.abs(reference - image))))
        pairs.append(dict(case=r['case'], stage=r['stage'], exact=True))
assert len(pairs) == 45 and not previous
(out / "report.json").write_text(json.dumps(dict(passed=True, exactHDRComparisons=pairs,
    processReaped=True, validation='Cached versus full uncached search; transport diagnostics and cache invalidation checked on GPU'), indent=2))
print("CACHE_VALIDATION_PASS", len(pairs), flush=True)
