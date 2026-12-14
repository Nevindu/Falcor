"""Extend an Analytic LF quality capture with matched Indexed renders."""
import argparse
import copy
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import numpy as np
import OpenEXR

ROOT = Path(__file__).resolve().parents[2]
DEPLOY = ROOT / "build/windows-ninja-msvc/bin/Release"
parser = argparse.ArgumentParser()
parser.add_argument("--baseline", required=True, type=Path)
args = parser.parse_args()
baseline = args.baseline.resolve()
settings = json.loads((baseline / "settings.json").read_text())
assert settings["referenceSPP"] == 4096
assert settings["baseConfiguration"]["options"]["lightFieldOptions"]["jointPoolBuilder"] == "Analytic"
out = ROOT / "build/lf-indexed-quality" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
out.mkdir(parents=True, exist_ok=False)
print("INDEXED_QUALITY_DIRECTORY", out, flush=True)

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def provenance():
    hashes = {}
    for folder, prefix in [("Source/Modules/ReSTIRPathTracing", "ReSTIRPathTracing"),
                           ("Source/RenderPasses/PathTracer", "RenderPasses/PathTracer")]:
        for source in (ROOT / folder).glob("*.slang"):
            deployed = DEPLOY / "shaders" / prefix / source.name
            assert source.read_bytes() == deployed.read_bytes(), source
            hashes[str(source.relative_to(ROOT))] = sha(source)
    for name in ["Rendering/Materials/IsotropicGGX.slang", "Rendering/Materials/BSDFs/SpecularMicrofacet.slang",
                 "Rendering/Materials/BSDFs/DiffuseSpecularBRDF.slang"]:
        source, deployed = ROOT / "Source/Falcor" / name, DEPLOY / "shaders" / name
        assert source.read_bytes() == deployed.read_bytes(), source
        hashes[str(source.relative_to(ROOT))] = sha(source)
    for name in ["Mogwai.exe", "Falcor.dll", "plugins/PathTracer.dll"]:
        hashes[name] = sha(DEPLOY / name)
    return hashes

hashes = provenance()
assert hashes == json.loads((baseline / "provenance.json").read_text()), "Rendering deployment changed since baseline"
render_script = ROOT / "tests/light_field/render_selection_quality.py"
assert render_script.read_bytes() == (baseline / render_script.name).read_bytes()
calibration = Path(settings["baseConfiguration"]["options"]["lightFieldOptions"]["calibrationProfile"])
assert calibration.read_bytes() == (baseline / "calibration.json").read_bytes()
(out / "provenance.json").write_text(json.dumps(hashes, indent=2))
(out / "calibration.json").write_bytes(calibration.read_bytes())
(out / "runner.py").write_bytes(Path(__file__).read_bytes())
(out / render_script.name).write_bytes(render_script.read_bytes())

# Use the original scorer without writing bytecode in the read-only reference checkout.
sys.dont_write_bytecode = True
scorer_dir = ROOT.parent / "Reservoir-Splatting/tools/area_restir_lf"
sys.path.insert(0, str(scorer_dir))
from fast_primary_metrics import PrimaryScorer

def read(path):
    with OpenEXR.File(str(path)) as file:
        image = next(iter(file.channels().values())).pixels[..., :3].copy()
    assert image.shape == (2560, 1440, 3)
    assert np.isfinite(image).all() and np.all(image >= 0) and np.any(image > 0), path
    return image

reference_path = next((baseline / "PT").glob("pt-4096spp.*.exr"))
scorer = PrimaryScorer(read(reference_path))
reference_config = json.loads((baseline / "PT/configuration.json").read_text())
old_metrics = json.loads((baseline / "metrics-reservoir-splatting-v2.json").read_text())
assert scorer.metadata == old_metrics["protocol"]
for name, digest in old_metrics["scorerSHA256"].items():
    assert sha(scorer_dir / name) == digest
manifest = dict(baseline=str(baseline), reference=str(reference_path), referenceSHA256=sha(reference_path),
                referenceSPP=4096, candidateSPP=1, seeds=settings["seeds"],
                metricProtocol=scorer.metadata, scorerSHA256=old_metrics["scorerSHA256"])
(out / "manifest.json").write_text(json.dumps(manifest, indent=2))
rows = []
for mode in ["RankedPool", "Weighted"]:
    for rounds in [1, 3]:
        name = f"{mode}-{rounds}round"
        directory = out / name
        directory.mkdir()
        case = copy.deepcopy(settings)
        case.update(mode=mode, rounds=rounds)
        case["baseConfiguration"]["options"]["lightFieldOptions"]["jointPoolBuilder"] = "Indexed"
        (directory / "settings.json").write_text(json.dumps(case, indent=2))
        env = {k: v for k, v in os.environ.items() if not k.startswith("LF_")}
        env.update(LF_QUALITY_OUTPUT=str(directory), LF_QUALITY_SETTINGS=str(directory / "settings.json"))
        print("START", name, flush=True)
        start = time.perf_counter()
        with (directory / "process.log").open("w") as log:
            try:
                process = subprocess.run([str(DEPLOY / "Mogwai.exe"), "--headless", "--device-type", "d3d12",
                    "--script", str(render_script)], cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=1800)
                code = process.returncode
            except subprocess.TimeoutExpired:
                code = -1
        (directory / "process-result.json").write_text(json.dumps(dict(exitCode=code,
            processReaped=True, seconds=time.perf_counter()-start), indent=2))
        assert code == 0, directory / "process.log"
        complete = json.loads((directory / "completion.json").read_text())
        assert complete["complete"] and complete["realizations"] == len(settings["seeds"])
        actual = json.loads((directory / "configuration.json").read_text())
        expected = json.loads((baseline / name / "configuration.json").read_text())
        assert actual["camera"] == reference_config["camera"]
        assert actual["options"]["lightFieldOptions"].pop("jointPoolBuilder") == "Indexed"
        assert expected["options"]["lightFieldOptions"].pop("jointPoolBuilder") == "Analytic"
        assert actual == expected, "Unmatched render settings"
        values, comparisons = [], []
        for index, seed in enumerate(settings["seeds"]):
            path = next(directory.glob(f"sample-{index:02d}.*.exr"))
            image = read(path)
            old = read(next((baseline / name).glob(f"sample-{index:02d}.*.exr")))
            values.append(dict(seed=seed, capture=path.name, **scorer(image)))
            difference = np.abs(image.astype(np.float64) - old.astype(np.float64))
            comparisons.append(dict(seed=seed, identical=bool(np.array_equal(image,old)),
                differentTargets=int(np.count_nonzero(difference)), maxAbsoluteDifference=float(difference.max()),
                meanAbsoluteDifference=float(difference.mean())))
        summary = {key: dict(mean=float(np.mean([value[key] for value in values])),
                            standardError=float(np.std([value[key] for value in values], ddof=1)/np.sqrt(len(values))))
                   for key in ["mape_subpixel", "rmse_subpixel", "relrmse_subpixel"]}
        old_row = next(row for row in old_metrics["results"] if row["mode"] == mode and row["rounds"] == rounds)
        rows.append(dict(mode=mode, rounds=rounds, indexedMetrics=summary, analyticMetrics=old_row["metrics"],
            perSeed=values, imageComparisons=comparisons,
            allImagesIdentical=all(value["identical"] for value in comparisons)))
        (out / "metrics.json").write_text(json.dumps(dict(manifest=manifest,results=rows), indent=2))
        print("COMPLETE", name, json.dumps(dict(metrics=summary, identical=rows[-1]["allImagesIdentical"])), flush=True)
assert provenance() == hashes
print("INDEXED_QUALITY_COMPLETE", out, flush=True)
