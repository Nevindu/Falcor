"""Native Cornell: 32 fresh trees, PrunedRace joint reuse x3, no T/repurposing.

Reuses the matched saved 4096-spp PT reference; preserves eight independent raw
frames, shared-exposure PNGs, uninstrumented timings and separate GPU stages.
"""
from datetime import datetime, timezone
import copy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import OpenEXR
from PIL import Image, ImageDraw, ImageFont

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
DEPLOY = ROOT / "build/windows-ninja-msvc/bin/Release"
OLD = ROOT / "build/lf-ssat-optimized-quality/20260928T213415Z"
out = ROOT / "build/lf-initial-tree-benchmark" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
out.mkdir(parents=True, exist_ok=False)
print("OUTPUT", out, flush=True)

def sha(path):
    with Path(path).open("rb") as f: return hashlib.file_digest(f, "sha256").hexdigest()

def save(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")

def provenance():
    hashes = {}
    for folder, prefix in [("Source/Modules/ReSTIRPathTracing", "ReSTIRPathTracing"),
                           ("Source/RenderPasses/PathTracer", "RenderPasses/PathTracer")]:
        for source in (ROOT / folder).glob("*.slang"):
            assert sha(source) == sha(DEPLOY / "shaders" / prefix / source.name), source
            hashes[str(source.relative_to(ROOT))] = sha(source)
    for name in ["Rendering/Materials/IsotropicGGX.slang", "Rendering/Materials/BSDFs/SpecularMicrofacet.slang",
                 "Rendering/Materials/BSDFs/DiffuseSpecularBRDF.slang"]:
        source = ROOT / "Source/Falcor" / name
        assert sha(source) == sha(DEPLOY / "shaders" / name), source
        hashes[str(source.relative_to(ROOT))] = sha(source)
    for name in ["Mogwai.exe", "Falcor.dll", "plugins/PathTracer.dll"]:
        hashes[name] = sha(DEPLOY / name)
    return hashes

def read(path):
    with OpenEXR.File(str(path)) as image:
        rgb = next(iter(image.channels().values())).pixels[..., :3].copy()
    assert rgb.shape == (2560, 1440, 3) and np.isfinite(rgb).all() and (rgb >= 0).all() and (rgb > 0).any(), path
    return rgb

manifest = json.loads((OLD / "manifest.json").read_text())
reference = Path(manifest["reference"])
assert sha(reference) == manifest["referenceSHA256"]
reference_config = json.loads((reference.parent / "configuration.json").read_text())
scorer_dir = ROOT.parent / "Reservoir-Splatting/tools/area_restir_lf"
for name, digest in manifest["scorerSHA256"].items(): assert sha(scorer_dir / name) == digest
sys.path.insert(0, str(scorer_dir))
from fast_primary_metrics import PrimaryScorer
reference_rgb = read(reference)
scorer = PrimaryScorer(reference_rgb)
assert scorer.metadata == manifest["protocol"]

settings = json.loads((OLD / "PrunedRace-3round/settings.json").read_text())
settings.update(initialTrees=32, rounds=3, mode="Weighted", unprofiledTiming=True,
                qualityProfile=True, timingPhases=["static"], timingWarmup=6, timingFrames=5)
assert settings["seeds"] == manifest["seeds"] and settings["referenceSPP"] == 4096
calibration = Path(settings["baseConfiguration"]["options"]["lightFieldOptions"]["calibrationProfile"])
(out / "calibration.json").write_bytes(calibration.read_bytes())
save(out / "settings.json", settings)
manifest.update(candidateFreshSPP=32, initialTrees=32, reuseRounds=3,
    notes="Eight independent single-frame estimates. No image averaging before scoring. Reference unchanged; raw linear metrics, relRMSE as a ratio.")
save(out / "manifest.json", manifest)
hashes = provenance()
save(out / "provenance.json", hashes)
(out / "git-state.txt").write_text(subprocess.check_output(["git", "status", "--short"], cwd=ROOT, text=True))
(out / "runner.py").write_bytes(Path(__file__).read_bytes())
(out / "render.py").write_bytes((ROOT / "tests/light_field/render_selection_quality.py").read_bytes())
env = {k: v for k, v in os.environ.items() if not k.startswith("LF_")}
env.update(LF_QUALITY_OUTPUT=str(out), LF_QUALITY_SETTINGS=str(out / "settings.json"), PYTHONDONTWRITEBYTECODE="1")
start = time.perf_counter()
with (out / "process.log").open("w") as log:
    try:
        process = subprocess.run([str(DEPLOY / "Mogwai.exe"), "--headless", "--device-type", "d3d12",
            "--script", str(out / "render.py")], cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=600)
        code = process.returncode
    except subprocess.TimeoutExpired:
        code = -1
save(out / "process-result.json", dict(exitCode=code, processReaped=True, seconds=time.perf_counter() - start))
assert code == 0, out / "process.log"
assert provenance() == hashes, "Deployed renderer changed during benchmark"
config = json.loads((out / "configuration.json").read_text())
effective = json.loads((out / "effective-properties.json").read_text())
assert config["camera"] == reference_config["camera"]
assert config["dimensions"] == reference_config["dimensions"] == [1440, 2560]
for k in ["maxSurfaceBounces", "maxDiffuseBounces", "maxSpecularBounces", "maxTransmissionBounces", "useRussianRoulette", "emissiveSampler"]:
    assert config["options"][k] == reference_config["options"][k], k
for k in ["representation", "filter", "boundary"]:
    assert config["options"]["lightFieldOptions"][k] == reference_config["options"]["lightFieldOptions"][k], k
assert calibration.read_bytes() == Path(reference_config["options"]["lightFieldOptions"]["calibrationProfile"]).read_bytes()
assert effective["samplesPerPixel"] == 32
assert effective["lightFieldOptions"]["rounds"] == 3 and not effective["lightFieldOptions"]["repurposing"]
assert effective["lightFieldOptions"]["ssatSampler"] == "PrunedRace"
assert not effective["reSTIRPathTracingOptions"]["useTemporalResampling"]
samples = json.loads((out / "samples.json").read_text())
assert [s["seed"] for s in samples] == manifest["seeds"]
for s in samples:
    st = s["statistics"]
    assert st["freshPaths"] == 32 * st["targets"] == 353894400
    assert st["anchorShifts"] == st["temporalDomains"] == 0
    assert st["ssatSampler"] == "PrunedRace"

tone = out / "tonemapped"
tone.mkdir()
def tonemap(rgb, name):
    pixels = np.uint8(np.clip((rgb / (1. + rgb)) ** (1. / 2.2), 0., 1.) * 255.)
    image = Image.fromarray(pixels)
    image.save(tone / name)
    with Image.open(tone / name) as check:
        assert check.size == (1440, 2560) and np.array_equal(np.asarray(check), pixels)
    return image

tonemap(reference_rgb, "PT-4096spp.png")
values = []
for index, seed in enumerate(manifest["seeds"]):
    path = next(out.glob(f"sample-{index:02d}.*.exr"))
    rgb = read(path)
    values.append(dict(seed=seed, capture=path.name, sha256=sha(path), **scorer(rgb)))
    tonemap(rgb, f"PrunedRace-32trees-3round-seed-{seed}.png")
keys = ("mape_subpixel", "rmse_subpixel", "relrmse_subpixel")
metrics = {k: dict(mean=float(np.mean([v[k] for v in values])),
    standardError=float(np.std([v[k] for v in values], ddof=1) / np.sqrt(len(values)))) for k in keys}
plain = json.loads((out / "unprofiled-timings.json").read_text())
profiled = json.loads((out / "timings.json").read_text())["static"]
events = {k: float(np.mean(v["records"])) for k, v in profiled["profiler"]["events"].items() if k.endswith("/gpu_time")}
timing = dict(meanMs=float(np.mean(plain["wallSamplesMs"])), medianMs=float(np.median(plain["wallSamplesMs"])),
    minMs=min(plain["wallSamplesMs"]), maxMs=max(plain["wallSamplesMs"]), samplesMs=plain["wallSamplesMs"],
    profiledMeanMs=float(np.mean(profiled["wallSamplesMs"])), gpuEvents=events)
save(out / "results.json", dict(timing=timing, metrics=metrics, perSeed=values, protocol=scorer.metadata,
    reference=str(reference), referenceSPP=4096, referenceNoiseEstimate=manifest["referenceNoiseEstimate"],
    errorTime=dict(tRMSE2=timing["meanMs"] * metrics["rmse_subpixel"]["mean"] ** 2,
                   tRelRMSE2=timing["meanMs"] * metrics["relrmse_subpixel"]["mean"] ** 2)))
font = ImageFont.truetype("C:/Windows/Fonts/segoeui.ttf", 24)
sheet = Image.new("RGB", (780, 750), "#f1f3f5")
draw = ImageDraw.Draw(sheet)
draw.text((20, 10), "Cornell | 32 trees | PrunedRace | 3 rounds", font=font, fill="#111827")
for x, name, label in [(20, "PT-4096spp.png", "PT reference: 4096 spp"),
        (400, f"PrunedRace-32trees-3round-seed-{manifest['seeds'][0]}.png", "32 trees: single frame")]:
    draw.text((x, 55), label, font=font, fill="#111827")
    with Image.open(tone / name) as image:
        sheet.paste(image.resize((360, 640), Image.Resampling.LANCZOS), (x, 95))
sheet.save(tone / "comparison.png")
save(tone / "manifest.json", dict(curve="(linearRGB/(1+linearRGB))**(1/2.2)", exposureMultiplier=1,
    nativeDimensions=[1440,2560], independentFrames=True, denoising=False, metricsUseRawHDR=True))
lines = ["# Cornell 32 initial trees / PrunedRace / three reuse rounds", "",
    "Native 1440x2560 interlaced Go, static camera, D3D12, Gaussian/LegacyClamp, Reconnection, three-bounce limits, Russian roulette ON. Six neighbors per round; Direct schedule; repurposing OFF; temporal reuse OFF.", "",
    f"Unprofiled frame time: **{timing['meanMs']:.3f} ms** ({1000/timing['meanMs']:.2f} fps), median {timing['medianMs']:.3f} ms, range {timing['minMs']:.3f}-{timing['maxMs']:.3f} ms. Five measured frames after six warmups. Includes renderFrame + device.wait; excludes capture/readback. Separate instrumented timing: {timing['profiledMeanMs']:.3f} ms.", "",
    "Error is computed on each of eight independent raw single frames against the unchanged matched 4096-spp conventional LF PT reference, then averaged. No temporal accumulation or denoising. MAPE and relRMSE are ratios; uncertainty shown is standard error across seeds. Reference uncertainty is retained, not subtracted.", "",
    "| MAPE | RMSE | relRMSE |", "|---:|---:|---:|",
    "| " + " | ".join(f"{metrics[k]['mean']:.6f} +/- {metrics[k]['standardError']:.6f}" for k in keys) + " |", "",
    "| Seed | MAPE | RMSE | relRMSE |", "|---:|---:|---:|---:|"]
for v in values: lines.append(f"| {v['seed']} | " + " | ".join(f"{v[k]:.6f}" for k in keys) + " |")
lines += ["", "Separate instrumented GPU breakdown (these are not a decomposition of the unprofiled headline time):", "",
    "| Stage | GPU ms |", "|---|---:|"]
for suffix, label in [("/tracePass/gpu_time", "Fresh tracing and initial-tree RIS"),
                      ("/LF initialize targets/gpu_time", "Target initialization"),
                      ("/LF weighted neighbor preselection/gpu_time", "PrunedRace preselection"),
                      ("/LF neighbor selection/gpu_time", "Neighbor selection"),
                      ("/LF path shifts/gpu_time", "Reuse shifts"),
                      ("/LF reservoir gather/gpu_time", "Reuse gather")]:
    lines.append(f"| {label} | {sum(v for k, v in events.items() if k.endswith(suffix)):.3f} |")
lines += ["", "One frame traces 353,894,400 fresh trees into 11,059,200 target reservoirs before three reuse rounds. Source/deployed shader hashes, camera/calibration, effective settings and counts verified; process exited and was reaped.", "",
    "Full-resolution PNGs for all eight seeds and the PT reference are in `tonemapped/`. They share exposure 1, Reinhard + gamma 2.2. Only the comparison sheet is resized. These are interlaced panel images.", "",
    "![Reference and first seed](tonemapped/comparison.png)"]
(out / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
print(json.dumps(dict(output=str(out), timing=timing, metrics=metrics), indent=2), flush=True)
