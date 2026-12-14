"""Compare raw LF reuse frames against an independently seeded dense PT reference."""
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
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
DEPLOY = ROOT / "build/windows-ninja-msvc/bin/Release"
parser = argparse.ArgumentParser()
parser.add_argument("--configuration", required=True, type=Path, help="Matched native benchmark configuration.json")
parser.add_argument("--reference-spp", type=int, default=4096)
parser.add_argument("--runs", type=int, default=8)
parser.add_argument("--output", type=Path)
parser.add_argument("--analyze-only", action="store_true")
args = parser.parse_args()
assert args.reference_spp >= 2 and args.reference_spp % 2 == 0 and args.runs >= 2
out = args.output or ROOT / "build/lf-selection-quality" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
out = out.resolve()
out.mkdir(parents=True, exist_ok=args.analyze_only)
print("QUALITY_DIRECTORY", out, flush=True)
base = json.loads(args.configuration.read_text())
assert base["dimensions"] == [1440, 2560]
base["horizontalCameraStep"] = 0
settings = dict(baseConfiguration=base, referenceSPP=args.reference_spp, referenceSeed=20000000,
                seeds=[100000 + 104729 * i for i in range(args.runs)])
cases = [("PT", 1)] + [(mode, rounds) for mode in ["RankedPool", "Weighted"] for rounds in [1, 3]]

def provenance():
    hashes = {}
    for folder, prefix in [("Source/Modules/ReSTIRPathTracing", "ReSTIRPathTracing"),
                           ("Source/RenderPasses/PathTracer", "RenderPasses/PathTracer")]:
        for source in (ROOT / folder).glob("*.slang"):
            deployed = DEPLOY / "shaders" / prefix / source.name
            assert source.read_bytes() == deployed.read_bytes(), source
            hashes[str(source.relative_to(ROOT))] = hashlib.sha256(source.read_bytes()).hexdigest()
    for name in ["Rendering/Materials/IsotropicGGX.slang", "Rendering/Materials/BSDFs/SpecularMicrofacet.slang",
                 "Rendering/Materials/BSDFs/DiffuseSpecularBRDF.slang"]:
        source, deployed = ROOT / "Source/Falcor" / name, DEPLOY / "shaders" / name
        assert source.read_bytes() == deployed.read_bytes(), source
        hashes[str(source.relative_to(ROOT))] = hashlib.sha256(source.read_bytes()).hexdigest()
    for name in ["Mogwai.exe", "Falcor.dll", "plugins/PathTracer.dll"]:
        hashes[name] = hashlib.sha256((DEPLOY / name).read_bytes()).hexdigest()
    return hashes

if not args.analyze_only:
    (out / "settings.json").write_text(json.dumps(settings, indent=2))
    (out / "provenance.json").write_text(json.dumps(provenance(), indent=2))
    for name in ["run_selection_quality.py", "render_selection_quality.py"]:
        (out / name).write_bytes((ROOT / "tests/light_field" / name).read_bytes())
    for mode, rounds in cases:
        directory = out / ("PT" if mode == "PT" else f"{mode}-{rounds}round")
        directory.mkdir()
        case = dict(settings, mode=mode, rounds=rounds)
        (directory / "settings.json").write_text(json.dumps(case, indent=2))
        env = {k: v for k, v in os.environ.items() if not k.startswith("LF_")}
        env.update(LF_QUALITY_OUTPUT=str(directory), LF_QUALITY_SETTINGS=str(directory / "settings.json"))
        print("START", directory.name, flush=True)
        start = time.perf_counter()
        with (directory / "process.log").open("w") as log:
            try:
                result = subprocess.run([str(DEPLOY / "Mogwai.exe"), "--headless", "--device-type", "d3d12",
                    "--script", str(ROOT / "tests/light_field/render_selection_quality.py")],
                    cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=1800)
                code = result.returncode
            except subprocess.TimeoutExpired:
                code = -1
        (directory / "process-result.json").write_text(json.dumps(dict(exitCode=code,
            processReaped=True, seconds=time.perf_counter() - start), indent=2))
        assert code == 0, directory / "process.log"
        assert json.loads((directory / "completion.json").read_text())["complete"]
        print("COMPLETE", directory.name, flush=True)
    assert provenance() == json.loads((out / "provenance.json").read_text())
else:
    settings = json.loads((out / "settings.json").read_text())
    args.reference_spp = settings["referenceSPP"]
    args.runs = len(settings["seeds"])

def read_rgb(path):
    with OpenEXR.File(str(path)) as file:
        channels = file.channels()
        rgb = next(iter(channels.values())).pixels[..., :3].astype(np.float64)
    assert rgb.shape == (2560, 1440, 3)
    assert np.isfinite(rgb).all() and np.any(rgb > 0) and np.all(rgb >= 0), path
    return rgb

reference = read_rgb(next((out / "PT").glob(f"pt-{args.reference_spp:04d}spp.*.exr")))
half = read_rgb(next((out / "PT").glob(f"pt-{args.reference_spp // 2:04d}spp.*.exr")))
# RGB channels are distinct physical LF targets; compute errors directly, without
# luminance mixing, tone mapping, clipping, masking, or subpixel reconstruction.
# Match Reservoir-Splatting's interlaced-physical-subpixel-v2 protocol.
EPS = max(0.01 * float(reference.mean()), 1e-20)
denom = reference + EPS
reference_rms = float(np.sqrt(np.mean(reference * reference)))

def metrics(rgb, floor=EPS):
    error = rgb - reference
    relative = error / (reference + floor)
    rmse = float(np.sqrt(np.mean(error * error)))
    return dict(MAPE_percent=float(100 * np.mean(np.abs(relative))), RMSE=rmse,
                relRMSE_percent=float(100 * np.sqrt(np.mean(relative * relative))),
                globalRelativeL2_percent=100 * rmse / reference_rms)

rows = []
images = {f"PT {args.reference_spp} spp": reference}
bright = reference >= 10.0
for mode, rounds in cases[1:]:
    name = f"{mode}-{rounds}round"
    config = json.loads((out / name / "configuration.json").read_text())
    assert config["camera"] == json.loads((out / "PT/configuration.json").read_text())["camera"]
    values = []
    regions = []
    sensitivity = {str(floor): [] for floor in [0.001, 0.1]}
    for index in range(args.runs):
        rgb = read_rgb(next((out / name).glob(f"sample-{index:02d}.*.exr")))
        values.append(dict(seed=settings["seeds"][index], **metrics(rgb)))
        squared = (rgb - reference)**2
        regions.append(dict(brightMSE=float(squared[bright].mean()),
            otherMSE=float(squared[~bright].mean()),
            brightFractionOfSquaredError=float(squared[bright].sum()/squared.sum())))
        for floor in sensitivity:
            sensitivity[floor].append(metrics(rgb, float(floor)))
        if index == 0:
            images[f"{mode}, {rounds} round" + ("s" if rounds > 1 else "")] = rgb
    summary = {key: dict(mean=float(np.mean([v[key] for v in values])),
                        standardError=float(np.std([v[key] for v in values], ddof=1) / np.sqrt(args.runs)))
               for key in values[0] if key != "seed"}
    rows.append(dict(mode=mode, rounds=rounds, metrics=summary, perSeed=values,
        brightRegion=dict(referenceThreshold=10.0, targetFraction=float(bright.mean()),
            meanFractionOfSquaredError=float(np.mean([v['brightFractionOfSquaredError'] for v in regions])),
            pooledBrightRMSE=float(np.sqrt(np.mean([v['brightMSE'] for v in regions]))),
            pooledOtherRMSE=float(np.sqrt(np.mean([v['otherMSE'] for v in regions])))),
        denominatorSensitivity={floor: {key: float(np.mean([v[key] for v in vals]))
                                       for key in vals[0]} for floor, vals in sensitivity.items()}))
    print(name, json.dumps(summary), flush=True)

noise = half - reference
paired = {}
for rounds in [1, 3]:
    ranked = next(row for row in rows if row['mode'] == 'RankedPool' and row['rounds'] == rounds)
    weighted = next(row for row in rows if row['mode'] == 'Weighted' and row['rounds'] == rounds)
    paired[str(rounds)] = {}
    for key in ranked['metrics']:
        differences = np.array([w[key] - r[key] for w,r in zip(weighted['perSeed'],ranked['perSeed'])])
        paired[str(rounds)][key] = dict(weightedMinusRanked=float(differences.mean()),
            pairedStandardError=float(differences.std(ddof=1)/np.sqrt(args.runs)))
result = dict(referenceSPP=args.reference_spp, candidateSPP=1, independentRealizations=args.runs,
    metricProtocol="interlaced-physical-subpixel-v2",
    domain="All 1440x2560x3 physical interlaced targets, raw linear HDR, fixed camera",
    metricDefinitions={"RMSE":"sqrt(mean((I-R)^2))", "MAPE_percent":"100*mean(abs(I-R)/(R+epsilon))",
        "relRMSE_percent":"100*sqrt(mean(((I-R)/(R+epsilon))^2))",
        "epsilon":"max(0.01*mean(R),1e-20)",
        "globalRelativeL2_percent":"100*sqrt(mean((I-R)^2)/mean(R^2))"},
    relativeDenominatorFloor=EPS, fractionBelowFloor=float(np.mean(reference < EPS)),
    referenceRMS=reference_rms, referenceMeanRGB=reference.mean(axis=(0,1)).tolist(),
    referenceNoiseEstimate=dict(RMSE=float(np.sqrt(np.mean(noise * noise))),
        relRMSE_percent=float(100*np.sqrt(np.mean((noise/denom)**2))),
        method="Half-reference minus full-reference; estimates full-reference sampling noise using two disjoint 2048-spp halves. Not an independent ground truth."),
    pairedComparisons=paired, results=rows)
(out / "metrics.json").write_text(json.dumps(result, indent=2))

# Common display transform and same-seed captures, for viewing only.
def display(rgb):
    mapped = rgb / (1 + rgb)
    srgb = np.where(mapped <= 0.0031308, 12.92 * mapped, 1.055 * mapped ** (1/2.4) - 0.055)
    return Image.fromarray(np.round(np.clip(srgb, 0, 1) * 255).astype(np.uint8))

canvas = Image.new("RGB", (5*360, 700), (20,20,20))
draw = ImageDraw.Draw(canvas)
for index, (label, rgb) in enumerate(images.items()):
    display(rgb).save(out / (label.replace(" ", "_").replace(",", "") + ".png"))
    canvas.paste(display(rgb).resize((360,640), Image.Resampling.LANCZOS), (index*360, 40))
    draw.text((index*360+8,12), label, fill="white")
canvas.save(out / "comparison.png")
print("QUALITY_COMPLETE", out, flush=True)
