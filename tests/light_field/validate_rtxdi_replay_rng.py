"""GPU regression for primary replay RNG; uses frozen CoffeeMaker fixtures.

Creates private runtimes. Only --deploy copies the two fixed shaders to the
development runtime. No PT timing/reference campaign is run. Probe instrumentation
records the real fresh primary BSDF RNG state, then compares the prefixes extracted
from both production replay entry points. Temporal reuse is disabled for the probe
so its input reservoirs are fresh. Clean runs exercise moving-camera T->S3.
"""
from pathlib import Path
import argparse
import difflib
import json
import os
import shutil
import subprocess
import numpy as np
import single_view_equal_time as b
import benchmark_lf_baseline_ablation as common

ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / "output/single-view-coffee-ts3"
OUT = ROOT / "output/restir-rtxdi-replay-fix"
MODULE = "shaders/ReSTIRPathTracing"
FILES = ["PathTracer.slang", "HybridShiftTraceRays.slang"]


def once(s, old, new):
    assert s.count(old) == 1, (old, s.count(old))
    return s.replace(old, new)


def prepare():
    OUT.mkdir(exist_ok=True)
    runtime = OUT / "runtime"
    assert not runtime.exists(), "Do not replace an existing validation runtime"
    shutil.copytree(BASE / "runtime", runtime, ignore=b.IGNORE)
    patches = []
    for name in FILES:
        src = b.ROOT / "Source/Modules/ReSTIRPathTracing" / name
        before = OUT / (Path(name).stem + ".before.slang")
        assert b.sha(runtime / MODULE / name) == b.sha(before)
        patches += list(difflib.unified_diff(before.read_text().splitlines(True),
            src.read_text().splitlines(True), fromfile=name + ":before", tofile=name + ":fixed"))
        shutil.copy2(src, runtime / MODULE / name)
    (OUT / "fix.patch").write_text("".join(patches))
    b.write(OUT / "manifest.json", dict(originalHashes=common.hashes(BASE / "runtime"),
        fixedHashes=common.hashes(runtime), note="Only two module shaders changed in clean runtime."))
    for version in ["before", "after"]:
        dst = OUT / ("probe-runtime-" + version)
        shutil.copytree(runtime, dst, ignore=b.IGNORE)
        if version == "before":
            for name in FILES:
                shutil.copy2(OUT / (Path(name).stem + ".before.slang"), dst / MODULE / name)
        instrument(dst)


def instrument(runtime):
    """Diagnostics never enter the production source or the clean runtime."""
    p = runtime / "shaders/RenderPasses/PathTracer/PathTracer.slang"
    s = p.read_text()
    marker = "bool valid = mi.sample(sd, path.sg, result, kUseBSDFSampling);"
    s = once(s, marker, """// Test only: snapshot actual RNG immediately before fresh primary BSDF sampling.
        if (path.getVertexIndex() == 1)
            outputColor[path.getPixel()].a = asfloat(restirpt.getCurrentSeed(path.sg));
        """ + marker)
    s = once(s, "outputColor[pixel] = float4(color, 1.f);",
        "outputColor[pixel] = float4(color, outputColor[pixel].a);")
    p.write_text(s)
    p = runtime / MODULE / "HybridShiftTraceRays.slang"
    s = p.read_text()
    # Extract the actual production initialization text, not a hand-written model.
    for function, audit in [("TraceReplayedPath", "auditShiftPrefix"),
                            ("TraceDenoiserReplayPath", "auditDenoiserPrefix")]:
        part = s.split(function + "(", 1)[1]
        prefix = part[part.index("    PathState path;"):part.index("    bool valid = generateScatterRayRandomReplay")]
        s += "\nuint " + audit + "(HitInfo dstPrimaryHit, ShadingData dstPrimarySd, ReSTIRPathFlags pathFlags, uint initRandomSeed)\n{\n"
        s += "    bool isPrevFrameForCamera=false, useExplicitPrimaryOrigin=false; float3 explicitPrimaryOrigin=0.f;\n"
        s += prefix + "    return gPathTracer.restirpt.getCurrentSeed(path.sg);\n}\n"
    p.write_text(s)
    p = runtime / MODULE / "SpatialResampling.cs.slang"
    s = p.read_text()
    marker = "if (!centralPrimaryHit.isValid() && !restirpt.kUseAreaReservoirs) return;"
    audit = """
        // Fresh inputs only: this test disables T and uses exactly one S round/tree.
        HitInfo auditHit; ShadingData auditSd = getPixelShadingData(params, vbuffer, pixel, auditHit);
        uint auditActual = asuint(outputColor[pixel].a);
        uint auditShift = auditShiftPrefix(auditHit, auditSd, centralReservoir.pathFlags, centralReservoir.initRandomSeed);
        uint auditDenoiser = auditDenoiserPrefix(auditHit, auditSd, centralReservoir.pathFlags, centralReservoir.initRandomSeed);
        const IMaterialInstance auditMi = gScene.materials.getMaterialInstance(auditSd, ExplicitLodTextureSampler(0), getMaterialInstanceHints(auditHit, true));
        bool auditNonDelta = (auditMi.getLobeTypes(auditSd) & uint(LobeType::NonDelta)) != 0;
        bool auditTested = centralReservoir.weight > 0.f && centralReservoir.pathFlags.rcVertexLength() > 1 && auditActual != asuint(1.f);
        uint auditBits = gScene.getMaterialID(auditHit.getTriangleHit().instanceID) & 31u;
        auditBits |= uint(auditNonDelta)<<5 | uint(auditTested)<<6 | uint(auditShift==auditActual)<<7 | uint(auditDenoiser==auditActual)<<8;
        float auditError = -1.f;
        if (auditTested && centralReservoir.pathFlags.rcVertexLength() == 255)
        {
            HitInfo rcHit=HitInfo(); float3 rcWo=0.f; float footprint=0.f;
            float3 replay=TraceReplayedPath(auditHit,auditSd,centralReservoir.pathFlags,centralReservoir.initRandomSeed,rcHit,rcWo,footprint,false);
            float3 difference=abs(replay-centralReservoir.integrand), value=abs(centralReservoir.integrand);
            auditError=max(difference.x,max(difference.y,difference.z))/max(1e-30f,max(value.x,max(value.y,value.z)));
            auditBits |= 1u<<9;
        }
"""
    s = once(s, marker, marker + audit)
    marker = "reservoirs[centralOffset] = dstReservoir;"
    s = once(s, marker, marker + "\n        sampleSurvivedFrames[pixel]=auditBits;\n        outputColor[pixel].a=auditError;")
    p.write_text(s)
    p = runtime / "shaders/RenderPasses/PathTracer/ResolveReSTIRPTPass.cs.slang"
    s = once(p.read_text(), "outDuplicationMap[pixel] = float4(spatialDuplicationValue, temporalDuplicationValue, 0.f, 0.f);",
        "outDuplicationMap[pixel] = float4(float(sampleSurvivedFrames[pixel]), outputColor[pixel].a, 0.f, 0.f);")
    p.write_text(s)


def run(case):
    job = OUT / case
    assert not job.exists(), "Existing results must not be overwritten"
    common.idle()
    job.mkdir()
    probe = case.startswith("probe-")
    nrd = case in ["nrd", "deployed"]
    off = case == "off"
    old = BASE / ("di-inside" if off else "decoupled") / "campaign/ts31-quality"
    cfg = b.read(old / "settings.json")
    cfg["seeds"] = cfg["seeds"][:2]
    runtime = OUT / "runtime"
    if case == "deployed":
        runtime = b.ROOT / "build/windows-ninja-msvc/bin/Release"
    if probe:
        runtime = OUT / ("probe-runtime-before" if "before" in case else "probe-runtime-after")
        cfg["options"]["reSTIRPathTracingOptions"]["useTemporalResampling"] = False
        cfg["options"]["useRussianRoulette"] = "-rr" in case
        cfg["options"]["useRTXDI"] = "-off" not in case
        cfg["options"]["reSTIRPathTracingOptions"]["sampleDI"] = not cfg["options"]["useRTXDI"]
        cfg["frames"] = 1
        cfg["checkpoints"] = [0]
    if nrd:
        cfg["dimensions"] = [360, 640]
        cfg["frames"] = 5
        cfg["checkpoints"] = [4]
        cfg["seeds"] = cfg["seeds"][:1]
    b.write(job / "settings.json", cfg)
    s = (BASE / "scripts-final/render_single_view_ts3.py").read_text()
    if probe or nrd:
        s = once(s, "from falcor import *", "from falcor import *\nimport sys\nsys.path.insert(0," + repr(str(BASE / "investigation/python310")) + ")\nimport numpy as np")
        channel = "dupMap" if probe else ("nrdDiffuseRadianceHitDist" if case == "deployed" else "nrdSpecularRadianceHitDist")
        s = once(s, "g.markOutput(output);m.addGraph(g);", "g.markOutput(output);g.markOutput('PathTracer." + channel + "');m.addGraph(g);")
        s = once(s, "def capture(label):", "def capture(label):\n    np.save(out/(label+'-diagnostic.npy'), np.asarray(g.get_output('PathTracer." + channel + "').to_numpy()))")
    worker = job / "worker.py"
    worker.write_text(s)
    env = {k:v for k,v in os.environ.items() if not k.startswith(("LF_", "SV_", "FALCOR_"))}
    env.update(SV_TS_OUTPUT=str(job), SV_TS_SETTINGS=str(job / "settings.json"), FALCOR_DEVMODE="0", PYTHONDONTWRITEBYTECODE="1")
    with (job / "process.log").open("w") as log:
        p = subprocess.run([str(runtime / "Mogwai.exe"), "--headless", "--device-type", "d3d12", "--script", str(worker)],
            cwd=b.ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=1200)
    assert p.returncode == 0 and (job / "completion.json").exists(), job / "process.log"
    print("COMPLETED", case, flush=True)


def analyze():
    rows = []
    for case in ["off", "on", "on-repeat"]:
        job = OUT / case
        if not (job / "completion.json").exists():
            continue
        prior = OUT / "on" if case == "on-repeat" else BASE / ("di-inside" if case == "off" else "decoupled") / "campaign/ts31-quality"
        for a, z in zip(b.read(job / "trajectories.json"), b.read(prior / "trajectories.json")):
            for ca, cz in zip(a["frames"], z["frames"]):
                x, y = b.rgb(job / ca["image"]), b.rgb(prior / cz["image"])
                rows.append(dict(case=case, seed=a["seed"], frame=ca["frame"], finite=bool(np.isfinite(x).all()),
                    differingRGB=int(np.count_nonzero(x.view("u4") != y.view("u4"))), maxAbs=float(np.max(np.abs(x-y)))))
    probes = []
    for job in sorted(OUT.glob("probe-*")):
        if not (job / "completion.json").exists():
            continue
        for path in sorted(job.glob("*-diagnostic.npy")):
            a = np.load(path); bits = a[...,0].astype("u4"); error = a[...,1]
            tested = (bits & 64) != 0
            groups = {}
            for name, mask in [("all", tested), ("nonDeltaAvailable", tested & ((bits&32)!=0)), ("pureDelta", tested & ((bits&32)==0))]:
                full = mask & ((bits&512)!=0)
                groups[name] = dict(tested=int(mask.sum()), shiftSeedMismatch=int((mask&((bits&128)==0)).sum()),
                    denoiserSeedMismatch=int((mask&((bits&256)==0)).sum()), fullReplay=int(full.sum()),
                    fullReplayFinite=bool(np.isfinite(error[full]).all()),
                    fullReplayOver1Percent=int((full&(error>.01)).sum()),
                    fullReplayExact=int((full&(error==0)).sum()),
                    fullReplayP99=float(np.quantile(error[full], .99)) if full.any() else None)
            probes.append(dict(case=job.name, capture=path.name, groups=groups))
    nrd = []
    for case in ["nrd", "deployed"]:
        for p in (OUT / case).glob("*-diagnostic.npy"):
            a = np.load(p); nrd.append(dict(case=case, file=p.name, finite=bool(np.isfinite(a).all()), nonzero=int(np.count_nonzero(a))))
    required = ["probe-before", "probe-after", "probe-after-rr", "probe-after-off", "off", "on", "on-repeat", "nrd", "deployed"]
    complete = all((OUT / case / "completion.json").exists() for case in required)
    b.write(OUT / "validation.json", dict(complete=complete, cleanImageChecks=rows, primaryReplayChecks=probes, denoiserOutput=nrd))
    assert all(r["finite"] and (r["case"] == "on" or r["differingRGB"] == 0) for r in rows)
    assert all(g["shiftSeedMismatch"] == g["denoiserSeedMismatch"] == 0
        for r in probes if "after" in r["case"] for g in r["groups"].values()), "Patched primary RNG mismatch"
    assert all(g["fullReplayFinite"] for r in probes for g in r["groups"].values())
    assert all(r["groups"]["all"]["tested"] > 0 for r in probes)
    assert all(r["groups"]["nonDeltaAvailable"]["shiftSeedMismatch"] > 0
        for r in probes if r["case"] == "probe-before"), "Control did not reproduce the bug"
    assert all(r["differingRGB"] > 0 for r in rows if r["case"] == "on"), "RTXDI-on fix had no effect"
    assert all(r["finite"] for r in nrd)
    # A zero specular NRD output is legitimate for these smooth materials.
    assert all(r["nonzero"] > 0 for r in nrd if r["case"] == "deployed")
    print(json.dumps(dict(cleanChecks=len(rows), probes=len(probes), denoiserChecks=len(nrd), complete=complete, availableChecksPassed=True)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("action", choices=["prepare", "run", "analyze", "deploy"]); p.add_argument("--case")
    args = p.parse_args()
    if args.action == "prepare": prepare()
    elif args.action == "run": run(args.case)
    elif args.action == "analyze": analyze()
    else:
        for name in FILES:
            shutil.copy2(b.ROOT / "Source/Modules/ReSTIRPathTracing" / name,
                b.ROOT / "build/windows-ninja-msvc/bin/Release" / MODULE / name)
        print("Two shader sources deployed; C++ binaries unchanged.")
