"""Exact-selection optimization ablations for fixed-nine and moving-five SSAT.

Only an isolated runtime is changed. Each variant gets an exhaustive GPU oracle,
eight native selected-ID/HDR comparisons, three clean timing processes, and a
separate instrumented phase with diagnostics disabled. Successful independent
changes can then be combined with --phase combine.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import statistics
import subprocess

import numpy as np

from experiment_ssat_coverage import idle_gpu, invoke, oracle_shader
from gris_1_tree_equal_time import read_rgb
from run_ssat_spatial_sigma_sweep import ROOT, read_json, write_json, sha

PREVIOUS = Path(r"D:\Falcor9-Benchmarks\ssat_fixed_weight_coverage\20261001T074606Z")
OUTPUT = Path(r"D:\Falcor9-Benchmarks\ssat_coverage_optimizations")
INDIVIDUALS = {
    "fixed9-control": ("fixed9", ()),
    "moving5-control": ("moving5", ()),
    "moving5-pools": ("moving5", ("pools",)),
    "fixed9-ownership": ("fixed9", ("ownership",)),
    "moving5-ownership": ("moving5", ("ownership",)),
    "fixed9-unique": ("fixed9", ("unique",)),
    "moving5-unique": ("moving5", ("unique",)),
}


def replace(text, old, new, count=1):
    if text.count(old) != count:
        raise AssertionError(f"Expected {count} occurrences, found {text.count(old)}: {old[:120]}")
    return text.replace(old, new)


def optimize(text, changes):
    start = text.index("    LFJointPool buildJointPoolSSATPruned(")
    end = text.index("    LFJointPool buildJointPoolSSAT(uint", start)
    before, body, after = text[:start], text[start:end], text[end:]
    if "pools" in changes:
        marker = "        uint3 coverageOrder = lfCoverageOrder(id, selectionSeed);"
        body = replace(body, marker, marker + """
#if LF_WEIGHTED_MULTIROUND && LF_WEIGHTED_ROUNDS == 3
        // Canonical pools: upper, middle, lower. Preserve each real round's seed.
        pool.rounds[0].seed = selectionSeed + 0x9e3779b9u * (coverageOrder.x == 0u ? 0u : coverageOrder.y == 0u ? 1u : 2u);
        pool.rounds[1].seed = selectionSeed + 0x9e3779b9u * (coverageOrder.x == 1u ? 0u : coverageOrder.y == 1u ? 1u : 2u);
        pool.rounds[2].seed = selectionSeed + 0x9e3779b9u * (coverageOrder.x == 2u ? 0u : coverageOrder.y == 2u ? 1u : 2u);
#endif
""")
        old = """            uint eligibleRounds = 0u;
            [unroll] for (uint round = 0; round < LF_WEIGHTED_ROUNDS; ++round)
                if (lfCoverageEligible(y - targetY, coverageOrder, round)) eligibleRounds |= 1u << round;"""
        body = replace(body, old, """#if LF_WEIGHTED_ROUNDS == 3
            int dy = y - targetY;
            uint eligibleRounds = (dy <= 0 ? 1u : 0u) | (abs(dy) <= 2 ? 2u : 0u) | (dy >= 0 ? 4u : 0u);
#else
""" + old + "\n#endif")
        body = replace(body, "        return pool;", """#if LF_WEIGHTED_MULTIROUND && LF_WEIGHTED_ROUNDS == 3
        LFJointPool ordered;
        [unroll] for (uint round = 0; round < 3u; ++round)
        {
            if (coverageOrder[round] == 0u) ordered.rounds[round] = pool.rounds[0];
            else if (coverageOrder[round] == 1u) ordered.rounds[round] = pool.rounds[1];
            else ordered.rounds[round] = pool.rounds[2];
        }
        return ordered;
#else
        return pool;
#endif""")
    if "ownership" in changes:
        marker = "        int targetY = int(lf.pixel(id).y);"
        body = replace(body, marker, marker + """
        // Horizontal shear: every valid family has the same vertical extent.
        // Five 3-bit fields map a family's pixel columns to their earliest owner.
        // Each column's three physical subpixels share that owner.
        uint columnOwners[7];
        int addressBases[7];
        for (uint i = 0; i < 7u; ++i)
        {
            addressBases[i] = 3 * (queries.bases[i].x - 2);
            uint owners = i * 0x1249u;
            for (int previous = int(i) - 1; previous >= 0; --previous)
            {
                if ((queries.validMask & (1u << uint(previous))) == 0u) continue;
                int delta = queries.bases[previous].x - queries.bases[i].x;
                int first = max(delta, 0), last = min(delta + 4, 4);
                if (first > last) continue;
                uint bits = ((1u << uint(3 * (last - first + 1))) - 1u) << uint(3 * first);
                owners = (owners & ~bits) | ((uint(previous) * 0x1249u) & bits);
            }
            columnOwners[i] = owners;
        }
""")
        begin = body.index("                int base = 3 * (queries.bases[i].x - 2);")
        finish = body.index("                masks[i] |= remaining;", begin) + len("                masks[i] |= remaining;")
        body = body[:begin] + """                int base = addressBases[i];
                uint remaining = lfSSATIntervalMask(ranges.x, ranges.y, base) |
                    lfSSATIntervalMask(ranges.z, ranges.w, base);
                while (remaining != 0u)
                {
                    uint shift = 3u * (firstbitlow(remaining) / 3u);
                    uint owner = (columnOwners[i] >> shift) & 7u;
                    uint owned = remaining & (7u << shift);
                    remaining &= ~owned;
                    int offset = base - addressBases[owner];
                    masks[owner] |= offset >= 0 ? owned << uint(offset) : owned >> uint(-offset);
                }""" + body[finish:]
    if "unique" in changes:
        begin = before.index("    [mutating] void insertWeightedKey(")
        end_method = before.index("\n#else", begin)
        method = before[begin:end_method]
        method = replace(method, "void insertWeightedKey(", "void insertUniqueWeightedKey(")
        method = replace(method,
            "        // Keep duplicate protection for the other neighborhood traversals.\n        for (uint i = 0; i < count; ++i) if (groups[i] == group) return;",
            "        // Caller guarantees one visit per candidate; other paths keep duplicate protection.")
        before = before[:end_method] + "\n" + method + before[end_method:]
        body = body.replace(".insertWeightedKey(", ".insertUniqueWeightedKey(")
    return before + body + after


def write_variant(out, name, mode, changes):
    source = (PREVIOUS / f"LFSSAT-{mode}.slang").read_bytes()
    neighborhood = (PREVIOUS / f"LFNeighbors-{mode}.slang").read_text()
    neighborhood = optimize(neighborhood, changes)
    (out / f"LFSSAT-{name}.slang").write_bytes(source)
    (out / f"LFNeighbors-{name}.slang").write_text(neighborhood, encoding="utf-8", newline="\n")
    return dict(name=name, mode=mode, changes=list(changes))


def setup(out):
    idle_gpu()
    out.mkdir(parents=True, exist_ok=False)
    shutil.copytree(PREVIOUS / "runtime", out / "runtime",
        ignore=shutil.ignore_patterns("*.log", "*.pdb", "*.lib", "*.exp", "__pycache__"))
    helpers = out / "tools"
    helpers.mkdir()
    for name in ("calibration.json", "metric-schema.json"):
        shutil.copy2(PREVIOUS/name, out/name)
    for name in ("experiment_ssat_coverage.py", "experiment_ssat_distribution.py", "run_ssat_spatial_sigma_sweep.py",
                 "gris_1_tree_equal_time.py", Path(__file__).name):
        shutil.copy2(ROOT/"tests/light_field"/name, helpers/name)
    worker = (PREVIOUS/"tools/render_selection_quality.py").read_text()
    worker = replace(worker,
        'profile_options = dict(options["lightFieldOptions"], measureReuseSuccess=False, profileReuseStages=True)',
        'profile_options = dict(options["lightFieldOptions"], measureReuseSuccess=False, profileReuseStages=True, neighborDiagnosticSamples=0)')
    worker = replace(worker, '    m.profiler.enabled = True',
        '    (out / "profile-effective-properties.json").write_text(json.dumps(dict(renderer.properties), indent=2, default=str))\n    m.profiler.enabled = True')
    (helpers/"render_selection_quality.py").write_text(worker, encoding="utf-8", newline="\n")
    manifest = dict(status="prepared", createdUtc=datetime.now(timezone.utc).isoformat(), previous=str(PREVIOUS),
        variants=[write_variant(out,n,m,c) for n,(m,c) in INDIVIDUALS.items()],
        seeds=read_json(PREVIOUS/"manifest.json")["seeds"],
        sharedHashes={str(p):sha(p) for p in (ROOT/"Source/Modules/ReSTIRPathTracing/LFSSAT.slang", ROOT/"Source/Modules/ReSTIRPathTracing/LFNeighbors.slang")})
    write_json(out/"manifest.json", manifest)
    write_json(out/"results.json", dict(records=[],oracles=[]))


def profile(folder):
    props=read_json(folder/"profile-effective-properties.json")["lightFieldOptions"]
    assert props["neighborDiagnosticSamples"] == 0 and not props["measureReuseSuccess"] and props["profileReuseStages"]
    stage=read_json(folder/"timings.json")["static"]
    events=stage["profiler"]["events"]
    gpu={key:statistics.mean(value["records"]) for key,value in events.items() if key.endswith("/gpu_time") and value["records"]}
    selection=[value for key,value in gpu.items() if key.endswith("LF weighted neighbor preselection/gpu_time")]
    assert len(selection)==1
    return dict(preselectionGpuMs=selection[0],gpuEvents=gpu,measuredFrames=stage["measuredFrames"])


def validate_native(folder, mode):
    previous=PREVIOUS/mode
    samples=read_json(folder/"samples.json")
    assert [s["seed"] for s in samples] == read_json(PREVIOUS/"manifest.json")["seeds"]
    cfg=read_json(folder/"configuration.json")
    old_cfg=read_json(previous/"configuration.json")
    assert cfg["camera"]==old_cfg["camera"] and cfg["dimensions"]==old_cfg["dimensions"]
    hashes=[]
    for i,row in enumerate(samples):
        binary=row["binary"]
        assert (folder/binary).read_bytes()==(previous/binary).read_bytes(), f"Native ID mismatch: {folder.name}, seed {i}"
        assert (folder/(binary+".guidance.f32")).read_bytes()==(previous/(binary+".guidance.f32")).read_bytes()
        exr=f"sample-{i:02d}.PathTracer.color.0.exr"
        assert np.array_equal(read_rgb(folder/exr),read_rgb(previous/exr)), f"Native HDR mismatch: {folder.name}, seed {i}"
        hashes.append(dict(seed=row["seed"],idsSha256=sha(folder/binary),hdrSha256=sha(folder/exr)))
    return dict(orderedSelectedIDsBitwiseEqual=True,hdrPixelsBitwiseEqual=True,guidanceBitwiseEqual=True,seeds=hashes)


def run(out, phase):
    manifest=read_json(out/"manifest.json")
    results=read_json(out/"results.json")
    runtime=out/"runtime"
    source=runtime/"shaders/ReSTIRPathTracing/LFSSAT.slang"
    neighbors=runtime/"shaders/ReSTIRPathTracing/LFNeighbors.slang"
    test=runtime/"shaders/Tests/Rendering/LFSSATOptimizedTests.cs.slang"
    originals={p:p.read_bytes() for p in (source,neighbors,test)}
    variants=manifest["variants"]
    if phase == "combine":
        assert manifest["status"] in ("individuals-complete","complete")
        combinations=[]
        for mode in ("fixed9","moving5"):
            control=next(r for r in results["records"] if r["name"]==mode+"-control")
            good=[]
            for row in results["records"]:
                if row["mode"]!=mode or len(row["changes"])!=1:
                    continue
                # Require >1% median improvement and no overlap of process medians.
                if row["medianMs"] < .99*control["medianMs"] and max(t["median"] for t in row["timingProcesses"]) < min(t["median"] for t in control["timingProcesses"]):
                    good.extend(row["changes"])
            if len(good)>1:
                name=mode+"-combined"
                existing=next((v for v in variants if v["name"]==name),None)
                if not existing:
                    existing=write_variant(out,name,mode,good)
                    variants.append(existing)
                combinations.append(existing)
            manifest.setdefault("successfulIndependentChanges",{})[mode]=good
        write_json(out/"manifest.json",manifest)
        variants=combinations
    else:
        variants=[v for v in variants if "combined" not in v["name"]]
    success=False
    def deploy(v):
        idle_gpu()
        source.write_bytes((out/f"LFSSAT-{v['name']}.slang").read_bytes())
        neighbors.write_bytes((out/f"LFNeighbors-{v['name']}.slang").read_bytes())
    try:
        for v in variants:
            name=v["name"]
            if any(r["name"]==name and r["passed"] for r in results["oracles"]): continue
            deploy(v)
            test.write_bytes(oracle_shader(originals[test],v["mode"]))
            log_path=out/f"oracle-{name}.log"
            with log_path.open("w") as log:
                p=subprocess.run([str(runtime/"FalcorTest.exe"),"--device-type","d3d12","--test-case","LightFieldSSATPruned"],
                    cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,timeout=600)
            if p.returncode or "[  PASSED  ] 1 test." not in log_path.read_text(errors="replace"):
                raise RuntimeError(f"Oracle failed: {name}")
            results["oracles"].append(dict(name=name,passed=True))
            write_json(out/"results.json",results)
            print("ORACLE",name,"passed",flush=True)
        test.write_bytes(originals[test])
        for v in variants:
            name=v["name"]
            if any(r["name"]==name for r in results["records"]): continue
            deploy(v)
            cfg=read_json(PREVIOUS/v["mode"]/"settings.json")
            cfg["baseConfiguration"]["options"]["lightFieldOptions"]["calibrationProfile"]=str(out/"calibration.json")
            cfg.update(qualityProfile=True,timingPhases=["static"],captureTimingPhases=[])
            folder=out/name
            timing=invoke(runtime,folder,out/"tools/render_selection_quality.py",cfg)
            validation=validate_native(folder,v["mode"])
            record=dict(**v,validation=validation,timingProcesses=[timing],stageProfile=profile(folder))
            results["records"].append(record)
            write_json(out/"results.json",results)
            print("NATIVE",name,"exact IDs + HDR; frame",timing["median"],"stage",record["stageProfile"]["preselectionGpuMs"],flush=True)
        for batch,order in enumerate((list(reversed(variants)),variants[1::2]+variants[::2]),1):
            for v in order:
                row=next(r for r in results["records"] if r["name"]==v["name"])
                if len(row["timingProcesses"])>batch: continue
                deploy(v)
                cfg=read_json(out/v["name"]/"settings.json")
                cfg.update(seeds=[],qualityProfile=False)
                cfg["lightFieldOverrides"]["neighborDiagnosticSamples"]=0
                folder=out/f"timing-{batch}-{v['name']}"
                timing=invoke(runtime,folder,out/"tools/render_selection_quality.py",cfg)
                row["timingProcesses"].append(timing)
                row["medianMs"]=statistics.median(t["median"] for t in row["timingProcesses"])
                write_json(out/"results.json",results)
                print("TIMING",batch,v["name"],timing["median"],flush=True)
        success=True
    finally:
        for p,b in originals.items(): p.write_bytes(b)
        manifest.update(status=("complete" if phase=="combine" else "individuals-complete") if success else "partial",
            lastFinishedUtc=datetime.now(timezone.utc).isoformat(),
            isolatedRuntimeRestored=all(p.read_bytes()==b for p,b in originals.items()),
            sharedSourcesUnchanged=all(sha(Path(p))==digest for p,digest in manifest["sharedHashes"].items()))
        write_json(out/"manifest.json",manifest)
    print("COMPLETE",phase,out,flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",type=Path)
    p.add_argument("--phase",choices=("individuals","combine"),default="individuals")
    args=p.parse_args()
    out=args.run or OUTPUT/datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    if not out.exists(): setup(out)
    print("OUTPUT",out,flush=True)
    run(out,args.phase)


if __name__=="__main__":
    main()
