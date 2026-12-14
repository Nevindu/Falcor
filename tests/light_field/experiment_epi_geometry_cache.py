"""Isolated, selection-preserving EPI timing ablation: guide and view cache.

Redirects every C++ compiler/linker output to the experiment directory. The
shared renderer is never edited. This tests costs, not a new sampling policy.
"""
from __future__ import annotations
import argparse
import copy
import json
import os
from pathlib import Path
import re
import shutil
import statistics
import subprocess
import time

import numpy as np
from gris_1_tree_equal_time import read_rgb, provenance, write_json

ROOT = Path(__file__).resolve().parents[2]
BUILD = ROOT / "build/windows-ninja-msvc"
DEPLOY = BUILD / "bin/Release"
NINJA = Path("C:/packman-repo/chk/ninja/1.10.2+pipeline2996563-windows-x86_64/ninja.exe")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def replace(text, old, new):
    assert text.count(old) == 1, (old, text.count(old))
    return text.replace(old, new)


def build(out):
    dst = out / "build"
    dst.mkdir()
    src = ROOT / "Source/Modules/ReSTIRPathTracing/ReSTIRPathTracingLF.cpp"
    code = src.read_text(encoding="utf-8")
    code = replace(code, 'weighted && options.jointPoolBuilder != "EPI" && (options.cacheJointNeighbors || compatibility)',
                   'weighted && (options.cacheJointNeighbors || compatibility)')
    (dst / src.name).write_text(code, encoding="utf-8")
    commands = subprocess.check_output([str(NINJA), "-f", "build-Release.ninja", "-t", "commands",
        "bin/Release/plugins/PathTracer.dll"], cwd=BUILD, text=True).splitlines()
    compile_cmd = next(c for c in commands if " -c " in c and c.endswith('ReSTIRPathTracing\\ReSTIRPathTracingLF.cpp"'))
    lib_cmd = next(c for c in commands if "lib.exe" in c and "/out:Source\\Modules\\ReSTIRPathTracing\\Release\\ReSTIRPathTracing.lib " in c)
    link_cmd = commands[-1]
    write_json(dst / "original-commands.json", [compile_cmd, lib_cmd, link_cmd])
    obj = r"Source\Modules\ReSTIRPathTracing\CMakeFiles\ReSTIRPathTracing.dir\Release\ReSTIRPathTracingLF.cpp.obj"
    lib = r"Source\Modules\ReSTIRPathTracing\Release\ReSTIRPathTracing.lib"
    compile_cmd = replace(compile_cmd, str(src), str(dst / src.name))
    compile_cmd = replace(compile_cmd, "/Fo" + obj, '/Fo"' + str(dst / "LF.cpp.obj") + '"')
    compile_cmd = re.sub(r"/Fd\S+", '/Fd"' + (dst / "compile.pdb").as_posix() + '"', compile_cmd)
    compile_cmd = compile_cmd.replace(" /showIncludes", "") + ' /I"' + str(src.parent) + '"'
    lib_cmd = lib_cmd.split(" && ", 1)[1].rsplit("  && cd .", 1)[0]
    lib_cmd = replace(lib_cmd, lib, '"' + str(dst / "ReSTIRPathTracing.lib") + '"')
    lib_cmd = replace(lib_cmd, obj, '"' + str(dst / "LF.cpp.obj") + '"')
    link_cmd = link_cmd.split(" -- ", 1)[1].rsplit("  && cd .", 1)[0]
    link_cmd = replace(link_cmd, lib, '"' + str(dst / "ReSTIRPathTracing.lib") + '"')
    for old, new in ((r"/out:bin\Release\plugins\PathTracer.dll", "PathTracer.dll"),
                     (r"/implib:Source\RenderPasses\PathTracer\Release\PathTracer.lib", "PathTracer.lib"),
                     (r"/pdb:bin\Release\plugins\PathTracer.pdb", "PathTracer.pdb")):
        link_cmd = replace(link_cmd, old, old.split(":", 1)[0] + ':"' + str(dst / new) + '"')
    link_cmd += " /MANIFEST:EMBED"
    assert "/FoSource" not in compile_cmd and "/FdSource" not in compile_cmd
    assert "/out:Source" not in lib_cmd and "/out:bin" not in link_cmd and "--intdir" not in link_cmd
    script = '@echo off\ncall "C:\\Program Files\\Microsoft Visual Studio\\18\\Community\\VC\\Auxiliary\\Build\\vcvars64.bat" >nul\n'
    for c in (compile_cmd, lib_cmd, link_cmd):
        script += c + "\nif errorlevel 1 exit /b %errorlevel%\n"
    (dst / "build-isolated.bat").write_text(script, newline="\r\n")
    with (dst / "build.log").open("w") as log:
        process = subprocess.run(["cmd.exe", "/c", str(dst / "build-isolated.bat")], cwd=BUILD,
                                 stdout=log, stderr=subprocess.STDOUT, timeout=600)
    assert process.returncode == 0, dst / "build.log"
    shutil.copy2(dst / "PathTracer.dll", out / "runtime/plugins/PathTracer.dll")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("diagnosis", type=Path)
    args = p.parse_args()
    diagnosis = args.diagnosis.resolve()
    base = Path(read(diagnosis / "report.json")["baseline"])
    out = diagnosis / "geometry-cache-ablation"
    out.mkdir(exist_ok=False)
    print("ABLATION_DIRECTORY", out, flush=True)
    frozen = provenance()
    write_json(out / "provenance.json", frozen)
    shutil.copy2(__file__, out / Path(__file__).name)
    runtime = out / "runtime"
    shutil.copytree(DEPLOY, runtime, ignore=shutil.ignore_patterns("*.pdb", "*.lib", "*.exp", "__pycache__", "*.log"))
    build(out)
    print("ISOLATED_PLUGIN_BUILT", flush=True)
    worker = (ROOT / "tests/light_field/render_selection_quality.py").read_text()
    worker = replace(worker, 'measureReuseSuccess=False, profileReuseStages=True)',
                     'measureReuseSuccess=False, profileReuseStages=True, neighborDiagnosticSamples=0)')
    (out / "render.py").write_text(worker)
    ns = runtime / "shaders/ReSTIRPathTracing/LFNeighbors.slang"
    es = runtime / "shaders/ReSTIRPathTracing/LFEPISelector.slang"
    originals = {ns:ns.read_bytes(), es:es.read_bytes()}
    n = ns.read_text(); e = es.read_text()
    fast_e = replace(e, 'bool score(LightField lf, float3 guide, float shear, uint address, out float logScore)',
                     'bool score(float3 source, float3 guide, float shear, out float logScore)')
    fast_e = replace(fast_e, '        float3 source = lf.center(address); // actual continuous camera coordinate\n', '')
    fast_n = replace(n, 'float3 guide = lf.center(id); // Explicit per-physical-target nominal guide.',
                     'float3 guide = float3(id % (3u * lf.params.frameDim.x), lf.pixel(id).y, cachedGuidance[id].z);')
    fast_n = replace(fast_n, 'epi.score(lf, guide, shear, address, logScore)',
                     'epi.score(float3(hits[sideHit], uint(row), cachedGuidance[address].z), guide, shear, logScore)')
    for filename, text in (("LFNeighbors-cached-views.slang", fast_n), ("LFEPISelector-cached-views.slang", fast_e)):
        (out / filename).write_text(text)
    manifest = dict(status="running", runs=[], scope="fixed-camera selection-preserving cost ablation; shared renderer unchanged")
    write_json(out / "report.json", manifest)
    while read(diagnosis / "report.json")["status"] == "running":
        time.sleep(2)
    assert read(diagnosis / "report.json")["status"] == "complete"
    try:
        for repeat in range(2):
            for variant in (["guide-only", "guide-and-views"] if repeat == 0 else ["guide-and-views", "guide-only"]):
                ns.write_bytes(originals[ns] if variant == "guide-only" else fast_n.encode())
                es.write_bytes(originals[es] if variant == "guide-only" else fast_e.encode())
                folder = out / f"{variant}-{repeat}"
                folder.mkdir()
                cfg = copy.deepcopy(read(base / "EPI-run1/settings.json"))
                cfg.update(qualityProfile=True, unprofiledTiming=True, timingPhases=["static"], captureTimingPhases=[])
                if repeat:
                    cfg["seeds"] = cfg["seeds"][:1]
                cfg["lightFieldOverrides"].update(neighborDiagnosticSamples=8192 if repeat == 0 else 0,
                                                  measureReuseSuccess=False, profileReuseStages=False)
                write_json(folder / "settings.json", cfg)
                env = {k:v for k,v in os.environ.items() if not k.startswith("LF_")}
                env.update(LF_QUALITY_OUTPUT=str(folder), LF_QUALITY_SETTINGS=str(folder / "settings.json"), PYTHONDONTWRITEBYTECODE="1")
                print("START", folder.name, flush=True)
                with (folder / "process.log").open("w") as log:
                    process = subprocess.run([str(runtime / "Mogwai.exe"), "--headless", "--device-type", "d3d12", "--script", str(out / "render.py")],
                                              cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=1800)
                assert process.returncode == 0 and read(folder / "completion.json")["complete"], folder
                for i, seed in enumerate(cfg["seeds"]):
                    file = f"sample-{i:02d}.PathTracer.color.0.exr"
                    assert np.array_equal(read_rgb(folder / file), read_rgb(base / "EPI-run1" / file)), (variant, seed)
                    if repeat == 0:
                        assert (folder / f"seed-{i:02d}.u32").read_bytes() == (diagnosis / "EPI-capture0" / f"seed-{i:02d}.u32").read_bytes(), (variant, seed, "IDs")
                        assert (folder / f"seed-{i:02d}.u32.guidance.f32").read_bytes() == (diagnosis / "SSAT-PrunedRace-capture0" / f"seed-{i:02d}.u32.guidance.f32").read_bytes(), "guidance"
                wall = read(folder / "unprofiled-timings.json")["wallSamplesMs"]
                events = read(folder / "timings.json")["static"]["profiler"]["events"]
                row = dict(variant=variant, repeat=repeat, medianWallMs=statistics.median(wall), equalHDRSeeds=cfg["seeds"],
                           selectedIDsBitwiseEqual=repeat == 0, guidanceBitwiseEqual=repeat == 0,
                           gpuMs={k:statistics.mean(v["records"]) for k,v in events.items() if k.endswith('/gpu_time')})
                manifest["runs"].append(row)
                write_json(out / "report.json", manifest)
                print("COMPLETE", folder.name, row["medianWallMs"], flush=True)
        manifest["status"] = "complete"
    finally:
        for path, data in originals.items():
            path.write_bytes(data)
        # Restore the copied DLL too, retaining the experimental DLL in build/.
        shutil.copy2(DEPLOY / "plugins/PathTracer.dll", runtime / "plugins/PathTracer.dll")
        manifest.update(sharedProvenanceUnchanged=provenance() == frozen, isolatedShadersRestored=True, isolatedPluginRestored=True)
        write_json(out / "report.json", manifest)
        assert manifest["sharedProvenanceUnchanged"]
    print("ABLATION_COMPLETE", out, flush=True)


if __name__ == "__main__":
    main()
