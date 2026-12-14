"""Isolated native EPI cost investigation; never edits shared renderer shaders."""
import argparse
import copy
import json
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import time

import numpy as np
from gris_1_tree_equal_time import provenance, read_rgb, sha, write_json

ROOT = Path(__file__).resolve().parents[2]
DEPLOY = ROOT / "build/windows-ninja-msvc/bin/Release"
BASE = Path("D:/Falcor9-Benchmarks/epi_9bins_5rows/20261011-coverage")


def read(p):
    return json.loads(p.read_text())


def replace(s, old, new):
    assert s.count(old) == 1, (old, s.count(old))
    return s.replace(old, new)


class Investigation:
    def __init__(self, out, resume=False):
        self.out = out.resolve()
        self.runtime = self.out / "runtime"
        self.shader = self.runtime / "shaders/ReSTIRPathTracing"
        if not resume:
            self.out.mkdir(parents=True, exist_ok=False)
            shutil.copytree(DEPLOY, self.runtime, ignore=shutil.ignore_patterns("*.pdb", "*.lib", "*.exp", "*.log", "__pycache__", ".shadercache"))
            worker = (ROOT / "tests/light_field/render_selection_quality.py").read_text()
            worker = replace(worker, 'measureReuseSuccess=False, profileReuseStages=True)',
                             'measureReuseSuccess=False, profileReuseStages=True, neighborDiagnosticSamples=0)')
            (self.out / "render.py").write_text(worker)
            shutil.copy2(__file__, self.out / Path(__file__).name)
            write_json(self.out / "provenance.json", provenance())
            write_json(self.out / "report.json", dict(status="running", baseline=str(BASE), runs=[]))
        self.report = read(self.out / "report.json")
        self.original = {n: (DEPLOY / "shaders/ReSTIRPathTracing" / n).read_bytes()
                         for n in ("LFNeighbors.slang", "LFEPISelector.slang", "LFReuse.cs.slang")}

    def restore(self):
        for n, data in self.original.items():
            (self.shader / n).write_bytes(data)
        assert provenance() == read(self.out / "provenance.json")

    def install(self, label, patches):
        self.restore()
        folder = self.out / "variants" / label
        folder.mkdir(parents=True, exist_ok=True)
        for n, text in patches.items():
            (folder / n).write_text(text)
            (self.shader / n).write_text(text)

    def run(self, label, arm="EPI-baseline", overrides=None, profile=True, expect_equal=True, seed_count=2):
        folder = self.out / label
        folder.mkdir(exist_ok=False)
        cfg = copy.deepcopy(read(BASE / f"{arm}-run1/settings.json"))
        cfg.update(seeds=cfg["seeds"][:seed_count], qualityProfile=profile, unprofiledTiming=profile,
                   timingPhases=["static"], captureTimingPhases=[], timingWarmup=24, timingFrames=16)
        cfg["lightFieldOverrides"].update(neighborDiagnosticSamples=8192, measureReuseSuccess=False,
                                            profileReuseStages=False, **(overrides or {}))
        write_json(folder / "settings.json", cfg)
        write_json(folder / "shader-hashes.json", {n: sha(self.shader / n) for n in self.original})
        env = {k:v for k,v in os.environ.items() if not k.startswith("LF_")}
        env.update(LF_QUALITY_OUTPUT=str(folder), LF_QUALITY_SETTINGS=str(folder / "settings.json"), PYTHONDONTWRITEBYTECODE="1")
        print("START", label, flush=True)
        start = time.perf_counter()
        with (folder / "process.log").open("w") as log:
            p = subprocess.run([str(self.runtime / "Mogwai.exe"), "--headless", "--device-type", "d3d12", "--script", str(self.out / "render.py")],
                               cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=1200)
        write_json(folder / "process-result.json", dict(exitCode=p.returncode, processReaped=True, seconds=time.perf_counter()-start))
        assert p.returncode == 0 and read(folder / "completion.json")["complete"], folder / "process.log"
        equal = []
        for i, seed in enumerate(cfg["seeds"]):
            filename = f"sample-{i:02d}.PathTracer.color.0.exr"
            same = np.array_equal(read_rgb(folder / filename), read_rgb(BASE / f"{arm}-run1" / filename))
            if expect_equal:
                assert same, (label, seed, "HDR differs")
            equal.append(same)
        row = dict(label=label, arm=arm, hdrBitwiseEqual=equal, seeds=cfg["seeds"], profile=profile)
        if profile:
            wall = read(folder / "unprofiled-timings.json")["wallSamplesMs"]
            events = read(folder / "timings.json")["static"]["profiler"]["events"]
            row.update(frameMs=statistics.median(wall), gpuMs={k:statistics.mean(v["records"]) for k,v in events.items() if k.endswith("/gpu_time")})
        self.report["runs"].append(row)
        write_json(self.out / "report.json", self.report)
        print("COMPLETE", label, row.get("frameMs", "capture"), flush=True)
        return row


def heap_variant(original):
    s = original.decode()
    start = s.index("    [mutating] void offer(uint capacity")
    end = s.index("\n    void sortedIDs", start)
    old = s[start:end]
    new = '''    // Diagnostic prototype: singleton addresses are unique across bins/rows.
    // Retain exactly the original random keys and final sorted-ID order.
    [mutating] void offer(uint capacity, uint epoch, uint target, uint group, uint address, float logScore)
    {
        if (capacity == 0 || !isfinite(logScore)) return;
        float key = lfEPILogRace(epoch, target, group) - logScore;
        if (!isfinite(key)) return;
        if (count == capacity)
        {
            if (!better(key, group, keys[0], groups[0])) return;
            uint node = 0;
            while (2u * node + 1u < count)
            {
                uint child = 2u * node + 1u;
                if (child + 1u < count && better(keys[child], groups[child], keys[child+1u], groups[child+1u])) ++child;
                if (!better(key, group, keys[child], groups[child])) break;
                groups[node] = groups[child]; keys[node] = keys[child];
                node = child;
            }
            groups[node] = group; keys[node] = key;
        }
        else
        {
            uint node = count++;
            while (node > 0)
            {
                uint parent = (node - 1u) / 2u;
                if (!better(keys[parent], groups[parent], key, group)) break;
                groups[node] = groups[parent]; keys[node] = keys[parent];
                node = parent;
            }
            groups[node] = group; keys[node] = key;
        }
    }
'''
    return s[:start] + "#if LF_SINGLETON_INTERLACED\n" + new + "#else\n" + old + "\n#endif\n" + s[end:]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    rig = Investigation(args.output)
    print("INVESTIGATION_DIRECTORY", rig.out, flush=True)
    try:
        rig.run("EPI-original")
        rig.run("SSAT-PrunedRace", arm="SSAT-PrunedRace")
        rig.run("EPI-indexed", overrides=dict(epiLookup="Indexed"))
        rig.run("EPI-wide", arm="EPI")
        rig.install("singleton-heap", {"LFEPISelector.slang": heap_variant(rig.original["LFEPISelector.slang"])})
        rig.run("EPI-heap", seed_count=8)
        # Verify selected-ID equality as well as all eight native HDR realizations.
        for i in range(2):
            assert (rig.out / "EPI-original" / f"seed-{i:02d}.u32").read_bytes() == (rig.out / "EPI-heap" / f"seed-{i:02d}.u32").read_bytes()
            assert (rig.out / "EPI-original" / f"seed-{i:02d}.u32").read_bytes() == (rig.out / "EPI-indexed" / f"seed-{i:02d}.u32").read_bytes()
        rig.report.update(status="complete", indexedAndHeapSelectedIDParity=True)
    except BaseException as e:
        rig.report.update(status="partial", failure=str(e))
        raise
    finally:
        rig.restore()
        rig.report.update(sharedRendererUnchanged=True, isolatedShadersRestored=True)
        write_json(rig.out / "report.json", rig.report)


if __name__ == "__main__":
    main()
