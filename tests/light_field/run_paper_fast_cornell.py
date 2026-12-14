"""Small Cornell A/B for the paper's Fast spatial-neighbor selection settings.

Run from any directory: python tests/light_field/run_paper_fast_cornell.py
Outputs stay under D:\\Falcor9-Benchmarks\\paper_fast_cornell_performance.
"""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import statistics
import subprocess

ROOT = Path(__file__).resolve().parents[2]
DEPLOY = ROOT / "build/windows-ninja-msvc/bin/Release"
WORKER = ROOT / "tests/light_field/render_paper_fast_cornell.py"
BASE = Path(r"D:\Falcor9-Benchmarks\guided_random_disk_r8_1tree_equal_time\20261001T103328Z\quality\reuse\settings.json")
OUTPUT = Path(r"D:\Falcor9-Benchmarks\paper_fast_cornell_performance")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    assert BASE.is_file() and WORKER.is_file()
    for relative in ("Mogwai.exe", "Falcor.dll", "plugins/PathTracer.dll"):
        assert (DEPLOY / relative).is_file(), relative
    for name in ("LFRandomDisk.slang", "LFCompatibility.slang", "LFReuse.cs.slang"):
        source = ROOT / "Source/Modules/ReSTIRPathTracing" / name
        deployed = DEPLOY / "shaders/ReSTIRPathTracing" / name
        assert source.is_file() and deployed.is_file() and sha(source) == sha(deployed), name
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = OUTPUT / stamp
    out.mkdir(parents=True, exist_ok=False)
    shutil.copy2(WORKER, out / WORKER.name)
    shutil.copy2(Path(__file__), out / Path(__file__).name)
    base = json.loads(BASE.read_text())
    source_calibration = Path(base["baseConfiguration"]["options"]["lightFieldOptions"]["calibrationProfile"])
    assert source_calibration.is_file()
    shutil.copy2(source_calibration, out / "calibration.json")
    shutil.copy2(BASE, out / "base-settings.json")
    (out / "source-hashes.json").write_text(json.dumps({
        name: sha(ROOT / "Source/Modules/ReSTIRPathTracing" / name)
        for name in ("LFRandomDisk.slang", "LFCompatibility.slang", "LFReuse.cs.slang")
    } | {name: sha(DEPLOY / name) for name in ("Mogwai.exe", "Falcor.dll", "plugins/PathTracer.dll")}, indent=2))
    (out / "git-status.txt").write_text(subprocess.check_output(
        ["git", "status", "--short", "--untracked-files=all"], cwd=ROOT, text=True))
    print("PAPER_FAST_CORNELL_OUTPUT", out, flush=True)
    cases = [("paper_resolution", [1920, 1080], True),
             ("pixel_count_control", [960, 720], True)]
    rows = []
    for label, dimensions, temporal in cases:
        for guided in (False, True):
            case_name = f"{label}-{'guided' if guided else 'unguided'}"
            folder = out / case_name
            config = dict(baseSettings=str(out / "base-settings.json"),
                calibration=str(out / "calibration.json"), dimensions=dimensions,
                temporal=temporal, guided=guided, warmup=40,
                measuredFrames=16, profile=True)
            (out / f"{case_name}.json").write_text(json.dumps(config, indent=2))
            env = {k: v for k, v in os.environ.items() if not k.startswith("LF_")}
            env.update(LF_PAPER_CASE=str(out / f"{case_name}.json"),
                       LF_PAPER_OUTPUT=str(folder), PYTHONDONTWRITEBYTECODE="1")
            with (out / f"{case_name}.log").open("w") as log:
                process = subprocess.run([str(DEPLOY / "Mogwai.exe"), "--headless",
                    "--device-type", "d3d12", "--script", str(out / WORKER.name)],
                    cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=1200)
            if process.returncode or not (folder / "statistics.json").is_file():
                raise RuntimeError(f"{case_name}: inspect {out / (case_name + '.log')}")
            properties = json.loads((folder / "effective-properties.json").read_text())
            assert properties["reSTIRPathTracingOptions"]["useTemporalResampling"] is temporal
            effective = properties["lightFieldOptions"]
            for key, expected in dict(neighbors="RandomScreenDisk", spatialNeighbors=1,
                angularNeighbors=0, spatialRadius=30.0, rounds=1,
                randomDiskGuiding="PositionNormal" if guided else "None",
                randomDiskCandidates=32, randomDiskEarlyStop=True, repurposing=False).items():
                assert effective[key] == expected, (case_name, key, effective[key], expected)
            walls = json.loads((folder / "wall-times.json").read_text())
            stats = json.loads((folder / "statistics.json").read_text())
            assert len(walls) == 16 and stats["targets"] == dimensions[0] * dimensions[1] * 3
            assert stats["freshPaths"] == stats["targets"] and stats["reuseCandidateSlots"] == 1
            assert stats["temporalDomains"] == stats["targets"]
            assert bool(stats["compatibilityHitBytes"]) == guided
            events = json.loads((folder / "profile.json").read_text())["events"]
            gpu = {key: statistics.mean(value["records"]) for key, value in events.items()
                   if key.endswith("/gpu_time") and value.get("records")}
            row = dict(case=case_name, dimensions=dimensions, physicalSubpixels=stats["targets"],
                guided=guided, temporal=temporal, wallMedianMs=statistics.median(walls),
                wallMeanMs=statistics.mean(walls), wallSamplesMs=walls,
                gpuEventsMs=gpu, statistics=stats, path=str(folder))
            rows.append(row)
            (out / "results.json").write_text(json.dumps(rows, indent=2))
            print(case_name, f"{row['wallMedianMs']:.3f} ms", flush=True)
    report = ["# Cornell, paper Fast selection settings", "",
        "M=1 neighbor, K=32 proposal candidates, R=30 px, one spatial reuse pass, ",
        "Omega=0.05, beta=8, early stop on. Falcor 9 DirectInterlaced, one initial tree, ",
        "temporal reuse on, repurposing off, 40 warm-up frames and 16 clean timed frames. ",
        "D3D12 GPU stage capture is separate from the clean timing.", "",
        "| Resolution | Physical subpixels | Unguided | Guided | Guided overhead |", 
        "|---|---:|---:|---:|---:|"]
    for label, dimensions, _ in cases:
        unguided = next(r for r in rows if r["case"] == label + "-unguided")
        guided = next(r for r in rows if r["case"] == label + "-guided")
        a, b = unguided["wallMedianMs"], guided["wallMedianMs"]
        report.append(f"| {dimensions[0]}x{dimensions[1]} | {unguided['physicalSubpixels']:,} | {a:.3f} ms | {b:.3f} ms | {b-a:+.3f} ms ({(b/a-1)*100:+.1f}%) |")
    report.extend(["", "GPU stage capture (instrumented separately from clean wall timing):", "",
        "| Resolution | Unguided selection | Guided selection | Added selection | Guided nominal-hit guidance | GPU frame difference |",
        "|---|---:|---:|---:|---:|---:|"])
    def event(row, suffix):
        matches = [v for k, v in row["gpuEventsMs"].items() if k.endswith(suffix)]
        assert len(matches) == 1, (row["case"], suffix, matches)
        return matches[0]
    for label, dimensions, _ in cases:
        unguided = next(r for r in rows if r["case"] == label + "-unguided")
        guided = next(r for r in rows if r["case"] == label + "-guided")
        u = event(unguided, "LF neighbor selection/gpu_time")
        g = event(guided, "LF neighbor selection/gpu_time")
        hit = event(guided, "LF joint guidance/gpu_time")
        total = event(guided, "/onFrameRender/gpu_time") - event(unguided, "/onFrameRender/gpu_time")
        report.append(f"| {dimensions[0]}x{dimensions[1]} | {u:.3f} ms | {g:.3f} ms | {g-u:.3f} ms | {hit:.3f} ms | {total:.3f} ms |")
    report.extend(["", "This reproduces the paper's Fast selection *parameters*, not its renderer: ",
        "Falcor traces physical RGB subpixels, uses a fresh nominal-hit pass and a distinct ",
        "proposal sequence/selector, and performs light-field path shifts. Its panel ",
        "calibration is native 1440x2560; 1920x1080 is a performance-only diagnostic. ",
        "The 960x720 control has 2,073,600 subpixels, matching the paper's 1920x1080 ",
        "pixel count. These timings should not be treated as a reproduction of the ",
        "paper's total-frame overhead.", "",
        "The paper reports 0.1–0.3 ms for Fast selection and 1.3–4.4% ",
        "total-frame overhead (Sec. 7.2, Table 1): ",
        "https://research.nvidia.com/labs/rtr/publication/junkins2026compatibility/junkins2026compatibility.pdf. ",
        "Falcor's M=1 shader still uses its general A-ES proposal/key loop; the paper ",
        "uses A-Chao for M=1, a precomputed R2 candidate sequence, and a different ",
        "renderer/G-buffer pipeline. The GPU and scene also differ."])
    (out / "REPORT.md").write_text("\n".join(report) + "\n")
    print("REPORT", out / "REPORT.md", flush=True)


if __name__ == "__main__":
    main()
