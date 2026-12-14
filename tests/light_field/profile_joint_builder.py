"""Native analytic builder diagnostics. Temporary deployed shaders; always restored.

Prefix probes are NOT renderers/correctness tests. Their observable checksums
prevent dead-code elimination. They retain production predicates up to each cut,
but removing later work changes register pressure, scheduling and divergence.
Timing differences are workload diagnostics, not exact additive attribution.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

ROOT = Path(__file__).resolve().parents[2]
DEPLOY = ROOT / "build/windows-ninja-msvc/bin/Release"
parser = argparse.ArgumentParser()
parser.add_argument("cases", nargs="*", default=["baseline", "counts", "intervals", "addresses", "support", "visibility", "scoring"])
args = parser.parse_args()
out = ROOT / "build/lf-joint-builder-profile" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
out.mkdir(parents=True)
print(out, flush=True)
files = {name: DEPLOY / "shaders/ReSTIRPathTracing" / name for name in ["LFNeighbors.slang", "LFReuse.cs.slang"]}
backups = {name: path.read_bytes() for name, path in files.items()}
for folder, prefix in [("Source/Modules/ReSTIRPathTracing", "ReSTIRPathTracing"), ("Source/RenderPasses/PathTracer", "RenderPasses/PathTracer")]:
    for source in (ROOT / folder).glob("*.slang"):
        assert source.read_bytes() == (DEPLOY / "shaders" / prefix / source.name).read_bytes(), source
for name, data in backups.items():
    (out / (name + ".original")).write_bytes(data)
(out / "runner.py").write_bytes(Path(__file__).read_bytes())

def replace_once(text, old, new):
    assert text.count(old) == 1, (old, text.count(old))
    return text.replace(old, new)

def shaders(case):
    neighbor = backups["LFNeighbors.slang"].decode().replace("\r\n", "\n")
    reuse = backups["LFReuse.cs.slang"].decode().replace("\r\n", "\n")
    if case == "baseline":
        return neighbor, reuse
    neighbor = replace_once(neighbor, "    uint count;", "    uint count;\n    uint diagnostic[12];\n    uint checksum;")
    start = neighbor.index("    LFNeighborPool buildJointPoolAnalytic")
    end = neighbor.index("    LFNeighborPool buildJointPool(uint", start)
    body = neighbor[start:end]
    body = body.replace("return buildJointPoolIndexed(id, shear);", "{ LFNeighborPool fallback = buildJointPoolIndexed(id, shear); fallback.diagnostic[0] = 1; return fallback; }")
    if case.startswith("analytic-"):
        case = case.removeprefix("analytic-")
        body = body.replace("{ LFNeighborPool fallback = buildJointPoolIndexed(id, shear); fallback.diagnostic[0] = 1; return fallback; }", "{ LFNeighborPool fallback = {}; return fallback; }")
    if case == "fallback-only":
        body = replace_once(body, "        int yMin =", "        return pool; // Diagnostic: execute only indexed fallback domains.\n        int yMin =")
    elif case == "no-fallback":
        body = body.replace("{ LFNeighborPool fallback = buildJointPoolIndexed(id, shear); fallback.diagnostic[0] = 1; return fallback; }", "{ LFNeighborPool fallback = {}; return fallback; }")
    elif case == "counts":
        fallback = "{ LFNeighborPool fallback = buildJointPoolIndexed(id, shear); fallback.diagnostic[0] = 1; return fallback; }"
        assert body.count(fallback) == 3
        pieces = body.split(fallback)
        body = pieces[0] + "".join(fallback.replace("return fallback;", f"fallback.diagnostic[{9 + i}] = 1; return fallback;") + pieces[i + 1] for i in range(3))
        body = body.replace("float dy = float(y) - q.y;", "pool.diagnostic[1]++;\n            float dy = float(y) - q.y;")
        body = body.replace("float D = sign *", "pool.diagnostic[2]++;\n                float D = sign *")
        body = body.replace("uint member = lf.targetID", "pool.diagnostic[3]++;\n                    uint member = lf.targetID")
        body = body.replace("float3 delta = coordinate(member) - q;", "pool.diagnostic[4]++;\n                    float3 delta = coordinate(member) - q;")
        body = body.replace("if (!indexedJointGroupVisible", "pool.diagnostic[5]++;\n                    if (!indexedJointGroupVisible")
        body = body.replace("pool.insert(group, score(group, q, shear, true));", "pool.diagnostic[6]++; pool.diagnostic[7] += groups[group].count;\n                    pool.insert(group, score(group, q, shear, true));")
        body = body.replace("        return pool;", "        pool.diagnostic[8] = pool.count;\n        return pool;")
        # Exact fallback count; systematic 1/1024 target sample for workload counts.
        offsets = [12, 20, 24, 28, 40, 44, 48, 52, 56, 60, 64, 68]
        # Statistics are cleared AFTER cache construction. Carry counts through
        # the diagnostic cache and aggregate in first-round selection instead.
        code = "\n".join(f"        lfCountWave(gReSTIR.lfStatistics, {offset}, " + (f"gJointPool[diagnosticBase + {i}]" if i == 0 or i >= 9 else f"(id % 1024u == 0u ? gJointPool[diagnosticBase + {i}] : 0u)") + ");" for i, offset in enumerate(offsets))
        reuse = replace_once(reuse, "    gJointPool[base + kLFPool] = pool.count;", "    for (uint i = 0; i < 12; ++i) gJointPool[base + i] = pool.diagnostic[i];\n    gJointPool[base + kLFPool] = 0; // Diagnostic output only.")
        marker = "    SampleGenerator rng = SampleGenerator(uint2(id, 0x4e454947u), gParams.seed + 0x9e3779b9u * gRound);"
        reuse = replace_once(reuse, marker, marker + "\n    if (gRound == 0)\n    {\n        uint diagnosticBase = id * (kLFPool + 1);\n" + code + "\n    }")
    elif case == "no-dedup":
        # Historical diagnostic; this scan has now been removed in production.
        body = body.replace("if (retained) continue;", "// Diagnostic: no pre-score retained-group suppression.")
    else:
        # Remove only the retained-group fast rejection; no prefix builds a pool.
        body = body.replace("if (retained) continue;", "// Prefix: no ranked pool exists.")
        markers = {
            "intervals": ("                for (int n = first; n <= last; ++n)", "                pool.checksum += uint(first) * 1664525u + uint(last);\n                continue;\n"),
            "addresses": ("                    // A conservative branch can contain extra addresses.", "                    pool.checksum += group + 1u;\n                    continue;\n"),
            "support": ("                    if (!isJointRepresentative", "                    pool.checksum += group + 1u;\n                    continue;\n"),
            "representative": ("                    if (!indexedJointGroupVisible", "                    pool.checksum += group + 1u;\n                    continue;\n"),
            "visibility": ("                    // score() evaluates ALL members", "                    pool.checksum += group + 1u;\n                    continue;\n"),
        }
        if case in markers:
            marker, addition = markers[case]
            body = replace_once(body, marker, addition + marker)
        else:
            assert case == "scoring"
        body = replace_once(body, "pool.insert(group, score(group, q, shear, true));", "pool.checksum += asuint(score(group, q, shear, true));")
        reuse = replace_once(reuse, "    gJointPool[base + kLFPool] = pool.count;", "    gJointPool[base] = pool.checksum; // Observable diagnostic sink; count is zero.\n    gJointPool[base + kLFPool] = pool.count;")
    neighbor = neighbor[:start] + body + neighbor[end:]
    return neighbor, reuse

template = (ROOT / "tests/light_field/render_benchmark.py").read_text()
template = template.replace("assert destination.exists() and sha(source) == sha(destination), source", "assert destination.exists(), source")
template = template.replace("    assert statistics[\"reuseForwardShifts\"] > 0, statistics", "    pass")
template = template.replace('assert before["reuseForwardShifts"] > 0, before', 'pass # Prefix probes deliberately emit empty pools.')
# Retain scene/options setup, but use continuous motion for reliable contiguous GPU events.
template = template[:template.index('render("initial", 0)')] + '''
render("initial", 0)
for i in range(warmup):
    render("warmup", i)
m.profiler.start_capture(4)
for i in range(3):
    render("measured", i)
render("profiler-drain", 0)
capture = m.profiler.end_capture()
(out / "profiler.json").write_text(json.dumps(capture, indent=2))
(out / "statistics.json").write_text(json.dumps(renderer.readLightFieldStatistics(), indent=2))
exit()
'''
report = []
try:
    for case in args.cases:
        directory = out / case
        directory.mkdir()
        for (name, path), text in zip(files.items(), shaders(case)):
            path.write_text(text)
            (directory / name).write_bytes(path.read_bytes())
        script = directory / "render.py"
        script.write_text(template)
        env = {k: v for k, v in os.environ.items() if not k.startswith("LF_")}
        env.update(LF_BENCH_OUTPUT=str(directory), LF_BENCH_WORKLOAD="legacy", LF_BENCH_STAGES="1",
            LF_BENCH_CACHE="1", LF_BENCH_REPURPOSING="1", LF_BENCH_JOINT_BUILDER="Analytic",
            LF_BENCH_SCHEDULE="Direct", LF_BENCH_CAMERA_STEP="0.00025", LF_BENCH_DEVICE_TYPE="d3d12",
            LF_BENCH_WARMUP="6", LF_BENCH_FRAMES="3")
        begin = time.perf_counter()
        with (directory / "process.log").open("w") as log:
            process = subprocess.run([str(DEPLOY / "Mogwai.exe"), "--headless", "--device-type", "d3d12", "--script", str(script)], cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=240)
        (directory / "process-result.json").write_text(json.dumps(dict(exitCode=process.returncode, seconds=time.perf_counter()-begin, processReaped=True)))
        assert process.returncode == 0, directory / "process.log"
        profile = json.loads((directory / "profiler.json").read_text())
        assert profile["frame_count"] == 3
        events = {k: v["records"] for k, v in profile["events"].items() if k.endswith("/gpu_time") and "LF joint" in k}
        row = dict(case=case, gpuEvents=events, statistics=json.loads((directory / "statistics.json").read_text()),
            frameTimes=json.loads((directory / "frame-times.json").read_text()))
        if case == "counts":
            stats = row["statistics"]
            mapping = dict(fallbackTargets="identityTests", sampledRows="inverseTests",
                sampledPeriods="inverseFailures", sampledAddresses="repeatedIdentityFailures",
                sampledSupportTests="temporalDomains", sampledVisibilityTests="temporalForwardShifts",
                sampledScoreCalls="temporalReverseShifts", sampledScoredMembers="reuseInverseTests",
                sampledRetainedGroups="reuseInverseFailures", fallbackDomainGuard="reuseIdentityFailures",
                fallbackQuadraticGuard="rejectedDeltaConnectionTests", fallbackArithmeticGuard="rejectedDeltaConnectionFailures")
            counts = {key: stats[value] for key, value in mapping.items()}
            counts.update(targets=stats["targets"], sampledTargets=(stats["targets"] + 1023) // 1024,
                variants=stats["jointCacheVariants"])
            assert counts["sampledRows"] > 0, "Counters were lost or not executed"
            assert counts["fallbackTargets"] == sum(counts[key] for key in ["fallbackDomainGuard", "fallbackQuadraticGuard", "fallbackArithmeticGuard"])
            (directory / "decoded-counts.json").write_text(json.dumps(counts, indent=2))
            row["decodedCounts"] = counts
        report.append(row)
        (out / "report.json").write_text(json.dumps(report, indent=2))
        print(case, json.dumps(events), flush=True)
finally:
    for name, contents in backups.items():
        files[name].write_bytes(contents)
    restored = all(files[name].read_bytes() == contents for name, contents in backups.items())
    (out / "restoration.json").write_text(json.dumps(dict(restored=restored, sha256={name: hashlib.sha256(data).hexdigest() for name, data in backups.items()}), indent=2))
    assert restored
