"""Check experimental pruned selections against full enumeration in the copied runtime."""
import argparse
from pathlib import Path
import subprocess

from run_ssat_spatial_sigma_sweep import ROOT, write_json


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run",type=Path)
    args = p.parse_args()
    out = args.run
    runtime = out / "runtime"
    source = runtime / "shaders/ReSTIRPathTracing/LFSSAT.slang"
    neighbors = runtime / "shaders/ReSTIRPathTracing/LFNeighbors.slang"
    test = runtime / "shaders/Tests/Rendering/LFSSATOptimizedTests.cs.slang"
    original = {path:path.read_bytes() for path in (source,neighbors,test)}
    records = []
    try:
        for name in ("target_view_prior","wide_vertical","wide_vertical_prior","spaced_rows"):
            source.write_bytes((out / f"LFSSAT-{name}.slang").read_bytes())
            n = (out / f"LFNeighbors-{name}.slang").read_bytes()
            t = original[test]
            if name.startswith("wide_vertical"):
                # The production reference builder is unused by the render path.
                # Extend its exhaustive scan to cover the wider experimental stencil.
                old = b"int extent = int(ssatGatherRadius + 1u);"
                assert n.count(old) == 1
                n = n.replace(old,b"int2 extent = int2(ssatGatherRadius + 1u, ssatGatherRadius + 3u);")
            if name.startswith("wide_vertical") or name == "spaced_rows":
                t = t.replace(b"queries.bases[family] - 2",b"queries.bases[family] - int2(2, 4)")
                t = t.replace(b"queries.bases[family] + 2",b"queries.bases[family] + int2(2, 4)")
            neighbors.write_bytes(n)
            test.write_bytes(t)
            log_path = out / f"oracle-{name}.log"
            with log_path.open("w") as log:
                completed = subprocess.run([str(runtime / "FalcorTest.exe"),"--device-type","d3d12",
                    "--test-case","LightFieldSSATPruned"],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,timeout=300)
            text = log_path.read_text(errors="replace")
            passed = completed.returncode == 0 and "[  PASSED  ]" in text
            records.append(dict(variant=name,returncode=completed.returncode,passed=passed,
                tail=text[-2000:]))
            write_json(out / "oracle-results.json",dict(records=records))
            print(name,passed,flush=True)
            if not passed:
                raise RuntimeError(f"Oracle validation failed; see {log_path}")
    finally:
        for path,data in original.items():
            path.write_bytes(data)
        write_json(out / "oracle-results.json",dict(records=records,
            isolatedRuntimeRestored=all(path.read_bytes()==data for path,data in original.items())))


if __name__ == "__main__":
    main()
