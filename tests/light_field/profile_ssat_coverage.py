"""Separate stage profiles to locate moving-window overhead after clean timing."""
import argparse
import statistics
from pathlib import Path

from experiment_ssat_coverage import invoke
from run_ssat_spatial_sigma_sweep import read_json,write_json


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("run",type=Path)
    out=p.parse_args().run
    assert read_json(out/"manifest.json")["status"]=="accepted"
    runtime=out/"runtime"
    source=runtime/"shaders/ReSTIRPathTracing/LFSSAT.slang"
    neighbors=runtime/"shaders/ReSTIRPathTracing/LFNeighbors.slang"
    originals={path:path.read_bytes() for path in (source,neighbors)}
    records=[]
    try:
        for name in ("fixed9","moving5"):
            source.write_bytes((out/f"LFSSAT-{name}.slang").read_bytes())
            neighbors.write_bytes((out/f"LFNeighbors-{name}.slang").read_bytes())
            cfg=read_json(out/name/"settings.json")
            cfg.update(seeds=[],qualityProfile=True,timingPhases=["static"],captureTimingPhases=[])
            cfg["lightFieldOverrides"]["neighborDiagnosticSamples"]=0
            folder=out/f"profile-{name}"
            clean=invoke(runtime,folder,out/"tools/render_selection_quality.py",cfg)
            profile=read_json(folder/"timings.json")["static"]
            events=profile["profiler"]["events"]
            gpu={key:statistics.mean(value["records"]) for key,value in events.items() if key.endswith("/gpu_time") and value["records"]}
            selection=[value for key,value in gpu.items() if key.endswith("LF weighted neighbor preselection/gpu_time")]
            assert len(selection)==1
            records.append(dict(name=name,preselectionGpuMs=selection[0],gpuEvents=gpu,extraCleanTiming=clean))
            write_json(out/"stage-profiles.json",dict(records=records))
            print("PROFILE",name,selection[0],flush=True)
    finally:
        for path,data in originals.items():
            path.write_bytes(data)
        write_json(out/"stage-profiles.json",dict(records=records,isolatedRuntimeRestored=all(path.read_bytes()==data for path,data in originals.items())))


if __name__=="__main__":
    main()
