"""Validate capture coverage and write the completed compact-reservoir run report."""
import array
import json
from pathlib import Path
import shutil
import sys

out=Path(sys.argv[1])
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def write(p,x):p.write_text(json.dumps(x,indent=2),encoding='utf-8')
r=read(out/'results.json');assert r['complete'] and r['parityPassed']
coverage=[];n=1440*2560*3
for frame in (24,36,48,55,63):
    valid=[]
    with (out/f'jobs/validation-off/neighbors-{frame:03d}.bin').open('rb') as f:
        for slot in range(7):
            ids=array.array('I');ids.fromfile(f,n)
            count=n-ids.count(0xffffffff);assert count>0,(frame,slot)
            valid.append(count)
        assert not f.read(1)
    coverage.append(dict(frame=frame,validIdsPerPlane=valid,totalIdsCompared=7*n))
write(out/'neighbor-coverage.json',coverage)
off=read(out/'jobs/validation-off/cache-state.json');on=read(out/'jobs/validation-on/cache-state.json')
assert off['reservoirStrideBytes']==96 and on['reservoirStrideBytes']==84
assert off['reservoirBankBytes']-on['reservoirBankBytes']==r['mainBankSavedBytes']
for name in ('timing-on-1','timing-on-2','timing-off'):
    s=read(out/'jobs'/name/'cache-state.json');assert s['selectedNeighborCaptureBytes']==0
manifest=read(out/'manifest.json');prior=Path(manifest['baseline'])
old=read(prior/'manifest.json')
changed=[p for p,h in manifest['sourceHashes'].items() if old['sourceHashes'].get(p)!=h]
write(out/'changed-sources.json',changed)
rows='\n'.join(f"| {x['label']} | {x['medianMs']:.4f} |" for x in r['timings'])
report=f'''# Point reservoir layout: Cornell TS3A3 quick check

Completed: implementation build, two layout-validation processes, and three independent profiler-off timing processes.

| Measurement | ms/frame |
| --- | ---: |
| Recorded baseline | {r['previousMedianMs']:.4f} |
{rows}
| Compact median of two process medians | {r['medianMs']:.4f} |

Difference against recorded baseline: {r['savedMs']:.4f} ms/frame, {r['percentLower']:.3f}% lower frame time. Difference against the single contemporary old-layout process: {r['contemporarySavedMs']:.4f} ms/frame. A quick check, not a confidence interval or multi-scene performance claim.

## Implementation

Point reservoirs can store a target ID and reconstruct the exact zero filter coordinates through the existing lfSample interface. The generic LFSample and CPU/shared layout remain unchanged. Non-Point reservoirs retain their full filter coordinates. compactPointReservoirs=true enables this layout. The delivered default remains false because this benchmark regressed frame time. Seeds, weights, path geometry and radiance retain their existing precision.

GPU reflection verified 96 -> 84 bytes/reservoir. The four full-resolution banks shrink from {off['reservoirBankBytes']} to {on['reservoirBankBytes']} bytes: {r['mainBankSavedBytes']/2**20:.2f} MiB saved. Scratch reservoirs also use the smaller stride.

## Exact parity

One paired seed trajectory (27182819), five checkpoints (24,36,48,55,63), all 11,059,200 targets. Full temporal IDs plus three spatial and three angular slot IDs, including rejected/invalid sentinels, compared byte-for-byte: 387,072,000 IDs, zero mismatches. Coverage verifies each plane contains valid selections; it is not an all-empty-buffer comparison.

All five float32 RGB images and retained primary-emission buffers were byte-identical. The final validation image also matches the frozen 34.10 ms baseline image exactly. All three uninstrumented timing runs match that final image. No historical checkpoint images other than frame63 were available in the quick baseline.

captureSelectedNeighbors is opt-in and records the actual selected IDs without altering RNG or selection. It preserves the active compact geometry gate and Point fast paths. The extra 309,657,600-byte capture buffer, its clears, and shader stores are absent in timed runs. This diagnostic supports full-sampling EPIDirect with equal prefix/final slot counts and one temporal candidate.

## Protocol

Same diffuse Cornell scene/calibration as {prior}; native1440x2560,66 DiscreteNominal Point views, OwningChannel, ReducedLattice SpatialAngular, General camera motion, cached temporal views, procedural singleton groups, compact geometry gate. Hybrid six-bounce paths, history cap20, T -> S3 -> A3. Exact prior64 camera poses and per-frame seeds retained.

Each timing process has >=2s and >=8 preconditioning frames, then resets and runs the64-frame trajectory. Medians use40 moving frames16..55. CPU wall renderFrame+device.wait; profiler off. Pose/seed assignment, IO, captures and statistics reads are outside measured frame calls. Validation processes are separate and excluded from timing aggregation.

## Evidence and limits

manifest.json freezes runtime/source/input hashes and points to the accessible D: baseline. parity.json records exact file comparisons. neighbor-coverage.json records valid selections per plane. jobs contains settings, effective properties, logs, complete frame times, captured images and neighbor buffers. completion.json confirms both validation workers and all three timing workers completed.

Parity is established for the tested scene, seed and five checkpoints. Box/Gaussian modes retain the old layout by construction but were not render-benchmarked here. No estimator, precision, sample count, neighbor algorithm or camera calibration was changed.
'''
(out/'REPORT.md').write_text(report,encoding='utf-8')
shutil.copy2(__file__,out/Path(__file__).name)
shutil.copy2(Path(__file__).resolve().parents[2]/'tmp/build-compact-point-reservoir.log',out/'build.log')
print(json.dumps(r),flush=True)
