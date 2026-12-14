"""Gaussian SSAT XY{-3,0,3}, sigma3/0.5, cutoff2; isolated matched-frame test."""
import argparse
import copy
from datetime import datetime, timezone
import difflib
import json
import os
from pathlib import Path
import shutil
import subprocess
import traceback

import numpy as np
import benchmark_pruned_four_tree_two_round as q
from benchmark_lf_baseline_ablation import hashes, idle, read, write, sha

ROOT=q.ROOT
FROZEN=q.BASE
PRIOR=q.OUT
OUT=ROOT/'build/lf-pruned-gaussian-xy3/20261022-point'
ARM='gaussian-xy3'


def replace(source, old, new, count=1):
    assert source.count(old)==count,(old,source.count(old),count)
    return source.replace(old,new)


def variants():
    s=(FROZEN/'runtime/shaders/ReSTIRPathTracing/LFSSAT.slang').read_text()
    n=(FROZEN/'runtime/shaders/ReSTIRPathTracing/LFNeighbors.slang').read_text()
    original=(s,n)
    s=replace(s,'#define LF_SSAT_PRUNED_CUTOFF 6','#define LF_SSAT_PRUNED_CUTOFF 2')
    s=replace(s,'// 3x3 unit-pixel spatial offsets at seven unit-view offsets (-3..3).',
        '// Isolated Gaussian XY{-3,0,+3}, radius-one gathers, seven view offsets {-3..3}.')
    s=replace(s,'float pad = float(radius + 2u);','float pad = float(radius + 4u);')
    s=replace(s,'// Union of nine (2r+1)^2 pixel windows centered on floor(query)+(-1..1)^2.',
        '// Radius-one windows at {-3,0,+3} tile nine pixel columns and nine rows.')
    s=replace(s,'all(abs(pixel - bases[query]) <= int(radius + 1u))',
        'all(abs(pixel - bases[query]) <= int(radius + 3u))')
    s=replace(s,'abs(y - bases[query].y) > 2','abs(y - bases[query].y) > 4')
    s=replace(s,'bases[query].x - 2','bases[query].x - 4')
    s=replace(s,'bases[query].x + 2','bases[query].x + 4')
    for axis,count in [('x',3),('y',2)]:
        s=replace(s,f'pixel.{axis} - bases[i].{axis} - d',f'pixel.{axis} - bases[i].{axis} - 3 * d',count)
        s=replace(s,f'centers[i].{axis} + float(d)',f'centers[i].{axis} + float(3 * d)',count)
    s=replace(s,'y - baseY - d','y - baseY - 3 * d')
    s=replace(s,'centers[3].y + float(d)','centers[3].y + float(3 * d)')
    s=replace(s,'uint terms = uint(3 - abs(pixel.x - bases[i].x));',
        'uint terms = 1u; // Disjoint radius-one windows at offsets -3,0,+3.')
    start=s.index('        for (int part = 0; part < 2 && first + part <= last; ++part)')
    end=s.index('        return ranges;',start)
    s=s[:start]+'''        // Nine columns can intersect three raw periods; compact all nonempty
        // cutoff-two runs. On Go, 27 addresses admit at most two such runs.
        int part = 0;
        for (int m = first; m <= last; ++m)
        {
            int a = max(lo, int(ceil(pitch * (float(m) + support.x) - b - 0.03125f)));
            int z = min(hi, int(floor(pitch * (float(m) + support.y) - b + 0.03125f)));
            if (part != 0) a = max(a, ranges.y + 1);
            if (a > z) continue;
            if (part == 0) ranges.xy = int2(a, z); else ranges.zw = int2(a, z);
            ++part;
        }
'''+s[end:]
    s=s.replace('Keep both possible periods; never wrap angular U.',
                'Visit all intersected periods; never wrap angular U.')
    n=replace(n,'static const int kLFSSATWindowRadius = 2;',
        'static const int kLFSSATWindowRadius = 4; // Isolated Gaussian XY3.')
    n=replace(n,'int extent = int(ssatGatherRadius + 1u);','int extent = int(ssatGatherRadius + 3u);')
    for name,old,new in zip(['LFSSAT','LFNeighbors'],original,[s,n]):
        (OUT/f'{name}-original.slang').write_text(old,encoding='utf8')
        (OUT/f'{name}-xy3.slang').write_text(new,encoding='utf8')
        (OUT/'runtime/shaders/ReSTIRPathTracing'/f'{name}.slang').write_text(new,encoding='utf8')
    patch=''.join(''.join(difflib.unified_diff(a.splitlines(True),b.splitlines(True),
        fromfile=name+'-original',tofile=name+'-xy3')) for name,a,b in zip(['LFSSAT','LFNeighbors'],original,[s,n]))
    (OUT/'xy3.patch').write_text(patch,encoding='utf8')


def prepare():
    if (OUT/'manifest.json').exists():
        m=read(OUT/'manifest.json')
        for p,h in m['controllerSources'].items():assert sha(Path(p))==h,p
        return
    idle(); assert shutil.disk_usage(ROOT).free>8*2**30
    previous=read(PRIOR/'manifest.json'); assert previous['status']=='complete' and previous['runtimeUnchanged']
    for rel,h in previous['runtimeHashes'].items():assert sha(FROZEN/'runtime'/rel)==h,rel
    OUT.mkdir(parents=True,exist_ok=False)
    shutil.copytree(FROZEN/'runtime',OUT/'runtime',ignore=shutil.ignore_patterns('*.log','*.pdb','__pycache__','.shadercache'))
    for name in ['worker.py','cornell_box.pyscene','calibration.json']:
        shutil.copy2(PRIOR/name,OUT/name)
    variants()
    old=read(PRIOR/'configs.json'); configs={ARM:copy.deepcopy(old['gaussian']),'pt':copy.deepcopy(old['pt'])}
    for c in configs.values():
        c['scene']=str(OUT/'cornell_box.pyscene')
        c['options']['lightFieldOptions']['calibrationProfile']=str(OUT/'calibration.json')
    write(OUT/'configs.json',configs)
    m=copy.deepcopy(previous)
    controllers=[Path(__file__),Path(q.__file__),Path(q.b.__file__),ROOT/'tests/light_field/benchmark_lf_baseline_ablation.py',
                 ROOT/'tests/light_field/single_view_equal_time.py',ROOT/'tests/light_field/gris_32_tree_equal_time.py']
    for path in controllers:shutil.copy2(path,OUT/path.name)
    m.update(status='prepared',createdUTC=datetime.now(timezone.utc).isoformat(),arms=[ARM],ptPilotSPP=27,
        runtime=str(OUT/'runtime'),runtimeHashes=hashes(OUT/'runtime'),
        parentRuntime=str(FROZEN/'runtime'),parentRuntimeHashes=previous['runtimeHashes'],
        controllerSources={str(p):sha(p) for p in controllers},
        inputHashes={name:sha(OUT/name) for name in ['configs.json','worker.py','cornell_box.pyscene','calibration.json']},
        gaussian='Gaussian sigma spatial3/angular0.5; X/Y offsets{-3,0,+3}; cutoff2; full nine-row/nine-column per-view support.',
        uniform='The prior uniform XY3 and Gaussian XY1 results are historical paired controls, not new renders.',
        scope='One requested Gaussian XY3 arm and fresh matched/adjacent PT. Isolated shader variant; production renderer untouched.',
        seeds=q.SEEDS,pairedPreviousCampaign=str(PRIOR),offsets=[-3,0,3],queries=63,gatherRadius=1,
        isolatedShaderChanges=['LFSSAT.slang','LFNeighbors.slang'])
    m.pop('completedUTC',None);m.pop('runtimeUnchanged',None)
    write(OUT/'manifest.json',m)


def oracle():
    if (OUT/'oracle.json').exists():assert read(OUT/'oracle.json')['passed'];return
    q.status('Validating Gaussian XY3 against exhaustive GPU selection')
    paths=[OUT/'runtime/shaders/ReSTIRPathTracing'/f'{n}.slang' for n in ['LFSSAT','LFNeighbors']]
    test=OUT/'runtime/shaders/Tests/Rendering/LFSSATOptimizedTests.cs.slang'
    originals={p:p.read_bytes() for p in paths+[test]}
    s,n,t=[p.read_text() for p in paths+[test]]
    predicate='''    bool cutoffFamilyAllows(LightField lf, uint i, int2 pixel, uint channel)
    {
        if (!contains(i, pixel)) return false;
        int address = 3 * pixel.x + int(channel);
        float b = float(3 * pixel.y) * lf.params.tanTilt - lf.params.offset;
        float pitch = lf.params.lineCount, views = float(lf.params.viewCount);
        float sign = lf.params.reverseViews != 0 ? -1.f : 1.f;
        float phase = .5f + sign * centers[i].z / views;
        float lower = saturate(phase - 2.f / views), upper = saturate(phase + 2.f / views);
        int lo = max(0, 3 * (bases[i].x - 4));
        int hi = min(3 * int(lf.params.frameDim.x) - 1, 3 * (bases[i].x + 4) + 2);
        int queryFirst = int(floor((float(lo) + b) / pitch - .001f));
        int queryLast = int(floor((float(hi) + b) / pitch + .001f));
        int actualPeriod = int(floor((float(address) + b) / pitch));
        // Address-centric membership without compact ranges, retaining the
        // existing query-period guard as part of the cutoff support contract.
        for (int period = actualPeriod - 1; period <= actualPeriod + 1; ++period)
        {
            int a = int(ceil(pitch * (float(period) + lower) - b - .03125f));
            int z = int(floor(pitch * (float(period) + upper) - b + .03125f));
            if (address >= a && address <= z && period >= queryFirst && period <= queryLast) return true;
        }
        return false;
    }
'''
    s=replace(s,'    float weight(float3 candidate, int2 pixel)',predicate+'\n    float weight(float3 candidate, int2 pixel)')
    start=n.index('    LFJointPool buildJointPoolSSATReference('); end=n.index('    LFJointPool buildJointPoolSSATPruned(')
    body=replace(n[start:end],'                    if (candidate == id) continue;','''                    if (candidate == id) continue;
                    bool cutoffAdmitted = false;
                    for (uint family = 0; family < 7; ++family)
                        cutoffAdmitted = cutoffAdmitted || queries.cutoffFamilyAllows(lf, family, pixel, channel);
                    if (!cutoffAdmitted) continue;''')
    n=n[:start]+body+n[end:]
    # Exercise the requested two reuse rounds across the host's native, edge,
    # reversed-view and extreme-sigma cases, using the exact production RNG.
    t='#undef LF_WEIGHTED_ROUNDS\n#define LF_WEIGHTED_ROUNDS 2\n'+t
    t=replace(t,'errors.x += w > 0.f && !retained ? 1u : 0u;',
        'errors.x += retained != queries.cutoffFamilyAllows(n.lf, family, int2(x / 3, y), uint(x % 3)) ? 1u : 0u;')
    helper='''float independentXY3Weight(LFSSATQueries q, float3 c, int2 pixel)
{
    float total = 0.f;
    for (uint i = 0; i < 7; ++i)
    {
        if ((q.validMask & (1u << i)) == 0 || any(abs(pixel - q.bases[i]) > 4)) continue;
        float u = (c.z - q.centers[i].z) / q.angularSigma;
        float wa = exp(-u*u);
        if (!(wa > 0.f)) continue;
        float wx = 0.f, wy = 0.f;
        int offsets[3] = {-3, 0, 3};
        for (uint j = 0; j < 3; ++j)
        {
            if (abs(pixel.x - q.bases[i].x - offsets[j]) <= 1)
            {
                float x = (c.x - (q.centers[i].x + float(offsets[j]))) / q.spatialSigma;
                wx += exp(-x*x);
            }
            if (abs(pixel.y - q.bases[i].y - offsets[j]) <= 1)
            {
                float y = (c.y - (q.centers[i].y + float(offsets[j]))) / q.spatialSigma;
                wy += exp(-y*y);
            }
        }
        total += wx * wy * wa;
    }
    return total;
}
'''
    t=replace(t,'[numthreads(16, 1, 1)]\nvoid pruned',helper+'\n[numthreads(16, 1, 1)]\nvoid pruned')
    t=replace(t,'                    float original = queries.weight(q, pixel);',
        '                    float original = queries.weight(q, pixel);\n                    errors.w += asuint(original) != asuint(independentXY3Weight(queries,q,pixel)) ? 1u : 0u;')
    try:
        for p,text in zip(paths+[test],[s,n,t]):p.write_text(text,encoding='utf8')
        (OUT/'oracle-queries.slang').write_text(s,encoding='utf8')
        (OUT/'oracle-neighbors.slang').write_text(n,encoding='utf8')
        (OUT/'oracle-test.slang').write_text(t,encoding='utf8')
        idle(); env={k:v for k,v in os.environ.items() if not k.startswith(('LF_','FALCOR_','SV_EQUAL_TIME'))}
        env.update(FALCOR_DEVMODE='0',PYTHONDONTWRITEBYTECODE='1')
        with (OUT/'oracle.log').open('w') as log:
            proc=subprocess.run([str(OUT/'runtime/FalcorTest.exe'),'--device-type','d3d12','--test-case','LightFieldSSATPruned'],
                cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=1200)
        log=(OUT/'oracle.log').read_text(errors='replace')
        assert proc.returncode==0 and '[  PASSED  ] 1 test.' in log,log[-5000:]
    finally:
        for p,content in originals.items():p.write_bytes(content)
    write(OUT/'oracle.json',dict(passed=True,cases=8192,rounds=2,cutoff=2,offsets=[-3,0,3],
        selectedIDsMatchExhaustive=True,independentKernelBitwise=True,boundsSafe=True,
        scope='Native and small panels, reversed views, eight shears, spatial sigmas .01 through32, slots1/6/16; exact GPU race RNG.',
        restoredBenchmarkShaders=True))


original_validate=q.validate
original_analyze=q.analyze


def validate():
    oracle()
    original_validate()


def analyze():
    original_analyze()
    m=read(OUT/'manifest.json')
    for rel,h in m['parentRuntimeHashes'].items():assert sha(FROZEN/'runtime'/rel)==h,rel
    current=read(OUT/'results.json'); previous=read(PRIOR/'results.json')
    r=current['rows'][ARM]; comparisons={}
    indices=np.random.default_rng(20261022).integers(0,8,(20000,8))
    for control in ['gaussian','uniform']:
        p=previous['rows'][control]; metrics={}
        assert [x['seed'] for x in r['errors']]==[x['seed'] for x in p['errors']]
        for k in q.METRICS:
            a=np.array([x[k] for x in r['errors']]);b=np.array([x[k] for x in p['errors']])
            metrics[k]=dict(errorRatio=float(a.mean()/b.mean()),
                errorRatio95=np.quantile(a[indices].mean(1)/b[indices].mean(1),[.025,.975]).tolist(),
                historicalTimeErrorRatio=r['timeMeanSquare'][k]/p['timeMeanSquare'][k])
        comparisons[control]=dict(metrics=metrics,historicalFrameMs=p['frameMs'],historicalTiming=True)
    current['pairedPreviousControls']=comparisons;write(OUT/'results.json',current)
    report=OUT/'REPORT.md'; text=report.read_text(encoding='utf8')
    text=text.replace('# Four-tree/two-round PrunedRace versus matched PT','# Gaussian XY3 PrunedRace versus matched PT')
    text=text.replace('Eight fresh independent frames per method','Eight independent frames per method, using the same seeds as the prior XY1/uniform comparison')
    lines=['','## Paired comparison with previous presets','',
        'Previous images use the same seeds and reference. Their timings are historical; only the new XY3/PT timings were measured in this campaign.','',
        '| Configuration | Frame ms | RMSE | relRMSE | MAPE % |','|---|---:|---:|---:|---:|']
    for name,row in [('Previous Gaussian XY1',previous['rows']['gaussian']),('New Gaussian XY3',r),('Previous uniform XY3',previous['rows']['uniform'])]:
        e=row['mean'];lines.append(f'| {name} | {row["frameMs"]:.4f} | {e["RMSE"]:.8f} | {e["relRMSE"]:.8f} | {100*e["MAPE"]:.5f} |')
    lines+=['','GPU exhaustive oracle passed 8,192 cases with two reuse rounds: guarded membership, ordered selected IDs, independent XY3 Gaussian weights, and pruning bounds. '+
        'All shared runtime files remained unchanged. The isolated shader patch and oracle sources are retained in this folder.','']
    report.write_text(text+'\n'.join(lines),encoding='utf8')
    m.update(parentRuntimeUnchanged=True);write(OUT/'manifest.json',m)
    q.status('Completed Gaussian XY3 matched-frame benchmark')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('phase',choices=['validate','run','analyze'])
    args=parser.parse_args()
    q.OUT=OUT;q.BASE=OUT;q.ARMS=[ARM]
    q.b.O=OUT;q.b.BASE=OUT;q.b.SEEDS=q.SEEDS
    q.b.prepare=prepare;q.b.validate=validate;q.b.launch=q.launch;q.b.analyze=analyze
    try:
        if args.phase=='run':q.b.run()
        elif args.phase=='validate':prepare();validate()
        else:prepare();analyze()
    except BaseException:
        if OUT.exists():q.status('Stopped for inspection',traceback=traceback.format_exc())
        raise
