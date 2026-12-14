"""Validate LF direct-light separation and benchmark native PrunedRace against PT.

Explicit validate/run commands launch sequential headless renderer processes.
The saved reference and scoring are physical-subpixel v2, never luminance.
"""
import argparse
import copy
from datetime import datetime, timezone
import os
from pathlib import Path
import shutil
import subprocess
import time

import numpy as np

import gris_32_tree_epi_uniform_equal_time as common
from gris_1_tree_equal_time import ROOT, DEPLOY, OLD_MANIFEST, SEEDS, METRICS, PrimaryScorer, provenance, read_json, write_json, sha
from benchmark_uniform_selector_optimizations import read_rgb

BASE = ROOT / 'build/lf-ssat-optimized-quality/20260928T213415Z/PrunedRace-3round/configuration.json'
WORKER = ROOT / 'tests/light_field/render_gris_32_tree_epi_uniform_equal_time.py'


def idle():
    p = subprocess.run(['powershell', '-NoProfile', '-Command',
        'Get-Process Mogwai,FalcorTest -ErrorAction SilentlyContinue | Select-Object -ExpandProperty Id'], capture_output=True, text=True)
    assert not p.stdout.strip(), 'Another renderer is active: ' + p.stdout


def prepare(out):
    if (out/'manifest.json').exists():
        m = read_json(out/'manifest.json')
        assert m['rendererProvenance'] == provenance(), 'Renderer changed after freezing'
        assert m['controllerSHA256'] == sha(Path(__file__)), 'Controller changed after preparation'
        return m
    out.mkdir(parents=True, exist_ok=True)
    assert shutil.disk_usage(out).free > 10 * 1024**3
    shutil.copytree(DEPLOY, out/'runtime', ignore=common.IGNORE)
    old = read_json(OLD_MANIFEST)
    reference = Path(old['reference'])
    assert sha(reference) == old['referenceSHA256']
    shutil.copy2(reference, out/'reference-4096spp.exr')
    shutil.copy2(ROOT/'build/lf-selection-quality/20260928T000256Z/calibration.json', out/'calibration.json')
    shutil.copy2(common.SCENE, out/'cornell_box.pyscene')
    for p in (Path(__file__), WORKER, Path(common.__file__), ROOT/'tests/light_field/gris_1_tree_equal_time.py', ROOT/'tests/light_field/gris_32_tree_equal_time.py'):
        shutil.copy2(p, out/p.name)
    base = read_json(BASE)
    base['initialTrees'] = 1
    base['scene'] = str(out/'cornell_box.pyscene')
    opts = base['options']
    opts['reSTIRPathTracingOptions'].pop('retraceScheduleType',None)
    opts['reSTIRPathTracingOptions'].pop('useReservoirCompression',None)
    opts['reSTIRPathTracingOptions'].update(sampleDI=False, useDecoupledShading=False, useTemporalResampling=False)
    opts['lightFieldOptions'].update(calibrationProfile=str(out/'calibration.json'),
        initialRISTarget='Luminance', ssatScoreMode='Gaussian', ssatPrunedViewCutoff=2,
        ssatSpatialSigma=3., ssatAngularSigma=.5, ssatCompatibility='None',
        neighborDiagnosticSamples=0, profileReuseStages=False, measureReuseSuccess=False)
    write_json(out/'base.json',base)
    hashes = provenance()
    for rel in hashes:
        if Path(rel).parts[0] == 'Source':
            dst=out/'source-snapshot'/rel
            dst.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(ROOT/rel,dst)
    m = dict(status='prepared', createdUTC=datetime.now(timezone.utc).isoformat(), rendererProvenance=hashes,
        controllerSHA256=sha(Path(__file__)), runtimeHashes={str(p.relative_to(out/'runtime')):sha(p) for p in common.runtime_files(out/'runtime')},
        reference=str(out/'reference-4096spp.exr'), referenceSHA256=sha(reference), referenceSPP=4096,
        originalReference=str(reference), metricSchema=old['protocol'], referenceNoiseEstimate=old['referenceNoiseEstimate'],
        camera=read_json(reference.parent/'configuration.json')['camera'], dimensions=[1440,2560], seeds=list(SEEDS),
        preset=dict(spatialOffsetsX=[-1,0,1],spatialOffsetsY=[-1,0,1],angularOffsets=list(range(-3,4)),queryCount=63,
            spatialSigma=3.,angularSigma=.5,angularEnumerationCutoff=2,gatherRadius=1,neighbors=6,rounds=3,initialTrees=1),
        lighting='Primary NEE, primary emission/background and BSDF-hit direct light bypass LF path reservoirs and are added once at resolve; full-light image and reference.',
        timing='24 warmup + 16 measured renderFrame/GPU-wait samples, three processes per setting, rotating-order calibration and final verification of under-budget PT SPP and SPP+1.',
        quality='Eight independent raw frames, no accumulation, temporal reuse, repurposing or denoising; physical-subpixel errors per seed.',
        timeError='frame_ms * mean(error_seed**2); MAPE uses fractions and its time product is heuristic')
    write_json(out/'manifest.json',m)
    return m


def configuration(base, method, phase, pt_spp=1):
    opts = copy.deepcopy(base['options'])
    opts.update(samplesPerPixel=1 if method=='reuse' else pt_spp,useReSTIRPT=method=='reuse',fixedSeed=900000)
    lf = opts['lightFieldOptions']
    lf.update(validateTransport=phase=='smoke' and method=='reuse')
    if method=='pt':
        lf.update(neighbors='None',jointPoolBuilder='Analytic',jointNeighborSelection='RankedPool',ssatSampler='Race',rounds=1,ssatPrunedViewCutoff=6)
    return dict(method=method,phase=phase,options=opts,scene=base['scene'],
        dimensions=[65,33] if phase=='smoke' else [1440,2560],seeds=list(SEEDS[:2] if phase=='smoke' else SEEDS),
        timingWarmup=24,timingTrials=16)


def launch(out,label,cfg,inputs):
    folder=out/label
    if (folder/'completion.json').exists():
        assert read_json(folder/'settings.json')==cfg
        common.audit(folder,cfg,inputs)
        return folder
    assert not folder.exists(), 'Incomplete process retained: '+str(folder)
    idle()
    assert provenance()==inputs['hashes']
    folder.mkdir(parents=True)
    write_json(folder/'settings.json',cfg)
    write_json(out/'progress.json',dict(status='running',active=label,updatedUTC=datetime.now(timezone.utc).isoformat()))
    print('START',label,flush=True)
    env={k:v for k,v in os.environ.items() if not k.startswith('LF_')}
    env.update(LF_EQUAL_TIME_OUTPUT=str(folder),LF_EQUAL_TIME_SETTINGS=str(folder/'settings.json'),FALCOR_DEVMODE='0',PYTHONDONTWRITEBYTECODE='1')
    start=time.perf_counter()
    with (folder/'process.log').open('w') as log:
        p=subprocess.run([str(out/'runtime/Mogwai.exe'),'--headless','--device-type','d3d12','--script',str(out/WORKER.name)],
            cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=1800)
    write_json(folder/'process-result.json',dict(exitCode=p.returncode,seconds=time.perf_counter()-start))
    assert p.returncode==0 and (folder/'completion.json').exists(), 'Renderer failed: '+str(folder)
    common.audit(folder,cfg,inputs)
    print('PASS',label,flush=True)
    return folder


def no_reuse(cfg):
    cfg['options']['lightFieldOptions'].update(neighbors='None',jointPoolBuilder='Analytic',jointNeighborSelection='RankedPool',
        ssatSampler='Race',ssatPrunedViewCutoff=6,rounds=1,validateTransport=False)


def images(folder):
    return [read_rgb(folder/f'sample-{i:02d}.PathTracer.color.0.exr') for i in range(2)]


def validate(out,inputs):
    records={}
    cfg=configuration(inputs['base'],'reuse','smoke')
    f=launch(out,'validation/production',cfg,inputs)
    for row in read_json(f/'samples.json'):
        stats=row['statistics']
        for k in ('identityFailures','inverseFailures','repeatedIdentityFailures','reuseInverseFailures','reuseIdentityFailures','rejectedDeltaConnectionFailures'):
            assert stats[k]==0,(k,stats[k])
        assert stats['reuseInverseTests']>0
    records['transport']='Passed primary and reuse identity/inverse checks for both seeds'
    for trees in (1,32):
        arms={}
        for separate in (False,True):
            cfg=configuration(inputs['base'],'reuse','smoke')
            no_reuse(cfg)
            cfg['options']['samplesPerPixel']=trees
            cfg['options']['lightFieldOptions']['initialRISTarget']='Channel'
            cfg['options']['reSTIRPathTracingOptions']['sampleDI']=not separate
            arms[separate]=images(launch(out,f'validation/no-reuse-{trees}-separate-{int(separate)}',cfg,inputs))
        diffs=[]
        for a,b in zip(arms[False],arms[True]):
            assert np.isfinite(b).all() and (b>=0).all() and (b>0).any()
            delta=np.abs(a.astype(np.float64)-b)
            tolerance=2e-5+3e-5*np.abs(a)
            diffs.append(dict(maxAbsolute=float(delta.max()),rmse=float(np.sqrt(np.mean(delta**2))),violations=int(np.sum(delta>tolerance))))
            assert (delta<=tolerance).all(),(trees,diffs[-1])
        records[f'partition-equivalence-{trees}-trees']=diffs
    direct={}
    for rounds in (1,3):
        cfg=configuration(inputs['base'],'reuse','smoke')
        # Falcor's zero-bounce setting retains primary NEE and the first
        # BSDF-hit emitter. One allows an indirect bounce as well.
        for k in ('maxSurfaceBounces','maxDiffuseBounces','maxSpecularBounces','maxTransmissionBounces'): cfg['options'][k]=0
        cfg['options']['lightFieldOptions']['rounds']=rounds
        direct[rounds]=images(launch(out,f'validation/direct-only-zero-bounce-rounds-{rounds}',cfg,inputs))
    assert all(np.array_equal(a,b) for a,b in zip(direct[1],direct[3])), 'Direct lighting changed under reuse'
    records['direct-only-reuse-invariance']='Both seeds bitwise equal at one and three rounds'
    cfg=configuration(inputs['base'],'pt','smoke',4)
    launch(out,'validation/pt',cfg,inputs)
    write_json(out/'validation.json',dict(passed=True,checks=records))
    print('VALIDATION COMPLETE',flush=True)


def quality(out,inputs,method,spp):
    cfg=configuration(inputs['base'],method,'quality',spp)
    folder=launch(out,'quality/'+method,cfg,inputs)
    scorer=PrimaryScorer(read_rgb(inputs['reference']),inputs['manifest']['protocol'])
    rows=[]
    samples=read_json(folder/'samples.json')
    assert [s['seed'] for s in samples]==list(SEEDS)
    for i,s in enumerate(samples):
        p=folder/f'sample-{i:02d}.PathTracer.color.0.exr'
        if method=='reuse':
            t=s['statistics']
            assert t['freshPaths']==t['targets']==3*1440*2560 and t['anchorShifts']==t['temporalDomains']==0
            assert t['reuseCandidateSlots']==6 and t['ssatPrunedViewCutoff']==2 and t['ssatQueriesPerInteriorTarget']==63
        rows.append(dict(seed=s['seed'],capture=str(p.relative_to(out)),sha256=sha(p),**scorer(read_rgb(p))))
    write_json(out/f'quality-{method}-scores.json',rows)
    return rows


def run(out,inputs,m):
    assert read_json(out/'validation.json')['passed']
    selection=common.timing_campaign(out,inputs,configuration,launch)
    rows={a:quality(out,inputs,a,selection['ptSpp']) for a in ('reuse','pt')}
    timing=common.verify_timing(out,inputs,selection,configuration,launch)
    result=common.summarize_results(rows,timing,selection,inputs)
    result.pop('epiSelection',None)
    result['selector']=m['preset']
    result['directLighting']='Excluded from reservoirs, retained in the full image'
    assert provenance()==m['rendererProvenance']
    assert all(sha(out/'runtime'/p)==h for p,h in m['runtimeHashes'].items())
    write_json(out/'results.json',result)
    lines=['# Separate-DI PrunedRace versus equal-time PT','',
        'CornellBox, native 1440x2560 interlaced LF. One initial RIS tree, three rounds, six neighbours. Gaussian weights: spatial sigma 3, angular sigma 0.5; X/Y query offsets {-1,0,+1}, seven angular offsets {-3,...,+3}, 63 queries; radius-one gather, historical +/-2 guarded enumeration envelope. Initial RIS target is Luminance. Temporal reuse, repurposing, decoupled shading, denoising and accumulation are off.','',
        'Direct lighting and directly visible emission/background are estimated per target from fresh paths, averaged over initial trees and added once after reuse. Both methods are scored against the same full-light 4096-SPP reference.','',
        f"PT match: {result['ptSpp']} SPP, {result['utilizationPercent']:.2f}% budget utilization. Headline times come from final rotating-order verification; PT SPP+1 exceeded the measured reuse budget.",'',
        '| Method | Frame ms | RMSE | relRMSE | MAPE % | T RMSE^2 | T relRMSE^2 | T MAPE^2 |',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for arm,r in result['rows'].items():
        e,t=r['metrics'],r['timeMeanSquaredError']
        lines.append(f"| {arm} | {r['frameMs']:.3f} | {e['rmse_subpixel']['mean']:.6f} | {e['relrmse_subpixel']['mean']:.6f} | {100*e['mape_subpixel']['mean']:.4f} | {t['rmse_subpixel']:.6f} | {t['relrmse_subpixel']:.6f} | {t['mape_subpixel']:.6f} |")
    lines+=['','Metrics are means of eight individual raw-frame errors over physical RGB subpixels. Relative denominators are reference + 0.01*mean(reference RGB). Time-error is frame ms * mean(per-seed error squared); MAPE uses fractions and its product is heuristic. Finite reference noise is retained. See results.json for all seeds, standard errors, paired comparisons, reference-noise estimate and timing samples.','',
        'Validation: partition equivalence with no reuse at 1 and 32 trees using channel-specific RIS (removes final scalar resampling noise); direct-only image invariance across one and three rounds; production transport identity/inverse checks. See validation.json.','']
    (out/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8')
    m.update(status='accepted',finishedUTC=datetime.now(timezone.utc).isoformat(),runtimeUnchanged=True)
    write_json(out/'manifest.json',m)
    write_json(out/'progress.json',dict(status='complete'))
    print('ACCEPTED',out,flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=('prepare','validate','run'))
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    out=args.output.resolve()
    m=prepare(out)
    inputs=dict(base=read_json(out/'base.json'),hashes=m['rendererProvenance'],reference=Path(m['reference']),
        referenceConfig=dict(camera=m['camera']),manifest=dict(protocol=m['metricSchema'],referenceNoiseEstimate=m['referenceNoiseEstimate']))
    if args.phase=='validate': validate(out,inputs)
    elif args.phase=='run': run(out,inputs,m)


if __name__=='__main__': main()
