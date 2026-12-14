"""Execute the approved fixed-coverage EPI sigma protocol in an isolated runtime."""
import argparse
import copy
import itertools
import os
from pathlib import Path
import random
import shutil
import statistics
import subprocess
import time
import numpy as np
from investigate_epi_cost import Investigation, ROOT, read
from gris_1_tree_equal_time import PrimaryScorer, read_rgb, provenance, sha, write_json
from compare_neighbor_selections import view_coordinate

KEYS = ('rmse_subpixel', 'relrmse_subpixel', 'mape_subpixel')

def label(x,y): return f'x{x:g}-y{y:g}'
def summary(v):
    return dict(mean=float(np.mean(v)), standardError=float(np.std(v,ddof=1)/np.sqrt(len(v))))

def diagnostics(folder, control, optics):
    values = []
    for i, sample in enumerate(read(folder/'samples.json')):
        meta = sample['metadata']
        ids = np.fromfile(folder/f'seed-{i:02d}.u32',dtype='<u4').reshape(meta['rounds'],meta['sampleCount'],meta['slots'])
        base = np.fromfile(control/f'seed-{i:02d}.u32',dtype='<u4').reshape(ids.shape)
        gp = folder/f'seed-{i:02d}.u32.epi-guide.f32'
        assert gp.read_bytes() == (control/gp.name).read_bytes(), 'Primary guides changed'
        guide = np.fromfile(gp,dtype='<f4').reshape(-1,4)
        valid = ids != 0xffffffff
        safe = np.where(valid,ids,0)
        sx = (safe % 4320 + .5)/3
        sy = safe // 4320 + .5
        u = view_coordinate(safe,1440,optics)
        du = u-guide[None,:,None,2]
        dx = sx-((guide[None,:,None,0]+.5)/3+guide[None,:,None,3]*du)
        dy = sy-(guide[None,:,None,1]+.5)
        # Same calibrated bin, independent of view reversal.
        sb = np.minimum(np.floor(((-u if optics['reverseViews'] else u)+33)),65)
        tb = np.minimum(np.floor(((-guide[:,2] if optics['reverseViews'] else guide[:,2])+33)),65)
        overlap = ((ids[:,:,:,None]==base[:,:,None,:]) & valid[:,:,:,None]).any(-1).sum(-1)
        joined = np.sort(ids.transpose(1,0,2).reshape(ids.shape[1],-1),axis=1)
        distinct = ((joined != 0xffffffff) & np.concatenate((np.ones((len(joined),1),bool), joined[:,1:]!=joined[:,:-1]),axis=1)).sum(1)
        values.append(dict(validCount=float(valid.sum(-1).mean()), sameViewFraction=float((sb==tb[None,:,None])[valid].mean()),
            absAngularSeparation=float(abs(du[valid]).mean()), absVerticalDisplacement=float(abs(dy[valid]).mean()),
            absEPIResidual=float(abs(dx[valid]).mean()), baselineOverlapByRound=overlap.mean(1).tolist(), distinctAcrossRounds=float(distinct.mean())))
    return values

def report(out, data):
    records=data['records']; baseline=records.get('x1-y1')
    for r in records.values():
        t=statistics.median(x['frameMs'] for x in r['runs'])
        r['frameMs']=t
        if 'perSeed' in r:
            r['metrics']={k:summary([s[k] for s in r['perSeed']]) for k in KEYS}
            r['timeMeanSquaredError']={k:t*float(np.mean([s[k]**2 for s in r['perSeed']])) for k in KEYS}
            r['timeSquaredMeanError']={k:t*r['metrics'][k]['mean']**2 for k in KEYS}
            r['pairedVsBaseline']={k:summary([a[k]-b[k] for a,b in zip(r['perSeed'],baseline['perSeed'])]) for k in KEYS}
    write_json(out/'results.json',data)
    lines=['# EPI sigma ablation', '', f"Status: {data['status']}; completed timing processes: {sum(len(r['runs']) for r in records.values())}/78.", '',
        'Native Cornell 1440x2560; 1 RIS tree; 3 rounds; 6 neighbours; 8 bins; 3 rows; cutoff disabled. Production heap, no period-skipping variant. Repurposing and temporal reuse OFF.', '',
        'Eight paired raw HDR seeds against the frozen 4096-spp reference. Frame time is the median of three process medians (24 warmups, 16 measured frames). Profiling and diagnostics are excluded from headline time. Partial rows are provisional.', '',
        '| X | Y | Mode | Runs | Frame ms | RMSE | relRMSE | MAPE % | t mean(RMSE²) | t mean(relRMSE²) | t mean(MAPE²) |',
        '|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in records.values():
        if 'metrics' not in r: continue
        m=r['metrics']; e=r['timeMeanSquaredError']
        lines.append(f"| {r['x']:g} | {r['y']:g} | {r['mode']} | {len(r['runs'])} | {r['frameMs']:.3f} | {m[KEYS[0]]['mean']:.6f} | {m[KEYS[1]]['mean']:.6f} | {100*m[KEYS[2]]['mean']:.4f} | {e[KEYS[0]]:.5f} | {e[KEYS[1]]:.5f} | {e[KEYS[2]]:.5f} |")
    lines += ['', 'Relative errors use reference + 0.008456253378533818. Time uses milliseconds; MAPE products use ratios. Time-error values are efficiency proxies, not equal-time renders; the MAPE product is heuristic. JSON includes per-seed errors, paired standard errors, both time-error definitions, stage times and neighbour diagnostics. The grid is exploratory and reference uncertainty is shared.', '']
    if data['status']=='complete':
        for k in KEYS:
            best=min(records,key=lambda n:records[n]['metrics'][k]['mean'])
            efficient=min(records,key=lambda n:records[n]['timeMeanSquaredError'][k])
            lines.append(f'- Lowest {k}: {best}; lowest time-weighted squared {k}: {efficient}.')
    (out/'report.md').write_text('\n'.join(lines),encoding='utf-8')

def plots(out,data):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    axis=[.25,.5,1,2,4]; rows=data['records']
    fig,axes=plt.subplots(2,3,figsize=(15,9),layout='constrained')
    getters=[('RMSE',lambda r:r['metrics'][KEYS[0]]['mean']),('relRMSE',lambda r:r['metrics'][KEYS[1]]['mean']),('MAPE %',lambda r:100*r['metrics'][KEYS[2]]['mean']),('Frame ms',lambda r:r['frameMs']),('t mean(RMSE²)',lambda r:r['timeMeanSquaredError'][KEYS[0]]),('t mean(relRMSE²)',lambda r:r['timeMeanSquaredError'][KEYS[1]])]
    for ax,(title,get) in zip(axes.flat,getters):
        a=np.array([[get(rows[label(x,y)]) for x in axis] for y in axis]); im=ax.imshow(a,origin='lower',cmap='viridis')
        ax.set(xticks=range(5),yticks=range(5),xticklabels=axis,yticklabels=axis,xlabel='sigma X',ylabel='sigma Y',title=title)
        for j,i in itertools.product(range(5),repeat=2): ax.text(i,j,f'{a[j,i]:.3g}',ha='center',va='center',color='white' if a[j,i]<np.median(a) else 'black')
        fig.colorbar(im,ax=ax)
    fig.savefig(out/'heatmaps.png',dpi=160); plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(15,4),layout='constrained')
    for ax,k in zip(axes,KEYS):
        for name,pairs in [('X sweep',[(x,1) for x in axis]),('Y sweep',[(1,y) for y in axis]),('X=Y',[(x,x) for x in axis])]:
            ax.errorbar(axis,[rows[label(x,y)]['metrics'][k]['mean'] for x,y in pairs],yerr=[rows[label(x,y)]['metrics'][k]['standardError'] for x,y in pairs],marker='o',label=name)
        ax.set(xscale='log',xlabel='sigma',ylabel=k); ax.legend()
    fig.savefig(out/'slices.png',dpi=160); plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(15,4),layout='constrained')
    for ax,k in zip(axes,KEYS):
        for name,r in rows.items(): ax.scatter(r['frameMs'],r['metrics'][k]['mean']); ax.annotate(name,(r['frameMs'],r['metrics'][k]['mean']),fontsize=6)
        frontier=[]
        for r in sorted(rows.values(),key=lambda v:v['frameMs']):
            if not frontier or r['metrics'][k]['mean']<frontier[-1]['metrics'][k]['mean']: frontier.append(r)
        ax.plot([r['frameMs'] for r in frontier],[r['metrics'][k]['mean'] for r in frontier],color='black'); ax.set(xlabel='Frame ms',ylabel=k)
    fig.savefig(out/'pareto.png',dpi=160); plt.close(fig)

def main():
    p=argparse.ArgumentParser(); p.add_argument('--output',type=Path,required=True); p.add_argument('--resume',action='store_true'); args=p.parse_args()
    rig=Investigation(args.output,resume=args.resume); out=rig.out
    plan=read(ROOT/'tests/light_field/epi_sigma_ablation_plan.json')
    plan.update(status='running',executionAuthorized=True,authorization='User: do this')
    write_json(out/'plan.json',plan); shutil.copy2(__file__,out/Path(__file__).name)
    base=read(Path(plan['fixedWorkload']['transportAndCameraTemplate']))
    control=Path(plan['baselineCaptureDirectory'])
    shutil.copy2(plan['fixedWorkload']['calibration'],out/'calibration.json')
    base['baseConfiguration']['options']['lightFieldOptions']['calibrationProfile']=str(out/'calibration.json')
    assert sha(Path(plan['quality']['reference']))==plan['quality']['referenceSHA256']
    scorer=PrimaryScorer(read_rgb(Path(plan['quality']['reference'])),read(Path(plan['quality']['metricSchema'])))
    optics=read(out/'calibration.json')['optics']
    path=out/'results.json'
    data=read(path) if args.resume and path.exists() else dict(status='running',records={},reference=plan['quality'],orders=[])
    def invoke(name,cfg):
        assert provenance()==read(out/'provenance.json')
        folder=out/name
        if folder.exists(): raise RuntimeError(f'Unfinished directory requires inspection: {folder}')
        folder.mkdir(); write_json(folder/'settings.json',cfg)
        env={k:v for k,v in os.environ.items() if not k.startswith('LF_')}
        env.update(LF_QUALITY_OUTPUT=str(folder),LF_QUALITY_SETTINGS=str(folder/'settings.json'),PYTHONDONTWRITEBYTECODE='1')
        print('START',name,flush=True); start=time.perf_counter()
        with (folder/'process.log').open('w') as log:
            done=subprocess.run([str(rig.runtime/'Mogwai.exe'),'--headless','--device-type','d3d12','--script',str(out/'render.py')],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=1200)
        write_json(folder/'process-result.json',dict(exitCode=done.returncode,seconds=time.perf_counter()-start))
        assert done.returncode==0 and read(folder/'completion.json')['complete'], folder
        actual=read(folder/'configuration.json'); previous=read(control/'configuration.json')
        assert actual['camera']==previous['camera'] and actual['dimensions']==[1440,2560]
        return folder
    try:
        if not data.get('referenceAuditPassed'):
            cfg=copy.deepcopy(base); cfg.update(mode='PT',referenceSPP=1,referenceSeed=20000000,rounds=1,qualityProfile=False,unprofiledTiming=False,lightFieldOverrides=dict(jointPoolBuilder='Analytic',ssatSampler='Race',jointNeighborSelection='RankedPool',neighbors='None',ssatCompatibility='None'))
            f=invoke('reference-audit',cfg)
            assert np.array_equal(read_rgb(next(f.glob('pt-0001spp.*.exr'))),read_rgb(Path(plan['auditImage'])))
            data['referenceAuditPassed']=True; report(out,data)
        arms=[(x,y,'Gaussian') for x,y in itertools.product(plan['factorialSweep']['epiSigmaX'],plan['factorialSweep']['epiSigmaY']) if (x,y)!=(1,1)]+[(1,1,'Uniform')]
        random.Random(plan['timing']['orderSeed']).shuffle(arms); arms=[(1,1,'Gaussian')]+arms
        for repeat,shift in enumerate([0,9,18]):
            order=arms[shift:]+arms[:shift]
            if len(data['orders'])<=repeat: data['orders'].append(order)
            for x,y,mode in order:
                name='uniform' if mode=='Uniform' else label(x,y)
                row=data['records'].get(name)
                if row and len(row['runs'])>repeat: continue
                cfg=copy.deepcopy(base)
                cfg.update(seeds=plan['quality']['seeds'] if repeat==0 else [],qualityProfile=True,unprofiledTiming=True,timingPhases=['static'],captureTimingPhases=[],timingWarmup=24,timingFrames=16)
                cfg['lightFieldOverrides'].update(plan['fixedWorkload']['lightFieldOptions'])
                cfg['lightFieldOverrides'].update(epiSigmaX=x,epiSigmaY=y,epiScoreMode=mode,neighborDiagnosticSamples=8192 if repeat==0 else 0)
                folder=invoke(f'{name}-run{repeat+1}',cfg)
                props=read(folder/'effective-properties.json')
                assert props['samplesPerPixel']==1 and not props['reSTIRPathTracingOptions']['useTemporalResampling']
                assert all(props['lightFieldOptions'][k]==v for k,v in cfg['lightFieldOverrides'].items())
                timed=read(folder/'timing-effective-properties.json') if repeat==0 else props
                assert timed['lightFieldOptions']['neighborDiagnosticSamples']==0 and not timed['lightFieldOptions']['profileReuseStages']
                wall=read(folder/'unprofiled-timings.json')['wallSamplesMs']; assert len(wall)==16 and np.isfinite(wall).all() and min(wall)>0
                events=read(folder/'timings.json')['static']['profiler']['events']
                if row is None: row=data['records'][name]=dict(x=x,y=y,mode=mode,runs=[])
                row['runs'].append(dict(folder=folder.name,frameMs=statistics.median(wall),wallSamplesMs=wall,gpuMs={k:statistics.mean(v['records']) for k,v in events.items() if k.endswith('/gpu_time')}))
                if repeat==0:
                    row['perSeed']=[]
                    for i,s in enumerate(read(folder/'samples.json')):
                        st=s['statistics']; assert st['freshPaths']==st['targets']==st['groups']==11059200 and st['reuseCandidateSlots']==6 and st['epiRowIndexBytes']==0
                        image=folder/f'sample-{i:02d}.PathTracer.color.0.exr'
                        if name=='x1-y1':
                            assert np.array_equal(read_rgb(image),read_rgb(control/image.name)), 'Baseline HDR mismatch'
                            assert (folder/f'seed-{i:02d}.u32').read_bytes()==(control/f'seed-{i:02d}.u32').read_bytes(), 'Baseline IDs mismatch'
                        row['perSeed'].append(dict(seed=s['seed'],sha256=sha(image),**scorer(read_rgb(image))))
                    row['selection']=diagnostics(folder,out/'x1-y1-run1',optics)
                report(out,data); print('COMPLETE',name,repeat+1,row['runs'][-1]['frameMs'],flush=True)
        data['interactions']={label(x,y):{k:summary([a[k]-b[k]-c[k]+d[k] for a,b,c,d in zip(data['records'][label(x,y)]['perSeed'],data['records'][label(x,1)]['perSeed'],data['records'][label(1,y)]['perSeed'],data['records']['x1-y1']['perSeed'])]) for k in KEYS} for x,y in itertools.product(plan['factorialSweep']['epiSigmaX'],plan['factorialSweep']['epiSigmaY'])}
        data['status']='complete'; plots(out,data)
    except BaseException as e:
        data.update(status='failed',failure=repr(e)); raise
    finally:
        data['sharedProvenanceUnchanged']=provenance()==read(out/'provenance.json'); report(out,data)
    print('EPI_SIGMA_ABLATION_COMPLETE',out,flush=True)

if __name__=='__main__': main()
