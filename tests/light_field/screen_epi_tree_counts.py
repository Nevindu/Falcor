"""Small native EPI 1/2/4-tree screen; no PT renders or renderer edits."""
import copy, os, shutil, statistics as st, subprocess
from pathlib import Path
import numpy as np
import diagnose_lf_joint_gap as d

ROOT=d.ROOT
SOURCE=ROOT/'build/epi-fixed-slots/20261014'
OUT=ROOT/'build/epi-tree-screen/20261014'
SEEDS=d.SEEDS[:4]

def prepare():
    OUT.mkdir(parents=True,exist_ok=True)
    if (OUT/'manifest.json').exists(): return
    assert shutil.disk_usage(OUT).free>12*(1<<30)
    m=d.read(SOURCE/'manifest.json')
    for rel,h in m['runtimeHashes'].items():
        if Path(rel).as_posix()=='shaders/ReSTIRPathTracing/LFEPISelector.slang':h=m['productionSHA256']
        assert d.sha(SOURCE/'runtime'/rel)==h,rel
    shutil.copytree(SOURCE/'runtime',OUT/'runtime',ignore=d.j.b.IGNORE)
    shutil.copy2(SOURCE/'worker.py',OUT/'worker.py')
    shutil.copy2(__file__,OUT/Path(__file__).name)
    ref=d.read(d.SOURCE/'references.json')['lf']['path']
    d.write(OUT/'manifest.json',dict(status='prepared',trees=[1,2,4],seeds=SEEDS,
        reference=ref,referenceSHA256=d.sha(Path(ref)),matchedPTRun=False,
        source=str(SOURCE),runtimeHashes={str(p.relative_to(OUT/'runtime')):d.sha(p) for p in d.j.b.files(OUT/'runtime')},
        protocol='Native Cornell 1440x2560, Point, full sampling, Hybrid, 3 rounds, 6 neighbours, uniform EPI 8 bins/3 rows. Primary emission separate, DI reused, temporal off. Four paired screening seeds plus deterministic replay. Two timing processes in reversed order, profiler-off wall timing and separate GPU scopes. No PT runs.'))

def config(trees,phase):
    c=copy.deepcopy(d.read(SOURCE/'quality/production-k6-r3-0/settings.json'))
    c.update(phase=phase,seeds=SEEDS+[SEEDS[0]] if phase=='quality' else [])
    c['options']['samplesPerPixel']=trees
    c['options']['lightFieldOptions'].update(neighborDiagnosticSamples=0,
        measureReuseSuccess=phase=='quality',profileReuseStages=phase=='profile')
    return c

def launch(trees,phase,repeat=0):
    label=f'{phase}/trees-{trees}-{repeat}'; folder=OUT/label; cfg=config(trees,phase)
    if (folder/'completion.json').exists():
        assert d.read(folder/'settings.json')==cfg
        return
    assert not folder.exists(),folder
    assert shutil.disk_usage(OUT).free>8*(1<<30)
    busy=subprocess.run(['powershell','-NoProfile','-Command','@(Get-Process Mogwai,FalcorTest -ErrorAction SilentlyContinue).Id'],capture_output=True,text=True)
    assert not busy.stdout.strip(),'another GPU process is running'
    folder.mkdir(parents=True);d.write(folder/'settings.json',cfg)
    d.write(OUT/'progress.json',dict(active=label));print('START',label,flush=True)
    env={k:v for k,v in os.environ.items() if not k.startswith(('LF_','SV_EQUAL_TIME'))}
    env.update(LF_EQUAL_TIME_OUTPUT=str(folder),LF_EQUAL_TIME_SETTINGS=str(folder/'settings.json'),FALCOR_DEVMODE='0',PYTHONDONTWRITEBYTECODE='1')
    with (folder/'process.log').open('w') as f:
        p=subprocess.run([str(OUT/'runtime/Mogwai.exe'),'--headless','--device-type','d3d12','--script',str(OUT/'worker.py')],cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT,timeout=1200)
    assert p.returncode==0 and (folder/'completion.json').exists(),folder
    assert '(Error)' not in (folder/'process.log').read_text(errors='replace')
    d.j.b.subset(d.read(folder/'effective-properties.json'),{k:v for k,v in cfg['options'].items() if k!='fixedSeed'})
    print('DONE',label,flush=True)

def report():
    m=d.read(OUT/'manifest.json');ref=np.load(m['reference']).astype('f8');eps=.01*ref.mean()
    results=[]
    for trees in [1,2,4]:
        folder=OUT/f'quality/trees-{trees}-0';samples=d.read(folder/'samples.json');rows=[]
        first=d.rgb(folder/samples[0]['image']);last=d.rgb(folder/samples[-1]['image'])
        assert np.array_equal(first.view('u1'),last.view('u1')),(trees,'deterministic replay')
        for i,row in enumerate(samples[:-1]):
            image=d.rgb(folder/row['image']);assert image.shape==ref.shape and np.isfinite(image).all()
            if trees==1:
                old=SOURCE/'quality/production-k6-r3-0';oldrow=d.read(old/'samples.json')[i]
                assert row['seed']==oldrow['seed']
                assert np.array_equal(image.view('u1'),d.rgb(old/oldrow['image']).view('u1'))
            err=image.astype('f8')-ref
            rows.append(dict(seed=row['seed'],RMSE=float(np.sqrt(np.mean(err**2))),relRMSE=float(np.sqrt(np.mean((err/(ref+eps))**2))),MAPE=float(np.mean(abs(err)/(ref+eps)))))
        times=[];stages=[]
        for rep in [0,1]:
            f=OUT/f'profile/trees-{trees}-{rep}';w=d.read(f/'wall-times.json');p=d.read(f/'profile.json')
            assert p['frame_count']==32
            times.append(st.median(w['beforeMs']+w['afterMs']))
            stages.append({k:st.mean(v['records']) for k,v in p['events'].items() if k.endswith('/gpu_time')})
        t=st.mean(times)
        results.append(dict(trees=trees,frameMs=t,processMedians=times,errors=rows,deterministicReplay=True,
            historicalReplay=trees==1,errorMean={k:st.mean(r[k] for r in rows) for k in ['RMSE','relRMSE','MAPE']},
            timeError={k:t*st.mean(r[k]**2 for r in rows) for k in ['RMSE','relRMSE','MAPE']},
            gpuMs={k:st.mean(s[k] for s in stages) for k in stages[0]}))
    for r in results:
        r['timeErrorRatioToOne']={k:r['timeError'][k]/results[0]['timeError'][k] for k in r['timeError']}
        r['pairedMSEImprovementSeeds']=sum(x['RMSE']**2<y['RMSE']**2 for x,y in zip(r['errors'],results[0]['errors']))
    d.write(OUT/'results.json',dict(results=results,epsilon=float(eps),matchedPTRun=False))
    lines=['# EPI initial-tree screening','',m['protocol'],'',
        '| Trees | Frame ms | RMSE | relRMSE | MAPE % | t RMSE squared | t relRMSE squared | t MAPE squared |',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in results:
        e=r['errorMean'];t=r['timeError']
        lines.append(f"| {r['trees']} | {r['frameMs']:.3f} | {e['RMSE']:.6f} | {e['relRMSE']:.6f} | {100*e['MAPE']:.3f} | {t['RMSE']:.6f} | {t['relRMSE']:.6f} | {t['MAPE']:.6f} |")
    lines+=['','| Trees | Initial trace GPU ms | Preselection GPU ms | Shifts GPU ms | Gather GPU ms |','|---|---:|---:|---:|---:|']
    for r in results:
        g=r['gpuMs'];v=[next(v for k,v in g.items() if k.endswith('/'+name+'/gpu_time')) for name in ['tracePass','LF weighted neighbor preselection','LF path shifts','LF reservoir gather']]
        lines.append('| '+str(r['trees'])+' | '+' | '.join(f'{x:.3f}' for x in v)+' |')
    lines+=['','All three configurations passed deterministic first-seed replay. All four one-tree images match archived production images bitwise. Effective properties were audited in every process. Full-illumination physical-subpixel errors, no luminance conversion. RMSE=sqrt(mean((I-R)^2)); relRMSE=sqrt(mean(((I-R)/(R+epsilon))^2)); MAPE=mean(abs(I-R)/(R+epsilon)); epsilon=.01*mean(R). Time-error uses milliseconds times the mean squared per-seed error; MAPE uses fractions. Reference: existing 16,384-SPP Point LF reference, hash in manifest.','',
        'GPU stage scopes are instrumented and do not sum exactly to profiler-off frame timing. Runtime and frozen inputs verified by hashes. Four seeds and two timing processes per arm constitute screening, not held-out validation or a new equal-time PT comparison. No production renderer edits.']
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    for rel,h in m['runtimeHashes'].items():assert d.sha(OUT/'runtime'/rel)==h,rel
    assert d.sha(Path(m['reference']))==m['referenceSHA256']
    m['status']='complete';d.write(OUT/'manifest.json',m);d.write(OUT/'progress.json',dict(status='complete',active=None))
    print('\n'.join(lines),flush=True)

if __name__=='__main__':
    prepare()
    for t in [1,2,4]:launch(t,'profile',0)
    for t in [1,2,4]:launch(t,'quality')
    for t in [4,2,1]:launch(t,'profile',1)
    report()
