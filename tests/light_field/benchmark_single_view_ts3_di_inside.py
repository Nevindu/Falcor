"""CoffeeMaker: DI inside single-view ReSTIR PT, RTXDI off; frozen renderer."""
import argparse
import copy
import shutil
from pathlib import Path
import numpy as np
import benchmark_single_view_ts3_plain_pt as h
import benchmark_single_view_ts3_decoupled as d
import benchmark_single_view_ts3 as old

b=h.b;BASE=h.BASE;OUT=BASE/'di-inside';OLD_CONFIG=h.config

def config(kind,phase,spp=1,seeds=None):
    c=OLD_CONFIG(kind,phase,spp,seeds)
    if kind=='ts3':
        c['options']['useRTXDI']=False
        c['options']['reSTIRPathTracingOptions'].update(sampleDI=True,useDecoupledShading=True)
    return c

def prepare():
    h.OUT=OUT;h.config=config;d.OUT=OUT
    h.prepare()
    prior=b.read(BASE/'decoupled/campaign/ts31-quality/settings.json')
    current=config('ts3','quality')
    expected=copy.deepcopy(prior);expected['options']['useRTXDI']=False
    expected['options']['reSTIRPathTracingOptions']['sampleDI']=True
    assert current==expected
    b.write(OUT/'configuration-diff.json',dict(changed={'useRTXDI':[True,False],'reSTIRPathTracingOptions.sampleDI':[False,True]},allOtherSettingsEqual=True))
    m=b.read(OUT/'manifest.json')
    m.update(protocol='Falcor9 CoffeeMaker original materials; single-view1440x2560 point; one RIS tree; T then ONE S pass with3 neighbours at20px radius; history20; Hybrid(.2,.01);6 bounces,RR off; decoupled shading ON. RTXDI OFF; sampleDI=true: reflected direct illumination participates in ReSTIR PT reservoirs. Full illumination retained. Same horizontal camera motion,1mm/frame after frames0-3.16 independent trajectories,frames4/35,no output accumulation.',
        storage='Reuse frozen parent runtime and reference. Retain native new quality images. Reuse compatible saved PT images only after native first-seed replay parity. Stop launching below2.5GiB.',
        timing='Fresh three-process medians for ReSTIR and adjacent normal-PT integer SPP. Profiler off,device fenced,frames4-35. Prior RTXDI arm timing is contextual only.',
        quality='Full linear RGB original formulas. Time-error=ms*(mean per-seed error)^2; paired20k bootstrap. Existing8192SPP reference reused; isolated refinement if needed.',
        note='No renderer or shader changes. This setting avoids the primary-RTXDI replay RNG branch identified in transport-followup; it is not a validation of every other shift path.')
    b.write(OUT/'manifest.json',m)
    shutil.copy2(Path(__file__),OUT/Path(__file__).name)
    shutil.copy2(BASE/'camera.json',OUT/'camera.json')
    print('PREPARED',flush=True)

def match():
    if (OUT/'matching.json').exists():return b.read(OUT/'matching.json')
    ts=h.timing('ts3',1);pt={}
    def get(n):
        if str(n) not in pt:pt[str(n)]=h.timing('plainpt',n)
        return pt[str(n)]['ms']
    # Previous PT timing is only a starting estimate; all selected timings are fresh.
    n=max(1,min(256,round((ts['ms']-.6)/1.95)))
    if get(n)<=ts['ms']:
        lo=n;hi=n+1
        while get(hi)<=ts['ms']:lo=hi;hi+=1;assert hi<=256
    else:
        hi=n;lo=n-1
        assert lo>=1,'PT1 exceeds ReSTIR budget'
        while get(lo)>ts['ms']:hi=lo;lo-=1;assert lo>=1
    closest=min([lo,hi],key=lambda n:abs(pt[str(n)]['ms']-ts['ms']))
    result=dict(ts3=ts,ptTimings=pt,lowerSPP=lo,upperSPP=hi,closestSPP=closest)
    b.write(OUT/'matching.json',result);print('MATCH',result,flush=True);return result

def quality(kind,spp):
    cfg=config(kind,'quality',spp)
    folder=None;reused=False
    if kind=='plainpt':
        candidate=BASE/'decoupled/campaign'/f'plainpt{spp}-quality'
        if (candidate/'controller-completion.json').exists() and b.read(candidate/'settings.json')==cfg:
            folder=candidate;reused=True
    if folder is None:folder=h.launch(f'{kind}{spp}-quality',cfg)
    replay=h.launch(f'{kind}{spp}-native-replay',config(kind,'quality',spp,[h.SEEDS[0]]))
    checks=[]
    for x,y in zip(b.read(folder/'trajectories.json')[0]['frames'],b.read(replay/'trajectories.json')[0]['frames']):
        im=b.rgb(folder/x['image']);other=b.rgb(replay/y['image'])
        n=int(np.count_nonzero(im.view('u4')!=other.view('u4')));assert n==0,(kind,spp,x['frame'],n)
        checks.append(dict(method=kind,spp=spp,frame=x['frame'],differentComponents=n))
    return dict(folder=str(folder),reused=reused,checks=checks)

def analyze(mt,sources):
    r=dict(configuration=b.read(OUT/'manifest.json')['protocol'],matching=mt,sources=sources,frames={})
    oldtime=b.read(BASE/'decoupled/matching.json')['ts3']
    for frame in h.FRAMES:
        meta=d.reference_meta(frame);ref=np.load(meta['path']).astype('f8')
        arms={'ts3':d.score_folder(Path(sources['ts3']['folder']),frame,ref,meta,mt['ts3'])}
        for spp in [mt['lowerSPP'],mt['upperSPP']]:
            name=f'plainpt{spp}';arms[name]=d.score_folder(Path(sources[name]['folder']),frame,ref,meta,mt['ptTimings'][str(spp)])
        arms['priorRTXDI']=d.score_folder(BASE/'decoupled/campaign/ts31-quality',frame,ref,meta,oldtime)
        r['frames'][str(frame)]=dict(reference=meta,arms=arms,comparisons={k:d.compare(arms['ts3'],a) for k,a in arms.items() if k!='ts3'})
    r['referenceAccepted']=max(x for f in r['frames'].values() for a in f['arms'].values() for x in a['referenceNoiseFractions'].values())<=.05
    b.write(OUT/'results.json',r);return r

def report(r):
    mt=r['matching'];k=h.KEYS
    lines=['# CoffeeMaker single-view: direct lighting inside ReSTIR PT','',r['configuration'],'',
        'The only changes from the preceding decoupled arm are useRTXDI=true to false and sampleDI=false to true. The production/frozen shaders are unchanged. Direct lighting remains in both full images. Normal PT uses conventional NEE/MIS and has both reuse systems disabled.','','## Timing and error','',
        f"Closest measured integer control: PT{mt['closestSPP']}; PT{mt['lowerSPP']} and PT{mt['upperSPP']} bracket the render budget. Timing is the median of three fresh process medians. Prior RTXDI timing is retained only for context.",
        '','| Frame | Method | Frame ms | RMSE | relRMSE | MAPE | paperMAPE | t RMSE^2 | t relRMSE^2 | t MAPE^2 | t paperMAPE^2 |','|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for frame,f in r['frames'].items():
        for name,a in f['arms'].items():
            label={'ts3':'ReSTIR PT, DI inside','priorRTXDI':'Prior ReSTIR PT + RTXDI'}.get(name,'Normal PT '+name.replace('plainpt','')+' SPP')
            lines.append('| '+' | '.join([frame,label,f"{a['timing']['ms']:.3f}",*[f"{a['mean'][x]:.6f}" for x in k],*[f"{a['timeError'][x]:.6f}" for x in k]])+' |')
    lines+=['','## Changes and uncertainty','','| Frame | Compared with | Metric | Error change | Paired95% interval | Time-error change |','|---|---|---|---:|---|---:|']
    for frame,f in r['frames'].items():
        for name,comp in f['comparisons'].items():
            for key,x in comp.items():
                lines.append(f"| {frame} | {name} | {key} | {x['changePercent']:+.2f}% | [{x['ci95Percent'][0]:+.2f}%, {x['ci95Percent'][1]:+.2f}%] | {100*(x['timeErrorRatio']-1):+.2f}% |")
    lines+=['','## Validation and interpretation','',
        'Errors use every linear RGB component at native resolution. RMSE=sqrt(mean(error^2)); relRMSE=sqrt(mean((error/(reference+.01mean(reference)))^2)); MAPE=mean(abs(error)/(reference+.01mean(reference))). paperMAPE keeps RGB errors but uses a Rec709 reference-luminance denominator.',
        'Time-error uses milliseconds times squared mean per-seed error, not the mean of squared per-seed errors. Bootstrap intervals use16 paired trajectories and exclude timing/reference uncertainty.',
        'The camera moves horizontally1mm/frame after four stationary frames; geometry/lights are static. PT uses fresh estimates, with no previous-frame image accumulation. Frames4 and35 are different camera poses.',
        f"Reference noise/error gate <=5%: {r['referenceAccepted']}.", '',
        'The prior RTXDI arm contains the replay RNG inconsistency identified in ../transport-followup/REPORT.md. This experiment disables that branch and also changes direct-light reuse, so a difference cannot be attributed solely to one of those mechanisms.',
        'No images are denoised or clamped for scoring. Native first-seed replay parity is recorded in sources.json. Complete settings, provenance, timings, per-seed errors and bootstrap intervals are retained.','']
    for frame,f in r['frames'].items():
        frac=max(x for a in f['arms'].values() for x in a['referenceNoiseFractions'].values())
        lines.append(f"- Frame{frame}: reference{f['reference']['spp']}SPP; largest noise/error ratio{frac:.2%}.")
    for name,t in [('ReSTIR',mt['ts3'])]+[(f'PT{n}',v) for n,v in mt['ptTimings'].items()]:
        lines.append(f"- {name}: process medians {t['processMedians']}.")
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf8')

def audit():
    m=b.read(BASE/'manifest.json')
    assert h.common.hashes(BASE/'runtime')==m['runtimeHashes']
    for record in b.read(BASE/'scene-input-hashes.json'):assert b.sha(Path(record['path']))==record['sha256']
    for frame in h.FRAMES:
        rm=b.read(BASE/f'references/frame-{frame}/reference.json');assert b.sha(Path(rm['path']))==rm['sha256']
    sources=b.read(OUT/'sources.json');captures=[]
    for source in sources.values():
        folder=Path(source['folder'])
        for run in b.read(folder/'trajectories.json'):
            for cap in run['frames']:
                p=folder/cap['image'];b.rgb(p,[1440,2560]);captures.append(dict(path=str(p),sha256=b.sha(p)))
    b.write(OUT/'final-audit.json',dict(passed=True,runtimeSceneOriginalReferencesUnchanged=True,captures=captures,
        nativeReplayChecks=[x for s in sources.values() for x in s['checks']],
        bytesRetained=sum(p.stat().st_size for p in OUT.rglob('*') if p.is_file()),remainingFreeBytes=shutil.disk_usage(OUT).free))

def run():
    prepare();mt=match();sources={}
    for kind,spp in [('ts3',1),('plainpt',mt['lowerSPP']),('plainpt',mt['upperSPP'])]:
        name='ts3' if kind=='ts3' else f'plainpt{spp}';sources[name]=quality(kind,spp)
        b.write(OUT/'sources.json',sources)
    while True:
        r=analyze(mt,sources);total=max(f['reference']['spp'] for f in r['frames'].values())
        if r['referenceAccepted'] or total>=131072:break
        d.extend_reference(total*2)
    report(r);audit()
    b.write(OUT/'progress.json',dict(complete=True,referenceAccepted=r['referenceAccepted'],referenceSPP=total))
    print('DI_INSIDE_COMPLETE',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','run','analyze']);a=p.parse_args()
    if a.action=='prepare':prepare()
    elif a.action=='run':run()
    else:
        prepare();r=analyze(b.read(OUT/'matching.json'),b.read(OUT/'sources.json'));report(r);audit()
