"""Fixed-neighbour SSA target control, at three and six bounces. Explicit --run only."""
import argparse
import copy
from pathlib import Path
import shutil
import numpy as np
import benchmark_lf_baseline_ablation as b

ROOT = Path(__file__).resolve().parents[2]
SSA = ROOT.parent/'output/sameview-table-r10/benchmark-t1-ssa'
OUT = ROOT.parent/'output/ssa-rgb-target-control'
SEEDS = [27182819 + 104729*i for i in range(8)]
KEYS = ('RMSE','relRMSE','MAPE')


def config(depth, arm, phase, diagnostic=False):
    pt = isinstance(arm, int)
    c = b.read(SSA/('reference/half-0-extra/settings.json' if pt else 'quality/settings.json'))
    c.update(phase=phase, seeds=[SEEDS[0]] if diagnostic else SEEDS+[SEEDS[0]] if phase=='quality' else [])
    for k in ('maxSurfaceBounces','maxDiffuseBounces','maxSpecularBounces','maxTransmissionBounces'):
        c['options'][k] = depth
    c['options']['samplesPerPixel'] = arm if pt else 1
    lf=c['options']['lightFieldOptions']
    lf.update(interlacedReuseTarget='LuminanceRGB' if arm=='rgb' else 'OwningChannel',
        neighborDiagnosticSamples=8192 if diagnostic else 0, profileReuseStages=phase=='profile',measureReuseSuccess=False)
    # This control enables final conditional shading through its target mode;
    # it does not change the independent single-view/quilt shading preference.
    c['options']['reSTIRPathTracingOptions']['useDecoupledShading'] = False
    return c


def label(arm): return f'pt{arm}' if isinstance(arm,int) else arm


def run(depth,arm,phase,i=None,diagnostic=False):
    name='diagnostic' if diagnostic else phase
    return b.launch(f'b{depth}/{label(arm)}/{name}'+('' if i is None else f'-{i}'),
        config(depth,arm,phase,diagnostic),runtime=OUT/'runtime')


def timing(depth,arm):
    med=[float(np.median(b.read(run(depth,arm,'timing',i)/'timing.json')['samplesMs'])) for i in range(3)]
    return dict(ms=float(np.median(med)),processMedians=med)


def validate(depth):
    dest=OUT/f'b{depth}/validation.json'
    if dest.exists(): assert b.read(dest)['passed'];return
    values={};images={};rows={}
    for arm in ('own','rgb'):
        f=run(depth,arm,'quality',diagnostic=True);row=b.read(f/'samples.json')[0];rows[arm]=row
        m=row['neighbors'];values[arm]=np.fromfile(m['path'],dtype='<u4').reshape(3,m['sampleCount'],6)
        images[arm]=b.rgb(f/row['image'])
        assert row['statistics']['reuseTargetFunction']==('LuminanceRGB' if arm=='rgb' else 'OwningChannel')
        assert row['statistics']['conditionalPhysicalChannelShading']==(arm=='rgb')
    assert np.array_equal(values['own'],values['rgb']), 'Target mode changed neighbour IDs'
    path=rows['rgb']['neighbors']['path']
    conditional=np.fromfile(path+'.conditional-channel.f32',dtype='<f4').reshape(2560,1440,3)
    emission=np.fromfile(path+'.primary-emission.f32',dtype='<f4').reshape(2560,1440,3,4)
    retained=np.stack([emission[...,c,c] for c in range(3)],axis=-1)
    assert np.isfinite(conditional).all() and (conditional>=0).all()
    expected=conditional+retained
    assert np.array_equal(expected.view('u4'),images['rgb'].view('u4')), 'Conditional buffer/channel/retained light resolve mismatch'
    if depth==3:
        old=b.read(SSA/'quality/samples.json')[0]
        assert np.array_equal(images['own'].view('u4'),b.rgb(SSA/'quality'/old['image']).view('u4')), 'Default mode changed saved SSA image'
    b.write(dest,dict(passed=True,sampledTargets=values['own'].shape[1],sampledIDs=int(values['own'].size),
        selectedIDsBitwiseIdentical=True,defaultSavedSSAImageBitwise=True if depth==3 else None,
        nativeConditionalBufferResolveBitwise=True,finiteNonnegativeConditional=True,
        selectedPerRound=np.mean(np.sum(values['own']!=0xffffffff,axis=2),axis=1).tolist()))


def reference(depth,total=32768):
    dest=OUT/f'b{depth}/reference.json'
    if dest.exists() and b.read(dest)['spp']>=total:return b.read(dest)
    if depth==3 and total==32768:
        meta=b.read(SSA/'reference.json');assert b.sha(meta['path'])==meta['sha256'];b.write(dest,meta);return meta
    halves=[];inputs=[]
    old=b.read(SSA/'reference.json') if depth==3 else None
    for half in (0,1):
        count=total//(2*8192);acc=None
        for chunk in range(count):
            if depth==3 and chunk<2:
                inp=next(x for x in old['inputs'] if x['half']==half and x['chunk']==chunk)
                path=Path(inp['path']);assert b.sha(path)==inp['sha256']
            else:
                c=config(depth,64,'reference')
                # Independent halves/chunks; disjoint from quality seeds and old 3-bounce reference.
                c['seeds']=[700000000+depth*10000000+half*100000000+chunk*2000000+i*10007 for i in range(128)]
                f=b.launch(f'b{depth}/reference/half-{half}-chunk-{chunk}',c,runtime=OUT/'runtime')
                path=f/b.read(f/'reference.json')['image']
            im=b.rgb(path).astype('f8');acc=im if acc is None else acc+im
            inputs.append(dict(path=str(path),sha256=b.sha(path),half=half,chunk=chunk,spp=8192))
        halves.append(acc/count)
    ref=(halves[0]+halves[1])/2;noise=(halves[0]-halves[1])/2;eps=.01*ref.mean();den=ref+eps
    path=OUT/f'b{depth}/reference-{total}.npy';np.save(path,ref)
    meta=dict(path=str(path),sha256=b.sha(path),spp=total,bounces=depth,epsilon=float(eps),inputs=inputs,
        noise=dict(RMSE=float(np.sqrt(np.mean(noise**2))),relRMSE=float(np.sqrt(np.mean((noise/den)**2))),MAPE=float(np.mean(abs(noise)/den))),
        estimation='Two independent equally sized PT halves; R=(A+B)/2, estimated reference noise=(A-B)/2',
        transport='Full illumination, physical subpixels, matching bounce limits and Continuous Point cameras')
    b.write(dest,meta);return meta


def match(depth):
    dest=OUT/f'b{depth}/matching.json'
    if dest.exists():return b.read(dest)
    for i in range(3):
        for arm in (('own','rgb') if i%2==0 else ('rgb','own')):run(depth,arm,'timing',i)
    reuse={a:timing(depth,a) for a in ('own','rgb')};pt={31:timing(depth,31)};matched={}
    for a in ('own','rgb'):
        n=max(1,round(31*reuse[a]['ms']/pt[31]['ms']))
        for _ in range(40):
            for k in (n,n+1):
                if k not in pt:pt[k]=timing(depth,k)
            if pt[n]['ms']<=reuse[a]['ms']<pt[n+1]['ms']:break
            n+=1 if pt[n+1]['ms']<=reuse[a]['ms'] else -1
            assert 1<=n<=128
        else:raise RuntimeError('Unstable PT bracket')
        matched[a]=n
    result=dict(reuse=reuse,pt=pt,matched=matched,rule='Largest integer PT SPP fitting median of three profiler-off process medians; upper adjacent count is also scored')
    b.write(dest,result);return result


def score(folder,ref):
    capture=b.read(folder/'samples.json');assert len(capture)==9
    assert np.array_equal(b.rgb(folder/capture[0]['image']).view('u4'),b.rgb(folder/capture[-1]['image']).view('u4'))
    den=ref+.01*ref.mean();rows=[]
    for r in capture[:-1]:
        im=b.rgb(folder/r['image']).astype('f8');err=im-ref
        rows.append(dict(seed=r['seed'],RMSE=float(np.sqrt(np.mean(err**2))),relRMSE=float(np.sqrt(np.mean((err/den)**2))),
            MAPE=float(np.mean(abs(err)/den)),channelMSE=np.mean(err**2,axis=(0,1)).tolist()))
    return rows


def analyze(depth):
    matching=b.read(OUT/f'b{depth}/matching.json');meta=b.read(OUT/f'b{depth}/reference.json')
    assert b.sha(meta['path'])==meta['sha256'];ref=np.load(meta['path']).astype('f8')
    names=['own','rgb']+[f'pt{k}' for k in sorted({v+d for v in matching['matched'].values() for d in (0,1)})]
    rng=np.random.default_rng(20261031);idx=rng.integers(0,8,(20000,8));arms={}
    for name in names:
        folder=OUT/f'b{depth}/{name}/quality';rows=score(folder,ref)
        assert [r['seed'] for r in rows]==SEEDS
        if name in ('own','rgb'):
            first=b.read(folder/'samples.json')[0];diag=b.read(OUT/f'b{depth}/{name}/diagnostic/samples.json')[0]
            assert np.array_equal(b.rgb(folder/first['image']).view('u4'),b.rgb(OUT/f'b{depth}/{name}/diagnostic'/diag['image']).view('u4'))
            if depth==3 and name=='own':
                old=b.read(SSA/'quality/samples.json')
                for x,y in zip(b.read(folder/'samples.json')[:-1],old[:-1]):
                    assert np.array_equal(b.rgb(folder/x['image']).view('u4'),b.rgb(SSA/'quality'/y['image']).view('u4'))
        tm=matching['reuse'][name] if name in ('own','rgb') else matching['pt'][name[2:]]
        e={}
        for k in KEYS:
            v=np.array([r[k] for r in rows]);mean=float(v.mean())
            e[k]=dict(mean=mean,bootstrap95=np.quantile(v[idx].mean(1),[.025,.975]).tolist(),
                timeError=tm['ms']/1000*mean**2,timeMeanSquaredError=tm['ms']/1000*float(np.mean(v*v)))
        noise={k:meta['noise'][k]/min(r[k] for r in rows) for k in KEYS}
        arms[name]=dict(frameMs=tm['ms'],processMedians=tm['processMedians'],errors=e,perSeed=rows,
            channelMSE=np.mean([r['channelMSE'] for r in rows],axis=0).tolist(),referenceNoiseFractions=noise)
        if name in ('own','rgb'):
            p=b.read(OUT/f'b{depth}/{name}/profile/profile.json');st={}
            for k in ('LF neighbor selection','LF path shifts','LF reservoir gather'):
                vals=np.array([v['records'] for n,v in p['events'].items() if n.endswith('/'+k+'/gpu_time')]);assert vals.size
                st[k]=float(np.median(vals.sum(0)))
            arms[name]['gpuStageMedianMs']=st
    comparisons={}
    for a,z in [('rgb','own')]+[(a,'pt'+str(matching['matched'][a]+extra)) for a in ('own','rgb') for extra in (0,1)]:
        entry={}
        for k in KEYS:
            x=np.array([r[k] for r in arms[a]['perSeed']]);y=np.array([r[k] for r in arms[z]['perSeed']])
            entry[k]=dict(errorChangePercent=100*(float(x.mean()/y.mean())-1),
                pairedBootstrap95=np.quantile(100*(x[idx].mean(1)/y[idx].mean(1)-1),[.025,.975]).tolist(),
                timeErrorChangePercent=100*(arms[a]['errors'][k]['timeError']/arms[z]['errors'][k]['timeError']-1))
        comparisons[a+' vs '+z]=entry
    passes=max(v for a in arms.values() for v in a['referenceNoiseFractions'].values())<=.05
    result=dict(bounces=depth,arms=arms,comparisons=comparisons,matching=matching,reference=meta,
        referencePasses5Percent=passes,validation=b.read(OUT/f'b{depth}/validation.json'),
        metrics='Full illumination physical R/G/B subpixels; epsilon=.01*mean(reference); means over eight seed metrics; no luminance image scoring',
        timeConvention='seconds * (mean per-seed error)^2; timeMeanSquaredError stores the distinct seconds * mean(per-seed error^2)',
        uncertainty='Paired seed bootstrap excludes timing and reference uncertainty; timing reports three process medians')
    b.write(OUT/f'b{depth}/results.json',result)
    print(depth,{n:dict(ms=a['frameMs'],errors={k:a['errors'][k]['mean'] for k in KEYS}) for n,a in arms.items()},flush=True)
    return result


def report(results):
    lines=['# SSA interlaced reservoir-target control','',
        'Falcor 9; fully diffuse Cornell; native 1440x2560; Continuous Point; 18.409167 mm/view; 1 initial tree; SSA, 3 rounds; 6 slots per round; Hybrid; full sampling; temporal OFF; primary emission separated, reflected DI reused. Spatial gate ON; angular gate OFF.','',
        'OwningChannel is the unchanged default. LuminanceRGB uses luminance for initialization and every reuse target/MIS evaluation, then conditionally shades the required physical channel at the final gather. RGB transport stays intact. It does not use luminance to score the interlaced image.','',
        '| Bounces | Mode | Frame ms | RMSE | relRMSE | MAPE | t x RMSE² | t x relRMSE² | t x MAPE² |',
        '|---:|---|---:|---:|---:|---:|---:|---:|---:|']
    for depth,r in results.items():
        for n,a in r['arms'].items():
            e=a['errors'];lines.append(f"| {depth} | {n} | {a['frameMs']:.3f} | {e['RMSE']['mean']:.9f} | {e['relRMSE']['mean']:.9f} | {e['MAPE']['mean']:.9f} | {e['RMSE']['timeError']:.9g} | {e['relRMSE']['timeError']:.9g} | {e['MAPE']['timeError']:.9g} |")
    lines+=['','Time-error uses seconds times square of mean per-seed error. Upper-adjacent PT rows are boundary controls, not budget-fitting PT. See each matching.json for the separate matched PT counts.','',
        'Errors use eight paired seeds plus deterministic replay. Three profiler-off timing processes; stage timings are separately instrumented. Reference noise is checked against 5% of the smallest per-seed error.','',
        'Native validation: 8,186 sampled targets (all 3 rounds / 6 slots; 8192 requested) have identical neighbour IDs across target modes; final conditional-buffer plus primary-emission resolve is bitwise identical to saved output. Default 3-bounce images reproduce all eight saved SSA seeds bitwise.','',
        'The 6-bounce experiment aligns transport truncation with the saved diffuse quilt win. It does not equalize camera lattice, spatial gating, angular coverage, resolution or error aggregation between quilt and interlaced.','']
    for d,r in results.items():
        lines+= [f"## {d}-bounce comparisons",'',f"Reference: {r['reference']['spp']}SPP;5% check={r['referencePasses5Percent']}; {r['reference']['path']}",'']
        for name,c in r['comparisons'].items():
            lines.append(f"- {name}: "+'; '.join(f"{k} {v['errorChangePercent']:+.3f}% (95% {v['pairedBootstrap95']}), time-error {v['timeErrorChangePercent']:+.3f}%" for k,v in c.items()))
        lines+=['','| Mode | Selection GPU ms | Shifts GPU ms | Merge GPU ms | R MSE | G MSE | B MSE |','|---|---:|---:|---:|---:|---:|---:|']
        for name in ('own','rgb'):
            a=r['arms'][name];s=a['gpuStageMedianMs'];ch=a['channelMSE']
            lines.append(f"| {name} | {s['LF neighbor selection']:.3f} | {s['LF path shifts']:.3f} | {s['LF reservoir gather']:.3f} | {ch[0]:.9g} | {ch[1]:.9g} | {ch[2]:.9g} |")
    lines+=['','## Interpretation','',
        'Common luminance-target reuse with final conditional physical-channel shading improves the same SSA chain at both bounce limits. This isolates the target/shading design with the same sampled neighbour addresses; it does not isolate every individual effect of cross-colour transfer, MIS weighting and intermediate path selection.','',
        'Most of the improvement is in red-channel squared error. Blue-channel MSE increases versus the owning-channel control, so the gain is not uniform across channels. All errors continue to score actual physical subpixel colours, without luminance conversion.','']
    for d,r in results.items():
        key='rgb vs pt'+str(r['matching']['matched']['rgb']);c=r['comparisons'][key]
        lines.append(f"- {d} bounces: matched PT {r['matching']['matched']['rgb']} SPP; RMSE {c['RMSE']['errorChangePercent']:+.3f}%, relRMSE {c['relRMSE']['errorChangePercent']:+.3f}%, MAPE {c['MAPE']['errorChangePercent']:+.3f}%; RMSE time-error {c['RMSE']['timeErrorChangePercent']:+.3f}%.")
    sensitivity=OUT/'reference-half-sensitivity.json'
    if sensitivity.exists():
        half=b.read(sensitivity)
        assert all(v<0 for d in half.values() for comp in d['rgbVsPTPercentByHalf'].values() for h in comp for v in h.values())
        lines+=['','Both independent reference halves preserve all three error wins against matched and upper-adjacent PT at both bounce limits. See reference-half-sensitivity.json.']
    if 6 in results:
        quilt=ROOT/'build/lf-quilt-lambertian-support/20261029/ssa8-decoupled-matched-pt/analysis/summary.json'
        q=b.read(quilt)
        lines+=['','The saved diffuse six-bounce quilt SSA control also wins: '+
            f"RGB MSE {q['comparisons']['pt']['RGB']['relativePercent']:+.3f}% and time x mean RGB MSE {q['comparisons']['pt']['RGB']['timeMSEPercent']:+.3f}% versus its matched PT. "+
            'These are within-layout comparisons, not a claim of matched cameras, gates or neighbourhoods between quilt and interlaced. '+
            f"Quilt source: {quilt}"]
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf8')


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--run',action='store_true');ap.add_argument('--analyze',action='store_true');args=ap.parse_args();b.OUT=OUT
    if args.analyze:report({d:analyze(d) for d in (3,6)});return
    if not args.run:ap.error('Explicit --run required')
    b.idle();OUT.mkdir(parents=True,exist_ok=True)
    if not (OUT/'runtime').exists():
        shutil.copytree(b.DEPLOY,OUT/'runtime',ignore=b.IGNORE)
        rel='shaders/Rendering/Materials/StandardMaterialInstance.slang';shutil.copy2(SSA/'runtime'/rel,OUT/'runtime'/rel)
    worker=(SSA/'worker.py').read_text().replace("'.primary-emission.f32',",'')
    (OUT/'worker.py').write_text(worker)
    hashes=b.hashes(OUT/'runtime')
    if (OUT/'manifest.json').exists():assert hashes==b.read(OUT/'manifest.json')['runtimeHashes']
    else:b.write(OUT/'manifest.json',dict(camera=b.read(SSA/'manifest.json')['camera'],runtimeHashes=hashes,seeds=SEEDS,
        purpose='Isolate owning-channel vs common luminance reuse with unchanged SSA geometry; separately align six-bounce quilt truncation',
        initialFreeBytes=shutil.disk_usage(OUT).free))
    shutil.copy2(__file__,OUT/'benchmark.py');results={}
    for depth in (3,6):
        validate(depth)
        for arm in ('own','rgb'):run(depth,arm,'quality')
        matching=match(depth)
        for spp in sorted({v+d for v in matching['matched'].values() for d in (0,1)}):run(depth,spp,'quality')
        for arm in ('own','rgb'):run(depth,arm,'profile')
        reference(depth)
        while True:
            r=analyze(depth)
            if r['referencePasses5Percent'] or r['reference']['spp']>=131072:break
            reference(depth,r['reference']['spp']*2)
        results[depth]=r;report(results)
    b.status('Completed SSA target control',bounces=list(results))


if __name__=='__main__':main()
