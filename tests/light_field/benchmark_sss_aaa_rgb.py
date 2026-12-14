"""One-tree SSS/AAA versus matched PT, with common luminance-target reuse."""
import argparse
from pathlib import Path
import shutil
import numpy as np
import benchmark_ssa_rgb_target as s

b=s.b
CTRL=s.OUT
OUT=s.ROOT.parent/'output/sss-aaa-rgb-target'
ARMS=('sss','ssa','aaa')


def config(depth,arm,phase,diagnostic=False):
    if isinstance(arm,int) or arm=='ssa':return s.config(depth,arm if isinstance(arm,int) else 'rgb',phase,diagnostic)
    if arm=='sss':
        c=b.read(s.ROOT.parent/'output/sameview-table-r10/benchmark-t1-s1-s3/s3/quality/settings.json')
        c.update(phase=phase,seeds=[s.SEEDS[0]] if diagnostic else s.SEEDS+[s.SEEDS[0]] if phase=='quality' else [])
        for k in ('maxSurfaceBounces','maxDiffuseBounces','maxSpecularBounces','maxTransmissionBounces'):c['options'][k]=depth
        lf=c['options']['lightFieldOptions']
        lf.update(interlacedReuseTarget='LuminanceRGB',epiDirectSpatialRounds=0,neighborDiagnosticSamples=8192 if diagnostic else 0,
            profileReuseStages=phase=='profile',measureReuseSuccess=False)
    else:
        assert arm=='aaa';c=s.config(depth,'rgb',phase,diagnostic)
        c['options']['lightFieldOptions'].update(epiDirectSpatialRounds=0,randomDiskSampling='Distinct',randomDiskGeometry='None')
    return c


def run(depth,arm,phase,i=None,diagnostic=False):
    name=f'pt{arm}' if isinstance(arm,int) else arm
    leaf='diagnostic' if diagnostic else phase
    return b.launch(f'b{depth}/{name}/{leaf}'+('' if i is None else f'-{i}'),config(depth,arm,phase,diagnostic),runtime=CTRL/'runtime')


def quality(depth,arm):
    name=f'pt{arm}' if isinstance(arm,int) else arm
    old=CTRL/f'b{depth}/{"rgb" if arm=="ssa" else name}/quality'
    if old.exists() and (arm=='ssa' or isinstance(arm,int)):
        assert b.read(old/'settings.json')==config(depth,arm,'quality')
        assert (old/'completion.json').exists()
        dest=OUT/f'b{depth}/{name}/quality-source.json'
        b.write(dest,dict(path=str(old),note='Identical settings, seeds and verified frozen runtime; existing captures reused. Timing is new.'))
        return old
    return run(depth,arm,'quality')


def timing(depth,arm):
    med=[float(np.median(b.read(run(depth,arm,'timing',i)/'timing.json')['samplesMs'])) for i in range(3)]
    return dict(ms=float(np.median(med)),processMedians=med)


def validate(depth):
    dest=OUT/f'b{depth}/validation.json'
    if dest.exists():assert b.read(dest)['passed'];return
    base=CTRL/f'b{depth}/rgb/diagnostic';prev=b.read(base/'samples.json')[0]
    pm=prev['neighbors'];ids=np.fromfile(pm['path'],dtype='<u4').reshape(3,pm['sampleCount'],6)
    checks={}
    for arm in ('sss','aaa'):
        f=run(depth,arm,'quality',diagnostic=True);r=b.read(f/'samples.json')[0];m=r['neighbors'];p=m['path']
        selected=np.fromfile(p,dtype='<u4').reshape(3,m['sampleCount'],6)
        assert np.array_equal(selected[:2],ids[:2]) if arm=='sss' else np.array_equal(selected[2],ids[2])
        conditional=np.fromfile(p+'.conditional-channel.f32',dtype='<f4').reshape(2560,1440,3)
        emission=np.fromfile(p+'.primary-emission.f32',dtype='<f4').reshape(2560,1440,3,4)
        expected=conditional+np.stack([emission[...,c,c] for c in range(3)],axis=-1)
        assert np.array_equal(expected.view('u4'),b.rgb(f/r['image']).view('u4'))
        assert np.isfinite(conditional).all() and (conditional>=0).all()
        assert r['statistics']['reuseTargetFunction']=='LuminanceRGB' and r['statistics']['conditionalPhysicalChannelShading']
        checks[arm]=dict(sampledTargets=m['sampleCount'],matchingSSARounds=[1,2] if arm=='sss' else [3],
            selectedIDsMatch=True,conditionalResolveBitwise=True,
            meanFilledSlots=np.sum(selected!=0xffffffff,axis=2).mean(1).tolist())
    b.write(dest,dict(passed=True,arms=checks))


def match(depth):
    dest=OUT/f'b{depth}/matching.json'
    if dest.exists():return b.read(dest)
    for i in range(3):
        order=ARMS[i:]+ARMS[:i]
        for arm in order:run(depth,arm,'timing',i)
    reuse={a:timing(depth,a) for a in ARMS};n0=30 if depth==3 else 28
    pt={n0:timing(depth,n0)};matched={}
    for arm in ARMS:
        n=max(1,round(n0*reuse[arm]['ms']/pt[n0]['ms']))
        for _ in range(32):
            for k in (n,n+1):
                if k not in pt:pt[k]=timing(depth,k)
            if pt[n]['ms']<=reuse[arm]['ms']<pt[n+1]['ms']:break
            n+=1 if pt[n+1]['ms']<=reuse[arm]['ms'] else -1
            assert 1<=n<=128
        else:raise RuntimeError('Unstable PT timing bracket')
        matched[arm]=n
    result=dict(reuse=reuse,pt=pt,matched=matched,rule='Largest integer PT SPP fitting median of three fresh profiler-off process medians; adjacent upper count also scored')
    b.write(dest,result);return result


def analyze(depth):
    matching=b.read(OUT/f'b{depth}/matching.json');meta=b.read(CTRL/f'b{depth}/reference.json')
    assert b.sha(meta['path'])==meta['sha256'];ref=np.load(meta['path']).astype('f8')
    names=list(ARMS)+sorted({v+d for v in matching['matched'].values() for d in (0,1)})
    idx=np.random.default_rng(20261101).integers(0,8,(20000,8));arms={}
    for arm in names:
        name=f'pt{arm}' if isinstance(arm,int) else arm
        folder=quality(depth,arm);rows=s.score(folder,ref);assert [r['seed'] for r in rows]==s.SEEDS
        if arm in ('sss','aaa'):
            q=b.read(folder/'samples.json')[0];d=b.read(OUT/f'b{depth}/{arm}/diagnostic/samples.json')[0]
            assert np.array_equal(b.rgb(folder/q['image']).view('u4'),b.rgb(OUT/f'b{depth}/{arm}/diagnostic'/d['image']).view('u4'))
        tm=matching['pt'][str(arm)] if isinstance(arm,int) else matching['reuse'][arm]
        e={}
        for k in s.KEYS:
            v=np.array([r[k] for r in rows]);mean=float(v.mean())
            e[k]=dict(mean=mean,bootstrap95=np.quantile(v[idx].mean(1),[.025,.975]).tolist(),
                timeError=tm['ms']/1000*mean**2,timeMeanSquaredError=tm['ms']/1000*float(np.mean(v*v)))
        noise={k:meta['noise'][k]/min(r[k] for r in rows) for k in s.KEYS}
        arms[name]=dict(frameMs=tm['ms'],processMedians=tm['processMedians'],errors=e,perSeed=rows,qualitySource=str(folder),
            channelMSE=np.mean([r['channelMSE'] for r in rows],0).tolist(),referenceNoiseFractions=noise)
        if arm in ARMS:
            p=CTRL/f'b{depth}/rgb/profile/profile.json' if arm=='ssa' else OUT/f'b{depth}/{arm}/profile/profile.json'
            events=b.read(p)['events'];st={}
            for k in ('LF neighbor selection','LF path shifts','LF reservoir gather'):
                x=np.array([a['records'] for n,a in events.items() if n.endswith('/'+k+'/gpu_time')]);assert x.size
                st[k]=float(np.median(x.sum(0)))
            arms[name]['gpuStageMedianMs']=st;arms[name]['profileSource']=str(p)
    comps={}
    for a,z in [(a,'pt'+str(matching['matched'][a]+d)) for a in ARMS for d in (0,1)]+[('ssa','sss'),('ssa','aaa'),('aaa','sss')]:
        entry={}
        for k in s.KEYS:
            x=np.array([r[k] for r in arms[a]['perSeed']]);y=np.array([r[k] for r in arms[z]['perSeed']])
            entry[k]=dict(errorChangePercent=100*(float(x.mean()/y.mean())-1),
                pairedBootstrap95=np.quantile(100*(x[idx].mean(1)/y[idx].mean(1)-1),[.025,.975]).tolist(),
                timeErrorChangePercent=100*(arms[a]['errors'][k]['timeError']/arms[z]['errors'][k]['timeError']-1))
        comps[a+' vs '+z]=entry
    result=dict(bounces=depth,arms=arms,matching=matching,comparisons=comps,reference=meta,
        referencePasses5Percent=max(v for a in arms.values() for v in a['referenceNoiseFractions'].values())<=.05,
        validation=b.read(OUT/f'b{depth}/validation.json'),
        metrics='Physical R/G/B subpixels, full illumination; epsilon=.01*mean(reference); mean per-seed RMSE/relRMSE/MAPE',
        timeConvention='seconds * (mean per-seed error)^2; separate timeMeanSquaredError also stored',
        uncertainty='Eight paired seeds; 20000 bootstrap draws exclude timing/reference uncertainty; three process timing medians')
    b.write(OUT/f'b{depth}/results.json',result)
    print(depth,{n:dict(ms=a['frameMs'],errors={k:a['errors'][k]['mean'] for k in s.KEYS}) for n,a in arms.items()},flush=True)
    return result


def report(results):
    lines=['# One-tree SSS / SSA / AAA with common luminance-target reuse','',
        '## Outcome','',
        'SSA is the only tested schedule that beats its matched PT on RMSE, relRMSE and MAPE at both bounce limits. SSS improves MAPE but loses RMSE; AAA is fastest but also loses RMSE. The common RGB/luminance reuse target therefore does not make every schedule competitive with PT. The mixed schedule remains important for these presets.','',
        '| Bounces | Schedule | Matched PT | RMSE change | relRMSE change | MAPE change | RMSE time-error change |',
        '|---:|---|---:|---:|---:|---:|---:|']
    for d,r in results.items():
        for name in ARMS:
            n=r['matching']['matched'][name];c=r['comparisons'][name+' vs pt'+str(n)]
            lines.append(f"| {d} | {name.upper()} | {n} SPP | {c['RMSE']['errorChangePercent']:+.2f}% | {c['relRMSE']['errorChangePercent']:+.2f}% | {c['MAPE']['errorChangePercent']:+.2f}% | {c['RMSE']['timeErrorChangePercent']:+.2f}% |")
    lines += ['',
        'Negative changes favour reuse. These are matched-frame comparisons, not five-second accumulation. Eight image seeds plus a repeated seed; timing is the median of three independent process medians. The confidence intervals below cover seed variation, not timing or reference uncertainty.','',
        'Interpretation: the SSS-to-SSA comparison keeps the first two spatial selections fixed and changes the final round to the joint EPIDirect band. SSA improves all errors, but this does not isolate geometry from gating or neighbour count: S accepts about 4.85 of six requested slots after gating, while A accepts about 5.995. S uses the same nominal view bin, which is not one identical camera in Continuous mode. A may include same-bin neighbours, so AAA is joint-band reuse rather than exclusively other-view reuse. No causal claim about correlation or effective sample count is established here.','',
        '## Configuration and absolute results','',
        'Falcor 9; fully diffuse Cornell; native 1440x2560; Continuous Point; 18.409167 mm/view; 1 tree; 3 reuse rounds; 6 requested neighbours per round; Hybrid; full sampling; temporal OFF; primary emission separated, reflected DI reused. interlacedReuseTarget=LuminanceRGB with conditional final physical-channel shading.','',
        'S = SameViewTableR10, normal/depth gate ON, no refill. A = optimized EPIDirect uniform enumeration, band +/-4 continuous views, +/-1 row, +/-8 panel-pixel residual, gate OFF. A is the existing joint band and may include same nominal-view-bin neighbours. SSS uses its dedicated spatial path, without unused EPI guide capture.','',
        'Runtime and depth-specific 32768-SPP references are reused from the validated SSA target control. SSA quality and matching existing PT quality captures are reused after settings/runtime checks; all frame timings are fresh.','',
        '| Bounces | Method | Frame ms | Matched PT SPP | RMSE | relRMSE | MAPE | t x RMSE² | t x relRMSE² | t x MAPE² |',
        '|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for d,r in results.items():
        for name,a in r['arms'].items():
            e=a['errors'];n=r['matching']['matched'].get(name,'')
            lines.append(f"| {d} | {name.upper()} | {a['frameMs']:.3f} | {n} | {e['RMSE']['mean']:.9f} | {e['relRMSE']['mean']:.9f} | {e['MAPE']['mean']:.9f} | {e['RMSE']['timeError']:.9g} | {e['relRMSE']['timeError']:.9g} | {e['MAPE']['timeError']:.9g} |")
    lines+=['','Time-error uses seconds times square of the mean per-seed error. Adjacent upper PT counts are sensitivity controls, not budget-fitting matches.','']
    for d,r in results.items():
        lines += [f'## {d} bounces','',f"Reference noise check (5%): {r['referencePasses5Percent']}. Source: {r['reference']['path']}",'',
            '| Method | Selection GPU ms | Shifts GPU ms | Merge GPU ms | R MSE | G MSE | B MSE |','|---|---:|---:|---:|---:|---:|---:|']
        for name in ARMS:
            a=r['arms'][name];st=a['gpuStageMedianMs'];c=a['channelMSE']
            lines.append(f"| {name.upper()} | {st['LF neighbor selection']:.3f} | {st['LF path shifts']:.3f} | {st['LF reservoir gather']:.3f} | {c[0]:.9g} | {c[1]:.9g} | {c[2]:.9g} |")
        lines+=['','Stage profiles are separately instrumented. SSA stage profile is the saved control; SSA total timing is fresh.','']
        for name,c in r['comparisons'].items():
            lines.append('- '+name+': '+'; '.join(f"{k} {v['errorChangePercent']:+.3f}% (95% [{v['pairedBootstrap95'][0]:+.3f}, {v['pairedBootstrap95'][1]:+.3f}]), time-error {v['timeErrorChangePercent']:+.3f}%" for k,v in c.items()))
        lines+=['',f"Validation: {r['validation']}",'']
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf8');b.write(OUT/'results.json',{str(k):v for k,v in results.items()})


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--run',action='store_true');ap.add_argument('--analyze',action='store_true');args=ap.parse_args();b.OUT=OUT
    if args.analyze:report({d:analyze(d) for d in (3,6)});return
    if not args.run:ap.error('Explicit --run required')
    b.idle();OUT.mkdir(parents=True,exist_ok=True)
    manifest=b.read(CTRL/'manifest.json');assert b.hashes(CTRL/'runtime')==manifest['runtimeHashes']
    reference=b.read(CTRL/'b3/reference.json');c=config(3,'sss','quality')
    assert b.sha(c['scene'])==reference['sceneSHA256']
    assert b.sha(c['options']['lightFieldOptions']['calibrationProfile'])==reference['calibrationSHA256']
    b.write(OUT/'manifest.json',dict(camera=manifest['camera'],runtime=str(CTRL/'runtime'),runtimeHashes=manifest['runtimeHashes'],seeds=s.SEEDS,
        sceneSHA256=reference['sceneSHA256'],calibrationSHA256=reference['calibrationSHA256'],initialFreeBytes=shutil.disk_usage(OUT).free))
    shutil.copy2(CTRL/'worker.py',OUT/'worker.py');shutil.copy2(__file__,OUT/'benchmark.py');results={}
    for depth in (3,6):
        validate(depth)
        for a in ('sss','aaa'):quality(depth,a)
        m=match(depth)
        for n in sorted({v+d for v in m['matched'].values() for d in (0,1)}):quality(depth,n)
        for a in ('sss','aaa'):run(depth,a,'profile')
        results[depth]=analyze(depth);assert results[depth]['referencePasses5Percent'],'Reference requires extension before final conclusions'
        report(results)
    b.status('Completed SSS / SSA / AAA matched-PT comparison',bounces=list(results))


if __name__=='__main__':main()
