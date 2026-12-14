"""Per-pose references, streaming HDR scoring, and paired trajectory analysis."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import numpy as np
from benchmark_quilt_tssa_motion import OUT, ORIGINAL, PRIMARY, CHECKPOINTS, ARMS, SEEDS, offset
from analyze_quilt_ssa8_matched_pt import reference
from analyze_quilt_schedules import paired
from single_view_equal_time import read, write, sha, rgb

A=OUT/'analysis'
EMISSION=np.array([85.,60.,20.])

def cache_reference(mm):
    folder=OUT/f'reference/pose-{mm:03d}'
    level=read(folder/'level.json');levelhash=sha(folder/'level.json')
    meta=folder/'cache.json'
    if meta.exists() and read(meta)['levelSHA256']==levelhash:return read(meta)
    ref,noise,inputs=reference(level)
    if mm==0:
        accepted=read(ORIGINAL/'ssa8-offline5s-32tree/analysis/scores.json')
        expected={r['path']:r['sha256'] for r in accepted['referenceInputs']}
        for row in inputs:
            if row['path'] in expected:assert row['sha256']==expected[row['path']]
    mask=np.all(np.abs(ref-EMISSION)<1e-5,axis=2)&np.all(np.abs(noise)<1e-5,axis=2)
    assert mask.sum()>0 and np.isfinite(ref).all()
    # This reference stays in full-radiance form for displays; scoring removes
    # deterministic primary emission from both image and reference using mask.
    noise[mask]=0
    for name,value in [('mean',ref),('noise',noise),('emitter',mask)]:np.save(folder/(name+'.npy'),value)
    result=dict(poseMM=mm,spp=level['spp'],levelSHA256=levelhash,inputs=inputs,
        cacheHashes={name:sha(folder/(name+'.npy')) for name in ['mean','noise','emitter']},
        noiseMSE=float(np.mean(noise**2)),emitterPixels=int(mask.sum()))
    write(meta,result);return result

class Scorer:
    def __init__(self):self.refs={}
    def load(self,mm):
        if mm not in self.refs:
            folder=OUT/f'reference/pose-{mm:03d}';meta=read(folder/'cache.json')
            assert sha(folder/'level.json')==meta['levelSHA256']
            for name,digest in meta['cacheHashes'].items():assert sha(folder/(name+'.npy'))==digest
            self.refs[mm]=(meta,*[np.load(folder/(name+'.npy'),mmap_mode='r') for name in ['mean','noise','emitter']])
        return self.refs[mm]
    def score(self,request):
        p=Path(request['path']);meta,ref,noise,emitter=self.load(request['poseMM'])
        im=rgb(p,[4092,4092]);light=im[emitter];lo,hi=light.min(0),light.max(0)
        n=request['spp'];u=2.**-24;bound=(n+3)*u/(1-(n+3)*u)*EMISSION
        assert np.array_equal(lo,hi),('Primary emission spatially varies',p,lo,hi)
        assert np.all(abs(lo-EMISSION)<=bound),(p,lo,bound)
        sums=np.zeros(3);view_sums=np.zeros((6,11))
        # Float64 arithmetic, bounded intermediates; no image downsampling.
        for y in range(0,4092,31):
            end=min(y+31,4092);err=im[y:end].astype('f8')-ref[y:end]
            err[emitter[y:end]]=0;ns=noise[y:end]
            sums += [np.sum(err*err),np.sum(err*ns),err.size]
            for row in range(y,end):
                view_sums[row//682]+=np.sum(err[row-y].reshape(11,372,3)**2,axis=(1,2))
        mse,cross=sums[:2]/sums[2];nmse=meta['noiseMSE']
        return dict(path=str(p),sha256=sha(p),MSE=float(mse),MSEHalfA=float(mse+nmse-2*cross),
            MSEHalfB=float(mse+nmse+2*cross),referenceNoiseMSE=nmse,referenceSPP=meta['spp'],
            referenceLevelSHA256=meta['levelSHA256'],emissionMeasured=lo.tolist(),emissionBound=bound.tolist(),
            perViewMSE=(view_sums[::-1].reshape(-1)/(682*372*3)).tolist())

def sources():
    return read(OUT/'quality-sources.json')

def score_sources(final=False):
    scorer=Scorer();rows=[]
    for arm,folders in sources().items():
        for foldername in folders:
            folder=Path(foldername);cfg=read(folder/'settings.json')
            base_camera=read(folder/'configuration.json')['camera']
            for run in read(folder/'trajectories.json'):
                for row in run['frames']:
                    expected=np.array(base_camera['position'])+[row['poseMM']*.001,0,0]
                    assert np.allclose(row['cameraPosition'],expected,rtol=0,atol=1e-6)
                    request=dict(path=str(folder/row['image']),arm=arm,seed=row['seed'],frame=row['frame'],poseMM=row['poseMM'],spp=cfg['options']['samplesPerPixel'])
                    old=row.get('score');meta=scorer.load(row['poseMM'])[0]
                    if old and old['referenceLevelSHA256']==meta['levelSHA256']:
                        if (folder/row['image']).exists():assert sha(folder/row['image'])==old['sha256']
                        score=old
                    else:score=scorer.score(request)
                    rows.append(dict(arm=arm,seed=row['seed'],frame=row['frame'],poseMM=row['poseMM'],**score))
    write(A/('scores.json' if final else 'pilot-scores.json'),rows)
    return rows

def gate(rows,pilot=False):
    result=[]
    for mm in sorted({r['poseMM'] for r in rows}):
        for arm in ARMS:
            for frame in sorted({r['frame'] for r in rows if r['poseMM']==mm}):
                selected=[r for r in rows if r['arm']==arm and r['frame']==frame]
                if not selected:continue
                ratio=selected[0]['referenceNoiseMSE']/np.mean([r['MSE'] for r in selected])
                result.append(dict(poseMM=mm,arm=arm,frame=frame,noiseMSEFraction=float(ratio),passed=bool(ratio<=(.007 if pilot else .01))))
    write(A/('pilot-reference-gate.json' if pilot else 'reference-gate.json'),result)
    return sorted({r['poseMM'] for r in result if not r['passed']})

def diagnostics():
    result={}
    for arm in ['TSSA-8','TSSS']:
        folder=OUT/'diagnostics'/arm
        if not (folder/'trajectories.json').exists():continue
        frames=read(folder/'trajectories.json')[0]['frames'];motion=[]
        for row in frames:
            s=row['statistics'];assert s['freshPaths']==s['targets']
            assert s['temporalDomains']==0 if row['frame']==0 else s['temporalDomains']>0
            assert s['quiltMotionVectorFormat']=='RG32Float'
            if 'motion' in row:
                p=folder/f"motion-{row['frame']:03d}.f32";mv=np.fromfile(p,dtype='f4').reshape(4092,4092,2)
                finite=np.isfinite(mv).all(2);v=mv[finite]*[372,682]
                assert np.any(np.abs(v[:,0])>.001),'Moving-camera vectors are unexpectedly all zero'
                yy,xx=np.indices((4092,4092));qx=xx%372+mv[:,:,0]*372;qy=yy%682+mv[:,:,1]*682
                inbounds=finite&(qx>=-.5)&(qx<371.5)&(qy>=-.5)&(qy<681.5)
                motion.append(dict(frame=row['frame'],finiteFraction=float(finite.mean()),
                    inBoundsFraction=float(inbounds.mean()),
                    horizontalPixelsPercentiles=np.percentile(v[:,0],[0,1,50,99,100]).tolist(),
                    verticalAbsMaxPixels=float(np.abs(v[:,1]).max()),sha256=sha(p)))
        result[arm]=dict(frames=frames,motion=motion,historyRetainedDuringMotion=True)
    write(A/'diagnostics.json',result);return result

def audit_quality_files():
    scores={r['path']:r for r in read(A/'scores.json')};retained=removed=0;emission={}
    for arm,folders in sources().items():
        seeds=[]
        for name in folders:
            folder=Path(name)
            for run in read(folder/'trajectories.json'):
                seeds.append(run['seed']);assert [r['frame'] for r in run['frames']]==CHECKPOINTS
                for row in run['frames']:
                    p=folder/row['image'];keep=row['frame'] in PRIMARY or run['seed']==SEEDS[0]
                    assert p.is_file()==keep,(p,keep)
                    score=scores[str(p)]
                    if keep:
                        assert sha(p)==score['sha256'];retained+=1
                    else:removed+=1
                    key=(arm,row['poseMM']);value=score['emissionMeasured']
                    if key in emission:assert value==emission[key],(key,value,emission[key])
                    emission[key]=value
        assert seeds==SEEDS,(arm,seeds)
    assert retained==321 and removed==495 and len(scores)==816
    result=dict(retainedHDRCaptures=retained,scoredTransientCapturesRemoved=removed,
        totalCheckpointScores=len(scores),retainedSHA256Verified=True,primaryEmissionSeedConstant=True,
        primaryCaptures=288,extraFirstSeedCaptures=33)
    write(A/'retention-audit.json',result);return result

def report():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    q=read(A/'scores.json');match=read(OUT/'matching.json');summary={};curves={}
    for arm in ARMS:
        r=[x for x in q if x['arm']==arm]
        assert len(r)==16*len(CHECKPOINTS) and {x['seed'] for x in r}==set(SEEDS)
        v={key:[float(np.mean([x[key] for x in r if x['seed']==seed and x['frame'] in PRIMARY])) for seed in SEEDS] for key in ['MSE','MSEHalfA','MSEHalfB']}
        t=match['timing'][{'TSSA-8':'reuse','TSSS':'spatial','PT':'pt'}[arm]]
        summary[arm]=dict(MSE=float(np.mean(v['MSE'])),RMSE=float(np.sqrt(np.mean(v['MSE']))),perSeed=v,
            timeMs=t['meanMotionMs'],p95Ms=t['p95MotionMs'],trajectorySeconds=t['meanTrajectorySeconds'])
        curves[arm]={str(f):float(np.mean([x['MSE'] for x in r if x['frame']==f])) for f in CHECKPOINTS}
    comparisons={}
    for control in ['PT','TSSS']:
        a,b=summary['TSSA-8']['perSeed'],summary[control]['perSeed'];c=paired(a['MSE'],b['MSE'],2)
        c['halfReferences']=[paired(a[k],b[k],2) for k in ['MSEHalfA','MSEHalfB']]
        direction=lambda r: -1 if r['ci95'][1]<0 else 1 if r['ci95'][0]>0 else 0
        c['halfConclusionStable']=all(direction(h)==direction(c) for h in c['halfReferences'])
        comparisons[control]=c
    failed=gate(q);assert not failed,('Reference noise gate failed',failed)
    diag=diagnostics()
    retention=audit_quality_files()
    assert len(diag)==2
    for a,b in zip(diag['TSSA-8']['motion'],diag['TSSS']['motion']):assert a['frame']==b['frame'] and a['sha256']==b['sha256']
    result=dict(arms=summary,comparisons=comparisons,curves=curves,matching=match,
        seeds=SEEDS,primaryCheckpoints=PRIMARY,referenceNoiseGatePassed=True,
        maxReferenceNoiseMSEFraction=max(r['noiseMSEFraction'] for r in read(A/'reference-gate.json')),retentionAudit=retention,
        analysisSHA256=sha(Path(__file__)),createdUTC=datetime.now(timezone.utc).isoformat())
    write(A/'summary.json',result)
    colors=['#008c95','#dd893b','#4b64b5'];fig,ax=plt.subplots(1,3,figsize=(14,4),layout='constrained')
    for i,arm in enumerate(ARMS):
        ax[0].bar(i,summary[arm]['MSE'],color=colors[i]);ax[1].bar(i,summary[arm]['timeMs'],color=colors[i])
        ax[2].plot(CHECKPOINTS,list(curves[arm].values()),'o-',color=colors[i],label=arm)
    for a in ax[:2]:a.set_xticks(range(3),ARMS)
    ax[0].set(ylabel='Linear RGB MSE',title='Six moving checkpoints, 16 trajectories');ax[1].set(ylabel='ms / full quilt frame',title='Clean synchronized timing')
    ax[2].axvspan(30,119,color='#ddd',alpha=.4);ax[2].set(xlabel='Trajectory frame',ylabel='Linear RGB MSE',title='Startup, motion, and stop');ax[2].legend()
    fig.savefig(A/'comparison.png',dpi=170);plt.close(fig)
    frame=90;mm=offset(frame);ref=np.load(OUT/f'reference/pose-{mm:03d}/mean.npy',mmap_mode='r')
    y=(5-33//11)*682;x=33%11*372;tile=ref[y:y+682,x:x+372];panels=[('Reference',tile)]
    for arm in ARMS:
        row=next(r for r in q if r['arm']==arm and r['seed']==SEEDS[0] and r['frame']==frame)
        panels.append((arm,rgb(Path(row['path']))[y:y+682,x:x+372]))
    errors=[np.sqrt(np.mean((im-tile)**2,axis=2)) for _,im in panels];limit=np.percentile(np.concatenate([e.ravel() for e in errors[1:]]),99)
    fig,axes=plt.subplots(2,4,figsize=(12,10),layout='constrained')
    for i,((label,im),err) in enumerate(zip(panels,errors)):
        axes[0,i].imshow((np.maximum(im,0)/(1+np.maximum(im,0)))**(1/2.2));axes[0,i].set_title(label);axes[0,i].axis('off')
        m=axes[1,i].imshow(err,vmin=0,vmax=limit,cmap='magma');axes[1,i].axis('off')
    fig.colorbar(m,ax=axes[1,:],label='RGB root mean square error, shared scale',shrink=.8)
    fig.suptitle('View 33, frame 90, first seed. Common display mapping; error below.')
    fig.savefig(A/'view33.png',dpi=140);plt.close(fig)
    table=''.join(f'<tr><td>{arm}</td><td>{r["MSE"]:.7f}</td><td>{r["RMSE"]:.6f}</td><td>{r["timeMs"]:.3f}</td><td>{r["p95Ms"]:.3f}</td></tr>' for arm,r in summary.items())
    statements=''.join(f'<p>TSSA-8 versus {arm}: <b>{c["relativePercent"]:+.2f}% MSE</b>, adjusted interval [{c["relativeCI95"][0]:+.2f}%, {c["relativeCI95"][1]:+.2f}%]; TSSA has lower error in {c["seedsLower"]}/16 trajectories.</p>' for arm,c in comparisons.items())
    html=f'''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Moving-camera TSSA-8 benchmark</title><style>body{{font:16px/1.6 system-ui;color:#203342;max-width:1200px;margin:36px auto;padding:0 22px}}img{{max-width:100%}}table{{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}}td,th{{padding:10px;border-bottom:1px solid #ccd7de;text-align:right}}td:first-child,th:first-child{{text-align:left}}</style>
<h1>One-tree TSSA-8 during horizontal camera motion</h1>{statements}
<table><tr><th>Method</th><th>Linear RGB MSE</th><th>RMSE</th><th>ms/frame</th><th>Motion p95 ms</th></tr>{table}</table>
<p>PT uses {match['spp']} spp, consuming {match['utilizationPercent']:.2f}% of the TSSA frame budget. TSSS is a one-tree algorithm control with its own measured cost. Quality is the mean of six moving-camera checkpoint errors within each trajectory, then the mean over 16 independent trajectories.</p><img src="comparison.png" alt="Error, timing, and transient curves">
<h2>Renderer and reuse</h2><p>Falcor 9, fully Lambertian Cornell, emission-only light, 4092×4092 quilt with 66 views and 18.409167 mm between views. One initial tree per pixel, Point filter, Hybrid shift, six bounces, RR, NEE and MIS. TSSA runs temporal reuse followed by spatial R10, spatial R10, then Pure EPI-8. TSSS replaces the final angular pass with spatial R10. Every S/A pass uses six neighbors. Temporal is additional to the three rounds.</p>
<p>Temporal uses FP32 RG32Float motion vectors for each view and the nearest previous pixel in the same view. The final post-angular/post-spatial reservoir is saved as history, capped at M=20. This is a reservoir-confidence cap, not 20 independent frames. Static scene geometry uses temporalUpdateForDynamicScene=false. Pure EPI selects six distinct other in-bounds views from a support of up to eight, using projected pixels with no spatial disk. Near projection boundaries the eligible support can be smaller. Spatial uses Falcor's disk sequence with radius 10. Round-dependent randomization is retained.</p>
<h2>Camera and time match</h2><p>150 poses represent a nominal five-second path at 30 Hz, not five seconds of offline computation. Frames 0–29 are stationary. Frames 30–119 translate camera position and target +1 mm per frame along world X, preserving orientation and array calibration. Frames 120–149 remain at +90 mm. Temporal history resets only between trajectories. Clean timing uses three rotated, warmed, capture-free trajectories per setting; the headline is the median of process mean times over moving frames 30–119. Each time includes pose/seed assignment, renderFrame and GPU fence. Quality capture and CPU scoring are excluded. PT sample count was selected by timing alone, with its integer successor checked before and after quality.</p>
<h2>Statistics, references, and emission</h2><p>Primary frames: {PRIMARY}. Each of 16 independent paired seeds contributes one average across these six checkpoints. Two paired t(15) comparisons use Bonferroni adjustment. Their intervals are difference intervals scaled by the observed control mean, not ratio confidence intervals. Transient curves are descriptive; frames are not counted as independent replications. Reference noise is retained in headline error. Independent reference halves give a sensitivity check, and estimated reference-noise MSE is at most {100*result['maxReferenceNoiseMSEFraction']:.3f}% of every method/checkpoint mean MSE.</p>
<p>Each camera pose has its own PT reference and emitter mask. The deterministic primary-light contribution is excluded from scores. On light pixels, captured radiance must be spatially constant and within the conservative FP32 summation bound gamma_(spp+3)×[85,60,20]. No transport tolerances were changed. Six primary captures for all seeds/methods and all checkpoints of the first seed are retained. Other transient captures were scored before removal; their hashes and per-image metrics remain.</p>
<img src="view33.png" alt="Matched view images and errors">
<h2>Validation and limitations</h2><p>Reduced-resolution strict transport checks, repeated-trajectory determinism, native motion/history diagnostics, effective settings, and frozen runtime hashes are verified. An initial benchmark-driver validation failed because a Python camera vector was retained by reference; the driver now copies its base pose. Those invalid captures were archived and excluded before any accepted timing/quality. This tests a static scene with a translating camera, not moving objects or an alternative history layout.</p>
<p><a href="summary.json">Summary and intervals</a> · <a href="scores.json">All checkpoint scores</a> · <a href="diagnostics.json">Motion and temporal diagnostics</a> · <a href="reference-gate.json">Reference adequacy</a> · <a href="../matching.json">Timing bracket</a> · <a href="../plan.json">Protocol</a> · <a href="../manifest.json">Provenance</a></p></html>'''
    (A/'report.html').write_text(html,encoding='utf-8');(A/Path(__file__).name).write_bytes(Path(__file__).read_bytes())
    return result

def main():
    p=argparse.ArgumentParser();p.add_argument('--phase',choices=['serve','score','report','all'],default='all');args=p.parse_args();A.mkdir(exist_ok=True)
    if args.phase=='serve':
        scorer=Scorer()
        for line in sys.stdin:
            try:print(json.dumps(dict(ok=True,score=scorer.score(json.loads(line)))),flush=True)
            except Exception as error:
                import traceback
                traceback.print_exc(file=sys.stderr);print(json.dumps(dict(ok=False,error=str(error))),flush=True);raise
        return
    if args.phase in ['score','all']:score_sources(final=True)
    if args.phase in ['report','all']:report()

if __name__=='__main__':main()
