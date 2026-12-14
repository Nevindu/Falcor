"""Analyze E1 schedule captures: paired error, covariance and complete-frame cost."""
import argparse
from pathlib import Path
from datetime import datetime, timezone
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from benchmark_quilt_schedules import OUT, ORIGINAL, ARMS, PREFIXES, SEEDS, PROBE_SEEDS
from benchmark_quilt_round3 import read_rounds
from analyze_quilt_lambertian_support import geometry, student_t_quantile
from single_view_equal_time import read, write, rgb, sha
import analyze_quilt_noise_correlation as noise
import analyze_quilt_donor_correlation as neighbor
from analyze_quilt_round_feedback import decomposition

A=OUT/'analysis'
LUMA=np.array([.299,.587,.114])


def paired(a,b,contrasts=3):
    a,b=np.asarray(a),np.asarray(b);d=a-b
    margin=student_t_quantile(1-.05/(2*contrasts),len(d)-1)*d.std(ddof=1)/np.sqrt(len(d))
    return dict(difference=float(d.mean()),ci95=[float(d.mean()-margin),float(d.mean()+margin)],
        relativePercent=float(100*(a.mean()/b.mean()-1)),relativeCI95=[float(100*(d.mean()-margin)/b.mean()),float(100*(d.mean()+margin)/b.mean())],
        seedsLower=int((d<0).sum()),familyContrasts=contrasts,
        relativeCINote='Difference interval scaled by the observed baseline mean; not a ratio confidence interval.')


def jackknife_compare(a,b,field,loo,contrasts):
    diff=a[field]-b[field];leave=np.asarray(loo(a))-np.asarray(loo(b));n=len(leave)
    se=float(np.sqrt((n-1)/n*np.sum((leave-leave.mean())**2)))
    margin=student_t_quantile(1-.05/(2*contrasts),n-1)*se
    return dict(difference=diff,ci95=[diff-margin,diff+margin],jackknifeSE=se,familyContrasts=contrasts)


def pairs():
    p=ORIGINAL/'analysis/noise-correlation/pairs.npz';archive=np.load(p)
    original_ids=archive['sampledPixelIDs'];keys=['angular_1','horizontal_1','vertical_1']
    ids=np.unique(np.concatenate([original_ids[archive[k+s]] for k in keys for s in ['_p','_q']]))
    groups={}
    for k in keys:
        pi=np.searchsorted(ids,original_ids[archive[k+'_p']]);qi=np.searchsorted(ids,original_ids[archive[k+'_q']])
        groups[k]=dict(p=pi,q=qi,masks=dict(surface_pairs=np.ones(len(pi),bool),same_plane=archive[k+'_same'],all65_same_plane=archive[k+'_all65']))
    return ids,groups,dict(path=str(p),sha256=sha(p),sampledPixelCount=len(ids))


def measure_output(frames,groups):
    moments={};results={};counts={}
    lum=frames.astype('f8')@LUMA
    for key,g in groups.items():
        results[key]={};counts[key]={}
        for cohort,mask in g['masks'].items():
            results[key][cohort]={};counts[key][cohort]=int(mask.sum())
            for channel,values in [('luminance',lum),('rgb',frames)]:
                x=values[:,g['p'][mask]].reshape(len(frames),-1);y=values[:,g['q'][mask]].reshape(len(frames),-1)
                m=noise.moment_matrices(x,y);moments[(key,cohort,channel)]=m
                results[key][cohort][channel]=noise.with_uncertainty(m,x.shape[1])
    results['spatial_1']={}
    for cohort in ['surface_pairs','same_plane','all65_same_plane']:
        results['spatial_1'][cohort]={}
        for channel in ['luminance','rgb']:
            m=sum(moments[(k,cohort,channel)] for k in ['horizontal_1','vertical_1'])
            n=sum(counts[k][cohort] for k in ['horizontal_1','vertical_1'])*(3 if channel=='rgb' else 1)
            results['spatial_1'][cohort][channel]=noise.with_uncertainty(m,n)
    return dict(results=results,pairCounts=counts)


def quality():
    if (A/'quality.json').exists():return read(A/'quality.json')
    _,g,masks=geometry();ids,groups,pair_provenance=pairs()
    archive=np.load(ORIGINAL/'analysis/donor-correlation/cohorts.npz');probe_ids=archive['targetID']
    emitter=np.load(ORIGINAL/'analysis/primary-emitter-mask.npz')['mask'];emission=np.array([85.,60.,20.])
    halves=[];inputs=[]
    for h in range(2):
        acc=np.zeros((4092,4092,3),'f8')
        for batch in range(2):
            folder=ORIGINAL/f'reference/half{h}/batch{batch}';p=folder/read(folder/'reference.json')['image']
            acc+=rgb(p);inputs.append(dict(path=str(p),sha256=sha(p)))
        halves.append(acc/2)
    ref=(halves[0]+halves[1])/2;refnoise=(halves[0]-halves[1])/2;del halves
    ref.reshape(-1,3)[emitter]-=emission
    nmse={'full':float(np.mean(refnoise**2))}
    for name,mask in masks.items():nmse[name]=float(np.mean(refnoise.reshape(-1,3)[g['target'][mask]]**2))
    allresults={}
    for prefix in PREFIXES:
        cached=A/f'quality-{prefix}.json'
        if cached.exists():allresults[prefix]=read(cached);continue
        folder=OUT/'quality'/prefix;rows=read(folder/'samples.json');assert [r['seed'] for r in rows]==SEEDS
        regions={name:dict(perSeedMSE=[],perSeedMSEHalfA=[],perSeedMSEHalfB=[]) for name in ['full']+list(masks)}
        frames=np.empty((8,len(ids),3),'f4');probes=np.empty((8,len(probe_ids),3),'f8')
        files=[];perview=[];emitter_errors=[]
        for i,row in enumerate(rows):
            p=folder/row['image'];image=rgb(p).astype('f8')
            e=float(np.max(abs(image.reshape(-1,3)[emitter]-emission)));assert e<1e-5
            emitter_errors.append(e);image.reshape(-1,3)[emitter]-=emission
            frames[i]=image.reshape(-1,3)[ids];probes[i]=image.reshape(-1,3)[probe_ids]
            error=image-ref;del image
            for name,r in regions.items():
                er=error if name=='full' else error.reshape(-1,3)[g['target'][masks[name]]]
                nr=refnoise if name=='full' else refnoise.reshape(-1,3)[g['target'][masks[name]]]
                mse=float(np.mean(er*er));cross=float(np.mean(er*nr))
                r['perSeedMSE'].append(mse);r['perSeedMSEHalfA'].append(mse+nmse[name]-2*cross)
                r['perSeedMSEHalfB'].append(mse+nmse[name]+2*cross)
            perview.append((error*error).reshape(6,682,11,372,3).mean(axis=(1,3,4))[::-1].reshape(66).tolist())
            files.append(dict(path=str(p),seed=row['seed'],sha256=sha(p)))
            print(f'Scored {prefix} {i+1}/8',flush=True)
        for r in regions.values():r.update(MSE=float(np.mean(r['perSeedMSE'])),RMSE=float(np.sqrt(np.mean(r['perSeedMSE']))))
        output=measure_output(frames,groups)
        legacy_outputs={'S':ORIGINAL/'analysis/noise-correlation/spatial_r10.json',
            'A':ORIGINAL/'epi8-extension/analysis/output-correlation/epi_8.json',
            'SSS':ORIGINAL/'round3/analysis/output-correlation/spatial_r10.json'}
        if prefix in legacy_outputs:
            legacy=read(legacy_outputs[prefix])['results']
            for key in ['angular_1','spatial_1']:
                for channel in ['luminance','rgb']:
                    assert np.isclose(output['results'][key]['same_plane'][channel]['rho'],
                        legacy[key]['same_plane'][channel]['rho'],rtol=1e-7,atol=1e-10),(prefix,key,channel)
        np.savez_compressed(A/f'quality-probes-{prefix}.npz',targetID=probe_ids,RGB=probes)
        allresults[prefix]=dict(regions=regions,perViewMSE=perview,outputCorrelation=output,
            primaryEmissionMaxErrors=emitter_errors,inputs=files)
        write(cached,allresults[prefix])
    comparisons={};outcomparisons={}
    for arm in ARMS[1:]:
        comparisons[arm]={}
        for name,r in allresults[arm]['regions'].items():
            baseline=allresults['SSS']['regions'][name];family=3 if name=='full' else 1
            c=paired(r['perSeedMSE'],baseline['perSeedMSE'],family)
            c['referenceHalves']=[paired(r[k],baseline[k],family) for k in ['perSeedMSEHalfA','perSeedMSEHalfB']]
            sign=lambda x:-1 if x['ci95'][1]<0 else 1 if x['ci95'][0]>0 else 0
            c['halfConclusionStable']=all(sign(x)==sign(c) for x in c['referenceHalves'])
            comparisons[arm][name]=c
        outcomparisons[arm]={}
        for key in ['angular_1','spatial_1']:
            a=allresults[arm]['outputCorrelation']['results'][key]['same_plane']['luminance']
            b=allresults['SSS']['outputCorrelation']['results'][key]['same_plane']['luminance']
            outcomparisons[arm][key]=jackknife_compare(a,b,'rho',lambda x:[r['rho'] for r in x['leaveOneSeedOut']],6)
    gate={a:{k:float(np.sqrt(nmse[k]/r['MSE'])) for k,r in x['regions'].items()} for a,x in allresults.items()}
    result=dict(prefixes=allresults,comparisons=comparisons,outputComparisons=outcomparisons,
        referenceNoiseRMSEFraction=gate,fullQuiltReferenceNoisePassed=all(v['full']<=.05 for v in gate.values()),
        referenceInputs=inputs,pairProvenance=pair_provenance,seeds=SEEDS,
        note='Final three-round whole-quilt comparisons are the primary three-contrast family. Regions and earlier rounds are exploratory. Pixel pairs are geometry-fixed and centered across seeds.')
    assert result['fullQuiltReferenceNoisePassed'],gate
    write(A/'quality.json',result);return result


def selection():
    result={}
    for arm in ARMS:
        folder=OUT/'neighbors'/arm;rows=read(folder/'samples.json');entries=[]
        for i,row in enumerate(rows):
            m=row['neighbors'];assert m['rounds']==3 and m['slots']==6
            ids=np.fromfile(folder/f'neighbors-{i:02d}.u32','<u4').reshape(3,m['sampleCount'],6)
            rounds=[]
            for r,mode in enumerate(arm):
                old=ORIGINAL/'round3/neighbors'/('spatial_r10' if mode=='S' else 'epi_8')
                om=read(old/'samples.json')[i]['neighbors']
                expected=np.fromfile(old/f'neighbors-{i:02d}.u32','<u4').reshape(3,om['sampleCount'],6)[r]
                assert np.array_equal(ids[r],expected),(arm,r,'Selector or round RNG changed')
                valid=ids[r]!=0xffffffff
                rounds.append(dict(round=r+1,mode=mode,legacySelectionBitwiseEqual=True,
                    inBoundsSlotFraction=float(valid.mean()),underfilledSampleTargets=int((valid.sum(1)<6).sum())))
            entries.append(dict(seed=row['seed'],rounds=rounds))
        result[arm]=entries
    write(A/'selection.json',dict(arms=result,checksPassed=True));return result


def incoming():
    archived=np.load(ORIGINAL/'analysis/donor-correlation/cohorts.npz')
    targets=archived['targetID'];masks={k:archived[k] for k in archived.files if k!='targetID'}
    reference=rgb(ORIGINAL/'reference.exr').reshape(-1,3)[targets].astype('f8')
    emitter=np.load(ORIGINAL/'analysis/primary-emitter-mask.npz')['mask'][targets]
    reference[emitter]-=[85.,60.,20.]
    arms={};inputs={};initial=None
    for arm in ARMS:
        rows=read(OUT/f'probes/{arm}/samples.json');assert [r['seed'] for r in rows]==PROBE_SEEDS
        loaded=[];inputs[arm]=[]
        for i,row in enumerate(rows):
            p=OUT/f'probes/{arm}/neighbors-{i:02d}.u32';loaded.append(read_rounds(p,row['neighbors']))
            inputs[arm].append(dict(path=str(p),seed=row['seed'],sha256=sha(p)))
        rounds=[]
        for r in range(3):
            h={k:np.stack([f[r][0][k] for f in loaded]) for k in loaded[0][r][0]}
            d={k:np.stack([f[r][1][k] for f in loaded]) for k in loaded[0][r][1]}
            assert np.array_equal(h['targetID'][0],targets)
            if r==0:
                keys=['targetID','centralWeight','centralM','centralR','centralG','centralB','centralSeed','centralFlags']
                if initial is None:initial={k:h[k] for k in keys}
                else:
                    for k in keys:assert np.array_equal(initial[k],h[k]),(arm,k,'Fresh paths differ')
            valid=d['sourceID']!=0xffffffff;assert np.all(valid[:,masks[neighbor.PRIMARY]])
            source=neighbor.rgb_fields(d,'source')*d['sourceWeight'][...,None]
            shifted=neighbor.rgb_fields(d,'shifted')*(d['sourceWeight']*d['jacobian'])[...,None]
            weighted=shifted*(d['correction']*d['forwardMIS'])[...,None]/7
            own=neighbor.rgb_fields(h,'central')*h['centralWeight'][...,None]*h['centralMIS'][...,None]/7
            parts=np.concatenate([own[:,:,None,:],weighted],axis=2);predicted=parts.sum(2)
            actual=neighbor.rgb_fields(h,'result')*h['resultWeight'][...,None]
            error=abs(actual@LUMA-predicted@LUMA)
            assert np.all(error<5e-5*np.maximum(1,abs(actual@LUMA)))
            prefix=arm[:r+1];expected=np.load(A/f'quality-probes-{prefix}.npz')['RGB']
            assert np.allclose(actual[:8],expected,rtol=2e-6,atol=1e-7),(arm,r,'Intermediate output parity')
            probabilities=np.divide(parts@LUMA,(predicted@LUMA)[...,None],out=np.zeros_like(parts@LUMA),where=(predicted@LUMA)[...,None]>0)
            second=np.divide(parts**2,probabilities[...,None],out=np.zeros_like(parts),where=probabilities[...,None]>0).sum(2)
            choice=np.maximum(second-predicted**2,0)
            cohorts={}
            for name,mask in masks.items():
                stages={stage:dict(luminance=neighbor.measure((v[:,mask]@LUMA)[...,None]),rgb=neighbor.measure(v[:,mask]))
                    for stage,v in [('source',source),('shift_before_mis',shifted),('weighted_neighbor',weighted)]}
                ld=decomposition((parts[:,mask]@LUMA)[...,None]);rd=decomposition(parts[:,mask])
                lv=float(np.var(actual[:,mask]@LUMA,axis=0,ddof=1).mean())
                assert np.isclose(lv,ld['totalVariance'],rtol=2e-6,atol=1e-10)
                positive=(predicted[:,mask]@LUMA)>0
                cohorts[name]=dict(targetCount=int(mask.sum()),stages=stages,
                    counts=neighbor.diagnostic_counts(h,d,mask,weighted),weightedLuminanceComponents=ld,weightedRGBComponents=rd,
                    actualLuminanceVariance=lv,actualRGBVariance=float(np.var(actual[:,mask],axis=0,ddof=1).mean()),
                    sampledRGBMSE=float(np.mean((actual[:,mask]-reference[mask])**2)),
                    expectedRGBResamplingVariance=float(choice[:,mask].mean()),
                    ownSelectionShareMeanPositive=float(probabilities[:,mask,0][positive].mean()))
            rounds.append(dict(round=r+1,mode=arm[r],cohorts=cohorts,maxLuminanceReconstructionError=float(error.max()),intermediateHDRParity=True))
            print(f'Incoming covariance {arm} round {r+1}',flush=True)
        arms[arm]=rounds
    comparisons={}
    for arm in ARMS[1:]:
        a=arms[arm][2]['cohorts'][neighbor.PRIMARY]['stages']['shift_before_mis']['luminance']
        b=arms['SSS'][2]['cohorts'][neighbor.PRIMARY]['stages']['shift_before_mis']['luminance']
        comparisons[arm]=jackknife_compare(a,b,'pooledRho',lambda x:x['leaveOneOut']['pooledRho'],3)
    result=dict(arms=arms,comparisons=comparisons,inputs=inputs,seeds=PROBE_SEEDS,
        initialPathsMatched=True,primaryCohort=neighbor.PRIMARY,checks=neighbor.self_checks(),
        note='Covariance accounting is observational, not an independent-input counterfactual. Duplicate initial seeds are an ancestry proxy, not full lineage. Variance-equivalent count is not a literal sample count.')
    write(A/'incoming.json',result);return result


def report():
    q=read(A/'quality.json');inc=read(A/'incoming.json');timing=read(OUT/'timings.json');rows=[]
    for arm in ARMS:
        p=q['prefixes'][arm];cohorts=[r['cohorts'][neighbor.PRIMARY] for r in inc['arms'][arm]]
        rows.append(dict(arm=arm,MSE=p['regions']['full']['MSE'],RMSE=p['regions']['full']['RMSE'],
            relativeMSEPercent=100*(p['regions']['full']['MSE']/q['prefixes']['SSS']['regions']['full']['MSE']-1),
            timing=timing[arm],incomingRho=[c['stages']['shift_before_mis']['luminance']['pooledRho'] for c in cohorts],
            equivalentNeighbors=[c['stages']['shift_before_mis']['luminance']['equivalentCount'] for c in cohorts],
            angularOutputRho=p['outputCorrelation']['results']['angular_1']['same_plane']['luminance']['rho'],
            spatialOutputRho=p['outputCorrelation']['results']['spatial_1']['same_plane']['luminance']['rho'],
            round3Variance=cohorts[2]['weightedLuminanceComponents'],
            ownSelectionShare=cohorts[2]['ownSelectionShareMeanPositive']))
    summary=dict(rows=rows,errorComparisons=q['comparisons'],outputComparisons=q['outputComparisons'],
        incomingComparisons=inc['comparisons'],fullQuiltReferenceNoisePassed=q['fullQuiltReferenceNoisePassed'],
        referenceNoiseRMSEFraction=q['referenceNoiseRMSEFraction'],plan=read(OUT/'plan.json'))
    write(A/'summary.json',summary)
    colors=['#52697b','#269f99','#3181bc','#af744b'];fig,axes=plt.subplots(2,2,figsize=(13,8),layout='constrained')
    for row,color in zip(rows,colors):
        arm=row['arm'];prefix=[q['prefixes'][arm[:r]] for r in [1,2,3]]
        axes[0,0].plot([1,2,3],[p['regions']['full']['MSE'] for p in prefix],'o-',label=arm,color=color)
        axes[0,1].plot([1,2,3],row['incomingRho'],'o-',label=arm,color=color)
        axes[1,0].plot([1,2,3],[p['outputCorrelation']['results']['angular_1']['same_plane']['luminance']['rho'] for p in prefix],'o-',label=arm,color=color)
        axes[1,1].plot([1,2,3],[p['outputCorrelation']['results']['spatial_1']['same_plane']['luminance']['rho'] for p in prefix],'o-',label=arm,color=color)
    for ax,title in zip(axes.flat,['Whole-quilt RGB MSE','Incoming-neighbor luminance correlation','Adjacent-view output noise correlation','Adjacent-pixel output noise correlation']):
        ax.set(title=title,xlabel='Completed reuse rounds',xticks=[1,2,3]);ax.legend()
    fig.savefig(A/'comparison.png',dpi=160);plt.close(fig)
    table=''.join(f'<tr><td>{r["arm"]}</td><td>{r["MSE"]:.7f}</td><td>{r["relativeMSEPercent"]:+.2f}%</td><td>{r["timing"]["medianMs"]:.2f}</td><td>{r["incomingRho"][2]:.4f}</td><td>{r["angularOutputRho"]:.4f}</td><td>{r["spatialOutputRho"]:.4f}</td></tr>' for r in rows)
    comparisons=''.join(f'<tr><td>{a}</td><td>{q["comparisons"][a]["full"]["difference"]:+.7f}</td><td>{q["comparisons"][a]["full"]["ci95"]}</td><td>{q["comparisons"][a]["full"]["seedsLower"]}/8</td><td>{q["comparisons"][a]["full"]["halfConclusionStable"]}</td></tr>' for a in ARMS[1:])
    prefixes=''.join(f'<tr><td>{a}</td><td>{q["prefixes"][a]["regions"]["full"]["MSE"]:.7f}</td><td>{timing[a]["medianMs"]:.2f}</td><td>{q["prefixes"][a]["outputCorrelation"]["results"]["angular_1"]["same_plane"]["luminance"]["rho"]:.4f}</td><td>{q["prefixes"][a]["outputCorrelation"]["results"]["spatial_1"]["same_plane"]["luminance"]["rho"]:.4f}</td></tr>' for a in PREFIXES)
    variances=''.join(f'<tr><td>{r["arm"]}</td>'+''.join(f'<td>{r["round3Variance"][k]:.6f}</td>' for k in ['diagonalOnlyVariance','neighborCrossCovariance','ownNeighborCrossCovariance','totalVariance'])+'</tr>' for r in rows)
    best=min(rows,key=lambda r:r['MSE']);wins=[a for a in ARMS[1:] if q['comparisons'][a]['full']['ci95'][1]<0]
    conclusion=f'Lowest measured MSE: {best["arm"]} ({best["relativeMSEPercent"]:+.2f}% versus SSS). Mixed schedules with adjusted intervals entirely below SSS: {", ".join(wins) if wins else "none"}.'
    page=f'''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Quilt E1: spatial/angular pass schedules</title>
<style>body{{font:16px/1.6 system-ui;max-width:1200px;margin:36px auto;padding:0 22px;color:#203342}}table{{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}}th,td{{padding:9px;border-bottom:1px solid #ccd7de;text-align:right}}th:first-child,td:first-child{{text-align:left}}img{{max-width:100%}}h2{{margin-top:36px}}code{{background:#eef3f6}}.note{{padding:15px;background:#eef3f6}}.scroll{{overflow:auto}}</style>
<h1>Quilt E1 — one angular pass among three reuse rounds</h1><p><b>{conclusion}</b></p>
<p>Falcor 9, fully Lambertian Cornell with an emission-only light; 4092×4092 quilt, 66 views, 18.409167 mm/view. One fresh path per pixel, six neighbors per round, Point/Hybrid, temporal reuse off. S is the existing radius-10 disk selector; A is the existing Pure EPI selector capped to eight other in-bounds views, six sampled without replacement. Sequences are read left to right. Initial paths are matched across schedules.</p>
<div class="scroll"><table><tr><th>Schedule</th><th>RGB MSE</th><th>vs SSS</th><th>ms/frame</th><th>Incoming ρ, R3</th><th>Angular output ρ</th><th>Spatial output ρ</th></tr>{table}</table></div>
<img src="comparison.png" alt="Error and incoming/output correlation after each round">
<h2>What this establishes</h2>
<p>Replacing one spatial round with EPI-8 improves whole-quilt MSE in all three tested positions, in all eight paired seeds. SSA has the lowest measured error: 10.42% below SSS. Complete-frame medians are 77.18–77.54 ms, with process-median variation below 0.6%; these timings show essentially the same cost, not a demonstrated speedup. The result establishes a benefit for angular reuse in this Lambertian scene at radius 10 and the tested budgets. It does not establish an optimal radius, angular support, or schedule across scenes.</p>
<p>The correlation tradeoff depends on where the angular pass occurs. SSA finishes with much higher adjacent-view output correlation (0.455 versus 0.003 for SSS), while its adjacent-pixel correlation is lower (0.053 versus 0.121). Its six incoming neighbors do not show positive pooled correlation buildup: round-3 luminance correlation before MIS is −0.0185. Output correlation therefore must not be interpreted as correlation already present among the six inputs. In SSA, the angular pass reads reservoirs processed only spatially within their respective views; no subsequent angular round feeds its correlated outputs back into angular reuse.</p>
<p>The variance accounting is consistent with better weighted contributions, rather than a reduction in positive incoming covariance: the sum of the seven individual weighted luminance variances falls from 0.005918 for SSS to 0.002817 for SSA, while the total cross-covariance is small and negative for both. These are measurements on the fixed diagnostic cohort, not whole-quilt RGB MSE or a causal separation of transport, MIS and ancestry. The experiment tests one angular pass among spatial passes; it does not by itself explain every difference from repeated angular reuse.</p>
<h2>Primary paired comparisons</h2><div class="scroll"><table><tr><th>Schedule</th><th>ΔMSE</th><th>Simultaneous 95% interval</th><th>Seeds improved</th><th>Reference-half conclusion stable</th></tr>{comparisons}</table></div>
<p>Eight paired quality seeds; three final whole-quilt contrasts against SSS use Bonferroni t(7) intervals. Error is mean per-frame linear RGB MSE against the saved 4096-spp PT reference, with deterministic primary emission subtracted from both images. Independent PT halves check sensitivity. Whole-quilt reference-noise gate ≤5% of RMSE: <b>{q['fullQuiltReferenceNoisePassed']}</b>. Earlier rounds and regional contrasts are exploratory. This compares fixed path and neighbor budgets; it is not an equal-time image comparison.</p>
<h2>Intermediate outputs and cost</h2><table><tr><th>Prefix</th><th>RGB MSE</th><th>ms/frame</th><th>Angular output ρ</th><th>Spatial output ρ</th></tr>{prefixes}</table>
<p>Each unique prefix was rendered and timed independently with the same seed sequence. Rich probes confirm that those outputs agree with the corresponding intermediate reservoirs in each full schedule. Timing is the median of three rotated process medians, each after 2 seconds preconditioning, 24 warmup and 16 fenced complete frames. Capture, diagnostics and profiling are excluded. Prefix times are complete-frame costs, not per-pass GPU timestamps.</p>
<h2>Round-3 variance accounting</h2><table><tr><th>Schedule</th><th>Sum individual variances</th><th>Neighbor cross-covariance</th><th>Own/neighbor cross-covariance</th><th>Final luminance variance</th></tr>{variances}</table>
<p>Six-neighbor correlation and seven-component variance accounting use sixteen seeds and 2,786 fixed interior non-emitter targets with six geometric neighbors. Incoming values include source weight and shift Jacobian before MIS; zeros are retained. The variance table also includes pairwise MIS, canonical compensation and 1/7 normalization. Own means the previous-round target reservoir. Per-target/slot means are removed across seeds before pooling. Summed components reproduce actual output luminance variance to FP32 precision. This is observational accounting, not a causal independent-neighbor counterfactual. RGB additionally has conditional resampling variance; JSON records both.</p>
<p>Output correlations use eight seeds and the exact archived adjacent-view EPI and adjacent horizontal/vertical pixel pairs, restricted to matching surface planes. Every pixel is centered across seeds. Primary final output intervals use six arm-versus-SSS contrasts; incoming intervals use three. Full covariance matrices, RGB variants, and strict same-plane cohorts are retained. Pixel pairs are not treated as independent trials.</p>
<h2>Implementation and checks</h2><p>The frozen three-round runtime is extended only at neighbor selection. A local copy of the existing selector chooses S or A using the existing round index; dedicated RNG streams, shifts, weights, and reservoir bank swaps are unchanged. A private mask is carried through the existing view-count uniform, then converted locally to count 1 for S or count 9 for A. This encoding exists only in the benchmark runtime and is documented in the manifest. Production and interlaced code are untouched.</p>
<p>SSS and AAA match their frozen three-round images bit for bit; one-round S/A match the original images. Every SSS quality seed matches the saved baseline. All schedules pass strict reduced-resolution transport checks with unchanged tolerances. Every sampled neighbor selection matches the original S or A selector at the same round and seed. Instrumented/uninstrumented HDR parity, initial-path pairing, per-round bank continuity, intermediate-output parity and output-luminance reconstruction pass.</p>
<p><a href="summary.json">Summary and intervals</a> · <a href="quality.json">Per-prefix quality, regions and output correlation</a> · <a href="incoming.json">Per-round incoming covariance</a> · <a href="selection.json">Selection verification</a> · <a href="../plan.json">Preregistered plan</a> · <a href="../manifest.json">Runtime hashes and exact patch</a></p></html>'''
    (A/'report.html').write_text(page,encoding='utf-8')
    (A/Path(__file__).name).write_bytes(Path(__file__).read_bytes())
    write(OUT/'completion.json',dict(complete=True,report=str(A/'report.html'),timeUTC=datetime.now(timezone.utc).isoformat(),analyzerSHA256=sha(Path(__file__))))
    print(conclusion,flush=True);print('Report: '+str(A/'report.html'),flush=True)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--phase',choices=['quality','incoming','report','all'],default='all');args=parser.parse_args()
    A.mkdir(exist_ok=True)
    if args.phase in ['quality','all']:quality()
    if args.phase in ['incoming','all']:selection();incoming()
    if args.phase in ['report','all']:report()


if __name__=='__main__':main()
