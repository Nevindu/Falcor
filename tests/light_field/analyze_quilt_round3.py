"""Error, per-round incoming-neighbor covariance and output covariance."""
import argparse
from datetime import datetime, timezone
from pathlib import Path
import math
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from benchmark_quilt_round3 import OUT, DEST, ARMS, ROUNDS, SEEDS, PROBE_SEEDS, read_rounds
from analyze_quilt_lambertian_support import geometry, student_t_quantile
from single_view_equal_time import read, write, rgb, sha
import analyze_quilt_noise_correlation as noise
import analyze_quilt_donor_correlation as neighbors

A=DEST/'analysis'
LUMA=np.array([.299,.587,.114])
LABELS={a:'Spatial-only' if a=='spatial_r10' else a.upper().replace('_','-') for a in ARMS}


def paired(a,b,contrasts=4):
    a,b=np.asarray(a),np.asarray(b);d=a-b
    margin=student_t_quantile(1-.05/(2*contrasts),len(d)-1)*d.std(ddof=1)/np.sqrt(len(d))
    return dict(difference=float(d.mean()),ci95=[float(d.mean()-margin),float(d.mean()+margin)],
        relativePercent=float(100*(a.mean()/b.mean()-1)),seedsLower=int((d<0).sum()),familyContrasts=contrasts)


def quality():
    if (A/'quality.json').exists():return read(A/'quality.json')
    module,g,masks=geometry();halves=[];inputs=[]
    for half in range(2):
        acc=np.zeros((4092,4092,3),'f8')
        for batch in range(2):
            folder=OUT/f'reference/half{half}/batch{batch}'
            path=folder/read(folder/'reference.json')['image'];acc+=rgb(path)
            inputs.append(dict(path=str(path),sha256=sha(path)))
        halves.append(acc/2)
    reference=(halves[0]+halves[1])/2;refnoise=(halves[0]-halves[1])/2;del halves
    emitter=np.load(OUT/'analysis/primary-emitter-mask.npz')['mask'];emission=np.array([85.,60.,20.])
    assert np.max(abs(reference.reshape(-1,3)[emitter]-emission))<1e-5
    reference.reshape(-1,3)[emitter]-=emission
    nmse={'full':float(np.mean(refnoise**2))}
    for name,mask in masks.items():nmse[name]=float(np.mean(refnoise.reshape(-1,3)[g['target'][mask]]**2))
    arms={}
    for arm in ARMS:
        folder=DEST/'quality'/arm;rows=read(folder/'samples.json');assert [r['seed'] for r in rows]==SEEDS
        regions={name:dict(perSeedMSE=[],perSeedMSEHalfA=[],perSeedMSEHalfB=[]) for name in ['full']+list(masks)}
        perview=[];emitter_errors=[]
        for row in rows:
            path=folder/row['image'];image=rgb(path).astype('f8')
            err=float(np.max(abs(image.reshape(-1,3)[emitter]-emission)));assert err<1e-5
            emitter_errors.append(err);image.reshape(-1,3)[emitter]-=emission
            error=image-reference;del image
            for name,r in regions.items():
                er=error if name=='full' else error.reshape(-1,3)[g['target'][masks[name]]]
                nr=refnoise if name=='full' else refnoise.reshape(-1,3)[g['target'][masks[name]]]
                mse=float(np.mean(er*er));cross=float(np.mean(er*nr))
                r['perSeedMSE'].append(mse);r['perSeedMSEHalfA'].append(mse+nmse[name]-2*cross)
                r['perSeedMSEHalfB'].append(mse+nmse[name]+2*cross)
            perview.append((error*error).reshape(6,682,11,372,3).mean(axis=(1,3,4))[::-1].reshape(66).tolist())
            inputs.append(dict(path=str(path),seed=row['seed'],sha256=sha(path)))
            print('Scored '+arm+' seed '+str(row['seed']),flush=True)
        for r in regions.values():r.update(MSE=float(np.mean(r['perSeedMSE'])),RMSE=float(np.sqrt(np.mean(r['perSeedMSE']))))
        arms[arm]=dict(regions=regions,perViewMSE=perview,primaryEmissionMaxErrors=emitter_errors)
    comparisons={}
    for arm in ARMS[1:]:
        comparisons[arm]={}
        for name,r in arms[arm]['regions'].items():
            baseline=arms['spatial_r10']['regions'][name]
            c=paired(r['perSeedMSE'],baseline['perSeedMSE'],4 if name=='full' else 1)
            c['referenceHalves']=[paired(r[k],baseline[k],4 if name=='full' else 1) for k in ['perSeedMSEHalfA','perSeedMSEHalfB']]
            def sign(x):return -1 if x['ci95'][1]<0 else 1 if x['ci95'][0]>0 else 0
            c['halfConclusionStable']=all(sign(x)==sign(c) for x in c['referenceHalves'])
            comparisons[arm][name]=c
    gate={a:{name:float(np.sqrt(nmse[name]/r['MSE'])) for name,r in arms[a]['regions'].items()} for a in ARMS}
    result=dict(arms=arms,comparisons=comparisons,seeds=SEEDS,inputs=inputs,referenceSPP=4096,
        referenceNoiseRMSEFraction=gate,referenceNoisePassed=all(v<=.05 for r in gate.values() for v in r.values()))
    write(A/'quality.json',result);return result


def output_correlation():
    destination=A/'output-correlation';destination.mkdir(exist_ok=True)
    original=OUT/'analysis/noise-correlation';metadata=read(original/'pair-metadata.json')
    archive=np.load(original/'pairs.npz');ids=archive['sampledPixelIDs'];groups=[]
    for key in metadata:
        if key=='spatial_1':continue
        pi=archive[key+'_p'];qi=archive[key+'_q']
        groups.append(dict(key=key,pi=pi,qi=qi,masks=dict(surface_pairs=np.ones(len(pi),bool),
            same_plane=archive[key+'_same'],all65_same_plane=archive[key+'_all65'])))
    noise.OUT=DEST;noise.DEST=destination
    result={a:read(destination/f'{a}.json') if (destination/f'{a}.json').exists()
        else noise.measure_arm(a,groups,ids,metadata,SEEDS) for a in ARMS}
    comparisons={a:{key:noise.comparison(result[a]['results'][key]['same_plane']['luminance'],
        result['spatial_r10']['results'][key]['same_plane']['luminance'],True) for key in ['angular_1','spatial_1']} for a in ARMS[1:]}
    write(destination/'summary.json',dict(comparisons=comparisons,pairArchive=str(original/'pairs.npz'),
        pairSHA256=sha(original/'pairs.npz'),analyzerSHA256=sha(Path(noise.__file__))))
    return result


def selection():
    module,g,_=geometry();result={}
    for arm in ARMS:
        folder=DEST/'neighbors'/arm;rows=read(folder/'samples.json');entries=[]
        for i,row in enumerate(rows):
            meta=row['neighbors'];assert meta['rounds']==ROUNDS and meta['slots']==6
            ids=np.fromfile(folder/f'neighbors-{i:02d}.u32','<u4').reshape(ROUNDS,meta['sampleCount'],6)
            assert len(g['target'])==meta['sampleCount'];rounds=[]
            old_folder=OUT/('epi8-extension/neighbors/epi_8' if arm=='epi_8' else 'neighbors/'+arm)
            old_meta=read(old_folder/'samples.json')[i]['neighbors']
            old_ids=np.fromfile(old_folder/f'neighbors-{i:02d}.u32','<u4').reshape(old_meta['sampleCount'],6)
            assert np.array_equal(ids[0],old_ids),(arm,'First round selection changed')
            for r in range(ROUNDS):
                v=ids[r]!=0xffffffff;safe=np.where(v,ids[r],0).astype('i8');x,y,view=module.coords(safe)
                if arm=='spatial_r10':
                    assert np.all((view==g['view'][:,None])[v])
                    assert np.all(((x-g['x'][:,None])**2+(y-g['y'][:,None])**2)[v]<=100)
                else:
                    support=int(arm.split('_')[1]);width=np.minimum(g['end']-g['first'],support+1)
                    first=np.clip(np.maximum(g['view']-width//2,0),g['first'],g['end']-width)
                    assert np.array_equal(v.sum(axis=1),np.minimum(6,width-1))
                    assert np.all(((view>=first[:,None])&(view<first[:,None]+width[:,None])&(view!=g['view'][:,None]))[v])
                    assert np.all((y==g['y'][:,None])[v])
                    expected=np.floor(g['x'].astype('f4')[:,None]+g['shear'][:,None]*(view-g['view'][:,None]).astype('f4')+np.float32(.5)).astype('i8')
                    assert np.all((x==expected)[v])
                    for s in range(1,6):assert not np.any(v[:,s]&np.any(ids[r,:,s,None]==ids[r,:,:s],axis=1))
                rounds.append(dict(round=r+1,inBoundsFraction=float(v.mean()),underfilledTargets=int((v.sum(1)<6).sum())))
            overlaps=[]
            for r in range(1,ROUNDS):
                current=ids[r];previous=ids[r-1];v=current!=0xffffffff
                # Count current slots whose neighbor appeared in the preceding round.
                repeated=v&np.any((current[:,:,None]==previous[:,None,:])&(previous[:,None,:]!=0xffffffff),axis=2)
                full=(v.sum(1)==6)&((previous!=0xffffffff).sum(1)==6)
                overlaps.append(dict(round=r+1,meanRepeatedSlotsFullSix=float(repeated[full].sum(1).mean()),
                    fractionRepeatedSlots=float(repeated.sum()/v.sum()),fullSixTargets=int(full.sum()),
                    theoreticalMeanIndependentRounds=None if arm=='spatial_r10' else float(np.mean(36/(width[full]-1)))))
            entries.append(dict(seed=row['seed'],rounds=rounds,overlap=overlaps,
                fullFrameUnavailableSlots=row['statistics']['neighborOutOfBounds']))
        result[arm]=entries
    write(A/'neighbor-selection.json',dict(checksPassed=True,arms=result));return result


def incoming():
    destination=A/'incoming-correlation';destination.mkdir(exist_ok=True)
    inputs={};raw={}
    for arm in ARMS:
        folder=DEST/'probes'/arm;rows=read(folder/'samples.json');assert [r['seed'] for r in rows]==PROBE_SEEDS
        loaded=[];inputs[arm]=[]
        for i,row in enumerate(rows):
            path=folder/f'neighbors-{i:02d}.u32';loaded.append(read_rounds(path,row['neighbors']))
            inputs[arm].append(dict(path=str(path),seed=row['seed'],sha256=sha(path)))
        rounds=[]
        for r in range(ROUNDS):
            h={k:np.stack([s[r][0][k] for s in loaded]) for k in loaded[0][r][0]}
            d={k:np.stack([s[r][1][k] for s in loaded]) for k in loaded[0][r][1]}
            rounds.append((h,d))
        raw[arm]=rounds
        if arm!=ARMS[0]:
            for k in ['targetID','centralWeight','centralM','centralR','centralG','centralB','centralSeed','centralFlags']:
                assert np.array_equal(rounds[0][0][k],raw[ARMS[0]][0][0][k]),(arm,k)
    _,_,_,masks=neighbors.geometry_masks(raw[ARMS[0]][0][0]['targetID'][0])
    reference=rgb(OUT/'reference.exr').reshape(-1,3).astype('f8')
    emitter=np.load(OUT/'analysis/primary-emitter-mask.npz')['mask'];reference[emitter]-=[85.,60.,20.]
    arms={}
    for arm in ARMS:
        rounds=[]
        for r,(h,d) in enumerate(raw[arm]):
            valid=d['sourceID']!=0xffffffff;assert np.all(valid[:,masks[neighbors.PRIMARY]])
            source=neighbors.rgb_fields(d,'source')*d['sourceWeight'][...,None]
            shifted=neighbors.rgb_fields(d,'shifted')*(d['sourceWeight']*d['jacobian'])[...,None]
            weighted=shifted*(d['correction']*d['forwardMIS'])[...,None]/7
            central=neighbors.rgb_fields(h,'central')*h['centralWeight'][...,None]
            predicted=central*h['centralMIS'][...,None]/7+weighted.sum(2)
            actual=neighbors.rgb_fields(h,'result')*h['resultWeight'][...,None]
            error=abs(actual@LUMA-predicted@LUMA)
            assert np.all(error<5e-5*np.maximum(1,abs(actual@LUMA))),(arm,r,error.max())
            source_ref=np.where(valid[...,None],reference[np.where(valid,d['sourceID'],0)],0)
            values=dict(source=source,source_pt_residual=source-source_ref,shift_before_mis=shifted,weighted_donor=weighted)
            assert all(np.isfinite(v).all() for v in values.values())
            cohorts={}
            for name,mask in masks.items():
                stages={stage:dict(luminance=neighbors.measure((v[:,mask]@LUMA)[...,None]),rgb=neighbors.measure(v[:,mask])) for stage,v in values.items()}
                cohorts[name]=dict(targetCount=int(mask.sum()),stages=stages,counts=neighbors.diagnostic_counts(h,d,mask,weighted))
            rounds.append(dict(round=r+1,cohorts=cohorts,maxLuminanceReconstructionError=float(error.max())))
            print('Measured incoming neighbors '+arm+' round '+str(r+1),flush=True)
        arms[arm]=rounds;write(destination/f'{arm}.json',dict(rounds=rounds))
    comparisons={a:neighbors.compare(arms[a][2]['cohorts'][neighbors.PRIMARY]['stages']['shift_before_mis']['luminance'],
        arms['spatial_r10'][2]['cohorts'][neighbors.PRIMARY]['stages']['shift_before_mis']['luminance']) for a in ARMS[1:]}
    result=dict(arms=arms,primaryRound=3,primaryStage='shift_before_mis',primaryCohort=neighbors.PRIMARY,
        comparisons=comparisons,seeds=PROBE_SEEDS,inputs=inputs,initialPathsMatched=True,
        ancestryNote='Equal active sourceSeed identifies repeated initial-seed ancestry, not necessarily identical shifted full paths; RNG aliases are also possible.',
        estimatorNote='Variance-equivalent count = 6/(1+5*rho), not literal independent samples; per-target/slot seed centering; zeros retained.',
        checks=neighbors.self_checks())
    write(destination/'summary.json',result);return result


def report():
    q=read(A/'quality.json');inc=read(A/'incoming-correlation/summary.json');timings=read(DEST/'timings.json')
    selected=read(A/'neighbor-selection.json')['arms']
    out={a:read(A/f'output-correlation/{a}.json')['results'] for a in ARMS}
    old=read(OUT/'epi8-extension/analysis/summary.json')
    rows=[]
    for arm in ARMS:
        region=q['arms'][arm]['regions']['full'];rhos=[];counts=[];ancestry=[]
        for r in inc['arms'][arm]:
            cohort=r['cohorts'][neighbors.PRIMARY];m=cohort['stages']['shift_before_mis']['luminance']
            rhos.append(m['pooledRho']);counts.append(m['equivalentCount'])
            c=cohort['counts'];ancestry.append(c['duplicateActiveSeedPairs']/c['activePairs'])
        rows.append(dict(arm=arm,label=LABELS[arm],MSE=region['MSE'],RMSE=region['RMSE'],
            relativeMSEPercent=100*(region['MSE']/q['arms']['spatial_r10']['regions']['full']['MSE']-1),
            timing=timings[arm],neighborRhoByRound=rhos,equivalentCountByRound=counts,
            meanRepeatedNeighborSlots=float(np.mean([o['meanRepeatedSlotsFullSix'] for e in selected[arm] for o in e['overlap']])),
            theoreticalRepeatedNeighborSlots=None if arm=='spatial_r10' else float(np.mean([o['theoreticalMeanIndependentRounds'] for e in selected[arm] for o in e['overlap']])),
            repeatedSeedPairFractionByRound=ancestry,angularOutputRho=out[arm]['angular_1']['same_plane']['luminance']['rho'],
            spatialOutputRho=out[arm]['spatial_1']['same_plane']['luminance']['rho']))
    summary=dict(rows=rows,errorComparisons=q['comparisons'],referenceNoisePassed=q['referenceNoisePassed'],
        fullQuiltReferenceNoisePassed=all(v['full']<=.05 for v in q['referenceNoiseRMSEFraction'].values()),
        referenceNoiseExceptions=[dict(arm=a,region=k,fraction=v) for a,r in q['referenceNoiseRMSEFraction'].items() for k,v in r.items() if v>.05],
        referenceNoiseRMSEFraction=q['referenceNoiseRMSEFraction'],neighborComparisons=inc['comparisons'],
        outputComparisons=read(A/'output-correlation/summary.json')['comparisons'],oneRoundResults=old,
        settings=read(DEST/'plan.json'))
    write(A/'summary.json',summary)
    x=np.arange(len(rows));colors=['#52697b','#269f99','#3181bc','#7f63b0','#cf8354']
    fig,axes=plt.subplots(2,2,figsize=(13,8),layout='constrained')
    for ax,key,title in [(axes[0,0],'MSE','Three rounds: emission-separated MSE'),(axes[0,1],'time','Full quilt time (ms)')]:
        vals=[r['timing']['medianMs'] if key=='time' else r[key] for r in rows]
        ax.bar(x,vals,color=colors);ax.set_xticks(x,[r['label'] for r in rows],rotation=15);ax.set_title(title)
    for r,c in zip(rows,colors):axes[1,0].plot([1,2,3],r['neighborRhoByRound'],'o-',label=r['label'],color=c)
    axes[1,0].set(title='Incoming-neighbor correlation after shift',xlabel='Reuse round',ylabel='Pooled correlation',xticks=[1,2,3]);axes[1,0].legend()
    axes[1,1].bar(x-.18,[r['angularOutputRho'] for r in rows],width=.36,label='Adjacent views')
    axes[1,1].bar(x+.18,[r['spatialOutputRho'] for r in rows],width=.36,label='Adjacent pixels')
    axes[1,1].set_xticks(x,[r['label'] for r in rows],rotation=15);axes[1,1].set_title('Final output noise correlation');axes[1,1].legend()
    fig.savefig(A/'comparison.png',dpi=170);plt.close(fig)
    table=''.join('<tr><td>'+r['label']+'</td>'+''.join('<td>'+v+'</td>' for v in [f"{r['MSE']:.7f}",f"{r['relativeMSEPercent']:+.2f}%",f"{r['timing']['medianMs']:.2f}",f"{r['neighborRhoByRound'][2]:.4f}",f"{r['equivalentCountByRound'][2]:.2f}",f"{r['angularOutputRho']:.4f}",f"{r['spatialOutputRho']:.4f}"])+'</tr>' for r in rows)
    roundtable=''.join('<tr><td>'+r['label']+'</td>'+''.join(f'<td>{v:.5f}</td>' for v in r['neighborRhoByRound'])+''.join(f'<td>{v:.2%}</td>' for v in r['repeatedSeedPairFractionByRound'])+'</tr>' for r in rows)
    error_table=''.join(f"<tr><td>{LABELS[arm]}</td><td>{q['comparisons'][arm]['full']['difference']:+.7f}</td><td>[{q['comparisons'][arm]['full']['ci95'][0]:+.7f}, {q['comparisons'][arm]['full']['ci95'][1]:+.7f}]</td><td>{q['comparisons'][arm]['full']['seedsLower']}/8</td><td>{q['comparisons'][arm]['full']['halfConclusionStable']}</td></tr>" for arm in ARMS[1:])
    overlap_table=''.join(f"<tr><td>{r['label']}</td><td>{r['meanRepeatedNeighborSlots']:.4f}</td><td>{r['theoreticalRepeatedNeighborSlots'] if r['theoreticalRepeatedNeighborSlots'] is not None else 'Disk sequence'}</td></tr>" for r in rows)
    from quilt_round_report_sections import sections
    implementation,one_round_comparison=sections(OUT,A,old,rows)
    html=f'''<!doctype html><meta charset="utf-8"><title>Lambertian quilt: three reuse rounds</title>
<style>body{{font:16px system-ui;max-width:1200px;margin:40px auto;padding:0 24px;color:#203342}}table{{border-collapse:collapse;width:100%;margin:24px 0;font-variant-numeric:tabular-nums}}th,td{{padding:10px;border-bottom:1px solid #ccd7de;text-align:right}}th:first-child,td:first-child{{text-align:left}}img{{width:100%}}p,li{{line-height:1.6}}li{{margin:8px 0}}code{{background:#edf2f5}}pre{{padding:18px;background:#edf2f5;overflow:auto;line-height:1.6}}h2{{margin-top:42px}}h3{{margin-top:28px}}nav{{padding:16px;background:#edf2f5}}</style>
<h1>Lambertian Cornell quilt — implementation and one/three-round results</h1>
<nav><a href="#implementation">Algorithms</a> · <a href="#one-round">One-round comparison</a> · <a href="#three-round">Three-round results</a></nav>
<p>Falcor 9; 4092×4092, 66 views, 18.409 mm/view. Fully Lambertian reflectors and emission-only light. One initial path tree per pixel; six neighbors in each of three rounds; temporal reuse off. Spatial disk radius 10 px. EPI support counts other eligible views. Pure EPI selects without replacement within each round and resamples each round. Later rounds read the preceding round's reservoirs.</p>
{implementation}
{one_round_comparison}
<h2 id="three-round">Three-round results and validation</h2>
<p><a href="visual-comparison/index.html">Inspect actual spatial-only and EPI-8 captures: native views, enlarged surface crops, signed errors, adjacent views and full quilts</a>.</p>
<p><a href="round-feedback/index.html">Investigation: why angular reuse loses its one-round advantage, including complete variance accounting and surface-region controls</a>.</p>
<table><tr><th>Method</th><th>MSE</th><th>vs spatial</th><th>ms</th><th>Neighbor ρ, round 3</th><th>Variance-equivalent count</th><th>Angular output ρ</th><th>Within-view output ρ</th></tr>{table}</table>
<img src="comparison.png"><h2>Correlation carried into each round</h2>
<table><tr><th>Method</th><th>ρ round 1</th><th>ρ round 2</th><th>ρ round 3</th><th>Repeated seed pairs, round 1</th><th>Round 2</th><th>Round 3</th></tr>{roundtable}</table>
<h2>Paired error changes relative to spatial-only</h2>
<table><tr><th>Method</th><th>ΔMSE</th><th>Adjusted 95% interval</th><th>Seeds with lower error</th><th>PT-half conclusion stable</th></tr>{error_table}</table>
<h2>Neighbor overlap between successive rounds</h2>
<p>Mean number of current-round slots that also appeared in the preceding round, restricted to targets with six available slots in both rounds. Pure EPI's independent-draw prediction is 36/N, averaged over the actual eligible support N at each target. Sampling without replacement applies within a round; repeats between rounds are permitted. First-round selections match the saved one-round experiment exactly.</p>
<table><tr><th>Method</th><th>Measured repeated slots</th><th>Independent angular-draw prediction</th></tr>{overlap_table}</table>
<p>Incoming-neighbor correlation centers each target/slot across 16 independent frame seeds, then pools the six-by-six covariance matrices over 2,786 fixed interior non-emitter targets with six geometric neighbors. Headline stage is shifted contribution, including source weight and Jacobian, before MIS; failed shifts remain zero. Source, reference-residual, after-MIS, RGB, and same-plane cohorts are saved in JSON. Variance-equivalent count is 6/(1+5ρ), not a literal count of independent paths. Equal initial seeds indicate shared ancestry, which can include differently shifted paths.</p>
<p>Output correlation uses eight seeds and the exact geometric pair sets from the one-round experiment. Each pixel is centered across seeds. Headline pairs are adjacent EPI-projected views and adjacent horizontal/vertical pixels within a view, restricted to matching surface planes. This measures shared noise, not shared scene brightness. All tested angular/spatial lags and RGB results are saved separately.</p>
<p>Error is mean per-frame RGB MSE against the existing 4096-spp PT reference, with deterministic primary emission subtracted from both. Four paired quality comparisons use Bonferroni t(7) intervals. Independent PT halves check reference sensitivity. Full-quilt reference noise gate (≤5% RMSE): <b>{summary['fullQuiltReferenceNoisePassed']}</b>. All-region gate: <b>{q['referenceNoisePassed']}</b>. Flagged diagnostic regions: <code>{summary['referenceNoiseExceptions']}</code>. These flagged subsets are not used for headline error conclusions. Correlation intervals use whole-seed jackknifing, not independent-pixel assumptions; 16 or eight seeds limit interval calibration. Primary correlation families are four final-round neighbor contrasts and eight output contrasts. Earlier rounds and other cohorts are diagnostic.</p>
<p>Timing is synchronized full-frame latency: median of three separately launched process medians, each 24 warmup and 16 measured frames after preconditioning. Captures, diagnostics and CPU image analysis are excluded from timing. A private build removes only the quilt one-round configuration restriction; frozen shaders/estimator are retained. One-round HDR parity, three-round strict transport checks, normal/probe HDR parity and reservoir continuity are verified.</p>
<p><a href="summary.json">Complete summary and comparisons</a> · <a href="neighbor-selection.json">Neighbor selection and round overlap</a> · <a href="incoming-correlation/summary.json">Incoming-neighbor details</a> · <a href="output-correlation/summary.json">Output comparisons</a></p>'''
    (A/'report.html').write_text(html,encoding='utf-8')
    (A/Path(__file__).name).write_bytes(Path(__file__).read_bytes())
    write(DEST/'completion.json',dict(complete=True,timeUTC=datetime.now(timezone.utc).isoformat(),referenceNoisePassed=q['referenceNoisePassed'],
        fullQuiltReferenceNoisePassed=summary['fullQuiltReferenceNoisePassed'],
        report=str(A/'report.html'),analyzerSHA256=sha(Path(__file__))))
    print('Report complete: '+str(A/'report.html'),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--phase',choices=['quality','output','neighbors','report','all'],default='all');args=parser.parse_args()
    A.mkdir(parents=True,exist_ok=True)
    if args.phase in ['quality','all']:quality()
    if args.phase in ['output','all']:output_correlation()
    if args.phase in ['neighbors','all']:selection();incoming()
    if args.phase in ['report','all']:report()
