"""Untimed baseline diagnostics and independently resolved GPU stage profiles."""
import argparse
import copy
import difflib
from pathlib import Path
import shutil
import statistics as st

import numpy as np

import benchmark_lf_baseline_ablation as b

OUT=b.OUT
RUNTIME=OUT/'diagnostic-runtime'
DIAG_SEEDS=b.SEEDS[:4]
QUANTILES=[0.,.5,.9,.99,.999,1.]


def prepare():
    if (OUT/'diagnostic-manifest.json').exists():return
    shutil.copytree(OUT/'runtime',RUNTIME,ignore=b.IGNORE)
    folder=RUNTIME/'shaders/ReSTIRPathTracing'
    reuse=(folder/'LFReuse.cs.slang').read_text()
    # Allocate/capture initial-hit geometry for EPI without applying the disk gate.
    assert reuse.count('#if LF_SINGLEVIEW_GEOMETRY\n')==1
    reuse=reuse.replace('#if LF_SINGLEVIEW_GEOMETRY\n','#if LF_SINGLEVIEW_GEOMETRY && LF_RANDOM_DISK\n')
    (OUT/'diagnostic-LFReuse.slang').write_text(reuse)
    (folder/'LFReuse.cs.slang').write_text(reuse)
    shift=(folder/'Shift.slang').read_text()
    shift=shift.replace('import LFMath;','import LFMath;\nimport LFStatistics;')
    marker='    bool isVisible = evalSegmentVisibility(isPrevFrame, dstPrimarySd.posW, shadowDestination, !rcVertexHitExists, restirpt.settings.additionalShadowRayOffset);'
    assert shift.count(marker)==1
    shift=shift.replace(marker,marker+'''
#if USE_LIGHT_FIELD && LF_MEASURE_REUSE_SUCCESS
    // Temporal reuse is disabled. These otherwise-unused counter slots are
    // explicitly remapped in diagnostic JSON, never interpreted as temporal work.
    lfCountWave(restirpt.lfStatistics, 40, 1u);
    lfCountWave(restirpt.lfStatistics, 44, uint(!isVisible));
    lfCountWave(restirpt.lfStatistics, 48, uint(isVisible));
#endif
''')
    (folder/'Shift.slang').write_text(shift)
    patches=[]
    for name in ['Shift.slang','LFReuse.cs.slang']:
        original=(OUT/'runtime/shaders/ReSTIRPathTracing'/name).read_text()
        modified=(folder/name).read_text()
        patches.extend(difflib.unified_diff(original.splitlines(True),modified.splitlines(True),fromfile='original/'+name,tofile='diagnostic/'+name))
    (OUT/'diagnostic.patch').write_text(''.join(patches))
    b.write(OUT/'diagnostic-manifest.json',dict(seeds=DIAG_SEEDS,sampledTargetsRequested=8192,
        geometry='Initial primary hits, camera/model/transport unchanged. EPI geometry recording does not gate or weight candidates.',
        visibility='temporalDomains=segment queries, temporalForwardShifts=occluded segments, temporalReverseShifts=visible segments. Only reuse shader LF_MEASURE_REUSE_SUCCESS instrumentation; temporal reuse OFF.',
        rounds='Initial state via gather bypass, then independent 1- and 2-round captures; verify selected-ID prefix and image parity.',
        storage='Full reservoir/emission readbacks are reduced to exact global summaries and sampled records then removed; original byte hashes retained.',
        runtimeHashes=b.hashes(RUNTIME)))


def configure(level,arm,rounds,seeds=DIAG_SEEDS):
    c=b.config(level,arm,seeds=seeds,rounds=max(1,rounds),diagnostic=True)
    if arm=='epi':c['options']['lightFieldOptions']['randomDiskGeometry']='SingleView'
    return c


def shader(initial):
    text=(OUT/'diagnostic-LFReuse.slang').read_text()
    if initial:
        marker='    uint id = gBatchBase + local, channel = reuseTargetChannel(id);'
        assert text.count(marker)==1
        text=text.replace(marker,marker+'\n    if (gParams.seed != 0u) { gOutput[id] = gCentral[id]; return; } // Untimed initial-state probe')
    (RUNTIME/'shaders/ReSTIRPathTracing/LFReuse.cs.slang').write_text(text)


def quant(x):
    x=np.asarray(x);x=x[np.isfinite(x)]
    return dict(count=int(x.size),mean=float(x.mean()) if x.size else None,
        probabilities=QUANTILES,quantiles=np.quantile(x,QUANTILES).tolist() if x.size else [])


def distinct_counts(ids):
    ordered=np.sort(ids,axis=-1)
    first=np.concatenate([np.ones_like(ordered[...,:1],dtype=bool),ordered[...,1:]!=ordered[...,:-1]],axis=-1)
    return np.sum((ordered!=0xffffffff)&first,axis=-1)


def view(ids,profile):
    ids=np.asarray(ids,dtype=np.uint64);s=(ids%4320).astype('f4');y=(ids//4320).astype('f4')
    opt=profile['optics']
    tilt=(3*y.astype('f8')*np.float32(opt['tanTilt'])).astype('f4')
    total=(s.astype('f8')+tilt.astype('f8')).astype('f4')
    numerator=(total.astype('f8')-float(np.float32(opt['offset']))).astype('f4')
    raw=(numerator.astype('f8')/float(np.float32(opt['lineCount']))).astype('f4')
    phase=(raw-np.floor(raw)).astype('f4')
    scaled=(float(opt['viewCount'])*phase.astype('f8')).astype('f4')
    camera=(scaled.astype('f8')-opt['viewCount']/2).astype('f4')
    return -camera if opt['reverseViews'] else camera


def analyze_capture(folder,level,arm,rounds):
    if (folder/'analysis.json').exists():return
    ref=np.load(b.read(OUT/f'references/{level}/metadata.json')['path']).reshape(-1).astype('f8')
    eps=.01*ref.mean();profile=b.read(OUT/f'profiles/{level}.json')
    partial=folder/'partial-analysis.json'
    rows=b.read(partial) if partial.exists() else []
    quality={r['seed']:r for r in b.read(OUT/level/'quality'/arm/'samples.json')}
    for k,row in enumerate(b.read(folder/'samples.json')):
        if k<len(rows):
            assert rows[k]['seed']==row['seed'] and rows[k]['rounds']==rounds
            assert (folder/f'compact-{k:02d}.npz').exists()
            continue
        n=row['neighbors'];p=folder/Path(n['path']).name
        ids=np.arange(n['sampleCount'],dtype='u4')*n['sampleStride']
        selected=np.fromfile(p,'<u4').reshape(max(1,rounds),n['sampleCount'],n['slots'])
        r=np.memmap(str(p)+'.reservoirs.bin',dtype='<f4',mode='r').reshape(-1,n['reservoirStride']//4)
        retained=np.memmap(str(p)+'.primary-emission.f32',dtype='<f4',mode='r').reshape(-1,4)
        image=b.rgb(folder/row['image']).reshape(-1);idx=np.arange(len(image));channel=idx%3
        oracle=(retained[idx,channel].astype('f8')+r[idx,6+channel].astype('f8')*r[:,5].astype('f8')).astype('f4')
        assert np.array_equal(oracle.view('u4'),image.view('u4')),(folder,k,'resolve oracle')
        if rounds==2:
            old=b.rgb(OUT/level/'quality'/arm/quality[row['seed']]['image']).reshape(-1)
            assert np.array_equal(image.view('u4'),old.view('u4')),(folder,k,'diagnostics altered image',float(np.max(abs(image-old))))
        err=image.astype('f8')-ref
        result=dict(seed=row['seed'],rounds=rounds,resolveBitwise=True,productionImageBitwise=rounds==2,
            errors=dict(RMSE=float(np.sqrt(np.mean(err*err))),relRMSE=float(np.sqrt(np.mean((err/(ref+eps))**2))),MAPE=float(np.mean(abs(err)/(ref+eps)))),
            reservoirWeight=quant(r[:,5]),resolvedContribution=quant(r[idx,6+channel].astype('f8')*r[:,5].astype('f8')),
            statistics=row['statistics'])
        s=row['statistics']
        result['segmentVisibility']=dict(queries=s['temporalDomains'],occluded=s['temporalForwardShifts'],visible=s['temporalReverseShifts'])
        assert result['segmentVisibility']['queries']==result['segmentVisibility']['occluded']+result['segmentVisibility']['visible']
        target=np.fromfile(str(p)+'.compat-target.f32','<f4').reshape(-1,6)
        sources=np.fromfile(str(p)+'.compat-source.f32','<f4').reshape(max(1,rounds),-1,6,6)
        tv=view(ids,profile);sv=view(np.where(selected==0xffffffff,0,selected),profile)
        dv=sv-tv[None,:,None];dx=(selected%4320).astype('f8')/3-(ids%4320)[None,:,None]/3
        depth=1.2-target[:,2].astype('f8')
        hit=np.sum(target[:,3:]**2,axis=-1)>0
        inverse=np.where(hit,1/np.maximum(depth,1e-12),0)
        shear=(2560*35/24)*profile['camera']['viewSpacing']*(1/1.2-inverse)
        # Prefer the exact GPU guide for EPI residuals and camera coordinates.
        guidefile=Path(str(p)+'.epi-guide.f32')
        if guidefile.exists():
            guide=np.fromfile(guidefile,'<f4').reshape(-1,4)
            assert np.array_equal(tv,guide[:,2]),'CPU calibrated views differ from shader'
            shear=guide[:,3]
        valid=selected!=0xffffffff
        samehit=hit[None,:,None]&(np.sum(sources[...,3:]**2,axis=-1)>0)&valid
        normaldot=np.sum(target[None,:,None,3:]*sources[...,3:],axis=-1)
        distance=np.linalg.norm(target[None,:,None,:3]-sources[...,:3],axis=-1)
        result['neighbors']=dict(rounds=[])
        if rounds==2:
            distinct=distinct_counts(selected)
            union=distinct_counts(np.concatenate([selected[0],selected[1]],axis=-1))
            result['neighbors'].update(meanUniqueAcrossTwoRounds=float(union.mean()),
                meanSharedAcrossRounds=float((distinct.sum(0)-union).mean()))
        for ri in range(max(1,rounds)):
            vv=valid[ri];hh=samehit[ri]
            result['neighbors']['rounds'].append(dict(round=ri+1,meanFilled=float(vv.sum(-1).mean()),
                meanDistinct=float(distinct_counts(selected[ri]).mean()),
                sameChannelFraction=float(np.sum(vv&(selected[ri]%3==ids[:,None]%3))/max(1,vv.sum())),
                absViewDelta=quant(abs(dv[ri][vv])),originSeparationMeters=quant(abs(dv[ri][vv])*profile['camera']['viewSpacing']),
                absEPIResidualPixels=quant(abs(dx[ri]-shear[:,None]*dv[ri])[vv]),
                sameHitFraction=float(hh.sum()/max(1,vv.sum())),surfaceDistanceMeters=quant(distance[ri][hh]),
                normalDot=quant(normaldot[ri][hh]),surfaceDistanceOver1cmFraction=float(np.mean(distance[ri][hh]>.01)) if hh.any() else None,
                normalDotBelowHalfFraction=float(np.mean(normaldot[ri][hh]<.5)) if hh.any() else None))
        # Keep compact byte-exact samples, all selected IDs and geometry; remove only our large scratch readbacks.
        np.savez_compressed(folder/f'compact-{k:02d}.npz',targetIDs=ids,reservoirs=r[ids].copy(),
            selected=selected,targetGeometry=target,sourceGeometry=sources,viewDelta=dv,
            epiResidual=dx-shear[None,:,None]*dv)
        rawpaths=[Path(str(p)+'.reservoirs.bin'),Path(str(p)+'.primary-emission.f32')]
        result['reducedRawReadbacks']=[dict(path=x.name,bytes=x.stat().st_size,sha256=b.sha(x)) for x in rawpaths]
        del r,retained,oracle
        rows.append(result)
        b.write(folder/'partial-analysis.json',rows)
        for x in rawpaths:
            assert x.resolve().is_relative_to(OUT.resolve()) and x.is_file()
            x.unlink()
    b.write(folder/'analysis.json',dict(level=level,arm=arm,rounds=rounds,rows=rows,
        caveats='Geometry summaries cover sampled targets and selected pairs. Visibility counts are aggregate directed reconnection-segment queries, not all zero shifts. Final reservoir-weight tails are not per-candidate MIS weights.'))


def run_diagnostics():
    prepare()
    build=b.read(OUT/'diagnostic-build/result.json')
    assert build['success'] and b.sha(RUNTIME/'plugins/PathTracer.dll')==build['dllSHA256']
    shader(False)
    manifest=b.read(OUT/'diagnostic-manifest.json')
    if 'runtimeHashes' in manifest:manifest['preparedRuntimeHashes']=manifest.pop('runtimeHashes')
    manifest['executedRuntimeHashes']=b.hashes(RUNTIME)
    b.write(OUT/'diagnostic-manifest.json',manifest)
    for level in b.SCALES:
        for arm,depth in [('epi',0),('epi',1),('disk',1),('epi',2),('disk',2)]:
            folder=OUT/f'{level}/diagnostics/{arm}-r{depth}'
            if (folder/'analysis.json').exists():continue
            shader(depth==0)
            f=b.launch(f'{level}/diagnostics/{arm}-r{depth}',configure(level,arm,depth),runtime=RUNTIME)
            analyze_capture(f,level,arm,depth)
        # Independently randomized rounds must preserve exactly the one-round prefix.
        for arm in ['epi','disk']:
            for k in range(len(DIAG_SEEDS)):
                a=np.load(OUT/f'{level}/diagnostics/{arm}-r1/compact-{k:02d}.npz')['selected']
                c=np.load(OUT/f'{level}/diagnostics/{arm}-r2/compact-{k:02d}.npz')['selected']
                assert np.array_equal(a,c[:1]),(level,arm,k,'round prefix')
    shader(False)
    summarize()


def summarize():
    result={}
    for level in b.SCALES:
        per={}
        for arm in ['epi','disk']:
            path=OUT/f'{level}/diagnostics/{arm}-r2/analysis.json'
            if not path.exists():continue
            two=b.read(path)['rows'];one=b.read(OUT/f'{level}/diagnostics/{arm}-r1/analysis.json')['rows']
            stages=[]
            for i in range(2):
                event=[]
                for a,c in zip(one,two):
                    prev={} if i==0 else a['statistics'];cur=a['statistics'] if i==0 else c['statistics']
                    diff={k:cur[k]-prev.get(k,0) for k in ['reuseForwardShifts','reuseReverseShifts','reuseForwardPositive','reuseReversePositive','temporalDomains','temporalForwardShifts','temporalReverseShifts',
                        'neighborProposalSlots','neighborAcceptedSlots','neighborGeometryRejected','neighborOutOfBounds']}
                    event.append(diff)
                means={k:st.mean(r[k] for r in event) for k in event[0]}
                stages.append(dict(round=i+1,meanCounts=means,
                    globalMeanFilled=means['neighborAcceptedSlots']/two[0]['statistics']['targets'] if means['neighborProposalSlots'] else None,
                    forwardPositiveFraction=means['reuseForwardPositive']/means['reuseForwardShifts'],
                    reversePositiveFraction=means['reuseReversePositive']/means['reuseReverseShifts'],
                    occludedFractionOfSegmentQueries=means['temporalForwardShifts']/means['temporalDomains'] if means['temporalDomains'] else None,
                    geometry={**{k:st.mean(r['neighbors']['rounds'][i][k]['mean'] for r in two) for k in ['absViewDelta','originSeparationMeters','absEPIResidualPixels','surfaceDistanceMeters','normalDot']},
                        'surfaceDistanceMedianMeters':st.mean(r['neighbors']['rounds'][i]['surfaceDistanceMeters']['quantiles'][1] for r in two)},
                    meanFilled=st.mean(r['neighbors']['rounds'][i]['meanFilled'] for r in two),
                    errors={k:st.mean(r['errors'][k] for r in (one if i==0 else two)) for k in b.METRICS}))
            initial=b.read(OUT/f'{level}/diagnostics/epi-r0/analysis.json')['rows']
            per[arm]=dict(rounds=stages,initialErrors={k:st.mean(r['errors'][k] for r in initial) for k in b.METRICS},
                meanUniqueAcrossTwoRounds=st.mean(r['neighbors']['meanUniqueAcrossTwoRounds'] for r in two),
                meanSharedAcrossRounds=st.mean(r['neighbors']['meanSharedAcrossRounds'] for r in two),
                finalWeightQuantilesMean=np.mean([r['reservoirWeight']['quantiles'] for r in two],axis=0).tolist())
        result[level]=per
    b.write(OUT/'reuse-diagnostics.json',result)


def profiles():
    build=b.read(OUT/'timer-build/result.json')
    assert build['success']
    runtime=OUT/'profile-runtime'
    assert b.sha(runtime/'Falcor.dll')==build['privateDLL']
    runs={}
    for repeat in range(2):
        jobs=[(s,a) for s in b.SCALES for a in ['epi','disk']]
        if repeat:jobs=jobs[::-1]
        for level,arm in jobs:
            folder=b.launch(f'{level}/profiles/{arm}-{repeat}',b.config(level,arm,'profile',seeds=[]),runtime=runtime)
            profile=b.read(folder/'profile.json');assert profile['frame_count']==32
            gpu={k[:-9]:st.mean(v['records']) for k,v in profile['events'].items() if k.endswith('/gpu_time')}
            assert all(np.isfinite(list(gpu.values()))) and all(v>=0 for v in gpu.values())
            old=OUT/'validation'/f'{level}-{arm}'
            if level=='full' and arm=='epi':old=OUT/'validation/full-epi'
            image=b.read(folder/'validation.json')['image'];original=b.read(old/'samples.json')[0]['image']
            assert np.array_equal(b.rgb(folder/image).view('u4'),b.rgb(old/original).view('u4')),(level,arm,'profile output parity')
            runs[f'{level}/{arm}/{repeat}']=dict(gpuMs=gpu,imageBitwise=True,wall=b.read(folder/'wall-times.json'))
    summary={}
    for level in b.SCALES:
        summary[level]={}
        for arm in ['epi','disk']:
            rr=[runs[f'{level}/{arm}/{i}']['gpuMs'] for i in range(2)]
            means={k:st.mean(x[k] for x in rr) for k in rr[0]}
            pick=lambda suffix:sum(v for k,v in means.items() if k.endswith(suffix))
            summary[level][arm]=dict(initialMs=pick('/tracePass'),selectionMs=pick('/LF weighted neighbor preselection')+pick('/LF neighbor selection'),
                shiftMs=pick('/LF path shifts'),mergeMs=pick('/LF reservoir gather'),gpuFrameMs=pick('/onFrameRender'),allScopes=means)
            measured=summary[level][arm]
            assert all(measured[k]>0 for k in ['initialMs','selectionMs','shiftMs','mergeMs','gpuFrameMs']),(level,arm,measured)
            assert measured['gpuFrameMs']>=max(measured[k] for k in ['initialMs','selectionMs','shiftMs','mergeMs']),(level,arm,measured)
    b.write(OUT/'stage-profiles.json',dict(summary=summary,runs=runs,
        timer='Private Falcor.dll resolves timestamp queries directly to readback, with integer tick subtraction. Headline times remain uninstrumented.',
        scope='Two reversed-order processes per arm; native whole-frame scopes, summed over two rounds. Per-frame fencing; no isolated-dispatch speed predictions.'))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('phase',choices=['prepare','diagnostics','profiles','summarize'])
    args=parser.parse_args()
    if args.phase=='prepare':prepare()
    elif args.phase=='diagnostics':run_diagnostics()
    elif args.phase=='profiles':profiles()
    else:summarize()
