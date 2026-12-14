"""Read-only scoring of the frozen EPI distance and Lambertian controls."""
from pathlib import Path
import importlib.util
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from single_view_equal_time import read,write,rgb,sha

ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'build/lf-quilt-inbounds-benchmark/20261028'
OUT=ROOT/'build/lf-quilt-epi-investigation/20261028'
DEST=OUT/'analysis-distance'
ARMS=['near6','near12','near32','diffuse_spatial','diffuse_all','diffuse_near6']
W=4092;NPIX=W*W;TW=372;TH=682


def setup(partial=False):
    if not partial:assert read(OUT/'render-completion.json')['complete']
    DEST.mkdir(parents=True,exist_ok=True)
    geometry=BASE/'investigation-existing/analyze.py'
    spec=importlib.util.spec_from_file_location('existing_geometry',geometry)
    helper=importlib.util.module_from_spec(spec);spec.loader.exec_module(helper)
    g=dict(np.load(BASE/'eligible-views.npz'))
    visible=dict(np.load(BASE/'investigation-existing/eligible65-visibility.npz'))
    e65=g['eligible']==65
    visible65=np.zeros(len(e65),bool)
    visible65[visible['sampleIndex']]=visible['samePlaneOtherCount']==65
    object_id=np.load(BASE/'investigation-existing/sampled-geometry.npz')['object']
    masks=dict(eligible65=e65,eligible65_allSamePlane=visible65,eligible65_someOtherSurface=e65&~visible65,
               eligible0to64=~e65,eligible65_nonLight=e65&(object_id!=8),
               eligible65_allSamePlane_nonLight=visible65&(object_id!=8),
               eligible65_someOtherSurface_nonLight=e65&~visible65&(object_id!=8))
    # Only the material declarations and roughness assignments differ.
    original=(OUT/'cornell_box.pyscene').read_text()
    for name in ['Floor','Back Wall','Ceiling','Left Wall','Right Wall','Large Box','Small Box']:
        original=original.replace(f"StandardMaterial('{name}')",f"PBRTDiffuseMaterial('{name}')")
    original='\n'.join(s for s in original.splitlines() if '.roughness = 0.5' not in s)+'\n'
    assert original==(OUT/'cornell_lambertian.pyscene').read_text()
    write(DEST/'provenance.json',dict(analyzerSHA256=sha(Path(__file__)),geometryHelperSHA256=sha(geometry),
        parent=str(BASE),control=str(OUT),geometryUnchangedAcrossMaterialControl=True,
        cohortCounts={k:int(v.sum()) for k,v in masks.items()}))
    return helper,g,masks


def cohort_stats(values,reference):
    error=values.astype('f8')-reference.astype('f8')
    variance=float(np.var(values.astype('f8'),axis=0,ddof=1).mean())
    mean_error=float(np.mean(error.mean(0)**2))
    return dict(mse=float(np.mean(error**2)),perSeedMSE=np.mean(error**2,axis=(1,2)).tolist(),
        sampleVariance=variance,meanImageMSE=mean_error,
        biasSquaredPlusReferenceNoiseEstimate=mean_error-variance/8,
        meanRGBError=error.mean((0,1)).tolist())


def scores(g,masks,partial=False):
    path=DEST/'scores.json'
    result=read(path) if path.exists() else {}
    reference_original=rgb(BASE/'reference.exr').astype('f8')
    reference_diffuse=rgb(OUT/'reference.exr').astype('f8') if (OUT/'reference.json').exists() else None
    old_sample=dict(np.load(BASE/'investigation-existing/sampled-rgb.npz'))
    for arm in ['spatial','inbounds']+ARMS:
        if arm in result:
            missing=[k for k in masks if k not in result[arm]['cohorts']]
            if missing:
                values=np.load(DEST/f'sampled-{arm}.npz')['values']
                reference=reference_diffuse if arm.startswith('diffuse') else reference_original
                sample_ref=reference.reshape(-1,3)[g['target']]
                result[arm]['cohorts'].update({k:cohort_stats(values[:,masks[k]],sample_ref[masks[k]]) for k in missing})
            continue
        baseline=arm in ('spatial','inbounds');folder=(BASE if baseline else OUT)/f'quality/{arm}'
        if partial and (not (folder/'completion.json').exists() or (arm.startswith('diffuse') and reference_diffuse is None)):continue
        reference=reference_diffuse if arm.startswith('diffuse') else reference_original
        assert reference is not None and read(folder/'completion.json')['complete']
        epsilon=read((OUT if arm.startswith('diffuse') else BASE)/'reference.json')['epsilon']
        rows=[];values=[];sum_error=np.zeros_like(reference)
        for r in read(folder/'samples.json'):
            image=rgb(folder/r['image'],[W,W]).astype('f8')
            error=image-reference;sum_error+=error
            rows.append(dict(seed=r['seed'],mse=float(np.mean(error**2)),
                relMSE=float(np.mean((error/(reference+epsilon))**2))))
            values.append(image.reshape(-1,3)[g['target']].astype('f4'))
        assert len(rows)==8
        values=np.stack(values);sample_ref=reference.reshape(-1,3)[g['target']]
        if baseline:assert np.array_equal(values,old_sample[arm])
        np.savez_compressed(DEST/f'sampled-{arm}.npz',values=values)
        mse=float(np.mean([r['mse'] for r in rows]));mean_err=float(np.mean((sum_error/8)**2))
        var=(mse-mean_err)*8/7
        result[arm]=dict(full=dict(mse=mse,meanRMSE=float(np.mean([np.sqrt(r['mse']) for r in rows])),
            meanRelRMSE=float(np.mean([np.sqrt(r['relMSE']) for r in rows])),
            perSeedMSE=[r['mse'] for r in rows],sampleVariance=var,meanImageMSE=mean_err,
            biasSquaredPlusReferenceNoiseEstimate=mean_err-var/8),
            cohorts={k:cohort_stats(values[:,mask],sample_ref[mask]) for k,mask in masks.items()},seeds=[r['seed'] for r in rows])
        write(path,result)
        print('Scored '+arm,flush=True)
    if not partial:assert set(result)==set(['spatial','inbounds']+ARMS)
    write(path,result)
    return result


def compare(results):
    boot=np.random.default_rng(20261028).integers(0,8,(20000,8));output={}
    pairs=[(a,'spatial') for a in ['inbounds','near6','near12','near32']]+[(a,'inbounds') for a in ['near6','near12','near32']]
    pairs += [('diffuse_all','diffuse_spatial'),('diffuse_near6','diffuse_spatial'),('diffuse_near6','diffuse_all')]
    for a,b in pairs:
        assert results[a]['seeds']==results[b]['seeds']
        entry={}
        for cohort in ['full']+list(results[a]['cohorts']):
            x=results[a]['full'] if cohort=='full' else results[a]['cohorts'][cohort]
            y=results[b]['full'] if cohort=='full' else results[b]['cohorts'][cohort]
            ax=np.array(x['perSeedMSE']);by=np.array(y['perSeedMSE'])
            entry[cohort]=dict(ratio=float(ax.mean()/by.mean()),
                ci95=np.percentile(ax[boot].mean(1)/by[boot].mean(1),[2.5,97.5]).tolist(),
                seedsWon=int((ax<by).sum()),varianceRatio=x['sampleVariance']/y['sampleVariance'])
        output[a+'/'+b]=entry
    write(DEST/'comparisons.json',output)
    return output


def diagnostics(helper,g):
    target=g['target'];own=g['view'];target_count=len(target)
    old=read(BASE/'donor-audit.json')
    expected_empty=old['fullFrameEmptySlots']
    geo=dict(np.load(BASE/'investigation-existing/sampled-geometry.npz'))
    reports={}
    for arm in ('near6','near12','near32'):
        max_donors=int(arm[4:]);folder=OUT/f'diagnostics/{arm}'
        row=read(folder/'samples.json')[0];meta=row['neighbors']
        assert meta['sampleCount']==target_count and meta['sampleStride']==old['sampleStride']
        ids=np.fromfile(folder/'neighbors-00.u32','<u4').reshape(target_count,6)
        valid=ids!=0xffffffff;safe=np.where(valid,ids,0).astype('i8')
        x,y,view=helper.coords(safe)
        assert np.array_equal(valid.sum(1),np.minimum(6,g['eligible']))
        assert not np.any(valid[:,1:]&~valid[:,:-1])
        for i in range(1,6):assert not np.any(valid[:,i]&np.any(ids[:,i,None]==ids[:,:i],axis=1))
        width=np.minimum(g['end']-g['first'],max_donors+1)
        desired=np.maximum(own-width//2,0)
        first=np.clip(desired,g['first'],g['end']-width);end=first+width
        assert np.all(((view>=first[:,None])&(view<end[:,None])&(view!=own[:,None]))[valid])
        assert np.all((y==g['y'][:,None])[valid])
        ex=np.floor(g['x'].astype('f4')[:,None]+g['shear'][:,None]*(view-own[:,None]).astype('f4')+np.float32(.5)).astype('i8')
        assert np.all((x==ex)[valid])
        if max_donors==6:
            for i in range(target_count):
                expected=[v for v in range(int(first[i]),int(end[i])) if v!=own[i]]
                assert sorted(view[i,valid[i]].tolist())==expected
        stats=row['statistics'];assert stats['neighborOutOfBounds']==expected_empty
        assert stats['neighborProposalSlots']==NPIX*6
        d,obj,pos,normal=helper.hit(safe.reshape(-1))
        obj=obj.reshape(target_count,6);pos=pos.reshape(target_count,6,3);normal=normal.reshape(target_count,6,3)
        plane=(obj==geo['object'][:,None])&(np.sum(normal*geo['normal'][:,None,:],axis=2)>.999)
        distance=abs(view-own[:,None]);world_distance=np.linalg.norm(pos-geo['position'][:,None,:],axis=2)
        records={}
        for name,mask in [('all',np.ones(target_count,bool)),('eligible65',g['eligible']==65)]:
            selected=valid&mask[:,None]
            records[name]=dict(meanViewGap=float(distance[selected].mean()),samePlaneFraction=float(plane[selected].mean()),
                worldDistanceMeters=helper.pct(world_distance[selected]))
        reports[arm]=dict(validationsPassed=True,records=records,fullFrameValidFraction=stats['neighborAcceptedSlots']/stats['neighborProposalSlots'],
           positiveForwardShiftsPerTarget=stats['reuseForwardPositive']/NPIX,
           conditionalPositiveForwardFraction=stats['reuseForwardPositive']/stats['reuseForwardShifts'],statistics=stats)
    write(DEST/'donor-audit.json',reports)
    return reports


def figure(results,comparisons):
    fig,axes=plt.subplots(1,2,figsize=(12,5),layout='constrained')
    sets=[(['inbounds','near32','near12','near6'],'spatial','Original StandardMaterial scene'),
          (['diffuse_all','diffuse_near6'],'diffuse_spatial','Lambertian material control')]
    labels={'inbounds':'All in-bounds views','near32':'Closest 32 eligible donors','near12':'Closest 12 eligible donors','near6':'Closest 6 eligible donors','diffuse_all':'All in-bounds views','diffuse_near6':'Closest 6 eligible donors'}
    for ax,(arms,base,title) in zip(axes,sets):
        for i,a in enumerate(arms):
            row=comparisons[a+'/'+base]['full'];r=(row['ratio']-1)*100;lo,hi=(np.array(row['ci95'])-1)*100
            ax.errorbar(r,i,xerr=[[r-lo],[hi-r]],fmt='o',color='#247baf',capsize=4)
            ax.annotate(f'{r:+.2f}%',(r,i),xytext=(0,9),textcoords='offset points',ha='center')
        ax.axvline(0,color='#888',lw=.8);ax.set_yticks(range(len(arms)),[labels[a] for a in arms]);ax.invert_yaxis()
        ax.set_xlabel('MSE change versus same-scene spatial-only (%)\n95% paired bootstrap interval');ax.set_title(title);ax.margins(y=.25);ax.set_xlim(-16,11)
    fig.suptitle('Distance controls · six angular proposals · no same-view fallback · eight paired seeds')
    fig.savefig(DEST/'distance-controls.png',dpi=180);plt.close(fig)


def main():
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--partial',action='store_true');args=parser.parse_args()
    helper,g,masks=setup(args.partial);r=scores(g,masks,args.partial)
    if args.partial:
        print('Completed scoring: '+', '.join(r),flush=True)
        return
    c=compare(r);d=diagnostics(helper,g)
    reference=read(OUT/'reference.json')
    fractions={k:reference['noise'][k]/min(r[a]['full'][field] for a in ARMS if a.startswith('diffuse'))
        for k,field in [('RMSE','meanRMSE'),('relRMSE','meanRelRMSE')]}
    write(DEST/'reference-noise-check.json',dict(spp=reference['spp'],fractions=fractions,passed=all(v<=.05 for v in fractions.values())))
    assert all(v<=.05 for v in fractions.values()),('Lambertian reference needs more samples',fractions)
    figure(r,c)
    write(DEST/'completion.json',dict(complete=True,analyzerSHA256=sha(Path(__file__)),referenceNoiseGatePassed=True,donorAuditPassed=True))
    print(json.dumps({k:v['full'] for k,v in c.items()},indent=2),flush=True)


if __name__=='__main__':main()
