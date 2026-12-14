"""Five-second spatial-only Cornell control: indirect output, 32 initial trees.

Frozen diagnostic runtime; no production shader edits. Includes standard
Reconnection/Hybrid and separately labeled Hybrid decoupled shading.
"""
import argparse
import copy
import difflib
import math
from pathlib import Path
import shutil
import statistics as st
import traceback
import numpy as np
import OpenEXR
import single_view_accumulated as a
import single_view_equal_time as common

ROOT=a.ROOT
OUT=ROOT/'build/single-view-indirect-gris/20261013'
HISTORY=ROOT/'build/primary-emission-shift-radius/20261013'
ARMS={
    'Reconnection32':(True,32,dict(shiftMapping='Reconnection',useDecoupledShading=False)),
    'Hybrid32':(True,32,dict(shiftMapping='Hybrid',useDecoupledShading=False)),
    'Hybrid32-decoupled':(True,32,dict(shiftMapping='Hybrid',useDecoupledShading=True)),
}
read,write,sha=a.read,a.write,a.sha


def rgb(path,dimensions=None):
    with OpenEXR.File(str(path)) as f:im=next(iter(f.channels().values())).pixels[...,:3].copy()
    assert np.isfinite(im).all() and im.min()>=0,path
    if dimensions:assert im.shape==(dimensions[1],dimensions[0],3)
    return im


class Config:
    def config(self,reuse,spp,phase,small=False,**kwargs):
        cfg=copy.deepcopy(read(OUT/'base-config.json'))
        cfg.update(phase=phase,dimensions=[65,33] if small else [1920,1080],scene=str(OUT/'cornell_box.pyscene'))
        cfg['camera']['aspectRatio']=cfg['dimensions'][0]/cfg['dimensions'][1]
        cfg['options'].update(samplesPerPixel=spp,useReSTIRPT=reuse,fixedSeed=900000)
        cfg['options']['reSTIRPathTracingOptions'].update(sampleDI=False,useTemporalResampling=False,
            useSpatialResampling=True,spatialIterations=3,spatialNeighborCount=6,spatialGatherRadius=10,
            usePairedNeighbors=False,useDecoupledShading=False)
        return cfg


def patch_shader(runtime,mode):
    p=runtime/'shaders/RenderPasses/PathTracer/PathTracer.slang'
    before=p.read_text();s=before
    comparisons=['> 2','> 1','> 2'] if mode=='indirect' else ['<= 2','<= 1','<= 2']
    for old,comparison in zip(['addToPathContribution(path, misWeight * bsdfProperties.emission);',
                              'addToPathContribution(path, Lr / pdfWarpFactor);',
                              'addToPathContribution(path, emitterRadiance);'],comparisons):
        assert s.count(old)==1,old
        s=s.replace(old,'#if !USE_RESTIRPT\n        if (path.getVertexIndex() '+comparison+')\n#endif\n        '+old)
    if mode=='indirect':
        old='float3 color = path.restirPTData.pathL0;';assert s.count(old)==1
        s=s.replace(old,'float3 color = float3(0.f); // Indirect-only diagnostic: sampleDI must be false.')
    p.write_text(s,encoding='utf-8')
    (OUT/(mode+'-only.patch')).write_text(''.join(difflib.unified_diff(before.splitlines(True),s.splitlines(True),fromfile='original/PathTracer.slang',tofile=mode+'/PathTracer.slang')))


def prepare():
    a.OUT=OUT;a.BASE=OUT;a.ARMS=ARMS;a.rgb=rgb
    OUT.mkdir(parents=True,exist_ok=True)
    if not (OUT/'manifest.json').exists():
        assert shutil.disk_usage(OUT).free>15*(1<<30)
        a.progress('Freezing indirect-only runtime and experiment inputs')
        m=read(HISTORY/'manifest.json')
        for rel,digest in m['frozenHashes'].items():assert sha(HISTORY/rel)==digest,rel
        for folder in ['runtime','source']:shutil.copytree(HISTORY/folder,OUT/folder,ignore=common.IGNORE)
        for name in ['cornell_box.pyscene','emitter-only.pyscene']:shutil.copy2(HISTORY/name,OUT/name)
        write(OUT/'base-config.json',read(HISTORY/'configs.json')['sv-hybrid10'])
        shutil.copy2(HISTORY/'validation/replay-lf-pt/device.json',OUT/'device.json')
        (OUT/'scripts').mkdir(exist_ok=True)
        for p in [Path(__file__),Path(a.__file__),Path(common.__file__),a.WORKER]:shutil.copy2(p,OUT/'scripts'/p.name)
        patch_shader(OUT/'runtime','indirect')
        plan=dict(budgetMs=5000,trials=8,dimensions=[1920,1080],arms=ARMS,
            ptPilotCandidatesSPP=[32,64,128],budgetToleranceFraction=.05,
            accumulation=dict(enabled=True,precisionMode='Double',autoReset=False,maxFrameCount=0,outputFormat='RGBA32Float'),
            independentTrialSeedStarts=[200000000+1000000*i for i in range(8)],
            referenceHalfSeedStarts=[300000000,400000000],referenceTotalSPPStages=[262144,1048576],
            referenceNoiseMSETargetFraction=.0025,
            scope='Indirect-only output; emission and first-surface direct contributions excluded. Their sampling/ray costs remain in both methods. No temporal reuse; each estimate has fresh seeds. 5s warmed rendering includes VBuffer, transport, reuse, GPU double accumulation and wait; excludes setup/capture.',
            grayscale='BT.709 Y=.2126R+.7152G+.0722B. Report reference-based grayscale MSE and empirical per-pixel variance across eight independent accumulated trials separately.',
            referencePolicy='Fresh indirect-only PT halves, disjoint from quality seeds. Extend for RGB and grayscale noise checks; report limits honestly.')
        write(OUT/'plan.json',plan)
        hashes={str(p.relative_to(OUT)):sha(p) for folder in ['runtime','source','scripts'] for p in common.files(OUT/folder)}
        for name in ['base-config.json','cornell_box.pyscene','emitter-only.pyscene','plan.json','indirect-only.patch']:hashes[name]=sha(OUT/name)
        write(OUT/'manifest.json',dict(status='prepared',frozenHashes=hashes,controllerSources={str(Path(p).resolve()):sha(Path(p)) for p in [__file__,a.__file__,common.__file__]},sourceCampaign=str(HISTORY)))
    m=read(OUT/'manifest.json')
    for p,digest in m['controllerSources'].items():assert sha(Path(p))==digest,p
    return Config(),read(OUT/'plan.json')


def validation(c,plan):
    a.validate(c,plan)
    if (OUT/'indirect-validation.json').exists():return
    checks=[]
    for name,arm in [('PT',(False,128,{})),*ARMS.items()]:
        cfg=a.config(c,plan,arm,'quality',small=True,frameCount=4,seedStart=520000000)
        cfg['scene']=str(OUT/'emitter-only.pyscene')
        folder=a.worker('indirect-validation/emitter-'+name,cfg)
        im=rgb(folder/read(folder/'result.json')['images']['AccumulatePass.output'])
        assert np.all(im==0),name
        checks.append(dict(arm=name,emitterOnlyZero=True))
    # Complementary PT outputs must reconstruct the full image for identical paths.
    cfg=a.config(c,plan,(False,128,{}),'quality',small=True,frameCount=4,seedStart=530000000)
    im={}
    for mode in ['indirect','direct','full']:
        if mode=='indirect':base=OUT
        else:
            base=OUT/('validation-runtime-'+mode)
            if not (base/'runtime').exists():
                base.mkdir(exist_ok=True);shutil.copytree(HISTORY/'runtime',base/'runtime',ignore=common.IGNORE)
                shutil.copy2(OUT/'device.json',base/'device.json')
                if mode=='direct':patch_shader(base/'runtime','direct')
        a.BASE=base
        folder=a.worker('indirect-validation/partition-'+mode,cfg)
        im[mode]=rgb(folder/read(folder/'result.json')['images']['AccumulatePass.output']).astype('f8')
    a.BASE=OUT
    np.testing.assert_allclose(im['direct']+im['indirect'],im['full'],rtol=3e-6,atol=2e-5)
    checks.append(dict(partitionMaxAbs=float(abs(im['direct']+im['indirect']-im['full']).max())))
    write(OUT/'indirect-validation.json',dict(passed=True,checks=checks))


def render(c,plan):
    costs={}
    for spp in plan['ptPilotCandidatesSPP']:
        folder=a.worker('pilots/pt'+str(spp),a.config(c,plan,(False,spp,{}),'pilot'))
        costs[spp]=read(folder/'calibration.json')['meanMs']/spp
    spp=min(costs,key=costs.get);write(OUT/'pt-selection.json',dict(chosenSPP=spp,millisecondsPerSPP=costs))
    arms=dict(ARMS,PT=(False,spp,{}));selected={}
    for trial,seed in enumerate(plan['independentTrialSeedStarts']):
        names=list(arms);rotation=trial%len(names);names=names[rotation:]+names[:rotation]
        for name in names:
            cfg=a.config(c,plan,arms[name],'quality',seedStart=seed)
            for attempt in range(3):
                folder=a.worker(f'quality/trial{trial}/{name}-attempt{attempt}',cfg)
                result=read(folder/'result.json')
                if abs(result['renderMs']/5000-1)<=.05:break
                cfg['frameCount']=max(1,round(result['frames']*5000/result['renderMs']))
                # A failed run is calibration only; retry on a fresh disjoint block.
                cfg['seedStart']=seed+(attempt+1)*100000
            else:raise RuntimeError('Timing tolerance failed: '+name)
            selected.setdefault(name,[]).append(str(folder.relative_to(OUT)))
            write(OUT/'quality-selection.json',selected)
            a.progress(f'{name} trial {trial+1}/8: {result["frames"]} frames in {result["renderMs"]/1000:.3f}s')


def score(spp,ref,ha,hb):
    result=a.score(spp,ref,ha,hb);Y=lambda im:im@np.array([.2126,.7152,.0722])
    yr=Y(ref);ya=Y(ha);yb=Y(hb);noise=(ha-hb)/2
    for name,row in result['arms'].items():
        ys=[]
        for tr in row['trials']:
            folder=OUT/tr['folder'];rr=read(folder/'result.json');im=rgb(folder/rr['images']['AccumulatePass.output']).astype('f8');y=Y(im);ys.append(y)
            tr['grayMSE']=float(np.mean((y-yr)**2));tr['grayRMSE']=math.sqrt(tr['grayMSE'])
            tr['graySplitMSE']=float(np.mean((y-ya)*(y-yb)))
            tr['paperMAPE']=float(np.mean(abs(im-ref)/(yr[...,None]+.01*yr.mean())))
        row['grayMSE']=st.mean(t['grayMSE'] for t in row['trials'])
        row['grayRMSE']=st.mean(t['grayRMSE'] for t in row['trials'])
        row['grayVariance']=float(np.var(np.stack(ys),axis=0,ddof=1).mean())
        row['grayMeanImageMSE']=float(((np.mean(ys,axis=0)-yr)**2).mean())
        row['grayTimeMSE']=st.mean(t['renderMs']*t['grayMSE'] for t in row['trials'])
        row['grayTimeVariance']=row['meanTimeMs']*row['grayVariance']
        row['paperMAPE']=st.mean(t['paperMAPE'] for t in row['trials'])
    bestgray=min(row['grayMSE'] for row in result['arms'].values())
    result['reference']['grayNoiseMSE']=float(np.mean(((ya-yb)/2)**2))
    result['reference']['grayNoiseMSEFractionOfBest']=result['reference']['grayNoiseMSE']/bestgray
    den=ref+.01*ref.mean()
    rn=float(np.sqrt(np.mean((noise/den)**2)))
    result['reference']['relativeNoiseRMSFractionOfBest']=rn/min(row['mean']['relRMSE'] for row in result['arms'].values())
    write(OUT/f'results-{spp}.json',result)
    return result


def report(result):
    lines=['# Spatial-only single-view indirect Cornell control','',read(OUT/'plan.json')['scope'],'',
           '1920x1080, 32 initial trees, 3 spatial rounds, 6 disk proposals, radius 10, center pinhole rays, three-bounce limits. Standard Reconnection and Hybrid shading are the paper-aligned controls; Hybrid decoupled shading is a separate modern control. This is Falcor 9, not an exact reproduction of the 2022 implementation.','',
           '| Method | Time s | Mean frames / total initial paths per pixel | RGB RMSE | relRMSE | MAPE % | Gray MSE | Gray variance |',
           '|---|---:|---|---:|---:|---:|---:|---:|']
    for name,r in result['arms'].items():
        e=r['mean'];lines.append(f"| {name} | {r['meanTimeMs']/1000:.4f} | {st.mean(t['frames'] for t in r['trials']):.1f} / {st.mean(t['initialPathsPerPixel'] for t in r['trials']):.1f} | {e['RMSE']:.6f} | {e['relRMSE']:.6f} | {100*e['MAPE']:.4f} | {r['grayMSE']:.8g} | {r['grayVariance']:.8g} |")
    lines+=['','Eight independent accumulated trials per method. PT SPP per frame selected by pilot time/sample, before scoring. Actual times include accumulation; every accepted trial is within 5% of 5 seconds. Any timing retry uses a fresh seed block.','',
            '| Method | t RMSE² | t relRMSE² | t MAPE² | Ratios to PT: RMSE / relRMSE / MAPE | Gray t MSE ratio |',
            '|---|---:|---:|---:|---|---:|']
    for name,r in result['arms'].items():
        e=r['timeError'];rat=' / '.join(f"{r['timeErrorRatioVsPT'][k]:.3f}" for k in a.METRICS)
        lines.append(f"| {name} | {e['RMSE']:.6g} | {e['relRMSE']:.6g} | {e['MAPE']:.6g} | {rat} | {r['grayTimeMSE']/result['arms']['PT']['grayTimeMSE']:.3f} |")
    lines+=['','RGB metrics use all pixel/channel values: epsilon=.01*mean(reference RGB); RMSE=sqrt(mean(error²)); relRMSE=sqrt(mean((error/(R+epsilon))²)); MAPE=mean(abs(error)/(R+epsilon)). Time-error=mean(trial ms * metric²), fractional MAPE; MAPE time-error is heuristic.','',
            'Grayscale uses BT.709 luminance. Gray MSE is error against the reference; Gray variance is the spatial mean of per-pixel sample variance across eight accumulated trials (denominator 7), not spatial variation of the scene or error image. The variance measure is reference-free but has finite-trial uncertainty. Gray mean-image MSE includes residual variance and is not a pure bias estimate. Paper-style RGB absolute error normalized by grayscale reference is separately recorded as paperMAPE in results.json.','',
            'Reference: '+str(result['reference']),'',
            'Indirect-only validation includes an emitter-only scene giving zero output, complementary PT direct+indirect matching full output, GPU versus CPU RGB accumulation and reset/seed replay. Output isolation retains original transport and DI tracing costs in every method. Final reference and all measured outputs use the same isolated runtime. Production sources are unchanged.','']
    (OUT/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8')


def main(mode):
    c,plan=prepare();validation(c,plan)
    if mode=='validate':return
    render(c,plan)
    for spp in plan['referenceTotalSPPStages']:
        result=score(spp,*a.make_reference(c,plan,spp))
        q=result['reference'];a.progress(f'Reference {spp}: RGB noise MSE fraction {q["noiseMSEFractionOfBest"]:.4f}; gray {q["grayNoiseMSEFractionOfBest"]:.4f}')
        if max(q['noiseMSEFractionOfBest'],q['grayNoiseMSEFractionOfBest'])<=.0025 and q['relativeNoiseRMSFractionOfBest']<=.05:break
    write(OUT/'results.json',result);report(result)
    m=read(OUT/'manifest.json')
    for rel,digest in m['frozenHashes'].items():assert sha(OUT/rel)==digest,rel
    for path,digest in m['controllerSources'].items():assert sha(Path(path))==digest,path
    m.update(status='complete',frozenInputsUnchanged=True);write(OUT/'manifest.json',m)
    a.progress('Complete',status='complete')


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('mode',choices=['validate','run']);args=parser.parse_args()
    try:main(args.mode)
    except BaseException:
        write(OUT/'failure.json',dict(traceback=traceback.format_exc()));raise
