"""Compare compact RGB anchor reuse/final copying with native gated-disk LF."""
import argparse
import copy
import os
from pathlib import Path
import shutil
import subprocess
import xml.etree.ElementTree as ET
import numpy as np
import benchmark_lf_point_primary_cache as common
from gris_1_tree_equal_time import PrimaryScorer, METRICS

ROOT=common.ROOT
OUT=ROOT/'build/lf-anchor-rgb-copy/20261013/campaign-v2'
ORIGINAL=common.ORIGINAL
read,write,rgb=common.read,common.write,common.rgb


def config(anchor=False):
    cfg=common.config(True)
    lf=cfg['options']['lightFieldOptions']
    lf.update(repurposing=anchor,repurposingMode='AnchorRGBCopy' if anchor else 'Shift',
              compactAnchorTracing=True,repurposeGratingUnits=2,anchorWeights=[1.,1.,1.])
    return cfg


def setup():
    common.OUT=OUT
    common.freeze()
    shutil.copy2(Path(__file__),OUT/Path(__file__).name)


def check_stats(folder,anchor,known_inverse_counts=None):
    for row in read(folder/'samples.json'):
        s=row['statistics']; n=s['groups'] if anchor else s['targets']
        trees=read(folder/'settings.json')['options']['samplesPerPixel']
        assert s['reuseTargets']==n and s['freshPaths']==n*trees
        assert s['anchorShifts']==s['temporalDomains']==0
        assert s['reservoirBankBytes']==n*96*4
        assert s['compatibilityHitBytes'] in (0,n*24)
        assert s['pointPrimaryHitCacheBytes'] in (0,n*16)
        assert s['reuseTargetFunction']==('LuminanceRGB' if anchor else 'OwningChannel')
        for k in ('reuseInverseFailures','reuseIdentityFailures'):
            expected=known_inverse_counts.get(row['seed'],0) if known_inverse_counts and k=='reuseInverseFailures' else 0
            assert s[k]==expected,(k,s[k],expected)


def anchor_oracle(folder):
    records=[]
    cfg=read(folder/'settings.json'); w,h=cfg['dimensions']
    for row in read(folder/'samples.json'):
        n=row['neighbors']; p=folder/Path(n['path']).name
        anchors=np.fromfile(str(p)+'.anchors.u32',dtype='<u4')
        group=np.fromfile(str(p)+'.target-groups.u32',dtype='<u4')
        reservoir=np.fromfile(str(p)+'.reservoirs.bin',dtype='<u4').reshape(-1,n['reservoirStride']//4)
        di=np.fromfile(str(p)+'.separate-di.f32',dtype='<f4').reshape(-1,4)[:,:3]
        assert len(anchors)==row['statistics']['groups']
        assert np.array_equal(group[anchors],np.arange(len(anchors)))
        positive=reservoir.view('<f4')[:,5]>0
        assert np.array_equal(reservoir[positive,0],anchors[positive]), 'Reservoir no longer lives at its active anchor'
        assert (reservoir[:,1:4]==0).all(), 'Point sample has filter jitter'
        f=reservoir.view('<f4')
        indirect=f[:,6:9]*f[:,5,None]
        final=di+indirect
        expected=final[group,np.arange(len(group))%3].reshape(h,w,3)
        image=rgb(folder/row['image'])
        assert np.allclose(image,expected,atol=2e-6,rtol=2e-6), float(np.max(abs(image-expected)))
        assert np.isfinite(final).all() and (di>=0).all() and (indirect>=0).all()
        assert np.count_nonzero(di)>0 and np.count_nonzero(indirect)>0
        selected=np.fromfile(p,dtype='<u4').reshape(n['rounds'],n['sampleCount'],n['slots'])
        valid=selected!=0xffffffff
        assert (selected[valid]<len(anchors)).all()
        central=anchors[np.arange(n['sampleCount'])*n['sampleStride']][None,:,None]
        src=anchors[np.where(valid,selected,0)]
        dist2=((src.astype(np.int64)%(3*w)-central.astype(np.int64)%(3*w))/3.)**2+(src//(3*w)-central.astype(np.int64)//(3*w))**2
        assert (dist2[valid]<=cfg['options']['lightFieldOptions']['spatialRadius']**2+1e-5).all()
        if cfg['options']['lightFieldOptions']['randomDiskGeometry']=='SingleView':
            target=np.fromfile(str(p)+'.compat-target.f32',dtype='<f4').reshape(n['sampleCount'],6)
            source=np.fromfile(str(p)+'.compat-source.f32',dtype='<f4').reshape(*selected.shape,6)
            cam=np.array(read(folder/'configuration.json')['camera']['position'],dtype=np.float32)
            td=np.linalg.norm(target[:,:3]-cam,axis=-1)[None,:,None]
            sd=np.linalg.norm(source[...,:3]-cam,axis=-1)
            normal=(target[None,:,None,3:]*source[...,3:]).sum(axis=-1)
            good=(normal>=.5)&(abs(td-sd)<.1*td)&((target[:,3:]**2).sum(axis=-1)[None,:,None]>0)&((source[...,3:]**2).sum(axis=-1)>0)
            assert good[valid].all()
        records.append(dict(seed=row['seed'],maxCopyDifference=float(abs(image-expected).max()),
            groups=len(anchors),accepted=int(valid.sum()),positiveDI=int(np.count_nonzero(di)),
            positiveIndirect=int(np.count_nonzero(indirect)),geometryPassed=True))
    return records


def inverse_probes():
    for cache in (True,False):
        cfg=config(True);cfg['dimensions']=[144,256];cfg['seeds']=[204729]
        cfg['options']['samplesPerPixel']=4
        cfg['options']['lightFieldOptions'].update(neighborDiagnosticSamples=65536,measureReuseSuccess=True,
            validateTransport=True,cachePointPrimaryHits=cache)
        common.run('inverse-probe/'+('cache' if cache else 'trace'),cfg)
    cfg=config(False);cfg['dimensions']=[144,256];cfg['seeds']=[204729]
    cfg['options']['samplesPerPixel']=4
    cfg['options']['lightFieldOptions'].update(measureReuseSuccess=True,validateTransport=True)
    common.run('inverse-probe/baseline',cfg)


def smoke():
    inverse_probes()
    checks={}; folders={}
    for name in ('gated','ungated','uncached','multi-tree'):
        cfg=config(True); cfg['dimensions']=[144,256];cfg['seeds']=[100000,204729]
        lf=cfg['options']['lightFieldOptions']
        lf.update(neighborDiagnosticSamples=65536,measureReuseSuccess=True,validateTransport=True)
        if name=='ungated': lf['randomDiskGeometry']='None'
        if name=='uncached': lf['cachePointPrimaryHits']=False
        if name=='multi-tree': cfg['options']['samplesPerPixel']=4
        folder=common.run('validation/'+name,cfg);folders[name]=folder
        check_stats(folder,True,{204729:4} if name=='multi-tree' else None)
        checks[name]=anchor_oracle(folder)
        write(OUT/'validation.json',checks)
    equality=common.compare(folders['gated'],folders['uncached'])
    assert equality['allBitwiseEqual']
    checks['cacheEquivalence']=equality
    # Gating must only reject committed proposals, never change or refill one.
    for gated,ungated in zip(read(folders['gated']/'samples.json'),read(folders['ungated']/'samples.json')):
        def ids(folder,row): return np.fromfile(folder/Path(row['neighbors']['path']).name,dtype='<u4')
        a=ids(folders['gated'],gated);b=ids(folders['ungated'],ungated)
        assert np.all((a==0xffffffff)|(a==b))
    checks['gatingOnlyRejects']=True
    # Do not hide the four-tree numerical failures or relax the transport test.
    # The same initial source (76955) fails identity evaluation in the baseline.
    old=read(OUT/'inverse-probe/baseline/samples.json')[0]['statistics']
    assert old['identityFailures']==2 and old['reuseInverseFailures']==12
    assert old['initialIdentityDiagnostics']['8'][3]==76955
    comparison=common.compare(OUT/'inverse-probe/cache',OUT/'inverse-probe/trace')
    assert comparison['allBitwiseEqual']
    checks['multiTreeKnownLimitation']=dict(seed=204729,sourceTarget=76955,anchorInverseFailures=4,
        baselineIdentityFailures=old['identityFailures'],baselineReuseInverseFailures=old['reuseInverseFailures'],
        cachedVersusTraced=comparison,initialBaselineSource=old['initialIdentityDiagnostics']['8'],
        initialBaselineReevaluation=old['initialIdentityDiagnostics']['9'],
        note='Existing near-singular shift evaluation (reconnectionJacobian=1351676288). One-tree checks remain strict at zero failures.')
    write(OUT/'validation.json',checks)


def native():
    ref=read(ORIGINAL/'reference.json')
    assert common.sha(ORIGINAL/'reference-16384spp.npy')==ref['sha256']
    scorer=PrimaryScorer(np.load(ORIGINAL/'reference-16384spp.npy'),ref['protocol'])
    rows={}
    for name,anchor in [('baseline',False),('anchor',True)]:
        folder=common.run('quality/'+name,config(anchor));check_stats(folder,anchor)
        if not anchor:
            equal=common.compare(folder,ORIGINAL/'quality/gated-1')
            write(OUT/'baseline-regression.json',equal);assert equal['allBitwiseEqual']
        rows[name]=[]
        for row in read(folder/'samples.json'):
            image=rgb(folder/row['image'])
            rows[name].append(dict(seed=row['seed'],image=str(folder/row['image']),**scorer(image)))
        write(OUT/'quality.json',dict(reference=ref,rows=rows))


def profile():
    orders=[('baseline-coarse','anchor-coarse','anchor-fine','baseline-fine'),
            ('anchor-fine','baseline-fine','baseline-coarse','anchor-coarse'),
            ('anchor-coarse','baseline-coarse','baseline-fine','anchor-fine')]
    for i,order in enumerate(orders,1):
        for name in order:
            cfg=config(name.startswith('anchor'))
            cfg.update(phase='profile',seeds=[],validationCapture=False)
            cfg['options']['lightFieldOptions']['profileReuseStages']=name.endswith('fine')
            folder=common.run(f'profile/{name}-{i}',cfg)
            assert read(folder/'profile.json')['frame_count']==32


def native_diagnostic():
    # Untimed native capture isolates active-anchor error from copy reconstruction.
    cfg=config(True);cfg['seeds']=[100000]
    cfg['options']['lightFieldOptions']['neighborDiagnosticSamples']=8192
    folder=common.run('native-diagnostic',cfg)
    check_stats(folder,True)
    oracle=anchor_oracle(folder)
    row=read(folder/'samples.json')[0]
    image=rgb(folder/row['image'])
    original=read(OUT/'quality/anchor/samples.json')[0]
    assert np.array_equal(image,rgb(OUT/'quality/anchor'/original['image']))
    p=folder/Path(row['neighbors']['path']).name
    anchors=np.fromfile(str(p)+'.anchors.u32',dtype='<u4')
    groups=np.fromfile(str(p)+'.target-groups.u32',dtype='<u4')
    target=np.arange(len(groups),dtype=np.int64)
    source=anchors[groups].astype(np.int64)
    active=target==source
    ref=np.load(ORIGINAL/'reference-16384spp.npy').reshape(-1).astype(np.float64)
    eps=read(ORIGINAL/'reference.json')['protocol']['mape_floor']
    baseline=read(OUT/'quality/baseline/samples.json')[0]
    base=rgb(OUT/'quality/baseline'/baseline['image']).reshape(-1).astype(np.float64)
    a=image.reshape(-1).astype(np.float64)
    result=dict(seed=100000,oracle=oracle,diagnosticsBitwiseUnchanged=True,regions={})
    for name,mask in [('activeAnchorSubpixels',active),('copiedSubpixels',~active),('all',np.ones(len(active),dtype=bool))]:
        result['regions'][name]=dict(count=int(mask.sum()),fraction=float(mask.mean()))
        for method,z in [('baseline',base),('anchor',a)]:
            d=(z-ref)[mask];den=(ref+eps)[mask]
            result['regions'][name][method]=dict(rmse=float(np.sqrt(np.mean(d*d))),
                relrmse=float(np.sqrt(np.mean((d/den)**2))),mape=float(np.mean(np.abs(d)/den)))
    e=(a-ref)**2
    result['copiedSubpixelMSEShare']=float(e[~active].sum()/e.sum())
    result['brightMismatchMSEShare']=float(e[(ref>10)|(a>10)].sum()/e.sum())
    di=np.fromfile(str(p)+'.separate-di.f32',dtype='<f4').reshape(-1,4)[:,:3]
    copied_di=di[groups,target%3]
    result['brightCopiedDIOnDarkReference']=dict(thresholdDI=10.,thresholdReference=1.,
        count=int(np.count_nonzero((copied_di>10)&(ref<1))),
        mseShare=float(e[(copied_di>10)&(ref<1)].sum()/e.sum()))
    width=cfg['dimensions'][0]
    distance=np.sqrt(((target%(width*3)-source%(width*3))/3.)**2+(target//(width*3)-source//(width*3))**2)
    result['copyDistancePanelPixels']=dict(mean=float(distance[~active].mean()),
        p50=float(np.percentile(distance[~active],50)),p95=float(np.percentile(distance[~active],95)),
        p99=float(np.percentile(distance[~active],99)),max=float(distance.max()))
    write(OUT/'copy-error-diagnostic.json',result)


def unit_tests():
    busy=subprocess.run(['powershell','-NoProfile','-Command',
        '@(Get-Process Mogwai,FalcorTest -ErrorAction SilentlyContinue).Id'],capture_output=True,text=True)
    assert not busy.stdout.strip(),'Another renderer is running'
    folder=OUT/'unit-tests';folder.mkdir(exist_ok=True)
    cpu=['LightFieldAnchorRGBCopyOptions','LightFieldOptions','LightFieldGrouping']
    gpu=['LightFieldNativeAddressing','LightFieldCameraInterlaced','LightFieldCameraQuilt',
         'LightFieldInitialTrees','LightFieldSingleViewDisk','LightFieldReuseEstimator','LightFieldFilterNormalization']
    for name in cpu+gpu:
        report=folder/(name+'.xml')
        if not report.exists():
            pattern='^'+name+(' (D3D12)' if name in gpu else '')+'$'
            command=[str(OUT/'runtime/FalcorTest.exe'),'--test-case',pattern,
                '--xml-report',str(report)]
            if name in gpu:command+=['--device-type','d3d12']
            env=dict(os.environ,FALCOR_DEVMODE='0')
            with (folder/(name+'.log')).open('w') as log:
                completed=subprocess.run(command,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=180)
            assert completed.returncode==0,name
        t=ET.parse(report)
        assert len(t.findall('.//testcase'))==1 and not t.findall('.//failure') and not t.findall('.//error') and not t.findall('.//skipped'),name
        print('PASS',name,flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['smoke','native','profile','diagnostic','tests','all']);a=p.parse_args()
    setup()
    if a.phase in ('smoke','all'):smoke()
    if a.phase in ('native','all'):native()
    if a.phase in ('profile','all'):profile()
    if a.phase in ('diagnostic','all'):native_diagnostic()
    if a.phase in ('tests','all'):unit_tests()
    manifest=read(OUT/'manifest.json')
    assert manifest['runtimeHashes']==common.runtime_hashes(OUT/'runtime')
    manifest.update(status='completed-'+a.phase,runtimeUnchanged=True)
    write(OUT/'manifest.json',manifest)
    write(OUT/'progress.json',dict(running=None,completed=a.phase))
    print('COMPLETE',a.phase,flush=True)


if __name__=='__main__':main()
