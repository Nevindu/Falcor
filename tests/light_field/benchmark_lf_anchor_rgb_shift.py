"""Frozen Cornell campaign for post-reuse anchor shifting and per-target DI."""
import argparse
import copy
import shutil
import subprocess
import os
import xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np
import benchmark_lf_anchor_rgb_copy as previous
import benchmark_lf_point_primary_cache as common
from gris_1_tree_equal_time import PrimaryScorer, METRICS

ROOT=common.ROOT
OUT=ROOT/'build/lf-anchor-rgb-shift/20261013/campaign-v2'
OLD=previous.OUT
read,write,rgb=common.read,common.write,common.rgb

def config(name):
    cfg=previous.config(name!='baseline')
    if name=='shift':cfg['options']['lightFieldOptions']['repurposingMode']='AnchorRGBShift'
    return cfg

def setup():
    common.OUT=OUT;common.freeze()
    shutil.copy2(Path(__file__),OUT/Path(__file__).name)

def check_stats(folder,name,expected_reuse=None):
    cfg=read(folder/'settings.json');trees=cfg['options']['samplesPerPixel']
    for row in read(folder/'samples.json'):
        s=row['statistics'];n=s['targets'] if name=='baseline' else s['groups']
        assert s['reuseTargets']==n and s['freshPaths']==n*trees
        assert s['reservoirBankBytes']==n*96*4
        hit_count=s['targets'] if name in ('baseline','shift') else n
        assert s['pointPrimaryHitCacheBytes']==(hit_count*16 if cfg['options']['lightFieldOptions']['cachePointPrimaryHits'] else 0)
        if name!='baseline':
            assert s['reuseInverseFailures']==(expected_reuse or {}).get(row['seed'],0),s
            assert s['reuseIdentityFailures']==s['inverseFailures']==0,s
        assert s['finalIndirectBytes']==(s['targets']*4 if name=='shift' else 0)
        assert s['destinationDITargets']==(s['targets']-n if name=='shift' else 0)
        if name!='shift':assert s['anchorShifts']==0

def data(folder,row,suffix,dtype='<f4'):
    return np.fromfile(str(folder/Path(row['neighbors']['path']).name)+suffix,dtype=dtype)

def frozen_run(cfg,name):
    control=OUT/('validation/frozen-'+name+'-control')
    if not (control/'completion.json').exists():
        assert not control.exists();control.mkdir(parents=True)
        write(control/'settings.json',cfg)
        env={k:v for k,v in os.environ.items() if not k.startswith(('LF_','SV_EQUAL_TIME'))}
        env.update(LF_EQUAL_TIME_OUTPUT=str(control),LF_EQUAL_TIME_SETTINGS=str(control/'settings.json'),FALCOR_DEVMODE='0')
        with (control/'process.log').open('w') as log:
            p=subprocess.run([str(OLD/'runtime/Mogwai.exe'),'--headless','--device-type','d3d12','--script',str(OUT/'worker.py')],
                cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=600)
        assert p.returncode==0
    assert read(control/'settings.json')==cfg
    return control

def baseline_control(cfg,folder):
    control=frozen_run(cfg,'baseline')
    equal=common.compare(folder,control);assert equal['allBitwiseEqual']
    counters=[]
    for a,b in zip(read(folder/'samples.json'),read(control/'samples.json')):
        keys=['identityTests','identityFailures','inverseTests','inverseFailures','repeatedIdentityFailures',
              'reuseInverseTests','reuseInverseFailures','reuseIdentityFailures']
        assert all(a['statistics'][k]==b['statistics'][k] for k in keys)
        counters.append(dict(seed=a['seed'],counters={k:a['statistics'][k] for k in keys}))
    return dict(images=equal,counters=counters,note='Existing baseline near-singular path behavior; frozen runtime reproduces all counters.')

def unequal_control(cfg,folder):
    old_cfg=copy.deepcopy(cfg);old_cfg['options']['lightFieldOptions']['repurposingMode']='AnchorRGBCopy'
    control=frozen_run(old_cfg,'unequal-copy')
    checks=[];counts={}
    for new,old in zip(read(folder/'samples.json'),read(control/'samples.json')):
        keys=('reuseForwardShifts','reuseReverseShifts','reuseInverseTests','reuseInverseFailures','reuseIdentityFailures')
        assert all(new['statistics'][k]==old['statistics'][k] for k in keys)
        assert np.array_equal(data(folder,new,'.reservoirs.bin','<u4'),data(control,old,'.reservoirs.bin','<u4'))
        assert np.array_equal(data(folder,new,'.shift-diagnostics.f32'),data(control,old,'.shift-diagnostics.f32'))
        counts[new['seed']]=old['statistics']['reuseInverseFailures']
        checks.append(dict(seed=new['seed'],reuseCounters={k:new['statistics'][k] for k in keys},
            anchorReservoirsBitwiseEqual=True,shiftDiagnosticsBitwiseEqual=True))
    return counts,dict(checks=checks,note='Unequal-anchor reuse failures exactly reproduced by old frozen copy renderer; final expansion inverse checks remain zero.')

def shift_oracle(folder):
    cfg=read(folder/'settings.json');checks=[]
    weights=np.array(cfg['options']['lightFieldOptions']['anchorWeights'])
    for row in read(folder/'samples.json'):
        anchors=data(folder,row,'.anchors.u32','<u4');groups=data(folder,row,'.target-groups.u32','<u4')
        r=data(folder,row,'.reservoirs.bin').reshape(-1,24)
        f=data(folder,row,'.expansion.f32').reshape(-1,4).astype('f8')
        di=data(folder,row,'.separate-di.f32').reshape(-1,4)[:,:3]
        actual=data(folder,row,'.final-indirect.f32')
        ids=np.arange(len(groups));is_anchor=ids==anchors[groups]
        assert np.array_equal(groups[anchors],np.arange(len(anchors)))
        assert np.array_equal(r[r[:,5]>0,0].view('<u4'),anchors[r[:,5]>0])
        assert (r[:,1:4]==0).all()
        n=np.bincount(groups,minlength=len(anchors))
        mass=np.bincount(groups,weights=weights[ids%3],minlength=len(anchors))
        alpha=weights[anchors%3]/mass
        # Match the explicit coefficients in PathRISState::toScalar.
        lum=np.array([.299,.587,.114])
        h=r[:,6:9].astype('f8')@lum
        dest=f[:,:3]@lum*f[:,3]
        denom=dest+h[groups]/np.maximum(n[groups]-1,1)
        comp=1-np.divide(dest,denom,out=np.zeros_like(dest),where=denom>0)
        comp[is_anchor]=0
        sums=np.bincount(groups,weights=comp,minlength=len(anchors))
        denom=h[groups]+dest/np.maximum(n[groups]-1,1)
        mis=np.divide(h[groups],denom,out=np.zeros_like(dest),where=denom>0)
        mis[is_anchor]=1+sums[groups[is_anchor]]
        expected=f[ids,ids%3]*f[:,3]*r[groups,5]*mis/(n[groups]*alpha[groups])
        assert np.allclose(expected,actual,rtol=4e-6,atol=2e-6),float(np.max(abs(expected-actual)))
        im=rgb(folder/row['image']).reshape(-1)
        resolved=actual+di[ids,ids%3]
        assert np.array_equal(im,resolved)
        assert np.isfinite(actual).all() and (actual>=0).all()
        assert np.array_equal(f[anchors,:3].astype('f4'),r[:,6:9]) and (f[anchors,3]==1).all()
        checks.append(dict(seed=row['seed'],maxCoefficientOracleDifference=float(abs(expected-actual).max()),
            finalResolveBitwiseEqual=True,groups=len(anchors),anchorShifts=row['statistics']['anchorShifts'],
            failedShifts=row['statistics']['failedAnchorShifts']))
    return checks

def smoke():
    folders={};result={}
    for name,variant in [('baseline','baseline'),('copy','copy'),('shift','shift'),('uncached','shift'),('unequal','shift')]:
        cfg=config(variant);cfg.update(dimensions=[144,256],seeds=[100000,204729])
        lf=cfg['options']['lightFieldOptions'];lf.update(neighborDiagnosticSamples=65536,validateTransport=True,measureReuseSuccess=True)
        if name=='uncached':lf['cachePointPrimaryHits']=False
        if name=='unequal':lf['anchorWeights']=[1.,3.,7.]
        folder=common.run('validation/'+name,cfg);folders[name]=folder
        expected=None
        if name=='unequal':expected,result['unequalControl']=unequal_control(cfg,folder)
        check_stats(folder,variant,expected)
        if name=='baseline':result['baselineControl']=baseline_control(cfg,folder)
        if variant=='shift':result[name]=shift_oracle(folder)
        write(OUT/'validation.json',result)
    result['cacheEquivalence']=common.compare(folders['shift'],folders['uncached'])
    assert result['cacheEquivalence']['allBitwiseEqual']
    paired=[]
    for baseline,copy,shift in zip(*[read(folders[n]/'samples.json') for n in ['baseline','copy','shift']]):
        di0=data(folders['baseline'],baseline,'.separate-di.f32')
        di1=data(folders['shift'],shift,'.separate-di.f32')
        assert np.array_equal(di0,di1),'Destination DI differs from original full-length paths'
        for suffix,dtype in [('.reservoirs.bin','<u4'),('.anchors.u32','<u4'),('.target-groups.u32','<u4')]:
            assert np.array_equal(data(folders['copy'],copy,suffix,dtype),data(folders['shift'],shift,suffix,dtype)),suffix
        a=np.fromfile(folders['copy']/Path(copy['neighbors']['path']).name,dtype='<u4')
        b=np.fromfile(folders['shift']/Path(shift['neighbors']['path']).name,dtype='<u4')
        assert np.array_equal(a,b)
        paired.append(dict(seed=shift['seed'],perTargetDIBitwiseEqual=True,anchorReservoirsBitwiseEqual=True,neighborsBitwiseEqual=True))
    result['pairedValidation']=paired
    write(OUT/'validation.json',result)

def native():
    ref=read(common.ORIGINAL/'reference.json')
    assert common.sha(common.ORIGINAL/'reference-16384spp.npy')==ref['sha256']
    score=PrimaryScorer(np.load(common.ORIGINAL/'reference-16384spp.npy'),ref['protocol'])
    result=dict(reference=ref,rows={},regression={})
    for name in ('baseline','copy','shift'):
        folder=common.run('quality/'+name,config(name));check_stats(folder,name)
        if name!='shift':
            other=OLD/('quality/baseline' if name=='baseline' else 'quality/anchor')
            equal=common.compare(folder,other);assert equal['allBitwiseEqual']
            result['regression'][name]=equal
        result['rows'][name]=[dict(seed=r['seed'],image=str(folder/r['image']),**score(rgb(folder/r['image']))) for r in read(folder/'samples.json')]
        write(OUT/'quality.json',result)

def profile():
    orders=[('baseline','copy','shift'),('shift','baseline','copy'),('copy','shift','baseline')]
    for repeat,order in enumerate(orders,1):
        for scope in ('coarse','fine'):
            for name in (order if scope=='coarse' else order[::-1]):
                cfg=config(name);cfg.update(phase='profile',seeds=[],validationCapture=False)
                cfg['options']['lightFieldOptions']['profileReuseStages']=scope=='fine'
                folder=common.run(f'profile/{name}-{scope}-{repeat}',cfg)
                assert read(folder/'profile.json')['frame_count']==32

def unit_tests():
    previous.OUT=OUT;previous.unit_tests()
    folder=OUT/'unit-tests';name='LightFieldFinalAnchorEstimator'
    report=folder/(name+'.xml')
    with (folder/(name+'.log')).open('w') as log:
        p=subprocess.run([str(OUT/'runtime/FalcorTest.exe'),'--test-case','^'+name+' (D3D12)$','--device-type','d3d12',
            '--xml-report',str(report)],cwd=ROOT,env=dict(os.environ,FALCOR_DEVMODE='0'),stdout=log,stderr=subprocess.STDOUT,timeout=180)
    assert p.returncode==0
    t=ET.parse(report);assert len(t.findall('.//testcase'))==1 and not t.findall('.//failure') and not t.findall('.//error')
    print('PASS',name,flush=True)

def additional_validation():
    # Check averaging across initial trees separately from transport tolerances.
    # Near-singular transport cases are already documented in the old campaign.
    folders={}
    for name in ('baseline','copy','shift'):
        cfg=config(name);cfg.update(dimensions=[144,256],seeds=[100000,204729])
        cfg['options']['samplesPerPixel']=4
        cfg['options']['lightFieldOptions'].update(neighborDiagnosticSamples=65536,
            validateTransport=False,measureReuseSuccess=False)
        folders[name]=common.run('validation-four-tree/'+name,cfg)
        check_stats(folders[name],name)
    result=dict(trees=4,oracle=shift_oracle(folders['shift']),paired=[])
    for baseline,copy,shift in zip(*[read(folders[n]/'samples.json') for n in ('baseline','copy','shift')]):
        assert np.array_equal(data(folders['baseline'],baseline,'.separate-di.f32'),data(folders['shift'],shift,'.separate-di.f32'))
        assert np.array_equal(data(folders['copy'],copy,'.reservoirs.bin','<u4'),data(folders['shift'],shift,'.reservoirs.bin','<u4'))
        result['paired'].append(dict(seed=shift['seed'],perTargetDIBitwiseEqual=True,anchorReservoirsBitwiseEqual=True))
    result['note']='Checks four-tree DI averaging and reconstruction. Transport inverse validation is covered by one-tree smoke; this probe does not retest the known multi-tree near-singular numerical limitation.'
    write(OUT/'additional-validation.json',result)

def main():
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['smoke','native','profile','tests','additional','all']);args=p.parse_args()
    setup()
    if args.phase in ('tests','all'):unit_tests()
    if args.phase in ('smoke','all'):smoke()
    if args.phase in ('native','all'):native()
    if args.phase in ('profile','all'):profile()
    if args.phase=='additional':additional_validation()
    m=read(OUT/'manifest.json');assert m['runtimeHashes']==common.runtime_hashes(OUT/'runtime')
    m.update(status='complete-'+args.phase,runtimeUnchanged=True);write(OUT/'manifest.json',m)
    write(OUT/'progress.json',dict(running=None,complete=args.phase))
    print('COMPLETE',args.phase,flush=True)

if __name__=='__main__':main()
