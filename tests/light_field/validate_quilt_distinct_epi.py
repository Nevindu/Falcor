"""Integration checks for without-replacement Pure EPI; no quality benchmark."""
import copy
from pathlib import Path
import shutil
import numpy as np
import benchmark_quilt_view_ablation as b
from benchmark_quilt_pure_epi import runtime_hashes
from single_view_equal_time import read, write, rgb, sha, IGNORE

OUT = b.ROOT/'build/lf-quilt-distinct-epi/20261028'
PARENT = b.ROOT/'build/lf-quilt-pure-epi/20261027/18p409167mm'
RUNTIME = OUT/'runtime'


class Checks(b.Campaign):
    def __init__(self):
        self.out=OUT
        if not (OUT/'manifest.json').exists():
            shutil.copytree(b.DEPLOY,RUNTIME,ignore=IGNORE)
            for name in ('worker.py','cornell_box.pyscene','calibration.json'):
                shutil.copy2(PARENT/name,OUT/name)
            self.manifest=dict(before=runtime_hashes(OUT/'before/runtime'), after=runtime_hashes(RUNTIME),
                controllerHash=sha(Path(__file__)),inputs={n:sha(OUT/n) for n in ('worker.py','cornell_box.pyscene','calibration.json')})
            write(OUT/'manifest.json',self.manifest)
        self.manifest=read(OUT/'manifest.json')
        assert self.manifest['controllerHash']==sha(Path(__file__))
        self.version='after'

    def check_runtime(self):
        assert runtime_hashes(b.DEPLOY)==self.manifest[self.version]
        for n,h in self.manifest['inputs'].items(): assert sha(OUT/n)==h

    def cfg(self,n,phase,small=True):
        cfg=copy.deepcopy(read(PARENT/'quality/epi8/settings.json'))
        cfg.update(arm=f'epi{n}',phase=phase,seeds=[713,714,715] if small else [b.SEEDS[0]],
            scene=str(OUT/'cornell_box.pyscene'),dimensions=[352,192] if small else [4092,4092])
        cfg['options']['lightFieldOptions'].update(calibrationProfile=str(OUT/'calibration.json'),
            quiltViewCount=n,validateTransport=phase=='validation',
            neighborDiagnosticSamples=4096 if phase=='diagnostics' else 0,
            measureReuseSuccess=phase=='diagnostics')
        return cfg


def main():
    c=Checks()
    regression=[]
    for mode in ('disk','interlaced'):
        cfg=c.cfg(8,'quality')
        cfg['options']['lightFieldOptions']['quiltPureEPI']=False
        if mode=='interlaced':
            cfg['options']['lightFieldOptions'].update(representation='DirectInterlaced',neighbors='SpatialOnly',
                quiltViewCount=0,spatialNeighbors=6)
        folders=[]
        for version,runtime in [('before',OUT/'before/runtime'),('after',RUNTIME)]:
            c.version=version; b.DEPLOY=runtime
            folders.append(c.launch(f'regression/{mode}/{version}',cfg))
        for x,y in zip(read(folders[0]/'samples.json'),read(folders[1]/'samples.json')):
            assert np.array_equal(rgb(folders[0]/x['image']),rgb(folders[1]/y['image'])),mode
        regression.append(dict(mode=mode,bitwiseEqual=True,seeds=cfg['seeds']))
    write(OUT/'regression.json',regression)
    b.DEPLOY=RUNTIME; c.version='after'
    validated=[]
    for n in (2,8,32,66):
        f=c.launch(f'validation/epi{n}',c.cfg(n,'validation'))
        for row in read(f/'samples.json'):
            s=row['statistics']
            assert s['reuseInverseTests']>0 and s['temporalDomains']==0
            assert all(s[k]==0 for k in b.FAILURES),(n,row['seed'],s)
            rgb(f/row['image'],[352,192])
        validated.append(n)
    diagnostics={}
    for n in (8,32,66):
        f=c.launch(f'diagnostics/epi{n}',c.cfg(n,'diagnostics',False))
        row=read(f/'samples.json')[0]; meta=row['neighbors']
        assert meta['slots']==6 and meta['rounds']==1
        ids=np.fromfile(f/'neighbors-00.u32',dtype='<u4').reshape(meta['sampleCount'],6)
        valid=ids!=meta['invalidId']; assert np.all(ids[valid]<4092**2)
        target=np.arange(meta['sampleCount'],dtype='i8')*meta['sampleStride']
        own=(5-target//4092//682)*11+target%4092//372
        q=np.where(valid,ids,0).astype('i8'); views=(5-q//4092//682)*11+q%4092//372
        first=np.clip(own-n//2,0,66-n)
        assert np.all(((views>=first[:,None])&(views<first[:,None]+n)&(views!=own[:,None]))[valid])
        assert np.all((q//4092%682-(target//4092%682)[:,None])[valid]==0)
        for i in range(6):
            for j in range(i):
                assert not np.any(valid[:,i]&valid[:,j]&(views[:,i]==views[:,j]))
        s=row['statistics']; assert s['neighborProposalSlots']==6*4092**2
        assert s['temporalDomains']==0
        diagnostics[n]=dict(sampledTargets=meta['sampleCount'],duplicateViews=0,sameViewDonors=0,
            sampledValidFraction=float(valid.mean()),sixEstimatorSlots=True,statistics=s)
    write(OUT/'diagnostics.json',diagnostics)
    c.check_runtime()
    write(OUT/'completion.json',dict(complete=True,strictValidationViewWindows=validated,
        strictValidationFrames=12,nativeDiagnosticViewWindows=[8,32,66],duplicateViews=0,
        diskAndInterlacedBitwiseUnchanged=True,primaryEmissionSeparated=True,
        note='Verification only. No new quality or timing claims for the changed sampling distribution.'))
    print('Distinct Pure EPI integration checks passed.',flush=True)


if __name__=='__main__': main()
