"""Same-seed profiler control and private exact shared-search cost experiment."""
from pathlib import Path
import argparse, json, os, shutil
import investigate_nominal_ssa_slowdown as base
import numpy as np
b=base.b

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args();out=a.out.resolve()
    assert out.drive.upper()=='D:' and (out/'replay-completion.json').exists()
    base.OUT=b.OUT=out;b.subset=base.prior.band.effective_subset
    os.environ['TEMP']=os.environ['TMP']=str(out/'scratch')
    if not (out/'followup-prepared.json').exists():
        b.idle()
        shutil.copy2(out/'worker.py',out/'worker-original-profile-seeds.py')
        text=(out/'worker.py').read_text()
        old='profiled = [estimate(3700000 + i * 7919) for i in range(33)]'
        new='profiled = [estimate(700000 + (24 + i % 16) * 1000003) for i in range(33)]'
        assert text.count(old)==1
        (out/'worker.py').write_text(text.replace(old,new))
        shutil.copytree(out/'runtime-current',out/'runtime-shared-search',ignore=b.IGNORE)
        rel='shaders/ReSTIRPathTracing/LFEPINominal.slang'
        shutil.copy2(out/'variants/shared-prefix/LFEPINominal.slang',out/'runtime-shared-search'/rel)
        b.write(out/'followup-prepared.json',dict(complete=True,workerOriginalSHA256=b.sha(out/'worker-original-profile-seeds.py'),workerSHA256=b.sha(out/'worker.py'),
            variantSHA256=b.sha(out/'runtime-shared-search'/rel),purpose='Isolate seed-set confound in profilerON/OFF and exact CSR search cost; production unchanged.',
            sameProfileSeeds='OFF uses16seeds;ON33frames withsame16cycled,use[1:]32forwallmedian.',
            CPUValidation=str(out/'variants/shared-prefix/cpu-validation.json')))
    for i in range(2):
        for arm in ('current-continuous','current-nominal'):
            base.run(arm,'profile',f'profile-same-seeds-{i}')
    for i in range(3):
        b.launch(f'shared-search/timing-{i}',base.config('current-nominal','timing'),out/'runtime-shared-search')
    b.launch('shared-search/profile',base.config('current-nominal','profile'),out/'runtime-shared-search')
    c=base.config('current-nominal','quality');c['seeds']=base.prior.SEEDS
    b.launch('shared-search/quality',c,out/'runtime-shared-search')
    r={}
    for arm in ('current-continuous','current-nominal'):
        rows=[]
        for i in range(2):
            w=b.read(out/arm/f'profile-same-seeds-{i}/wall-times.json')
            prof=b.read(out/arm/f'profile-same-seeds-{i}/profile.json')
            stages={}
            for rnd in range(1,4):
                stages[str(rnd)]={}
                for event in ('LF neighbor selection','LF path shifts','LF reservoir gather'):
                    hits=[np.array(x['records']) for k,x in prof['events'].items() if f'/LF reuse round {rnd}/' in k and k.endswith('/'+event+'/gpu_time')]
                    assert hits
                    stages[str(rnd)][event]=float(np.median(np.sum(hits,axis=0)))
            rows.append(dict(beforeMs=float(np.median(w['beforeMs'])),profiledMs=float(np.median(w['profiledMs'][1:])),afterMs=float(np.median(w['afterMs'])),roundProfile=stages))
        r[arm]=rows
    samples=b.read(out/'shared-search/quality/samples.json');old=b.read(base.NEW/'ssa/quality/samples.json')
    parity=[]
    for row,prior in zip(samples,old):
        assert row['seed']==prior['seed']
        x=b.rgb(out/'shared-search/quality'/row['image']);y=b.rgb(base.NEW/'ssa/quality'/prior['image'])
        parity.append(dict(seed=row['seed'],bitwise=bool(np.array_equal(x.view('u4'),y.view('u4'))),maxAbsoluteDifference=float(np.max(abs(x-y)))))
    base.prior.band.OUT=out
    values=[float(np.median(b.read(out/'shared-search'/f'timing-{i}/timing.json')['samplesMs'])) for i in range(3)]
    w=b.read(out/'shared-search/profile/wall-times.json')
    r['shared-search']=dict(frameMs=float(np.median(values)),processMedians=values,roundProfile=base.prior.band.stages('shared-search'),imageParity=parity,
        profileWallMedians=dict(beforeMs=float(np.median(w['beforeMs'])),profiledMs=float(np.median(w['profiledMs'][1:])),afterMs=float(np.median(w['afterMs']))))
    b.write(out/'followup-results.json',r)
    print(json.dumps(r,indent=2),flush=True)
    b.write(out/'followup-completion.json',dict(complete=True,imageParity=all(x['bitwise'] for x in parity)))
if __name__=='__main__':main()
