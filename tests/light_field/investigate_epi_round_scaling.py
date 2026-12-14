"""Isolated EPI heap/round scaling probes; fixed candidate coverage and RNG."""
import argparse, os, shutil, statistics, subprocess
from pathlib import Path
import numpy as np
import diagnose_lf_joint_gap as d

ROOT=d.ROOT
SOURCE=d.OUT
OUT=ROOT/'build/epi-round-scaling/20261014'
NAMES=('LFEPISelector.slang','LFNeighbors.slang','LFReuse.cs.slang')

def replace(s,a,b):
    assert s.count(a)==1,(a,s.count(a))
    return s.replace(a,b)

def prepare():
    OUT.mkdir(parents=True,exist_ok=True)
    if (OUT/'manifest.json').exists(): return
    assert shutil.disk_usage(OUT).free>20*(1<<30)
    shutil.copytree(SOURCE/'runtime',OUT/'runtime',ignore=d.j.b.IGNORE)
    (OUT/'original').mkdir()
    for n in NAMES: shutil.copy2(SOURCE/'runtime/shaders/ReSTIRPathTracing'/n,OUT/'original'/n)
    shutil.copy2(SOURCE/'worker.py',OUT/'worker.py')
    shutil.copy2(__file__,OUT/Path(__file__).name)
    d.write(OUT/'manifest.json',dict(source=str(SOURCE),sourceManifestSHA256=d.sha(SOURCE/'manifest.json'),
        status='prepared',purpose=__doc__,runtimeHashes={str(p.relative_to(OUT/'runtime')):d.sha(p) for p in d.j.b.files(OUT/'runtime')}))

def variant(name):
    ss={n:(OUT/'original'/n).read_text(encoding='utf-8') for n in NAMES}
    s=ss['LFEPISelector.slang']
    if name in ('width6','capacity6','linear6','linearsort6'):
        s=replace(s,'static const uint kLFEPIWidth = 8;','static const uint kLFEPIWidth = 6;')
    if name=='capacity6':
        s=replace(s,'void offerUnique(uint capacity,','void offerUnique(uint requestedCapacity,')
        at=s.index('    [mutating] void offerUnique(')
        pos=s.index('        if (capacity == 0',at)
        s=s[:pos]+'        const uint capacity = 6;\n'+s[pos:]
    if name=='looprounds':
        s=replace(s,'[unroll] for (uint round = 0; round < LF_EPI_ROUNDS; ++round)',
                    '[loop] for (uint round = 0; round < LF_EPI_ROUNDS; ++round)')
    if name=='serialgeometry':
        s=replace(s,'[unroll] for (uint round = 0; round < LF_EPI_ROUNDS; ++round)',
                    '[unroll] for (uint round = 0; round < 1; ++round)')
        reuse=ss['LFReuse.cs.slang']
        reuse=replace(reuse,'    LFEPIRounds epi = gNeighbors.buildEPIPools(id);\n    [unroll] for (uint round = 0; round < LF_EPI_ROUNDS; ++round)\n    {\n        uint selected[kLFEPIWidth]; epi.pools[round].sortedIDs(selected);',
            '    [loop] for (uint round = 0; round < LF_EPI_ROUNDS; ++round)\n    {\n        LFNeighborhood localNeighbors = gNeighbors;\n        localNeighbors.selectionSeed += 0x9e3779b9u * round;\n        LFEPIRounds epi = localNeighbors.buildEPIPools(id);\n        uint selected[kLFEPIWidth]; epi.pools[0].sortedIDs(selected);')
        ss['LFReuse.cs.slang']=reuse
    if name in ('linear6','linearsort6'):
        start=s.index('        uint node;',s.index('void offerUnique('))
        end=s.index('\n    }',start)
        s=s[:start]+'''        // Six scalar compare/exchanges; retain the same six total-order keys.
        [unroll] for (uint slot = 0; slot < 6; ++slot)
        {
            if (slot >= count || better(key, group, keys[slot], groups[slot]))
            {
                LFEPIRaceKey oldKey = keys[slot]; uint oldGroup = groups[slot];
                keys[slot] = key; groups[slot] = group;
                key = oldKey; group = oldGroup;
            }
        }
        count = min(count + 1u, 6u);'''+s[end:]
    if name=='linearsort6':
        start=s.index('        for (uint i = 0; i < kLFEPIWidth; ++i) selected[i]')
        end=s.index('\n    }',start)
        s=s[:start]+'''        [unroll] for (uint i = 0; i < 6; ++i)
            selected[i] = i < count ? groups[i] : kLFEPIInvalid;
        [unroll] for (uint phase = 0; phase < 6; ++phase)
            [unroll] for (uint i = phase & 1u; i + 1u < 6; i += 2)
            {
                uint a = selected[i], b = selected[i + 1u];
                selected[i] = min(a, b); selected[i + 1u] = max(a, b);
            }'''+s[end:]
    ss['LFEPISelector.slang']=s
    return ss

def run(name,rounds,repeat,quality=False,seeds=2):
    label=f'{"quality" if quality else "profile"}/{name}-r{rounds}-{repeat}'
    folder=OUT/label
    cfg=d.cfg('lf-epi-uniform',rounds,'quality' if quality else 'profile')
    cfg['seeds']=d.SEEDS[:seeds] if quality else []
    cfg['validationCapture']=not quality and repeat==0
    if (folder/'completion.json').exists():
        assert d.read(folder/'settings.json')==cfg
        return
    assert not folder.exists(),folder
    assert shutil.disk_usage(OUT).free>12*(1<<30)
    busy=subprocess.run(['powershell','-NoProfile','-Command','@(Get-Process Mogwai,FalcorTest -ErrorAction SilentlyContinue).Id'],capture_output=True,text=True)
    assert not busy.stdout.strip()
    ss=variant(name)
    for n,s in ss.items(): (OUT/'runtime/shaders/ReSTIRPathTracing'/n).write_text(s,encoding='utf-8')
    folder.mkdir(parents=True)
    d.write(folder/'settings.json',cfg)
    d.write(folder/'shader-hashes.json',{n:d.sha(OUT/'runtime/shaders/ReSTIRPathTracing'/n) for n in NAMES})
    env={k:v for k,v in os.environ.items() if not k.startswith(('LF_','SV_EQUAL_TIME'))}
    env.update(LF_EQUAL_TIME_OUTPUT=str(folder),LF_EQUAL_TIME_SETTINGS=str(folder/'settings.json'),FALCOR_DEVMODE='0',PYTHONDONTWRITEBYTECODE='1')
    print('START',label,flush=True)
    d.write(OUT/'progress.json',dict(active=label))
    with (folder/'process.log').open('w') as log:
        p=subprocess.run([str(OUT/'runtime/Mogwai.exe'),'--headless','--device-type','d3d12','--script',str(OUT/'worker.py')],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=1200)
    assert p.returncode==0 and (folder/'completion.json').exists(),folder
    assert '(Error)' not in (folder/'process.log').read_text(errors='replace')
    d.j.b.subset(d.read(folder/'effective-properties.json'),{k:v for k,v in cfg['options'].items() if k!='fixedSeed'})
    if quality:
        old=SOURCE/f'quality/lf-epi-uniform-r{rounds}'
        refs=d.read(old/'samples.json')
        checks=[]
        for row,ref in zip(d.read(folder/'samples.json'),refs):
            same=np.array_equal(d.rgb(folder/row['image']),d.rgb(old/ref['image']))
            here=folder/Path(row['neighbors']['path']).name;there=old/Path(ref['neighbors']['path']).name
            ids=here.read_bytes()==there.read_bytes()
            reservoirs=d.sha(Path(str(here)+'.reservoirs.bin'))==d.sha(Path(str(there)+'.reservoirs.bin'))
            assert same and ids and reservoirs,(label,row['seed'])
            checks.append(dict(seed=row['seed'],imageBitwiseEqual=same,selectedIDsBitwiseEqual=ids,
                fullReservoirBankBitwiseEqual=reservoirs))
        d.write(folder/'equivalence.json',checks)
    else:
        times=d.read(folder/'wall-times.json')
        events=d.read(folder/'profile.json')['events']
        stages={k:statistics.mean(v['records']) for k,v in events.items() if k.endswith('/gpu_time')}
        same=None
        if cfg['validationCapture']:
            original=SOURCE/f'quality/lf-epi-uniform-r{rounds}'
            ref=d.read(original/'samples.json')[0]['image']
            same=np.array_equal(d.rgb(folder/d.read(folder/'validation.json')['image']),d.rgb(original/ref))
            assert same,label
        result=dict(variant=name,rounds=rounds,repeat=repeat,frameMs=statistics.median(times['beforeMs']+times['afterMs']),
            preselectMs=next(v for k,v in stages.items() if k.endswith('/LF weighted neighbor preselection/gpu_time')),gpuStages=stages,imageBitwiseEqual=same)
        d.write(folder/'analysis.json',result)
        print('RESULT',name,rounds,result['frameMs'],result['preselectMs'],flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('--variants',nargs='+',choices=['baseline','width6','capacity6','looprounds','linear6','linearsort6','serialgeometry'],default=['baseline','width6','capacity6','looprounds','linear6'])
    p.add_argument('--rounds',nargs='+',type=int,default=[3]);p.add_argument('--repeat',type=int,default=0)
    p.add_argument('--quality',action='store_true');p.add_argument('--seeds',type=int,default=2);a=p.parse_args()
    prepare()
    try:
        for n in a.variants:
            for r in a.rounds: run(n,r,a.repeat,a.quality,a.seeds)
    finally:
        for n in NAMES: shutil.copy2(OUT/'original'/n,OUT/'runtime/shaders/ReSTIRPathTracing'/n)
        m=d.read(OUT/'manifest.json');m.update(status='probes_complete',runtimeRestored=True);d.write(OUT/'manifest.json',m)

if __name__=='__main__':main()
