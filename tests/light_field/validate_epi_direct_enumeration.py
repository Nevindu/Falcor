"""Verified enumeration vs occupied EPIDirect and uniform EPI. No PT renders."""
import argparse
import copy
import json
import os
from pathlib import Path
import subprocess
import time

import numpy as np
import validate_epi_direct as v
import validate_epi_direct_occupied as occupied

OUT = v.ROOT / 'build/epi-direct-enumeration/20261017/final'
PRIOR = v.ROOT / 'build/epi-direct-occupied/20261017/final'
CASES = {
    'epi-k6-r2': ('EPI', 6, 2),
    'direct-on-k6-r2': ('EPIDirect', 6, 2),
    'enum-k6-r2': ('EPIDirect', 6, 2),
    'enum-k3-r3': ('EPIDirect', 3, 3),
    'enum-k6-r3': ('EPIDirect', 6, 3),
}
v.CASES = CASES
v.TIMED_CASES = tuple(CASES)[:3]


def prepare(out):
    path = out / 'manifest.json'
    if path.exists():
        m = v.read(path)
        assert m['controllerSHA256'] == v.sha(Path(__file__)), 'Use a fresh campaign after changing controller'
        assert m['runtimeHashes'] == v.runtime_hashes(v.DEPLOY), 'Runtime changed'
        return m
    out.mkdir(parents=True, exist_ok=True)
    old = v.read(PRIOR / 'configs.json')
    configs = {}
    for name, (builder, slots, rounds) in CASES.items():
        cfg = copy.deepcopy(old['epi-k6-r2' if builder == 'EPI' else 'direct-on-k6-r2'])
        cfg['options']['lightFieldOptions'].update(epiDirectEnumeration=name.startswith('enum-'),
            epiNeighbors=slots, rounds=rounds)
        configs[name] = cfg
    v.write(out / 'configs.json', configs)
    (out / 'worker.py').write_bytes((PRIOR / 'worker.py').read_bytes())
    (out / 'controller.py').write_bytes(Path(__file__).read_bytes())
    m = dict(status='prepared', created=time.time(), controllerSHA256=v.sha(Path(__file__)),
        runtime=str(v.DEPLOY), runtimeHashes=v.runtime_hashes(v.DEPLOY),
        workerSHA256=v.sha(out / 'worker.py'), baseline=str(PRIOR),
        scope='Native Point Cornell, full sampling, 4 trees, 2 rounds, 6 neighbours; Hybrid; '
              'primary emission separated, reflected DI reused. Current band V4/R8/3 rows. '
              'Two unique quality seeds plus deterministic repeat; no matched PT.',
        sampling='Verified full-band enumeration per round, uniform size-K streaming reservoir, sorted output. '
                 'No retry, segment cap, occupancy table or cross-round geometry cache.')
    v.write(path, m)
    return m


def analyze(out):
    r = v.analyze(out)
    parity = {}
    for name in ('epi-k6-r2', 'direct-on-k6-r2'):
        folder = out / 'native' / name
        if not (folder / 'samples.json').exists(): continue
        before = PRIOR / 'native' / name
        checks = []
        for now, old in zip(v.read(folder / 'samples.json'), v.read(before / 'samples.json')):
            assert now['seed'] == old['seed']
            assert np.array_equal(v.rgb(folder/now['image']).view('u4'), v.rgb(before/old['image']).view('u4'))
            assert now['sidecarHashes'] == old['sidecarHashes']
            assert v.sha(folder/Path(now['neighbors']['path']).name) == v.sha(before/Path(old['neighbors']['path']).name)
            checks.append(dict(seed=now['seed'], imageBitwise=True, reservoirsEmissionBitwise=True, sampledIDsBitwise=True))
        parity[name] = checks
    r['controlParity'] = parity
    replay = out/'captured-replay.bin.enum.u32'
    if replay.exists():
        data = np.fromfile(replay, '<u4').reshape(-1,16)
        c = data[:,8:]
        pool = np.load(occupied.OLD/'occupancy-support.npz')['pool']
        expected = np.tile(pool,4)
        assert np.array_equal(c[:,5], expected), 'GPU enumeration misses/duplicates eligible CPU-oracle addresses'
        assert np.array_equal(c[:,6], np.minimum(expected,6)), 'Enumeration underfills'
        assert np.array_equal(c[:,2], c[:,3]+c[:,4]+c[:,5])
        folder = out/'native/enum-k6-r2'
        matches = False
        if (folder/'samples.json').exists():
            rendered=[]
            for row in v.read(folder/'samples.json')[:2]:
                rendered.append(np.fromfile(folder/Path(row['neighbors']['path']).name,'<u4').reshape(-1,6))
            assert np.array_equal(data[:,:6],np.concatenate(rendered)), 'GPU oracle and renderer ID mismatch'
            matches=True
        keys=['periods','nonemptyIntervals','testedStripes','forwardRejected','self','eligible','selected']
        r['enumerationReplay'] = dict(targetRounds=len(data), means={key:float(c[:,i].mean()) for i,key in enumerate(keys)},
            fullSlotsFraction=float(np.mean(c[:,6]==6)), exactCPUCountMatch=True, matchedRenderIDs=matches)
    r['scope'] = 'Two unique native seeds; no matched PT. Full physical-subpixel illumination errors. EPI coverage differs.'
    v.write(out/'results.json',r)
    return r


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=['prepare','small','native','timing','profile','replay','analyze'])
    p.add_argument('--out',type=Path,default=OUT)
    p.add_argument('--cases',nargs='+',choices=tuple(CASES))
    a=p.parse_args(); out=a.out.resolve(); m=prepare(out); cases=a.cases or list(CASES)
    if a.phase in ('small','native'):
        for name in cases:
            folder=v.launch(out,v.DEPLOY,f'{a.phase}/{name}',v.configuration(out,name,'quality',a.phase=='small'))
            v.validate_quality(folder)
    elif a.phase=='timing':
        chosen=[n for n in v.TIMED_CASES if n in cases]
        for rep,order in enumerate([chosen,chosen[::-1]]):
            for name in order: v.launch(out,v.DEPLOY,f'timing/{name}-{rep}',v.configuration(out,name,'timing'))
    elif a.phase=='profile':
        for name in v.TIMED_CASES:
            if name in cases: v.launch(out,v.DEPLOY,f'profile/{name}',v.configuration(out,name,'profile'))
    elif a.phase=='replay':
        path=occupied.replay_input(out)
        env=dict(os.environ,LF_EPI_DIRECT_REPLAY=str(path),FALCOR_DEVMODE='0')
        with (out/'captured-replay.log').open('w') as log:
            subprocess.run([str(v.DEPLOY/'FalcorTest.exe'),'--device-type','d3d12',
                '--test-case','LightFieldEPIDirectCapturedReplay'],env=env,cwd=v.ROOT,
                stdout=log,stderr=subprocess.STDOUT,check=True,timeout=180)
    if a.phase!='prepare':
        r=analyze(out)
        print(json.dumps({k:r[k] for k in ('timings','errors','controlParity','enumerationReplay') if k in r},indent=2))
    assert v.runtime_hashes(v.DEPLOY)==m['runtimeHashes']
    m.update(lastCompletedPhase=a.phase,runtimeUnchanged=True)
    v.write(out/'manifest.json',m)
    v.write(out/'progress.json',dict(active=None,completedPhase=a.phase,finished=time.time()))


if __name__=='__main__': main()
