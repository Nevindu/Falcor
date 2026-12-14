"""Validate occupied-period EPIDirect against its original saved native run.

No PT renders. Timings exclude counters/captures; attempt counts come from a
separate GPU replay whose neighbour IDs must match the actual rendered frames.
"""
import argparse
import copy
import json
import os
from pathlib import Path
import subprocess
import time

import numpy as np
import validate_epi_direct as v

OUT = v.ROOT / "build/epi-direct-occupied/20261017"
OLD = v.ROOT / "build/epi-direct/20261017"
CASES = {
    "epi-k6-r2": ("EPI", 6, 2, False),
    "direct-off-k6-r2": ("EPIDirect", 6, 2, False),
    "direct-on-k6-r2": ("EPIDirect", 6, 2, True),
    "direct-on-k3-r3": ("EPIDirect", 3, 3, True),
    "direct-on-k6-r3": ("EPIDirect", 6, 3, True),
}
v.CASES = CASES
v.TIMED_CASES = tuple(CASES)[:3]


def prepare(out):
    manifest_path = out / "manifest.json"
    if manifest_path.exists():
        manifest = v.read(manifest_path)
        assert manifest['controllerSHA256'] == v.sha(Path(__file__))
        assert manifest['runtimeHashes'] == v.runtime_hashes(v.DEPLOY)
        return manifest
    out.mkdir(parents=True, exist_ok=True)
    configs = {}
    for name, (builder, slots, rounds, occupied) in CASES.items():
        source = "epi-k6-r2" if builder == "EPI" else "direct-k6-r2"
        cfg = copy.deepcopy(v.read(OLD / 'configs.json')[source])
        cfg['options']['lightFieldOptions'].update(
            epiDirectOccupiedPeriods=occupied, epiNeighbors=slots, rounds=rounds)
        configs[name] = cfg
    v.write(out / 'configs.json', configs)
    (out / 'worker.py').write_bytes((OLD / 'worker.py').read_bytes())
    manifest = dict(created=time.time(), status='prepared', controllerSHA256=v.sha(Path(__file__)),
                    runtime=str(v.DEPLOY), runtimeHashes=v.runtime_hashes(v.DEPLOY),
                    workerSHA256=v.sha(out / 'worker.py'), baseline=str(OLD),
                    scope='Native point Cornell, full sampling, 4 trees, 2 rounds, 6 neighbours; '
                          'same coverage, guards, 4 attempts, first 2 stratified. No matched PT.')
    v.write(manifest_path, manifest)
    return manifest


def replay_input(out):
    folder = OLD / 'native/direct-k6-r2'
    cfg = v.read(folder / 'settings.json')
    optics = v.read(Path(cfg['options']['lightFieldOptions']['calibrationProfile']))['optics']
    assert optics['viewCount'] == 66
    assert all(np.float32(optics[k]) == np.float32(val) for k,val in
               [('lineCount',18.449),('tanTilt',.150359),('offset',5.4876)])
    records = v.read(folder / 'samples.json')[:2]
    packets = []
    expected = []
    for record in records:
        meta = record['neighbors']
        path = folder / Path(meta['path']).name
        guide = np.fromfile(str(path) + '.epi-guide.f32', '<f4').reshape(-1, 4)
        count = len(guide)
        ids = np.fromfile(path, '<u4').reshape(meta['rounds'], count, meta['slots'])
        for rnd in range(meta['rounds']):
            packet = np.zeros((count, 8), '<u4')
            packet[:, :4] = guide.view('<u4')
            packet[:, 4] = np.arange(count, dtype='u4') * meta['sampleStride']
            packet[:, 5] = (record['seed'] + 0x9e3779b9 * rnd) & 0xffffffff
            packet[:, 6] = rnd
            packet[:, 7] = int(optics['reverseViews'])
            packets.append(packet)
            expected.append(ids[rnd])
    packets = np.concatenate(packets)
    header = np.array([*cfg['dimensions'], len(packets), meta['slots']], '<u4')
    path = out / 'captured-replay.bin'
    path.write_bytes(header.tobytes() + packets.tobytes())
    np.save(out / 'captured-replay-expected.npy', np.concatenate(expected))
    return path


def analyze(out):
    result = v.analyze(out)
    parity = {}
    for name, old_name in [('epi-k6-r2', 'epi-k6-r2'), ('direct-off-k6-r2', 'direct-k6-r2')]:
        folder, before = out / 'native' / name, OLD / 'native' / old_name
        if not (folder / 'samples.json').exists():
            continue
        rows, prior = v.read(folder / 'samples.json'), v.read(before / 'samples.json')
        checks = []
        for a, b in zip(rows, prior):
            assert a['seed'] == b['seed']
            assert np.array_equal(v.rgb(folder/a['image']).view('u4'), v.rgb(before/b['image']).view('u4'))
            assert a['sidecarHashes'] == b['sidecarHashes'], 'Reservoir/emission hashes changed'
            assert v.sha(folder/Path(a['neighbors']['path']).name) == v.sha(before/Path(b['neighbors']['path']).name)
            checks.append(dict(seed=a['seed'], imageBitwise=True, reservoirsBitwise=True, neighboursBitwise=True))
        parity[name] = checks
    result['originalParity'] = parity
    first_lookup = OUT / 'native/direct-on-k6-r2'
    current = out / 'native/direct-on-k6-r2'
    if current != first_lookup and (current/'samples.json').exists() and (first_lookup/'samples.json').exists():
        checks = []
        for a,b in zip(v.read(current/'samples.json'),v.read(first_lookup/'samples.json')):
            assert a['seed'] == b['seed']
            assert np.array_equal(v.rgb(current/a['image']).view('u4'),v.rgb(first_lookup/b['image']).view('u4'))
            assert a['sidecarHashes'] == b['sidecarHashes']
            assert v.sha(current/Path(a['neighbors']['path']).name) == v.sha(first_lookup/Path(b['neighbors']['path']).name)
            checks.append(dict(seed=a['seed'],imageBitwise=True,reservoirsBitwise=True,neighboursBitwise=True))
        result['staticUnionParity'] = checks
    replay = out / 'captured-replay.bin'
    if Path(str(replay)+'.off.u32').exists():
        expected = np.load(out / 'captured-replay-expected.npy')
        counter_names = ['attempts', 'emptyPeriod', 'emptyOccupiedMask', 'emptyStripe',
                         'forwardRejected', 'self', 'duplicate', 'accepted']
        result['attemptReplay'] = {}
        for suffix, name in [('off','direct-off-k6-r2'), ('on','direct-on-k6-r2')]:
            data = np.fromfile(str(replay)+f'.{suffix}.u32','<u4').reshape(-1,16)
            ids, counters = data[:,:6], data[:,8:]
            assert np.array_equal(counters[:,0], counters[:,1:].sum(axis=1))
            if suffix == 'off':
                assert np.array_equal(ids, expected), 'Hoisted GPU replay differs from original GPU IDs'
            folder = out / 'native' / name
            matched_render = False
            if (folder / 'samples.json').exists():
                rendered = []
                for row in v.read(folder/'samples.json')[:2]:
                    m = row['neighbors']
                    rendered.append(np.fromfile(folder/Path(m['path']).name, '<u4').reshape(-1,6))
                assert np.array_equal(ids, np.concatenate(rendered)), 'Counter replay differs from render'
                matched_render = True
            counts = {k:int(n) for k,n in zip(counter_names,counters.sum(axis=0))}
            result['attemptReplay'][suffix] = dict(counts=counts, targetRounds=len(data),
                meanAttempts=float(counters[:,0].mean()), meanSelected=float(counters[:,7].mean()),
                attemptsPerAccepted=counts['attempts']/counts['accepted'],
                fullSlotsFraction=float(np.mean(counters[:,7]==6)), matchedRenderIDs=matched_render)
    v.write(out/'results.json', result)
    print(json.dumps({k:result[k] for k in ['timings','originalParity','attemptReplay'] if k in result},indent=2))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=['prepare','small','native','timing','profile','replay','analyze'])
    parser.add_argument('--out',type=Path,default=OUT)
    parser.add_argument('--cases',nargs='+',choices=tuple(CASES))
    args = parser.parse_args()
    out = args.out.resolve()
    manifest = prepare(out)
    cases = args.cases or list(CASES)
    if args.phase in ('small','native'):
        for name in cases:
            folder = v.launch(out,v.DEPLOY,f'{args.phase}/{name}',v.configuration(out,name,'quality',args.phase=='small'))
            v.validate_quality(folder)
    elif args.phase == 'timing':
        chosen = [n for n in v.TIMED_CASES if n in cases]
        for rep,order in enumerate([chosen,chosen[::-1]]):
            for name in order:
                v.launch(out,v.DEPLOY,f'timing/{name}-{rep}',v.configuration(out,name,'timing'))
    elif args.phase == 'profile':
        for name in v.TIMED_CASES:
            if name in cases:
                v.launch(out,v.DEPLOY,f'profile/{name}',v.configuration(out,name,'profile'))
    elif args.phase == 'replay':
        path = replay_input(out)
        env = dict(os.environ,LF_EPI_DIRECT_REPLAY=str(path),FALCOR_DEVMODE='0')
        with (out/'captured-replay.log').open('w') as log:
            subprocess.run([str(v.DEPLOY/'FalcorTest.exe'),'--device-type','d3d12',
                            '--test-case','LightFieldEPIDirectCapturedReplay'],env=env,cwd=v.ROOT,
                           stdout=log,stderr=subprocess.STDOUT,check=True,timeout=300)
    if args.phase != 'prepare':
        analyze(out)
    assert v.runtime_hashes(v.DEPLOY) == manifest['runtimeHashes']
    manifest.update(lastCompletedPhase=args.phase,status='in-progress',runtimeUnchanged=True)
    v.write(out/'manifest.json',manifest)
    v.write(out/'progress.json',dict(active=None,completedPhase=args.phase,finished=time.time()))


if __name__ == '__main__':
    main()
