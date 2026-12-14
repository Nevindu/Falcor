"""Replay frozen matched LF/SV presets with GPU timestamps and untimed image validation.

This is a diagnostic campaign, not new equal-time matching. No production files are
modified. LF coarse/fine scopes quantify timestamp instrumentation overhead.
"""
import copy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'build/lf-sv-gated-profile/20261013'
LF = ROOT / 'build/lf-singleview-disk/20261013/campaign-v2'
SV = ROOT / 'build/single-view-separate-di-1tree/20261013'


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    path.write_text(json.dumps(value, indent=2))


def sha(path):
    return hashlib.file_digest(path.open('rb'), 'sha256').hexdigest()


PROTOCOL = '''if cfg['phase'] == 'profile':
    precondition_start = time.perf_counter()
    i = 0
    while time.perf_counter() - precondition_start < 2:
        estimate(1700000 + i * 7919)
        i += 1
    before = []
    for i in range(40):
        elapsed = estimate(700000 + i * 1000003)
        if i >= 24:
            before.append(elapsed)
    m.profiler.enabled = True
    for i in range(24):
        estimate(1700000 + i * 7919)
    # Falcor consumes the first frame to establish the capture lanes; GPU
    # queries are read one frame late. Save all 32 resulting records.
    m.profiler.start_capture(33)
    profiled = [estimate(3700000 + i * 7919) for i in range(33)]
    save('profile.json', m.profiler.end_capture())
    m.profiler.enabled = False
    after = []
    for i in range(40):
        elapsed = estimate(700000 + i * 1000003)
        if i >= 24:
            after.append(elapsed)
    save('wall-times.json', dict(beforeMs=before, afterMs=after, profiledMs=profiled,
         note='Before/after: profiler OFF. No captures or statistics inside timed regions.',
         seedAssignmentTimed=False, waitForDevice=True, captureFrames=33, warmupFrames=24))
    if cfg.get('validationCapture'):
        estimate(100000)
        CAPTURE_CODE
elif cfg['phase'] == 'timing':'''


def runtime_hashes(runtime):
    # Executables, runtime DLLs and shader source actually deployed by each campaign.
    return {str(p.relative_to(runtime)): sha(p) for p in sorted(runtime.rglob('*'))
            if p.is_file() and p.suffix.lower() in ('.exe', '.dll', '.slang', '.slangh')}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    definitions = {
        'sv': (SV, SV/'validation/reuse-native/settings.json', 'render_single_view_equal_time.py', 'SV_EQUAL_TIME'),
        'lf-coarse': (LF, LF/'quality/gated-1/settings.json', 'render_lf_singleview_disk.py', 'LF_EQUAL_TIME'),
        'lf-fine': (LF, LF/'quality/gated-1/settings.json', 'render_lf_singleview_disk.py', 'LF_EQUAL_TIME'),
    }
    provenance_path = OUT/'provenance.json'
    if provenance_path.exists():
        provenance = read(provenance_path)
    else:
        provenance = dict(purpose=__doc__, controllerSHA256=sha(Path(__file__)),
            originalFrameMs=dict(lf=53.792999940924346, sv=15.9664),
            runtimes={name:dict(path=str(root/'runtime'), hashes=runtime_hashes(root/'runtime'))
                      for name,root in [('lf',LF),('sv',SV)]},
            profileScope='GPU timestamp regions, not RT-unit or memory hardware counters')
        write(provenance_path, provenance)
    for name,(campaign,settings,worker_name,prefix) in definitions.items():
        source = (campaign/worker_name).read_text(encoding='utf-8')
        capture = ("save('validation.json', dict(seed=100000, image=capture('validation')))"
                   if prefix == 'LF_EQUAL_TIME' else
                   "m.frameCapture.baseFilename = 'validation'\n        m.frameCapture.capture()\n        device.wait()\n        save('validation.json', dict(seed=100000, image=completed_capture('validation').name))")
        assert source.count("if cfg['phase'] == 'timing':") == 1
        source = source.replace("if cfg['phase'] == 'timing':", PROTOCOL.replace('CAPTURE_CODE',capture))
        (OUT/(name+'-worker.py')).write_text(source,encoding='utf-8')
    sequence = [variant for order in [('sv','lf-coarse','lf-fine'),
                 ('lf-fine','sv','lf-coarse'),('lf-coarse','lf-fine','sv')]
                for variant in order]
    counts = dict.fromkeys(definitions,0)
    started = time.time()
    for index,name in enumerate(sequence):
        repeat = counts[name]
        counts[name] += 1
        folder = OUT/f'{name}-{repeat+1}'
        if (folder/'completion.json').exists():
            assert read(folder/'profile.json')['frame_count'] == 32
            continue
        assert not folder.exists(), f'Incomplete run must be inspected before retry: {folder}'
        busy = subprocess.run(['powershell','-NoProfile','-Command',
            '@(Get-Process Mogwai,FalcorTest -ErrorAction SilentlyContinue).Id'],capture_output=True,text=True)
        assert not busy.stdout.strip(), 'Another renderer is running'
        folder.mkdir()
        campaign,settings,worker_name,prefix = definitions[name]
        cfg = copy.deepcopy(read(settings))
        cfg.update(phase='profile', seeds=[], validationCapture=(repeat==0))
        if name.startswith('lf'):
            cfg['options']['lightFieldOptions']['profileReuseStages'] = name == 'lf-fine'
        write(folder/'settings.json',cfg)
        env = {k:v for k,v in os.environ.items() if not k.startswith(('LF_','SV_EQUAL_TIME'))}
        env.update({prefix+'_OUTPUT':str(folder),prefix+'_SETTINGS':str(folder/'settings.json'),
                    'FALCOR_DEVMODE':'0'})
        write(OUT/'progress.json', dict(completed=index,total=len(sequence),running=folder.name,
                                      seconds=time.time()-started))
        print('START',folder.name,flush=True)
        with (folder/'process.log').open('w') as log:
            result = subprocess.run([str(campaign/'runtime/Mogwai.exe'),'--headless',
                '--device-type','d3d12','--script',str(OUT/(name+'-worker.py'))],
                cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=600)
        assert result.returncode == 0, f'{folder}: {result.returncode}'
        assert read(folder/'completion.json')['complete']
        assert read(folder/'profile.json')['frame_count'] == 32
        print('DONE',folder.name,flush=True)
        write(OUT/'progress.json',dict(completed=index+1,total=len(sequence),running=None,
                                     seconds=time.time()-started))
    provenance['runtimeUnchanged'] = all(
        runtime_hashes(Path(row['path'])) == row['hashes'] for row in provenance['runtimes'].values())
    assert provenance['runtimeUnchanged']
    provenance['workerHashes'] = {p.name:sha(p) for p in OUT.glob('*-worker.py')}
    write(provenance_path,provenance)
    print('PROFILE_CAMPAIGN_COMPLETE',flush=True)


if __name__ == '__main__':
    main()
