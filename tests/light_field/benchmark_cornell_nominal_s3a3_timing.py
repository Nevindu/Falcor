"""Prepare/run/report a D:-only, timing-only Cornell S3 -> A3 benchmark."""
import argparse
import hashlib
import json
import os
import shutil
import statistics
import subprocess
import time
from pathlib import Path

SOURCE = Path('D:/Falcor9-Benchmarks/cornell-nominal-band-sweep-rect/20261112T155921945476Z')
WORKER = Path(__file__).with_name('render_cornell_nominal_s3a3_timing.py')


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def write(path, data):
    path.write_text(json.dumps(data, indent=2), encoding='utf-8')


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def prepare(out):
    assert out.resolve().drive.lower() == 'd:' and (out / 'benchmark-registration.json').exists()
    assert not (out / 'manifest.json').exists(), 'Already prepared; inspect before resuming'
    prior = read(SOURCE / 'manifest.json')
    runtime = Path(prior['runtime'])
    assert shutil.disk_usage(out).free > 8 * 2**30
    print('Copying frozen runtime to', out / 'runtime', flush=True)
    shutil.copytree(runtime, out / 'runtime')
    for name in ('cornell_box.pyscene', 'calibration.json'):
        shutil.copy2(SOURCE / name, out / name)
    shutil.copy2(SOURCE / 'manifest.json', out / 'prior-manifest.json')
    shutil.copy2(WORKER, out / 'worker.py')
    shutil.copy2(__file__, out / Path(__file__).name)
    config = read(SOURCE / 'config.json')
    config['scene'] = str(out / 'cornell_box.pyscene')
    options = config['options']
    lf = options['lightFieldOptions']
    lf.update(calibrationProfile=str(out / 'calibration.json'), rounds=2, epiDirectSpatialRounds=1,
        epiNeighbors=3, spatialNeighbors=3, angularNeighbors=0, epiDirectFinalNeighbors=0,
        epiDirectFinalSeedRound=-1, epiDirectViewRadius=4., epiRowRadius=1,
        epiDirectResidualRadius=8., epiDirectNominalRowMaskTile=0, profileReuseStages=False,
        neighborDiagnosticSamples=0, measureReuseSuccess=False, validateTransport=False)
    write(out / 'config.json', config)
    hashes = {}
    for p in sorted((out / 'runtime').rglob('*')):
        if p.is_file():
            rel = p.relative_to(out / 'runtime').as_posix()
            hashes[rel] = sha(p)
            assert hashes[rel] == sha(runtime / rel), rel
    expected = prior['runtimeHashes']
    mismatches = [rel for rel, digest in expected.items() if hashes.get(rel) != digest]
    assert not mismatches, ('Preserved runtime differs from prior manifest', mismatches[:10])
    (out / 'scratch').mkdir()
    (out / 'shader-cache').mkdir()
    write(out / 'manifest.json', dict(runtime=str(out / 'runtime'), sourceRuntime=str(runtime),
        sourceCampaign=str(SOURCE), runtimeHashes=hashes, sourceManifestSHA256=sha(SOURCE / 'manifest.json'),
        priorSourceMetadata=prior.get('source'), numpyPath=prior['numpyPath'], numpyHashes=prior['numpyHashes'],
        camera=prior['camera'], workerSHA256=sha(out / 'worker.py'), configSHA256=sha(out / 'config.json'),
        sceneSHA256=sha(out / 'cornell_box.pyscene'), calibrationSHA256=sha(out / 'calibration.json'),
        preservedRuntimeHashParity=True, runtimeCopyHashParity=True))
    write(out / 'protocol.json', dict(schedule='S3 -> A3 (two sequential rounds)',
        dimensions=[1440,2560], samplesPerPixel=1, initialRISTreesPerPhysicalSubpixel=1, bounces=6,
        spatial='SameViewRect +/-116 horizontal subpixel addresses, +/-37 rows; three neighbors',
        angular='DiscreteNominal Point EPIDirect rank tiles; V=4, Ry=1, Rx=8 logical pixels; three neighbors; mask off',
        gating='Normal/depth gates on; no refill', temporal=False, repurposing=False, shift='Hybrid',
        scene='Fully diffuse Cornell, emission-only StandardMaterial light, 18.409167 mm/view',
        lighting='Primary emission separate, reflected DI reused; RTXDI off',
        reference=None, errorMetrics='None; no reference read or rendered',
        timing='Three independent processes. Each: 2s preconditioning, 24 warmup, 16 GPU-fenced frames; profiler off. Headline: median of process medians.',
        timedSeeds=[700000+1000003*(24+i) for i in range(16)], captureSeed=27182819,
        profile='One separate profiler-on process; 32 event records using the same 16 seeds twice. Not additive to profiler-off frame time.',
        capture='One native interlaced frame, linear EXR plus display PNG of that same frame; capture outside timing'))
    print('PREPARED', out, flush=True)


def idle():
    proc = subprocess.run(['powershell','-NoProfile','-Command','@(Get-Process Mogwai,FalcorTest -ErrorAction SilentlyContinue).Id'], capture_output=True,text=True)
    assert not proc.stdout.strip(), 'Another renderer is active; do not interrupt it'
    rows=[]
    for i in range(3):
        raw=subprocess.check_output(['nvidia-smi','--query-gpu=utilization.gpu,memory.used,temperature.gpu','--format=csv,noheader,nounits'],text=True).strip()
        rows.append([float(v.strip()) for v in raw.split(',')])
        if i < 2: time.sleep(1)
    assert max(row[0] for row in rows) <= 10, ('Other GPU workload active', rows)
    return rows


def run(out):
    manifest=read(out/'manifest.json')
    assert sha(out/'worker.py') == manifest['workerSHA256']
    for label in ('timing-0','timing-1','timing-2','profile'):
        folder=out/label
        if (folder/'completion.json').exists():
            assert read(folder/'process-result.json')['code']==0
            continue
        assert not folder.exists(), 'Inspect incomplete job: '+str(folder)
        before=idle()
        folder.mkdir()
        cfg=read(out/'config.json')
        cfg.update(phase='profile' if label=='profile' else 'timing',capture=label=='timing-0')
        cfg['options']['lightFieldOptions']['profileReuseStages']=label=='profile'
        write(folder/'settings.json',cfg)
        write(folder/'gpu-before.json',before)
        env={k:v for k,v in os.environ.items() if not k.startswith(('LF_','SV_','FALCOR_'))}
        env.update(LF_S3A3_RUN=str(out),LF_S3A3_JOB=str(folder),FALCOR_DEVMODE='0',
            TEMP=str(out/'scratch'),TMP=str(out/'scratch'),PYTHONDONTWRITEBYTECODE='1')
        command=[str(out/'runtime/Mogwai.exe'),'--headless','--device-type','d3d12',
            '--shadercache',str(out/'shader-cache'),'--script',str(out/'worker.py')]
        write(folder/'launch.json',dict(command=command,cwd=str(out),scratch=str(out/'scratch')))
        print('RUNNING',label,flush=True)
        start=time.perf_counter()
        with (folder/'process.log').open('w') as log:
            proc=subprocess.run(command,cwd=out,env=env,stdout=log,stderr=subprocess.STDOUT,
                timeout=900,creationflags=subprocess.CREATE_NO_WINDOW)
        write(folder/'process-result.json',dict(code=proc.returncode,seconds=time.perf_counter()-start))
        assert proc.returncode==0 and (folder/'completion.json').exists(), label
        assert '(Error)' not in (folder/'process.log').read_text(errors='replace'),label
        print('FINISHED',label,flush=True)


def report(out):
    medians=[]
    for i in range(3):
        folder=out/f'timing-{i}'
        assert read(folder/'completion.json')['complete'] and read(folder/'process-result.json')['code']==0
        t=read(folder/'timing.json')
        assert len(t['samplesMs'])==16 and not t['profilerEnabled']
        medians.append(statistics.median(t['samplesMs']))
    assert read(out/'profile/completion.json')['complete'] and read(out/'profile/process-result.json')['code']==0
    p=read(out/'profile/profile.json')
    stages={name:statistics.median(ev['records']) for name,ev in p['events'].items() if name.endswith('/gpu_time')}
    assert all(any(f'/LF reuse round {i}/' in name for name in stages) for i in (1,2))
    assert not any('/LF reuse round 3/' in name for name in stages)
    exrs=list((out/'images').glob('*.exr'))
    assert len(exrs)==1 and exrs[0].stat().st_size>0
    pngs=list((out/'images').glob('*.png'));assert len(pngs)==1
    frame=statistics.median(medians)
    result=dict(frameMs=frame,fps=1000/frame,processMedianMs=medians,gpuStageMedianMs=stages,
        adapter=read(out/'timing-0/device.json'),capture=read(out/'timing-0/capture.json'),
        images={str(p.relative_to(out)):dict(bytes=p.stat().st_size,sha256=sha(p)) for p in exrs+pngs},
        errorMetricsComputed=False,referenceRendered=False,profileFrameCount=p['frame_count'])
    write(out/'results.json',result)
    lines=['# Cornell nominal S3 -> A3 quick timing','',
        f'Frame time: **{frame:.6f} ms**, **{1000/frame:.3f} FPS**.',
        f'Independent process medians: {", ".join(f"{v:.6f}" for v in medians)} ms.','',
        'Native 1440x2560 DiscreteNominal Point; 1 initial tree per physical subpixel; Hybrid, six bounces. '
        'S3 SameViewRect (+/-116 horizontal addresses, +/-37 rows), then A3 nominal rank tiles '
        '(+/-4 views, +/-1 row, +/-8 logical pixels), normal/depth gates, no refill. Temporal/repurposing/RTXDI off.',
        ('Private host build enables matching three-slot nominal rank-tile spatial prefixes. Current host sources and deployed shaders are hash recorded; Falcor core and diffuse scene/material policy are preserved. Production source files are unchanged.' if read(out/'manifest.json').get('privateHostChange') else 'Frozen runtime and scene copied with SHA-256 parity from the prior nominal band sweep. No production source changes.'),'',
        'Timing: three separately warmed processes; 2s preconditioning, 24 warmup, 16 fenced frames each, profiler OFF. '
        'Median of process medians. Setup, seed assignment, capture and readback excluded.','',
        'GPU stages below are medians from a separate profiler-ON process; they cannot reconstruct profiler-OFF frame time.','',
        '| Round | Selection ms | Shift ms | Gather ms |','|---|---:|---:|---:|']
    for i,label in ((1,'S3'),(2,'A3')):
        vals=[next(v for k,v in stages.items() if f'/LF reuse round {i}/' in k and k.endswith('/'+name+'/gpu_time')) for name in ('LF neighbor selection','LF path shifts','LF reservoir gather')]
        lines.append('| '+label+' | '+' | '.join(f'{v:.6f}' for v in vals)+' |')
    lines += ['',f'One frame retained (seed 27182819): `{exrs[0].name}` and the display PNG of the same interlaced image.',
        'PNG display mapping: RGB/(1+RGB), gamma 1/2.2. No reconstruction, accumulation or error metrics.',
        'Exact config, camera, materials, binary/shader hashes, seeds, raw timing, profile and process evidence are retained beside this report.']
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    write(out/'completion.json',dict(complete=True,timingProcesses=3,profileProcesses=1,interlacedFramesSaved=1,
        errorMetricsComputed=False,reportSHA256=sha(out/'REPORT.md'),resultsSHA256=sha(out/'results.json'),
        completedUTC=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))
    print(json.dumps(dict(frameMs=frame,fps=1000/frame,processMedianMs=medians,images=[str(p) for p in exrs+pngs])),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=['prepare','run','report'])
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    assert args.out.resolve().drive.lower()=='d:'
    globals()[args.action](args.out.resolve())
