"""Freeze, validate and run the single-view Cornell 1/32-tree benchmark.

Explicit `run` renders. `validate` runs only campaign correctness checks.
Completed worker folders are audited and reused on resume; failed workers are
retained and stop the controller. No existing experiment folder is overwritten.
"""
from __future__ import annotations
import argparse
import copy
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import statistics as st
import subprocess
import time
import traceback
import numpy as np
import OpenEXR
from gris_32_tree_equal_time import select_pt_spp, summarize_timing

ROOT = Path(__file__).resolve().parents[2]
DEPLOY = ROOT / 'build/windows-ninja-msvc/bin/Release'
HERE = Path(__file__).resolve().parent
WORKER = HERE / 'render_single_view_equal_time.py'
PLAN = ROOT / 'docs/light_field/SINGLE_VIEW_RESTIR_EQUAL_TIME_PLAN.json'
PROTOCOL = PLAN.with_name('SINGLE_VIEW_RESTIR_EQUAL_TIME_PROTOCOL.md')
METRICS = ('RMSE', 'relRMSE', 'MAPE')
IGNORE = shutil.ignore_patterns('*.pdb', '*.lib', '*.exp', '*.log', '*.pyc', '__pycache__', '.shadercache')


def read(path):
    return json.loads(path.read_text())


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(data, indent=2, default=str))
    for attempt in range(500):
        try:
            temp.replace(path)
            return
        except PermissionError:
            if attempt == 499:
                raise
            time.sleep(.01)


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def files(folder):
    for directory, dirs, names in os.walk(folder):
        excluded = IGNORE(directory, dirs + names)
        dirs[:] = [d for d in dirs if d not in excluded]
        for name in names:
            if name not in excluded:
                yield Path(directory) / name


def rgb(path, dimensions=None):
    with OpenEXR.File(str(path)) as f:
        result = next(iter(f.channels().values())).pixels[..., :3].copy()
    if dimensions:
        assert result.shape == (dimensions[1], dimensions[0], 3), (path, result.shape)
    assert np.isfinite(result).all() and result.min() >= 0 and result.max() > 0, path
    return result


def exr(path, value):
    OpenEXR.File({}, {'RGB': np.ascontiguousarray(value, dtype=np.float32)}).write(str(path))


def subset(actual, expected, prefix=''):
    for key, value in expected.items():
        got = actual.get(key)
        if isinstance(value, dict):
            subset(got or {}, value, prefix + key + '.')
        elif isinstance(value, list):
            assert got is not None and np.allclose(got, value, rtol=1e-6, atol=1e-7), (prefix+key, got, value)
        elif isinstance(value, float):
            assert got is not None and math.isclose(got, value, rel_tol=1e-6, abs_tol=1e-7), (prefix+key, got, value)
        else:
            assert got == value, (prefix+key, got, value)


class Campaign:
    def __init__(self, root):
        self.root = root.resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.manifest_path = self.root / 'manifest.json'
        if not self.manifest_path.exists():
            runtime_size = sum(p.stat().st_size for p in files(DEPLOY))
            free = shutil.disk_usage(self.root).free
            assert free > runtime_size + (8 << 30), 'Insufficient C: space'
            self.progress('Freezing runtime, sources and inputs')
            shutil.copytree(DEPLOY, self.root / 'runtime', ignore=IGNORE)
            shutil.copytree(ROOT / 'Source', self.root / 'source', ignore=IGNORE)
            shutil.copy2(PLAN, self.root / PLAN.name)
            shutil.copy2(PROTOCOL, self.root / PROTOCOL.name)
            # Cornell is procedural and imports no external assets.
            shutil.copy2(ROOT / read(PLAN)['scene'], self.root / 'cornell_box.pyscene')
            for p in (Path(__file__), WORKER, HERE / 'gris_32_tree_equal_time.py'):
                shutil.copy2(p, self.root / p.name)
            for args, name in ((['status', '--short'], 'git-status.txt'), (['diff', '--binary'], 'working-tree.diff')):
                result = subprocess.run(['git', *args], cwd=ROOT, capture_output=True)
                (self.root / name).write_bytes(result.stdout)
            hashes = {str(p.relative_to(self.root)): sha(p) for folder in ('runtime', 'source') for p in files(self.root / folder)}
            for p in self.root.iterdir():
                if p.is_file() and p.name not in ('progress.json',):
                    hashes[p.name] = sha(p)
            write(self.manifest_path, dict(createdUTC=datetime.now(timezone.utc).isoformat(),
                  frozenHashes=hashes, storage=dict(runtimeBytes=runtime_size, initialFreeBytes=free),
                  supportValidation=str(ROOT / 'build/single-view-restir-support/20261012/validation.json')))
        self.manifest = read(self.manifest_path)
        self.plan = read(self.root / PLAN.name)
        self.device = read(self.root / 'device.json') if (self.root / 'device.json').exists() else None
        self.camera = read(self.root / 'camera.json') if (self.root / 'camera.json').exists() else None

    def progress(self, message, **extra):
        write(self.root / 'progress.json', dict(timeUTC=datetime.now(timezone.utc).isoformat(), message=message, **extra))
        print(message, flush=True)

    def config(self, reuse, spp, phase, *, small=False, seeds=None, spatial=True):
        options = copy.deepcopy(self.plan['commonPathTracerOptions'])
        options.update(samplesPerPixel=spp, useReSTIRPT=reuse, fixedSeed=900000,
                       reSTIRPathTracingOptions=copy.deepcopy(self.plan['reSTIRPathTracingOptions']))
        options['reSTIRPathTracingOptions']['useSpatialResampling'] = spatial
        dims = [65, 33] if small else self.plan['dimensions']
        camera = copy.deepcopy(self.plan['camera'])
        camera['aspectRatio'] = dims[0] / dims[1]
        cfg = dict(options=options, phase=phase, dimensions=dims, camera=camera,
                    vbufferOptions=self.plan['vbufferOptions'], scene=str(self.root / 'cornell_box.pyscene'),
                    seeds=seeds if seeds is not None else self.plan['qualitySeeds'],
                    streaming=phase == 'reference')
        if phase == 'timing':
            cfg['preconditioningSeconds'] = 2.0
        return cfg

    def audit(self, folder, cfg):
        subset(read(folder / 'effective-properties.json'), {k:v for k,v in cfg['options'].items() if k!='fixedSeed'})
        subset(read(folder / 'vbuffer-properties.json'), cfg['vbufferOptions'])
        state = read(folder / 'configuration.json')
        subset(state, dict(dimensions=cfg['dimensions'], scene=cfg['scene'], accumulation='None', profilerEnabled=False))
        subset(state['camera'], cfg['camera'])
        device = read(folder / 'device.json')
        assert device['api'] == 'Direct3D 12'
        if self.device:
            assert device == self.device, 'Device changed'
        else:
            self.device = device
            write(self.root / 'device.json', device)
        if cfg['dimensions'] == self.plan['dimensions']:
            if self.camera:
                assert state['camera'] == self.camera, 'Camera differs across native workers'
            else:
                self.camera = state['camera']
                write(self.root / 'camera.json', self.camera)
        if cfg['phase'] == 'timing':
            t = read(folder / 'timing.json')
            subset(t, dict(warmupTrials=24, measuredTrials=16, profilerEnabled=False,
                          captureEnabled=False, statisticsReadback=False, seedAssignmentTimed=False))
            assert t['preconditioningSeconds'] == cfg['preconditioningSeconds'] == 2.0
            assert t['preconditioningFrames'] > 0
            assert len(t['samplesMs']) == 16 and min(t['samplesMs']) > 0
        else:
            rows = read(folder / 'samples.json')
            assert [r['seed'] for r in rows] == cfg['seeds']
        log = (folder / 'process.log').read_text(errors='replace')
        assert '(Error)' not in log and 'Traceback (most recent call last)' not in log, folder

    def worker(self, label, cfg):
        folder = self.root / label
        if (folder / 'completion.json').exists():
            assert read(folder / 'settings.json') == cfg, 'Cannot resume with different settings'
            self.audit(folder, cfg)
            if cfg['streaming']:
                assert (folder / 'sum.npy').exists(), 'Incomplete streaming reduction'
            return folder
        if folder.exists():
            raise RuntimeError(f'Incomplete worker retained for investigation: {folder}')
        assert shutil.disk_usage(self.root).free > (8 << 30)
        busy = subprocess.run(['powershell', '-NoProfile', '-Command',
                              '@(Get-Process Mogwai,FalcorTest -ErrorAction SilentlyContinue).Id'], capture_output=True, text=True)
        assert not busy.stdout.strip(), 'Another GPU renderer is running'
        folder.mkdir(parents=True)
        write(folder / 'settings.json', cfg)
        env = {k:v for k,v in os.environ.items() if not k.startswith(('LF_', 'SV_EQUAL_TIME'))}
        env.update(SV_EQUAL_TIME_OUTPUT=str(folder), SV_EQUAL_TIME_SETTINGS=str(folder / 'settings.json'),
                   FALCOR_DEVMODE='0', PYTHONDONTWRITEBYTECODE='1')
        self.progress('Running ' + label)
        start = time.monotonic()
        total, consumed, stream_records = None, 0, []
        with (folder / 'process.log').open('w') as log:
            p = subprocess.Popen([str(self.root / 'runtime/Mogwai.exe'), '--headless', '--device-type', 'd3d12',
                                  '--script', str(self.root / WORKER.name)], cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
            write(folder / 'process.json', dict(pid=p.pid, startedUTC=datetime.now(timezone.utc).isoformat()))
            try:
                while p.poll() is None:
                    if cfg['streaming'] and (folder / 'samples.json').exists():
                        for row in read(folder / 'samples.json')[consumed:]:
                            path = folder / row['image']
                            assert path.resolve().parent == folder.resolve()
                            image = rgb(path, cfg['dimensions']).astype(np.float64)
                            total = image if total is None else total + image
                            stream_records.append(dict(**row, sha256=sha(path)))
                            path.unlink()  # Only this acknowledged, campaign-owned capture.
                            (folder / f'ack-{consumed:04d}').write_text('reduced in CPU float64')
                            consumed += 1
                            if consumed % 16 == 0:
                                self.progress(f'{label}: {consumed}/{len(cfg["seeds"])} reference frames reduced')
                    if time.monotonic() - start > 7200:
                        raise TimeoutError(label)
                    time.sleep(.04 if cfg['streaming'] else .5)
            except BaseException:
                p.terminate()
                p.wait(timeout=30)
                raise
        assert p.returncode == 0 and (folder / 'completion.json').exists(), f'Worker failed: {folder}'
        if cfg['streaming']:
            assert consumed == len(cfg['seeds'])
            np.save(folder / 'sum.npy', total)
            write(folder / 'stream-reduction.json', dict(frames=consumed, arithmetic='CPU float64', framesDeleted=True, records=stream_records))
        write(folder / 'elapsed.json', dict(wallSeconds=time.monotonic()-start))
        self.audit(folder, cfg)
        return folder

    def validate(self):
        target = self.root / 'validation.json'
        if target.exists():
            assert read(target)['status'] == 'passed-with-diagnostic-limitations'
            return
        comparisons = []
        for trees in (1, 32):
            cfg = self.config(True, trees, 'smoke', small=True, seeds=[100000, 999999, 100000])
            a = self.worker(f'validation/repeat-{trees}-a', cfg)
            b = self.worker(f'validation/repeat-{trees}-b', cfg)
            images = [rgb(a / r['image'], cfg['dimensions']) for r in read(a / 'samples.json')]
            np.testing.assert_array_equal(images[0], images[2])
            np.testing.assert_array_equal(images[0], rgb(b / read(b / 'samples.json')[0]['image']))
            assert not np.array_equal(images[0], images[1])
            native = self.worker(f'validation/native-{trees}', self.config(True, trees, 'smoke', seeds=[100000]))
            rgb(native / read(native / 'samples.json')[0]['image'], self.plan['dimensions'])
        # Test brightness with independent seed ensembles, including visible
        # emitters and background. This is a scalar diagnostic, not a bias proof.
        seeds = [15000000 + 7919*i for i in range(128)]
        means = {}
        for reuse, spp in ((False, 32), (True, 1), (True, 16), (True, 17), (True, 32)):
            label = ('restir' if reuse else 'pt') + str(spp)
            cfg = self.config(reuse, spp, 'ensemble', small=True, seeds=seeds, spatial=False)
            folder = self.worker('validation/ensemble-' + label, cfg)
            means[label] = [float(rgb(folder / r['image']).astype(np.float64).mean()) for r in read(folder / 'samples.json')]
        baseline = np.array(means['pt32'])
        for label, values in means.items():
            if label == 'pt32':
                continue
            delta = np.array(values)-baseline
            se = float(delta.std(ddof=1)/np.sqrt(len(delta)))
            z = abs(float(delta.mean())) / max(se, 1e-20)
            comparisons.append(dict(method=label, mean=float(np.mean(values)), ptMean=float(baseline.mean()),
                                    pairedDifference=float(delta.mean()), standardError=se, z=z, passFourSE=z<=4))
        write(self.root / 'validation/ensemble-results.json', dict(means=means, comparisons=comparisons))
        assert all(c['passFourSE'] for c in comparisons), 'No-reuse ensemble brightness check failed'
        # Frozen-source audit: preserve exact implementation as evidence.
        checks = {
            'Modules/ReSTIRPathTracing/ReSTIRPT.slang': [
                'pathReservoir.weight / (pathReservoir.M * pHat)', 'pathReservoir.M = 1;',
                'path.getSampleIdx() == totalSamples - 1', 'path.getSampleIdx() == 0',
                'path.restirPTData.pathRcInfo.initRandomSeed', '+ spatialRoundId'],
            'Modules/ReSTIRPathTracing/PathReservoir.slang': ['r.M = 1;', 'this.M += 1',
                'this.initRandomSeed = sampleSelected ? initRandomSeed : this.initRandomSeed'],
            'Modules/ReSTIRPathTracing/ReSTIRPathTracing.cpp': ['iteration < mOptions.spatialIterations',
                'std::swap(mpReservoirs, mpPrevReservoirs)'],
            'Modules/ReSTIRPathTracing/ReSTIRPathTracing.h': ['reservoirCountPerPixel = 1',
                'useReservoirCompression = false', 'ReSTIRPT::RetraceScheduleType::Compact'],
        }
        for rel, patterns in checks.items():
            source = (self.root / 'source' / rel).read_text()
            for pattern in patterns:
                assert pattern in source, (rel, pattern)
        write(target, dict(status='passed-with-diagnostic-limitations', seedReplay='bitwise within and across processes',
              nativeSmokeTreeCounts=[1,32], noReuseEnsemble=comparisons, sourceAudit=checks,
              priorSupportValidation=self.manifest['supportValidation'],
              limitations=['Per-pixel merge/replay counters and sampled-neighbour rejection readbacks were not implemented; merge and round scheduling are source-audited.',
                           'Camera matrices are not exposed by Python; all available pose/lens fields are audited.']))

    def timing(self, label, reuse, spp):
        folder = self.worker(label, self.config(reuse, spp, 'timing'))
        return read(folder / 'timing.json')['samplesMs']

    def triple(self, label, reuse, spp):
        result = summarize_timing([self.timing(f'{label}/r{i}', reuse, spp) for i in range(3)])
        write(self.root / label / 'summary.json', result)
        assert result['processMedianCv'] <= .05, ('Timing CV exceeds 5%', label, result)
        return result

    def interleaved(self, label, trees, spp):
        series = {k:[] for k in ('reuse','pt','nextPt')}
        order = list(series)
        for i in range(3):
            for method in order[i:] + order[:i]:
                series[method].append(self.timing(f'{label}/r{i}-{method}', method=='reuse',
                    trees if method=='reuse' else spp + (method=='nextPt')))
        result = {k:summarize_timing(v) for k,v in series.items()}
        result['ptSpp'] = spp
        result['bracketValid'] = result['pt']['robustMedianMs'] <= result['reuse']['robustMedianMs'] < result['nextPt']['robustMedianMs']
        result['cvValid'] = all(result[k]['processMedianCv']<=.05 for k in series)
        write(self.root / label / 'summary.json', result)
        self.progress(f'{label}: PT{spp} {result["pt"]["robustMedianMs"]:.3f} ms; ReSTIR {result["reuse"]["robustMedianMs"]:.3f} ms; PT{spp+1} {result["nextPt"]["robustMedianMs"]:.3f} ms')
        return result

    def comparison(self, trees, attempt=0):
        label = f'timing-v2/trees-{trees}' + (f'-recovery-{attempt}' if attempt else '')
        finished = self.root / label / 'comparison.json'
        if finished.exists():
            saved = read(finished)
            if saved['status'] == 'unresolved-integer-boundary':
                return self.boundary_alternative(label, saved)
            if saved['status'] != 'accepted' and attempt < 2:
                return self.comparison(trees, attempt+1)
            return saved
        budget = self.triple(label+'/search/reuse', True, trees)['robustMedianMs']
        probes = {}
        def measure(spp):
            if spp not in probes:
                probes[spp] = self.triple(f'{label}/search/pt-{spp}', False, spp)
                # Retain and retime any measured reversal instead of using it.
                ordered = sorted(probes)
                for a,b in zip(ordered, ordered[1:]):
                    if probes[a]['robustMedianMs'] > probes[b]['robustMedianMs']:
                        probes[a] = self.triple(f'{label}/search/retime-pt-{a}-after-{spp}', False, a)
                        probes[b] = self.triple(f'{label}/search/retime-pt-{b}-after-{spp}', False, b)
                        assert probes[a]['robustMedianMs'] <= probes[b]['robustMedianMs'], 'Unresolved timing reversal'
                write(self.root / label / 'probes.json', probes)
            return probes[spp]
        match = select_pt_spp(budget, measure)
        write(self.root / label / 'initial-match.json', match)
        spp = match['ptSpp']
        for boundary_attempt in range(3):
            pre = self.interleaved(f'{label}/calibration-{boundary_attempt}', trees, spp)
            if pre['bracketValid'] and pre['cvValid']:
                break
            if not pre['cvValid']:
                continue
            spp += -1 if pre['pt']['robustMedianMs'] > pre['reuse']['robustMedianMs'] else 1
            assert 1 <= spp < 128
        else:
            self.progress(f'{label}: integer boundary unresolved after three checks; preserving ambiguity')
            spp = pre['ptSpp']
        # Order alternates across the two independent comparisons.
        quality = {}
        for method in (('reuse','pt') if trees==1 else ('pt','reuse')):
            cfg = self.config(method=='reuse', trees if method=='reuse' else spp, 'quality')
            folder = self.worker(label+'/quality-'+method, cfg)
            quality[method] = str(folder.relative_to(self.root))
            for row in read(folder / 'samples.json'):
                rgb(folder / row['image'], self.plan['dimensions'])
        post = self.interleaved(label+'/verification', trees, spp)
        drift = {k:abs(post[k]['robustMedianMs']/pre[k]['robustMedianMs']-1) for k in ('reuse','pt','nextPt')}
        valid = pre['bracketValid'] and pre['cvValid'] and post['bracketValid'] and post['cvValid'] and max(drift.values())<=.05
        result = dict(trees=trees, ptSpp=spp, pre=pre, post=post, drift=drift, quality=quality,
                      status='accepted' if valid else 'partial-timing-verification-failed')
        write(finished, result)
        if not valid and pre['cvValid'] and post['cvValid'] and max(drift.values())<=.05:
            result['status'] = 'unresolved-integer-boundary'
            write(finished, result)
            return self.boundary_alternative(label, result)
        if not valid and attempt < 2:
            self.progress(f'{label}: final timing verification failed; retaining attempt and rerunning the comparison from timing')
            return self.comparison(trees, attempt+1)
        return result

    def boundary_alternative(self, label, result):
        # This is a sensitivity arm, not a retrospectively accepted PT match.
        spp = result['ptSpp'] + 1
        cfg = self.config(False, spp, 'quality')
        folder = self.worker(label+'/quality-pt-next', cfg)
        for row in read(folder/'samples.json'):
            rgb(folder/row['image'], self.plan['dimensions'])
        result['quality']['ptNext'] = str(folder.relative_to(self.root))
        result['boundaryNote'] = 'Adjacent PT sample counts crossed the measured reuse budget between checks. Both PT counts are reported; no uniquely stable largest integer match is claimed.'
        write(self.root/label/'comparison.json', result)
        return result

    def reference(self, total_spp):
        target = self.root / f'reference/{total_spp}/reference.npy'
        if target.exists():
            return np.load(target)
        frames = total_spp // 32
        halves=[]
        for half, start in enumerate(self.plan['reference']['seedStartByHalf']):
            chunk_sums=[]
            # Fixed 128-frame chunks make extension and successful-block resume exact.
            for begin in range(0,frames,128):
                cfg = self.config(False,16,'reference',seeds=list(range(start+begin,start+begin+128)))
                folder=self.worker(f'reference/half-{half}/frames-{begin:04d}-{begin+127:04d}',cfg)
                chunk_sums.append(np.load(folder/'sum.npy'))
            halves.append(sum(chunk_sums)/frames)
        target.parent.mkdir(parents=True,exist_ok=True)
        for i,half in enumerate(halves):
            np.save(target.parent/f'half-{i}.npy',half)
            exr(target.parent/f'half-{i}.exr',half)
        reference=(halves[0]+halves[1])*.5
        np.save(target,reference)
        exr(target.with_suffix('.exr'),reference)
        write(target.parent/'provenance.json',dict(totalSPP=total_spp,framesPerHalf=frames,sppPerFrame=16,
              arithmetic='CPU float64',hashes={p.name:sha(p) for p in target.parent.iterdir() if p.suffix in ('.npy','.exr')}))
        return reference

    def score(self, comparisons, total_spp):
        reference=self.reference(total_spp)
        eps=max(.01*float(reference.mean()),1e-20)
        denom=reference+eps
        halves=[np.load(self.root/f'reference/{total_spp}/half-{i}.npy') for i in range(2)]
        delta=(halves[0]-halves[1])*.5
        noise=dict(RMSE=float(np.sqrt(np.mean(delta*delta))),relRMSE=float(np.sqrt(np.mean((delta/denom)**2))))
        results=[]
        def errors(image, ref):
            difference=image-ref
            relative=difference/(ref+eps)
            return dict(RMSE=float(np.sqrt(np.mean(difference*difference))),
                        relRMSE=float(np.sqrt(np.mean(relative*relative))), MAPE=float(np.mean(np.abs(relative))))
        for comparison in comparisons:
            arms={}
            methods = ('reuse','pt','ptNext') if 'ptNext' in comparison['quality'] else ('reuse','pt')
            for method in methods:
                folder=self.root/comparison['quality'][method]
                scores=[]
                for row in read(folder/'samples.json'):
                    image=rgb(folder/row['image']).astype(np.float64)
                    scores.append(dict(seed=row['seed'],**errors(image,reference),
                                       againstHalves=[errors(image,half) for half in halves]))
                timing=comparison['post']['nextPt' if method=='ptNext' else method]['robustMedianMs']
                metrics={}
                for key in METRICS:
                    values=[s[key] for s in scores]
                    metrics[key]=dict(mean=st.mean(values),sd=st.stdev(values),se=st.stdev(values)/math.sqrt(len(values)),
                                      timeError=timing*st.mean(v*v for v in values))
                arms[method]=dict(frameMs=timing,spp=comparison['trees'] if method=='reuse' else comparison['ptSpp']+(method=='ptNext'),
                                  metrics=metrics,perSeed=scores)
            differences={}
            for key in METRICS:
                ds=[a[key]-b[key] for a,b in zip(arms['reuse']['perSeed'],arms['pt']['perSeed'])]
                mean=st.mean(ds); margin=2.364624251*st.stdev(ds)/math.sqrt(8)
                differences[key]=dict(mean=mean,ci95=[mean-margin,mean+margin],
                     errorRatio=arms['reuse']['metrics'][key]['mean']/arms['pt']['metrics'][key]['mean'],
                     timeErrorRatio=arms['reuse']['metrics'][key]['timeError']/arms['pt']['metrics'][key]['timeError'])
            half_signs=[np.sign(st.mean(r['againstHalves'][i]['MAPE'] for r in arms['reuse']['perSeed'])-
                                st.mean(r['againstHalves'][i]['MAPE'] for r in arms['pt']['perSeed'])) for i in range(2)]
            results.append(dict(trees=comparison['trees'],ptSpp=comparison['ptSpp'],timingStatus=comparison['status'],
                 budgetUtilization=arms['pt']['frameMs']/arms['reuse']['frameMs'],arms=arms,pairedDifferences=differences,
                 halfMapeOrderingAgrees=bool(half_signs[0]==half_signs[1])))
            if 'ptNext' in arms:
                alternative={}
                for key in METRICS:
                    ds=[a[key]-b[key] for a,b in zip(arms['reuse']['perSeed'],arms['ptNext']['perSeed'])]
                    mean=st.mean(ds); margin=2.364624251*st.stdev(ds)/math.sqrt(8)
                    alternative[key]=dict(mean=mean,ci95=[mean-margin,mean+margin],
                         errorRatio=arms['reuse']['metrics'][key]['mean']/arms['ptNext']['metrics'][key]['mean'],
                         timeErrorRatio=arms['reuse']['metrics'][key]['timeError']/arms['ptNext']['metrics'][key]['timeError'])
                results[-1]['pairedDifferencesAgainstNextPt']=alternative
                results[-1]['boundaryNote']=comparison['boundaryNote']
                half_signs_next=[np.sign(st.mean(r['againstHalves'][i]['MAPE'] for r in arms['reuse']['perSeed'])-
                                        st.mean(r['againstHalves'][i]['MAPE'] for r in arms['ptNext']['perSeed'])) for i in range(2)]
                results[-1]['halfMapeOrderingAgrees'] &= bool(half_signs_next[0]==half_signs_next[1])
        noise_fraction={key:noise[key]/min(arm['metrics'][key]['mean'] for r in results for arm in r['arms'].values()) for key in noise}
        accepted=max(noise_fraction.values())<=.05 and all(r['halfMapeOrderingAgrees'] for r in results)
        result=dict(referenceSPP=total_spp,epsilon=eps,referenceNoise=noise,referenceNoiseFractions=noise_fraction,
                    referenceAccepted=accepted,comparisons=results,validation=read(self.root/'validation.json'))
        write(self.root/f'results-{total_spp}.json',result)
        return result

    def run(self):
        self.validate()
        self.reference(4096)
        comparisons=[self.comparison(trees) for trees in (1,32)]
        for spp in (4096,8192,16384):
            self.progress(f'Scoring against {spp}-SPP split reference')
            result=self.score(comparisons,spp)
            if result['referenceAccepted']:
                break
        self.progress('Verifying frozen runtime and source hashes')
        for rel,digest in self.manifest['frozenHashes'].items():
            assert sha(self.root/rel)==digest, ('Frozen input changed',rel)
        result['frozenInputsUnchanged']=True
        result['status']='complete' if all(c['status']=='accepted' for c in comparisons) else 'complete-with-timing-limitations'
        write(self.root/'results.json',result)
        self.report(result)
        self.progress('Benchmark '+result['status'],referenceSPP=result['referenceSPP'],referenceAccepted=result['referenceAccepted'])

    def report(self,result):
        lines=['# Single-view Cornell equal-time benchmark','',f"Status: {result['status']}. Reference: {result['referenceSPP']} SPP; noise gate passed: {result['referenceAccepted']}.",'',
               '1440×2560; pixel-centre pinhole RGB; three spatial rounds; six unpaired disk proposals; radius 8; Hybrid shifts; temporal reuse off. Timings include VBufferRT and PathTracer, with two seconds of untimed preconditioning, 24 warmups and 16 measured estimates per process. Final times are medians of three process medians.','',
               '| Arm | Trees / SPP | Frame ms | RMSE | relRMSE | MAPE % | ms×RMSE² | ms×relRMSE² | ms×MAPE² |',
               '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
        details=[]
        for comparison in result['comparisons']:
            for method in comparison['arms']:
                arm=comparison['arms'][method]; e=arm['metrics']
                label=f"ReSTIR-{comparison['trees']}" if method=='reuse' else f"PT for {comparison['trees']}-tree" + (' (boundary sensitivity)' if method=='ptNext' else '')
                lines.append(f"| {label} | {arm['spp']} | {arm['frameMs']:.3f} | {e['RMSE']['mean']:.6g} | {e['relRMSE']['mean']:.6g} | {100*e['MAPE']['mean']:.4f} | {e['RMSE']['timeError']:.6g} | {e['relRMSE']['timeError']:.6g} | {e['MAPE']['timeError']:.6g} |")
            details += ['',f"{comparison['trees']}-tree PT budget utilization: {100*comparison['budgetUtilization']:.2f}%. Timing status: {comparison['timingStatus']}.",'']
            if 'boundaryNote' in comparison:
                details += [comparison['boundaryNote'], '']
            for key,d in comparison['pairedDifferences'].items():
                details.append(f"- {key}: ReSTIR/PT error ratio {d['errorRatio']:.4f}; time-error ratio {d['timeErrorRatio']:.4f}; paired ReSTIR−PT 95% interval {d['ci95']}.")
            if 'pairedDifferencesAgainstNextPt' in comparison:
                details += ['', 'Against the next-SPP PT sensitivity arm:', '']
                for key,d in comparison['pairedDifferencesAgainstNextPt'].items():
                    details.append(f"- {key}: error ratio {d['errorRatio']:.4f}; time-error ratio {d['timeErrorRatio']:.4f}; paired 95% interval {d['ci95']}.")
        lines += details
        lines += ['',f"Reference noise / smallest measured error: {result['referenceNoiseFractions']}. MAPE ordering was also checked against each independent half.",'',
                  'Eight independent estimates per arm. Time-error uses time × mean(per-seed error²), with MAPE stored as a ratio. Confidence intervals condition on the finite reference and exclude timing uncertainty.','',
                  'Validation: same-seed replay is bitwise identical within and across fresh processes; native smoke and small no-reuse brightness ensembles passed. Prior support tests covered 1/16/17/32 trees and PT through 128 SPP.','',
                  ('Isolated GPU diagnostics: '+str(result['validation'].get('gpuDiagnostics','Not run; merge/round scheduling is source-audited only.'))), '',
                  'Validation limitations: '+ ' '.join(result['validation']['limitations']) + ' Brightness ensembles are not a proof of unbiasedness.','',
                  'See results.json for per-seed metrics, standard deviations, standard errors and paired intervals; trees-*/comparison.json for full timing brackets/drift; manifest.json for frozen inputs. Reference generation and all image capture are outside timing budgets.']
        (self.root/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=['validate','run'])
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    campaign=Campaign(args.output)
    try:
        campaign.validate() if args.command=='validate' else campaign.run()
    except BaseException:
        write(campaign.root/'failure.json',dict(timeUTC=datetime.now(timezone.utc).isoformat(),traceback=traceback.format_exc()))
        campaign.progress('Stopped on failure; existing artifacts retained')
        raise
