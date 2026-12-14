"""Isolated cached-view diagnosis against the accepted LF execution optimizations."""
import argparse, copy, json, os, shutil, statistics, subprocess
from pathlib import Path
import numpy as np
import diagnose_lf_joint_gap as d

ROOT = d.ROOT
OUT = ROOT / 'build/lf-cached-view/20261014'
BASE = ROOT / 'build/lf-execution-audit/20261014'
SHADERS = ['ReSTIRPathTracing/LFReuse.cs.slang', 'ReSTIRPathTracing/LFShift.slang',
           'ReSTIRPathTracing/LightField.slang', 'RenderPasses/PathTracer/PathTracer.slang']
OLD = '''    float J;
    PathReservoir shifted = shiftLFPath(gLF, gReSTIR, gParams, source, reusePhysicalTarget(destinationID), source.lfSample.filterZ, false, J);'''
CACHED = '''    uint dest = reusePhysicalTarget(destinationID);
    uint2 pixel = gLF.pixel(dest);
    float3 center = float3(3u * pixel.x + gLF.channel(dest), pixel.y, gReSTIR.lfEPIPrimaryGuide[dest].z);
    float J;
    PathReservoir shifted = shiftLFPathAt(gLF, gReSTIR, gParams, source, dest, center, source.lfSample.filterZ, false, J, true);'''

def replace(s, a, b):
    assert s.count(a) == 1, (a, s.count(a))
    return s.replace(a, b)

def prepare():
    if (OUT / 'manifest.json').exists(): return
    OUT.mkdir(parents=True, exist_ok=True)
    assert shutil.disk_usage(OUT).free > 15 * 2**30
    shutil.copytree(BASE / 'runtime', OUT / 'runtime', ignore=d.j.b.IGNORE, dirs_exist_ok=True)
    shutil.copy2(BASE / 'worker.py', OUT / 'worker.py')
    for rel in SHADERS:
        path = OUT / 'original' / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(OUT / 'runtime/shaders' / rel, path)
    d.write(OUT / 'manifest.json', dict(status='investigating', baseline=str(BASE),
        runtimeHashes={str(p.relative_to(OUT / 'runtime')): d.sha(p) for p in d.j.b.files(OUT / 'runtime')},
        matchedPTRun=False))

def variant(kind):
    bodies = {rel: (OUT / 'original' / rel).read_text() for rel in SHADERS}
    if kind == 'production':
        return {rel: (OUT / 'production/shaders' / rel).read_text() for rel in SHADERS}
    rel = SHADERS[0]
    if kind in ('baseline-dump', 'cached-dump', 'baseline-math', 'cached-math', 'baseline-math2', 'cached-math2'):
        bodies = variant(kind.split('-')[0])
        shift = SHADERS[1]
        marker = '    ReconnectionData rc = ReconnectionData(hit, -ray.dir, hit.isValid() ? float3(1) : float3(0), 0.f);'
        dump = '''    uint stride = max(1u, lf.targetCount() / 32u);
    if (destination % stride == 0 && destination / stride < 32u)
    {
        uint slot = (destination / stride) * 8u;
        restirpt.lfStatistics.Store(16, 32u);
        restirpt.lfDiagnostics[slot] = float4(destinationCenter, float(destination));
        restirpt.lfDiagnostics[slot + 1] = float4(ray.origin, ray.tMin);
        restirpt.lfDiagnostics[slot + 2] = float4(ray.dir, ray.tMax);
        restirpt.lfDiagnostics[slot + 3] = asfloat(hit.data);
        if (hit.isValid())
        {
            ShadingData probeSd = loadShadingData(hit, ray.origin, ray.dir, false);
            restirpt.lfDiagnostics[slot + 4] = float4(probeSd.posW, 0.f);
            restirpt.lfDiagnostics[slot + 5] = float4(probeSd.frame.N, 0.f);
            restirpt.lfDiagnostics[slot + 6] = float4(probeSd.faceN, 0.f);
            restirpt.lfDiagnostics[slot + 7] = float4(probeSd.V, restirpt.computePrimaryRayFootprint(probeSd.faceN, ray.origin, ray.dir, probeSd.posW));
        }
    }
'''
        if '-math' in kind:
            bodies[shift] = bodies[shift].replace('import LightField;', 'import LightField;\nimport LFMath;')
            start = dump.index('        if (hit.isValid())')
            dump = dump[:start] + '''        restirpt.lfDiagnostics[slot + 4] = float4(lfNormalize(lf.camera.u), lf.params.viewSpacing);
        restirpt.lfDiagnostics[slot + 5] = float4(lf.camera.u, lfDot(lf.camera.u, lf.camera.u));
        precise float scaledView = destinationCenter.z * lf.params.viewSpacing;
        restirpt.lfDiagnostics[slot + 6] = float4(scaledView, sqrt(lfDot(lf.camera.u, lf.camera.u)), 1.f / sqrt(lfDot(lf.camera.u, lf.camera.u)), 0.f);
        restirpt.lfDiagnostics[slot + 7] = float4(lf.camera.origin, 0.f);
    }
'''
        bodies[shift] = replace(bodies[shift], marker, dump + marker)
        return bodies
    if kind == 'cached': bodies[rel] = replace(bodies[rel], OLD, CACHED)
    elif kind == 'fp64probe':
        bodies[rel] = replace(bodies[rel], OLD, CACHED.replace('    float J;', '''    precise double unitView = double(center.z) / double(gLF.params.viewCount);
    precise float recoveredView = float(unitView * double(gLF.params.viewCount));
    center.z = recoveredView;
    float J;'''))
    elif kind == 'rounded':
        bodies[rel] = replace(bodies[rel], OLD, CACHED.replace('false, J, true);', 'false, J, true, true);'))
        bodies[SHADERS[1]] = replace(bodies[SHADERS[1]], 'bool usePointPrimaryHitCache = false)',
            'bool usePointPrimaryHitCache = false, bool roundCameraOffset = false)')
        bodies[SHADERS[1]] = replace(bodies[SHADERS[1]],
            'lf.rayAt(destinationCenter, shifted.lfSample.filterZ, previousCamera)',
            'lf.rayAt(destinationCenter, shifted.lfSample.filterZ, previousCamera, roundCameraOffset)')
        bodies[SHADERS[2]] = replace(bodies[SHADERS[2]],
            'Ray rayAt(float3 nominalCenter, float3 z, bool previous = false)',
            'Ray rayAt(float3 nominalCenter, float3 z, bool previous = false, bool roundCameraOffset = false)')
        marker = '        precise float3 origin = cam.origin + (sample.z * params.viewSpacing) * lfNormalize(cam.u);'
        bodies[SHADERS[2]] = replace(bodies[SHADERS[2]], marker, marker + '''
        if (roundCameraOffset)
        {
            precise float viewOffset = float(double(sample.z) * double(params.viewSpacing));
            origin = cam.origin + viewOffset * lfNormalize(cam.u);
        }''')
    elif kind == 'branched':
        bodies[rel] = replace(bodies[rel], OLD, CACHED.replace('float J;', '''if (gLF.params.representation != 1) center = gLF.center(dest);
    float J;'''))
    elif kind == 'fallback':
        bodies[rel] = replace(bodies[rel], OLD, '''    uint dest = reusePhysicalTarget(destinationID);
    float3 center;
    if (gReSTIR.lfCaptureEPIPrimaryGuide && gLF.params.filter == 0 && gLF.params.representation == 1)
    {
        uint2 pixel = gLF.pixel(dest);
        center = float3(3u * pixel.x + gLF.channel(dest), pixel.y, gReSTIR.lfEPIPrimaryGuide[dest].z);
    }
    else center = gLF.center(dest);
    float J;
    PathReservoir shifted = shiftLFPathAt(gLF, gReSTIR, gParams, source, dest, center, source.lfSample.filterZ, false, J, true);''')
    elif kind == 'precise':
        bodies[rel] = replace(bodies[rel], OLD, CACHED.replace('float3 center =', 'precise float3 center ='))
    elif kind == 'diagnostic':
        probe = '''    uint dest = reusePhysicalTarget(destinationID);
    uint2 pixel = gLF.pixel(dest);
    precise float3 cachedCenter = float3(3u * pixel.x + gLF.channel(dest), pixel.y, gReSTIR.lfEPIPrimaryGuide[dest].z);
    precise float3 recomputedCenter = gLF.center(dest);
    Ray cachedRay = gLF.rayAt(cachedCenter, float3(0), false);
    Ray recomputedRay = gLF.rayAt(recomputedCenter, float3(0), false);
    lfCountWave(gReSTIR.lfStatistics, 80, uint(asuint(cachedCenter.z) != asuint(recomputedCenter.z)));
    lfCountWave(gReSTIR.lfStatistics, 84, uint(any(asuint(cachedRay.origin) != asuint(recomputedRay.origin))));
    lfCountWave(gReSTIR.lfStatistics, 88, uint(any(asuint(cachedRay.dir) != asuint(recomputedRay.dir))));
    lfCountWave(gReSTIR.lfStatistics, 92, 1u);
'''
        bodies[rel] = replace(bodies[rel], OLD, probe + OLD)
    elif kind != 'baseline': raise ValueError(kind)
    return bodies

def launch(kind, case='point', phase='quality', repeat=0):
    prepare()
    folder = OUT / case / phase / f'{kind}-{repeat}'
    if (folder / 'completion.json').exists(): return folder
    assert not folder.exists(), folder
    assert shutil.disk_usage(OUT).free > 6 * 2**30
    busy = subprocess.run(['powershell', '-NoProfile', '-Command',
        '@(Get-Process Mogwai,FalcorTest -ErrorAction SilentlyContinue).Id'], capture_output=True, text=True)
    assert not busy.stdout.strip(), busy.stdout
    binaries = OUT / 'production' if kind == 'production' else BASE / 'runtime'
    for rel in ['Falcor.dll', 'plugins/PathTracer.dll']:
        shutil.copy2(binaries / rel, OUT / 'runtime' / rel)
    for rel, body in variant(kind).items():
        (OUT / 'runtime/shaders' / rel).write_text(body, encoding='utf-8')
        p = OUT / 'variants' / kind / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(body, encoding='utf-8')
    cfg = copy.deepcopy(d.read(BASE / 'native/quality/production-0/settings.json'))
    cfg.update(phase=phase, seeds=d.SEEDS if case=='native' else d.SEEDS[:2])
    lf = cfg['options']['lightFieldOptions']
    lf.update(neighborDiagnosticSamples=8192 if phase=='quality' else 0,
        measureReuseSuccess=phase=='quality', profileReuseStages=phase=='profile')
    if phase=='profile': cfg['seeds'] = []
    if case!='native': cfg['dimensions'] = [144,256]
    if case=='glass': cfg['scene'] = str(ROOT / 'data/light_field/validation_glass.pyscene')
    if case=='three': lf['epiNeighbors'] = 3
    if case=='one-tree': cfg['options']['samplesPerPixel'] = 1
    if case=='reconnection': cfg['options']['reSTIRPathTracingOptions']['shiftMapping'] = 'Reconnection'
    if case=='rolled': cfg['camera'] = dict(up=[0.2, 1.0, 0.1])
    if case=='nominal': lf['epiGuidance'] = 'Nominal'
    if case=='gaussian': lf['filter'] = 'Gaussian'
    if case=='ssat': lf.update(jointPoolBuilder='SSAT', ssatSampler='PrunedRace', ssatPrunedViewCutoff=2, spatialNeighbors=3, angularNeighbors=3)
    folder.mkdir(parents=True)
    d.write(folder / 'settings.json', cfg)
    env = {k:v for k,v in os.environ.items() if not k.startswith(('LF_', 'SV_EQUAL_TIME', 'FALCOR_LF_'))}
    env.update(LF_EQUAL_TIME_OUTPUT=str(folder), LF_EQUAL_TIME_SETTINGS=str(folder / 'settings.json'),
        FALCOR_DEVMODE='0', PYTHONDONTWRITEBYTECODE='1')
    print('START', kind, case, phase, repeat, flush=True)
    with (folder / 'process.log').open('w') as log:
        p = subprocess.run([str(OUT / 'runtime/Mogwai.exe'), '--headless', '--device-type', 'd3d12',
            '--script', str(OUT / 'worker.py')], cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=1200)
    d.write(folder / 'exit.json', dict(returncode=p.returncode))
    assert p.returncode==0 and (folder / 'completion.json').exists(), folder
    assert '(Error)' not in (folder / 'process.log').read_text(errors='replace'), folder
    d.j.b.subset(d.read(folder / 'effective-properties.json'), {k:v for k,v in cfg['options'].items() if k!='fixedSeed'})
    print('DONE', folder, flush=True)
    return folder

def compare(kind, case='point', baseline=None):
    a = Path(baseline) if baseline else OUT / case / 'quality/baseline-0'
    b = OUT / case / 'quality' / f'{kind}-0'
    rows = []
    xs, ys = d.read(a/'samples.json'), d.read(b/'samples.json')
    assert len(xs)==len(ys)
    for x,y in zip(xs,ys):
        assert x['seed']==y['seed']
        ix, iy = d.rgb(a/x['image']), d.rgb(b/y['image'])
        delta=ix.astype('f8')-iy.astype('f8')
        rows.append(dict(seed=x['seed'], imageBitwise=bool(np.array_equal(ix.view('u1'),iy.view('u1'))),
            maxAbs=float(abs(delta).max()), differenceRMSE=float(np.sqrt(np.mean(delta**2))), changedValues=int(np.count_nonzero(delta)),
            banksBitwise=x['sidecarHashes']==y['sidecarHashes'],
            neighborsBitwise=(a/Path(x['neighbors']['path']).name).read_bytes()==(b/Path(y['neighbors']['path']).name).read_bytes()))
    d.write(OUT / case / f'{kind}-parity.json', rows)
    passed=all(r['imageBitwise'] and r['banksBitwise'] and r['neighborsBitwise'] for r in rows)
    print('PARITY',kind,case,passed,json.dumps(rows),flush=True)
    return passed

def timings(kinds=('baseline', 'fallback'), repeats=None):
    result = {}
    for kind in kinds:
        medians, gpu = [], []
        for folder in sorted((OUT / 'native/profile').glob(kind + '-*')):
            if repeats and int(folder.name.rsplit('-', 1)[1]) not in repeats[kind]: continue
            if not (folder / 'completion.json').exists(): continue
            w, p = d.read(folder / 'wall-times.json'), d.read(folder / 'profile.json')
            assert p['frame_count'] == 32
            medians.append(statistics.median(w['beforeMs'] + w['afterMs']))
            gpu.append({k: statistics.mean(v['records']) for k,v in p['events'].items() if k.endswith('/gpu_time')})
        if not medians: continue
        def stage(name): return statistics.mean(sum(v for k,v in g.items() if k.endswith('/' + name + '/gpu_time')) for g in gpu)
        result[kind] = dict(frameMs=statistics.mean(medians), processMedians=medians,
            shiftMs=stage('LF path shifts'), gatherMs=stage('LF reservoir gather'), initMs=stage('LF initialize targets'))
    d.write(OUT / 'timings.json', result)
    print(json.dumps(result, indent=2), flush=True)
    return result

def integrate():
    assert not (OUT / 'production').exists()
    assert compare('fallback', 'native', BASE / 'native/quality/production-0')
    times = timings()
    assert times['fallback']['frameMs'] < times['baseline']['frameMs']
    cpp = ROOT / 'Source/Modules/ReSTIRPathTracing/ReSTIRPathTracingLF.cpp'
    shader = ROOT / 'Source/Modules' / SHADERS[0]
    assert cpp.read_text() == (BASE / 'production/ReSTIRPathTracingLF.cpp').read_text()
    assert shader.read_text() == (OUT / 'original' / SHADERS[0]).read_text()
    shutil.copy2(cpp, OUT / 'original/ReSTIRPathTracingLF.cpp')
    s = cpp.read_text()
    marker = '    DefineList reuseDefines = defines;'
    s = replace(s, marker, marker + '''
    // Reuse the current frame's EPI view only for the validated Point/full-sampling path.
    reuseDefines.add("LF_CACHE_POINT_VIEW", lfDirectReuse(*mpLightField) && lfPointIdentityInitialization(*mpLightField) &&
        !mOptions.useTemporalResampling && mpLightField->useEPIPrimaryHit() ? "1" : "0");''')
    body = variant('fallback')[SHADERS[0]]
    start, end = body.index('    uint dest = reusePhysicalTarget(destinationID);'), body.index('    validateReuseShift(source, shifted,')
    code = body[start:end]
    code = code.replace('    if (gReSTIR.lfCaptureEPIPrimaryGuide', '''    // This guide is written by initial tracing, including misses, before reuse.
    // Keep the uniform validity check and the original calibration fallback.
    // Removing the fallback changed FP32 ray rounding in the D3D12 shader;
    // the cached and recomputed view bits themselves were identical.
    if (gReSTIR.lfCaptureEPIPrimaryGuide''')
    # J and shifted are used after the specialization, so declare them in each arm.
    body = replace((OUT / 'original' / SHADERS[0]).read_text(), OLD,
        '#if LF_CACHE_POINT_VIEW\n' + code.rstrip() + '\n#else\n' + OLD + '\n#endif')
    cpp.write_text(s, encoding='utf-8')
    shader.write_text(body, encoding='utf-8')
    production = OUT / 'production'
    production.mkdir()
    shutil.copy2(cpp, production / cpp.name)
    for rel in SHADERS:
        src = ROOT / ('Source/RenderPasses/PathTracer/PathTracer.slang' if rel == SHADERS[3] else 'Source/Modules/' + rel)
        dst = production / 'shaders' / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
    command = '@echo off\ncall "C:\\Program Files\\Microsoft Visual Studio\\18\\Community\\VC\\Auxiliary\\Build\\vcvars64.bat" >nul\n'
    command += f'"C:\\packman-repo\\chk\\cmake\\3.24.1+nv3-windows-x86_64\\bin\\cmake.exe" --build "{ROOT / "build/windows-ninja-msvc"}" --config Release --target PathTracer -j 8\n'
    (OUT / 'build.cmd').write_text(command)
    with (OUT / 'build.log').open('w') as log:
        proc = subprocess.run(['cmd', '/c', str(OUT / 'build.cmd')], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
    assert proc.returncode == 0, 'see build.log'
    deploy = ROOT / 'build/windows-ninja-msvc/bin/Release'
    for rel in ['Falcor.dll', 'plugins/PathTracer.dll']:
        dst = production / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(deploy / rel, dst)
        shutil.copy2(deploy / rel, OUT / 'runtime' / rel)
    for rel, body in variant('production').items():
        (OUT / 'runtime/shaders' / rel).write_text(body, encoding='utf-8')
    print('PRODUCTION BUILD COMPLETE', flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action');p.add_argument('--kind', default='baseline');p.add_argument('--case', default='point');p.add_argument('--repeat',type=int,default=0)
    a=p.parse_args()
    if a.action=='screen':
        for k in ['baseline','cached','diagnostic','precise']:
            launch(k)
            if k!='baseline': compare(k)
    elif a.action=='compare': compare(a.kind,a.case)
    elif a.action=='timings': timings(('baseline', 'fallback', 'production'))
    elif a.action=='integrate': integrate()
    else: launch(a.kind,a.case,a.action,a.repeat)
