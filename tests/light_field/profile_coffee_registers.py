"""Opt-in current CoffeeMaker LF/SV register and local-memory investigation.

Output must be an allocated D: run. No production renderer files are changed.
"""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

ROOT = Path(__file__).resolve().parents[2]
WS = ROOT.parent
LF = Path('D:/Falcor9-Benchmarks/coffee-interlaced-ts3-equal-time/20261103T182552929455Z')
SV = WS / 'output/single-view-coffee-ts3/di-inside'
NGFX = Path.home()/'.cache/ngfx261/ProgramFiles64Folder/NVIDIA Corporation/Nsight Graphics 2026.1.0/host/windows-desktop-nomad-x64/ngfx.exe'
SEEDS = [27182819 + 104729*i for i in range(4)]

SDK_TRIGGER = r'''
# SDK0.9 D3D12 ABI, read from installed NVIDIA headers. CLI injects the DLL.
def start_hardware_trace():
    class VersionParams(ctypes.Structure):
        _fields_=[('version',ctypes.c_uint32)]
    getmodule=ctypes.windll.kernel32.GetModuleHandleW
    getmodule.argtypes=[wintypes.LPCWSTR];getmodule.restype=wintypes.HMODULE
    handle=getmodule('WarpVizTarget.dll');assert handle,'Nsight injection DLL is not loaded'
    ngfx=ctypes.CDLL('WarpVizTarget.dll',handle=handle)
    codes=[]
    for name in ['NGFX_GPUTrace_InitializeTraceActivityD3D12','NGFX_GPUTrace_StartTraceD3D12']:
        f=getattr(ngfx,name);f.argtypes=[ctypes.POINTER(VersionParams)];f.restype=ctypes.c_int
        params=VersionParams(ctypes.sizeof(VersionParams)|(1<<16))
        code=f(ctypes.byref(params));codes.append(dict(call=name,result=code))
        save('sdk-trigger.json',dict(calls=codes,frame=8,afterWarmup=True))
        assert code==0,(name,code)
    print('SDK_TRACE_STARTED',flush=True)
'''

def read(p): return json.loads(Path(p).read_text())
def write(p, x): Path(p).write_text(json.dumps(x, indent=2), encoding='utf8')
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()

TAIL = r'''
def reset_history():
    if cfg['representation']=='sv':
        di=cfg['options']['RTXDIOptions']
        renderer.set_properties(dict(RTXDIOptions=dict(di,mode='NoResampling')))
        renderer.set_properties(dict(useReSTIRPT=True,RTXDIOptions=di))
    pose(0);renderer.reset()

def trajectory(seed,profile=False,images=False):
    reset_history();times=[];captures=[]
    for frame in range(37 if profile else 36):
        if profile and frame==4:m.profiler.start_capture(33)
        times.append(estimate((seed+15485863*frame)%4294967296,max(0,frame-3)))
        if images and frame in [4,35]:
            captures.append(dict(seed=seed,frame=frame,image=capture(f'seed-{seed}-frame-{frame}')))
    if profile:
        p=m.profiler.end_capture();assert p['frame_count']==32,p['frame_count']
        save('profile.json',p)
    return times,captures

start=time.perf_counter();i=0
while time.perf_counter()-start<2 or i<24:
    estimate(700000+7919*i,1+i%24);i+=1
if cfg['phase']=='validation':
    rows=[]
    for seed in cfg['seeds']:
        _,caps=trajectory(seed,images=True);rows.extend(caps)
        save('validation.json',rows)
elif cfg['phase']=='profile':
    before,_=trajectory(cfg['seeds'][0])
    m.profiler.enabled=True
    for i in range(12):estimate(800000+7919*i,1+i%12)
    profiled,_=trajectory(cfg['seeds'][0],profile=True)
    m.profiler.enabled=False
    after,_=trajectory(cfg['seeds'][0])
    save('timing.json',dict(beforeMs=before[4:],afterMs=after[4:],profiledMs=profiled[4:36],
        note='Fenced profiler-off before/after moving frames4..35; separate GPU timestamps.'))
elif cfg['phase']=='hardware':
    _,caps=trajectory(cfg['seeds'][0],images=True);save('validation.json',caps)
    save('ready.json',dict(profilerEnabled=m.profiler.enabled,ready=True))
    print('HARDWARE_READY',flush=True)
    started=time.perf_counter();frames=0
    while time.perf_counter()-started<cfg['hardwareLoopSeconds']:
        trajectory(cfg['seeds'][0]);frames+=36
    save('hardware-loop.json',dict(frames=frames,seconds=time.perf_counter()-started))
save('completion.json',dict(complete=True));print('REGISTER_PROFILE_DONE',cfg['representation'],cfg['phase'],flush=True);exit()
'''

def prepare(out):
    assert out.drive.upper()=='D:' and (out/'benchmark-registration.json').exists()
    if (out/'manifest.json').exists(): return
    assert shutil.disk_usage(out).free>15*2**30
    runtime=out/'runtime'
    shutil.copytree(LF/'runtime',runtime,ignore=shutil.ignore_patterns('*.pdb','*.nv-gpudmp','__pycache__','*.log','ShaderCache'))
    (out/'scratch').mkdir()
    shutil.copy2(LF/'calibration.json',out/'calibration.json')
    lf=read(LF/'planned-settings.json');sv=read(SV/'campaign/ts31-timing-0/settings.json')
    lf['options']['lightFieldOptions']['calibrationProfile']=str(out/'calibration.json')
    for name,cfg in [('lf',lf),('sv',sv)]:
        cfg.update(representation=name,seeds=SEEDS,phase='validation')
        write(out/f'{name}-settings.json',cfg)
    prefix=(LF/'worker.py').read_text().split('\nif reference:\n    pose(',1)[0]
    guard="if cfg['sceneName']=='coffee' and cfg['phase']!='validation':\n    assert (out.parents[2]/'coffee-camera-right-validated.json').exists(), 'Camera-right CoffeeMaker validation must precede benchmarks'\n"
    assert guard in prefix;prefix=prefix.replace(guard,'')
    (out/'worker-lf.py').write_text(prefix+TAIL)
    prefix=(ROOT/'tests/light_field/render_single_view_ts3.py').read_text().split('\nif reference:\n    estimate(',1)[0]
    assert 'if reference:\n    estimate(' not in prefix
    (out/'worker-sv.py').write_text(prefix+'\nrenderer=pt;graph=g\n'+TAIL)
    for name in ['lf','sv']:compile((out/f'worker-{name}.py').read_text(),f'worker-{name}','exec')
    files=[p for p in runtime.rglob('*') if p.is_file() and p.suffix.lower() in ['.dll','.exe','.slang','.slangh']]
    write(out/'manifest.json',dict(sourceRuntime=str(LF/'runtime'),runtime=str(runtime),
        runtimeHashes={str(p.relative_to(runtime)):sha(p) for p in files},
        sources=dict(lf=str(LF),sv=str(SV)),seeds=SEEDS,
        protocol='CoffeeMaker original materials; native1440x2560; Point;1tree; T->one S3; DI inside, RTXDI off, Hybrid(.2,.01),6bounces,RRoff;1mm/frame camera-right motion after4 stationary frames. LF Continuous SameViewTableR10 and conditional physical-channel; SV20px disk decoupled ON.',
        timing='Three rotated processes/arm; profiler-off fenced32frames before/after separate32GPUtimestamp frames. Nsight separate; debug-shaders remains optimized; capture times not benchmark times.',
        scope='Registers/occupancy/local-memory traffic do not alone establish compiler spills. No new PT/reference or quality campaign.',
        storage='All new runtime/captures/scratch D:. Existing saved inputs read-only.'))
    shutil.copy2(__file__,out/Path(__file__).name)
    (out/'source-status.txt').write_text(subprocess.check_output(['git','status','--short'],cwd=ROOT,text=True))
    print('PREPARED',out,flush=True)

def launch(out,arm,phase,repeat=0,debug=False,runtime=None):
    prepare(out)
    name='sv' if arm=='sv' else 'lf'
    dst=out/f'{arm}-{phase}{"-debug" if debug else ""}-{repeat}'
    if (dst/'completion.json').exists() and (dst/'exit.json').exists():return dst
    assert not dst.exists(),f'Inspect incomplete folder {dst}'
    dst.mkdir();cfg=read(out/f'{name}-settings.json');cfg.update(phase=phase,hardwareLoopSeconds=10)
    if phase!='validation':cfg['seeds']=SEEDS[repeat:repeat+1]
    # Single-view has a separate reuse frame index. Match the first saved
    # trajectory for capture parity rather than changing its sequence position.
    if phase=='hardware' and name=='sv':cfg['seeds']=SEEDS[:1]
    # Mark individual LF stages only in diagnostic timestamp/hardware captures.
    # Debug markers don't enable shader validation or diagnostic counters.
    if name=='lf':cfg['options']['lightFieldOptions']['profileReuseStages']=phase!='validation'
    write(dst/'settings.json',cfg)
    runtime=Path(runtime) if runtime else out/'runtime'
    env={k:v for k,v in os.environ.items() if not k.startswith(('LF_','SV_TS_','FALCOR_'))}
    overrides=dict(LF_EQUAL_TIME_OUTPUT=str(dst),LF_EQUAL_TIME_SETTINGS=str(dst/'settings.json'),
        SV_TS_OUTPUT=str(dst),SV_TS_SETTINGS=str(dst/'settings.json'),FALCOR_DEVMODE='0',PYTHONDONTWRITEBYTECODE='1',
        TMP=str(out/'scratch'),TEMP=str(out/'scratch'))
    env.update(overrides)
    worker=out/f'worker-{name}.py'
    if phase=='hardware':
        text=worker.read_text().replace('def trajectory(seed,profile=False,images=False):',
            SDK_TRIGGER+'\ndef trajectory(seed,profile=False,images=False,trigger=False):')
        text=text.replace('        if profile and frame==4:m.profiler.start_capture(33)',
            '        if trigger and frame==8:start_hardware_trace()\n        if profile and frame==4:m.profiler.start_capture(33)')
        text=text.replace("    print('HARDWARE_READY',flush=True)",
            "    print('HARDWARE_READY',flush=True)\n    trajectory(cfg['seeds'][0],trigger=True)")
        worker=out/f'hardware-worker-{name}.py';worker.write_text(text)
        compile(text,str(worker),'exec')
    app=['--headless','--device-type','d3d12','--script',str(worker)]
    if debug:app.append('--debug-shaders')
    cmd=[str(runtime/'Mogwai.exe'),*app]
    if phase=='hardware':
        (dst/'capture').mkdir()
        cmd=[str(NGFX),'--activity','GPU Trace Profiler','--platform','Windows',
            '--exe',str(runtime/'Mogwai.exe'),'--dir',str(ROOT),'--env',';'.join(k+'='+v for k,v in overrides.items())+';',
            '--args',subprocess.list2cmdline(app),'--output-dir',str(dst/'capture'),
            '--start-with-ngfx-sdk','--max-duration-ms','300','--allocated-timestamps','1000000',
            '--allocated-event-buffer-memory-kb','200000','--allocated-hes-buffer-memory-kb','10000',
            '--pm-bandwidth-limit','500','--architecture','Blackwell GB20x','--metric-set-name','Top-Level Triage',
            '--set-gpu-clocks','unaltered','--collect-screenshot','0','--auto-export','--verbose']
        cmd+=['--real-time-shader-profiler','--pc-samples-per-pm-interval-per-sm','65536']
    write(dst/'launch.json',dict(command=cmd,environmentOverrides=overrides,cwd=str(ROOT)))
    print('RUN',dst.name,flush=True);start=time.perf_counter()
    with (dst/'stdout.log').open('w') as log:
        p=subprocess.Popen(cmd,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
        write(dst/'process.json',dict(pid=p.pid))
        code=p.wait(timeout=480)
    write(dst/'exit.json',dict(code=code,seconds=time.perf_counter()-start))
    if phase=='hardware' and code==0:
        assert (dst/'sdk-trigger.json').exists() and list((dst/'capture').glob('*.ngfx-gputrace'))
        assert (dst/'capture/BASE_UNLOCKED/GPUTRACE_REGIMES.xls').exists()
        write(dst/'completion.json',dict(complete=True,scope='Hardware capture and autoexport only',
            workerTerminatedByProfilerAfterCapture=True,notOrdinaryTiming=True))
    assert code==0 and (dst/'completion.json').exists(),dst
    print('DONE',dst.name,flush=True);return dst

def parity(out,arm,other=None):
    import numpy as np
    import diagnose_lf_joint_gap as d
    current=out/f'{arm}-validation-0';rows=read(current/'validation.json');checks=[]
    if other:
        old=Path(other);oldrows=read(old/'validation.json')
    else:
        old=LF/'campaign/coffee/ts31-quality' if arm=='lf' else SV/'campaign/ts31-quality'
        runs=read(old/'trajectories.json')
        oldrows=[dict(seed=r['seed'],**{k:v for k,v in x.items() if k!='seed'}) for r in runs for x in r['frames']]
    for row in rows:
        target=next(x for x in oldrows if x['seed']==row['seed'] and x['frame']==row['frame'])
        a=d.rgb(current/row['image']);b=d.rgb(old/target['image'])
        n=int(np.count_nonzero(a.view('u4')!=b.view('u4')))
        checks.append(dict(seed=row['seed'],frame=row['frame'],differentComponents=n,maxAbs=float(np.max(abs(a-b)))))
    write(current/'parity.json',dict(reference=str(old),passed=all(x['differentComponents']==0 for x in checks),checks=checks))
    assert all(x['differentComponents']==0 for x in checks),checks
    print('PARITY',arm,'PASS',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','launch','parity']);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--arm',default='lf');p.add_argument('--phase',default='profile');p.add_argument('--repeat',type=int,default=0)
    p.add_argument('--debug',action='store_true');p.add_argument('--runtime',type=Path);p.add_argument('--other',type=Path);a=p.parse_args()
    if a.action=='prepare':prepare(a.out)
    elif a.action=='launch':launch(a.out,a.arm,a.phase,a.repeat,a.debug,a.runtime)
    else:parity(a.out,a.arm,a.other)
