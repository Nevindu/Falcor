"""Verify the delivered default after rejecting the compact layout's timing regression."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import benchmark_temporal_profile_ts3a3 as base

out=Path(sys.argv[1]);read,write,sha=base.read,base.write,base.sha
manifest=read(out/'manifest.json');runtime=out/'runtime-final'
assert not runtime.exists() or not any(runtime.iterdir()), 'Do not overwrite an existing final runtime'
runtime.mkdir(exist_ok=True)
for name in manifest['runtimeHashes']:
    dst=runtime/name;dst.parent.mkdir(parents=True,exist_ok=True)
    if name=='plugins/PathTracer.dll':shutil.copy2(base.BUILD/name,dst)
    else:shutil.copy2(out/'runtime'/name,dst)
job=out/'jobs/default-verification';job.mkdir()
c=read(out/'config.json');c.update(phase='timing',variant='delivered-default',seeds=[27182819])
c['options']['lightFieldOptions'].pop('compactPointReservoirs',None)
c['options']['lightFieldOptions']['captureSelectedNeighbors']=False
write(job/'settings.json',c)
env={k:v for k,v in os.environ.items() if not k.startswith(('LF_','SV_','FALCOR_'))}
env.update(LF_POINT_RUN=str(out),LF_POINT_JOB=str(job),FALCOR_DEVMODE='0',TEMP=str(out/'scratch'),TMP=str(out/'scratch'),PYTHONDONTWRITEBYTECODE='1',LF_TEMPORAL_PROFILE_SPLIT='0')
cmd=[str(runtime/'Mogwai.exe'),'--headless','--device-type','d3d12','--shadercache',str(out/'shader-cache'),'--script',str(out/'worker.py')]
write(job/'launch.json',dict(command=cmd,purpose='Verify final default and image; excluded from headline benchmark aggregation'))
base.idle()
with (job/'process.log').open('w') as log:
    p=subprocess.run(cmd,cwd=out,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=600,creationflags=subprocess.CREATE_NO_WINDOW)
write(job/'process-result.json',dict(code=p.returncode))
assert p.returncode==0 and read(job/'completion.json')['complete']
props=read(job/'effective-properties.json');s=read(job/'cache-state.json')
assert not props['lightFieldOptions']['compactPointReservoirs'] and s['reservoirStrideBytes']==96
assert s['selectedNeighborCaptureBytes']==0
assert sha(job/'final-image.npy')==sha(out/'jobs/validation-off/final-image.npy')
changes={}
for name in ('Source/Modules/ReSTIRPathTracing/LightField.h','Source/Modules/ReSTIRPathTracing/ReSTIRPathTracingLF.cpp'):
    dst=out/'final-sources'/name;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(base.REPO/name,dst);changes[name]=sha(dst)
write(out/'final-default-verification.json',dict(complete=True,compactPointReservoirsDefault=False,strideBytes=96,imageIdentical=True,
    pathTracerDLLSHA256=sha(runtime/'plugins/PathTracer.dll'),sourceHashes=changes,
    changesSinceBenchmark='Set compactPointReservoirs default false due to slowdown; correct legacy diagnostic-export layout metadata for compact reservoirs. Rendering algorithms unchanged.'))
shutil.copy2(base.REPO/'tmp/build-compact-point-final.log',out/'final-build.log')
shutil.copy2(__file__,out/Path(__file__).name)
with (out/'REPORT.md').open('a',encoding='utf-8') as f:
    f.write('\n## Delivered default\n\nThe final rebuild defaults compactPointReservoirs to false and corrects the raw reservoir export layout metadata for the opt-in compact format. A separate64-frame run with the option omitted verified96-byte reservoirs, capture disabled, and an image identical to the validated baseline. This verification run is excluded from headline timing aggregation. See final-default-verification.json and runtime-final. The earlier benchmark runtime remains unchanged.\n')
print('FINAL_DEFAULT_VERIFIED',flush=True)
