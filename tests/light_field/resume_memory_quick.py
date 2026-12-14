"""One retry of the quick timing run after a cold-start device removal."""
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time
import benchmark_temporal_profile_ts3a3 as original

out=Path(sys.argv[1]);read,write=original.read,original.write
c=read(out/'config.json');medians=[]
for repeat in range(2):
    gpu=original.idle()
    job=out/'jobs'/f'retry-timing-{repeat+1}';job.mkdir()
    write(job/'settings.json',c);(job/'gpu-before.txt').write_text(gpu)
    env={k:v for k,v in os.environ.items() if not k.startswith(('LF_','SV_','FALCOR_'))}
    env.update(LF_POINT_RUN=str(out),LF_POINT_JOB=str(job),FALCOR_DEVMODE='0',
        TEMP=str(out/'scratch'),TMP=str(out/'scratch'),PYTHONDONTWRITEBYTECODE='1',LF_TEMPORAL_PROFILE_SPLIT='0')
    command=[str(out/'runtime/Mogwai.exe'),'--headless','--device-type','d3d12','--shadercache',str(out/'shader-cache'),'--script',str(out/'worker.py')]
    write(job/'launch.json',dict(command=command,cwd=str(out),environmentOverrides={k:v for k,v in env.items() if k.startswith(('LF_','FALCOR_')) or k in ('TEMP','TMP','PYTHONDONTWRITEBYTECODE')}))
    print('RETRY_RUN',repeat+1,flush=True);start=time.perf_counter()
    with (job/'process.log').open('w') as log:
        p=subprocess.run(command,cwd=out,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=600,creationflags=subprocess.CREATE_NO_WINDOW)
    write(job/'process-result.json',dict(code=p.returncode,seconds=time.perf_counter()-start))
    if p.returncode!=0 or not (job/'completion.json').exists():
        write(out/'failure.json',dict(complete=False,reason='Renderer retry failed; no valid timing comparison.',job=str(job)))
        raise RuntimeError(str(job))
    assert read(job/'completion.json')['complete']
    times=read(job/'timing.json')['samplesMs'];assert len(times)==40
    medians.append(statistics.median(times));print('MEDIAN_MS',medians[-1],flush=True)
result=dict(complete=True,processMediansMs=medians,medianMs=statistics.median(medians),previousMedianMs=36.09315003268421)
result.update(savedMs=result['previousMedianMs']-result['medianMs'],percentFaster=100*(1-result['medianMs']/result['previousMedianMs']))
write(out/'results.json',result);write(out/'completion.json',dict(complete=True,jobs=2,movingFrames=80,qualityComparison=False,coldStartFailure=True))
print(json.dumps(result),flush=True)
