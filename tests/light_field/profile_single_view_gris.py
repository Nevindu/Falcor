"""Exploratory GPU stage profiles; never used for equal-time matching."""
import os
from pathlib import Path
import subprocess
from single_view_equal_time import read,write,sha,ROOT
from investigate_single_view_gris import Investigation,CAMPAIGN,OUT

c=Investigation(CAMPAIGN)
worker=OUT/'profile-worker.py'
text=(CAMPAIGN/'render_single_view_equal_time.py').read_text(encoding='utf-8')
needle="if cfg['phase'] == 'timing':"
assert text.count(needle)==1
text=text.replace(needle,"""if cfg['phase'] == 'profile':
    m.profiler.enabled = True
    for i in range(32):
        estimate(1700000 + i * 7919)
    m.profiler.start_capture(17)
    for i in range(17):
        estimate(3700000 + i * 7919)
    save('profile.json', m.profiler.end_capture())
elif cfg['phase'] == 'timing':""")
worker.write_text(text,encoding='utf-8')
for name,reuse,spp in [('restir-1',True,1),('restir-32',True,32),('pt69',False,69)]:
    folder=OUT/'profiles'/name
    if (folder/'completion.json').exists():continue
    assert not folder.exists(),folder
    busy=subprocess.run(['powershell','-NoProfile','-Command','@(Get-Process Mogwai,FalcorTest -ErrorAction SilentlyContinue).Id'],capture_output=True,text=True)
    assert not busy.stdout.strip(),'Another renderer is running'
    folder.mkdir(parents=True)
    cfg=c.config(reuse,spp,'profile',seeds=[])
    write(folder/'settings.json',cfg)
    env={k:v for k,v in os.environ.items() if not k.startswith(('LF_','SV_EQUAL_TIME'))}
    env.update(SV_EQUAL_TIME_OUTPUT=str(folder),SV_EQUAL_TIME_SETTINGS=str(folder/'settings.json'),FALCOR_DEVMODE='0')
    with (folder/'process.log').open('w') as log:
        result=subprocess.run([str(CAMPAIGN/'runtime/Mogwai.exe'),'--headless','--device-type','d3d12','--script',str(worker)],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=600)
    assert result.returncode==0,result
    assert read(folder/'completion.json')['complete']
    p=read(folder/'profile.json')
    print(name,'profile saved',folder/'profile.json',flush=True)
write(OUT/'profiles/provenance.json',dict(workerSHA256=sha(worker),source='Original frozen runtime, profile-enabled diagnostic runs',exclusion='Not used for original frame times or matched-time comparisons'))
