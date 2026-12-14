"""Extract selector DXIL (portable compiler IR, not NVIDIA hardware counters)."""
import json,re,subprocess
from pathlib import Path
from investigate_epi_round_scaling import ROOT,OUT

def main():
    dst=OUT/'dxil';dst.mkdir(exist_ok=True)
    dxc=ROOT/'build/windows-ninja-msvc/_deps/dxc-src/bin/x64/dxc.exe'
    rows=[]
    for p in sorted((OUT/'runtime/.shadercache').iterdir()):
        if not p.is_file() or p.read_bytes()[:4]!=b'DXBC':continue
        result=subprocess.run([str(dxc),'-dumpbin',str(p)],capture_output=True,text=True)
        assert result.returncode==0,p
        s=result.stdout
        if 'define void @preselectWeightedNeighbors()' not in s:continue
        (dst/(p.name+'.ll')).write_text(s,encoding='utf-8')
        row=dict(cache=p.name,mtime=p.stat().st_mtime,bytes=p.stat().st_size,
            localArrays=re.findall(r'%\d+ = alloca .*',s),
            irInstructions=len(re.findall(r'^  (?:%\d+ = |(?:store|br|ret) )',s,re.M)),
            localLoadInstructions=len(re.findall(r'= load ',s)),localStoreInstructions=len(re.findall(r'^  store ',s,re.M)))
        rows.append(row)
    (dst/'index.json').write_text(json.dumps(rows,indent=2),encoding='utf-8')
    print(json.dumps(rows,indent=2))

if __name__=='__main__':main()
