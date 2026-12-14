"""Mogwai GPU replay of saved temporal queries. No rendering."""
import json,os,sys
from pathlib import Path
from falcor import *
out=Path(os.environ['LF_ALL_OUTPUT'])
sys.path.insert(0,os.environ['LF_ALL_NUMPY'])
import numpy as np
device=Device(type=DeviceType.D3D12)
flags=ResourceBindFlags.ShaderResource|ResourceBindFlags.UnorderedAccess
def kernel(file,entry,defines):
    desc=ProgramDesc();desc.compiler_flags=SlangCompilerFlags.FloatingPointModePrecise;desc.shader_model=ShaderModel.SM6_5
    desc.add_shader_module().add_file('ReSTIRPathTracing/'+file);desc.cs_entry(entry)
    return ComputePass(device,desc,dict(SAMPLE_GENERATOR_TYPE='0',**defines))
def params(root,reverse):
    p=root['gLF']['params'];p['frameDim']=uint2(1440,2560);p['representation']=1;p['viewCount']=66;p['reverseViews']=int(reverse)
    p['interlacedViewMode']=0;p['lineCount']=18.449;p['tanTilt']=.150359;p['offset']=5.4876
rows=[]
for reverse,tag in [(True,'reversed'),(False,'forward')]:
    data=np.load(out/f'offline-{tag}.npz');queries=data['queries'];count=len(queries)
    qb=device.create_structured_buffer(16,count,flags);qb.from_numpy(queries)
    result=device.create_structured_buffer(16,count,flags)
    views=device.create_structured_buffer(4,1440*2560*3,flags)
    build=kernel('LFTemporalViewCache.cs.slang','buildViews',{'LF_TEMPORAL_VIEW_CACHE':'0','LF_TEMPORAL_FAST_SCORE':'1'})
    params(build.root_var,reverse);build.root_var['gOutputViews']=views
    build.execute(65536,(1440*2560*3+65535)//65536);device.wait()
    for mode,name in [(0,'same'),(1,'all'),(2,'exhaustive')]:
        prior=None
        for cache in [0,1]:
            prog=kernel('LFTemporalAllChannelTests.cs.slang','main',{'ALL_CHANNEL_TEST_MODE':str(mode),'LF_TEMPORAL_VIEW_CACHE':str(cache),'LF_TEMPORAL_FAST_SCORE':'1'})
            root=prog.root_var;params(root,reverse);root['queries']=qb;root['results']=result;root['gCount']=count
            if cache:root['gLFTemporalViews']=views
            prog.execute(65536,(count+65535)//65536);device.wait()
            actual=result.to_numpy().view(np.uint32).reshape(-1,4).copy()
            bad=actual[:,0]!=data[name+'_ids']
            r=dict(reverse=reverse,mode=name,cache=cache,queries=count,idMismatches=int(bad.sum()),maxChecks=int(actual[:,1].max()),cacheMismatches=0 if prior is None else int(np.any(actual!=prior,axis=1).sum()),examples=np.flatnonzero(bad)[:10].tolist())
            rows.append(r);(out/'gpu-results.json').write_text(json.dumps(rows,indent=2));print(r,flush=True)
            assert not bad.any() and r['cacheMismatches']==0,r
            prior=actual
(out/'gpu-completion.json').write_text(json.dumps(dict(complete=True,rows=len(rows))))
exit()
