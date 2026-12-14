"""Mogwai worker: GPU count readback and legacy selected-ID/RNG parity.

Launch through experiment_spatial_shared_search.py unit, with output and NumPy
dependency directories explicitly routed by the controller.
"""
import json,os,sys
from pathlib import Path
from falcor import *
out=Path(os.environ['LF_SPATIAL_UNIT_OUTPUT']);out.mkdir(exist_ok=True)
sys.path.insert(0,os.environ['LF_SPATIAL_NUMPY'])
import numpy as np
device=Device(type=DeviceType.D3D12)
flags=ResourceBindFlags.ShaderResource|ResourceBindFlags.UnorderedAccess
def kernel(entry,generator):
    desc=ProgramDesc();desc.compiler_flags=SlangCompilerFlags.FloatingPointModePrecise;desc.shader_model=ShaderModel.SM6_5
    desc.add_shader_module().add_file('ReSTIRPathTracing/LFSameViewSharedPrefixTests.cs.slang');desc.cs_entry(entry)
    return ComputePass(device,desc,dict(SAMPLE_GENERATOR_TYPE=str(generator)))
source=Path(os.environ['LF_SPATIAL_SOURCE'])
sys.path.insert(0,str(source/'tests/light_field'))
from generate_sameview_prefix import build
_,meta=build(source/'Source/Modules/ReSTIRPathTracing/LFSameViewR10.slangh')
prog=kernel('exportCounts',0)
count=18449000
buffer=device.create_structured_buffer(12,count,flags)
prog.root_var['sharedRecords']=buffer;prog.root_var['gWork']=count
prog.execute(65536,(count+65535)//65536);device.wait()
actual=buffer.to_numpy().view(np.uint32).reshape(-1,3)
thresholds=np.asarray(meta['thresholds'],dtype=np.uint32);records=np.asarray(meta['packed'],dtype=np.uint32)
mismatches=0;first=[]
for base in range(0,count,262144):
    r=np.arange(base,min(base+262144,count),dtype=np.uint32)
    expected=records[np.searchsorted(thresholds,r,side='right')]
    bad=np.any(actual[base:base+len(r)]!=expected,axis=1)
    mismatches+=int(np.count_nonzero(bad))
    for idx in np.flatnonzero(bad)[:max(0,8-len(first))]:first.append(dict(residue=int(r[idx]),actual=actual[base+idx].tolist(),expected=expected[idx].tolist()))
row=dict(residues=count,packedRecordMismatches=mismatches,first=first)
(out/'export-counts.json').write_text(json.dumps(row,indent=2));print(row,flush=True)
assert mismatches==0,row
rows=[]
for generator in [0,1]:
    prog=kernel('samples',generator)
    cases=[(11059200,27182819,0),(11059200,27287548,0),(262144,100000,1)] if generator==0 else [(262144,100000,1)]
    for count,seed,mixed in cases:
        root=prog.root_var
        p=root['gLF']['params'];p['frameDim']=uint2(1440,2560);p['representation']=1;p['viewCount']=66;p['reverseViews']=1
        p['interlacedViewMode']=0;p['lineCount']=18.449;p['tanTilt']=.150359;p['offset']=5.4876
        root['gSeed']=seed;root['gMixed']=mixed
        result=device.create_structured_buffer(4,4,flags);result.from_numpy(np.zeros(4,dtype=np.uint32))
        root['result']=result;root['gWork']=count
        prog.execute(min(count,65536),(count+65535)//65536);device.wait()
        v=result.to_numpy().view(np.uint32).tolist()
        row=dict(entry='samples',generator=generator,targets=count,seed=seed,mixedRequestsAndViewModes=bool(mixed),checks=v[0],countOrSlotMismatches=v[1],rngMismatches=v[2],filledSlots=v[3])
        rows.append(row);(out/'results.json').write_text(json.dumps(rows,indent=2));print(row,flush=True)
        assert v[0]==count*3 and v[1]==v[2]==0,row
(out/'completion.json').write_text(json.dumps(dict(complete=True,countResidues=18449000,samplingTargetRounds=sum(r['checks'] for r in rows))))
exit()

