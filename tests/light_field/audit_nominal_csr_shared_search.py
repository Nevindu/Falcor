"""Prepare a private nominal-CSR search experiment and replay saved guide slices.

No renderer is launched and no production shader is modified. Writes only to a
fresh variant subdirectory of the explicitly supplied D: benchmark run.
"""
from pathlib import Path
import argparse, difflib, hashlib, json
import numpy as np

TABLE_RUN=Path('D:/Falcor9-Benchmarks/epi-direct-nominal-csr/20261112T011747991924Z')
GUIDE_RUN=Path('D:/Falcor9-Benchmarks/cornell-diffuse-ssa-nominal-csr/20261112T014951474342Z')
HELPER='''    // Private diagnostic: share the common prefix of the two exact searches.
    // A midpoint inside the closed residual band splits the remaining lower
    // and upper searches; a midpoint outside it advances one shared traversal.
    uint2 rangeBounds(uint first, uint past, float guideN, float shift, float radius)
    {
        while (first < past)
        {
            uint mid = first + (past - first) / 2u;
            float residual = lfNominalResidual(address(mid), guideN, shift);
            if (residual < -radius) first = mid + 1u;
            else if (residual > radius) past = mid;
            else return uint2(bound(first, mid, guideN, shift, radius, false),
                              bound(mid + 1u, past, guideN, shift, radius, true));
        }
        return uint2(first, first);
    }
'''

def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def summary(a):
    a=np.asarray(a)
    return dict(mean=float(a.mean()),min=int(a.min()),max=int(a.max()),p50=float(np.median(a)),p95=float(np.quantile(a,.95)))

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);args=p.parse_args()
    out=args.out.resolve();assert out.drive.upper()=='D:' and out.is_dir()
    dest=out/'variants/shared-prefix';assert not dest.exists();dest.mkdir(parents=True)
    source=out/'runtime-current/shaders/ReSTIRPathTracing/LFEPINominal.slang'
    text=source.read_text()
    marker='    LFNominalRanges ranges('
    assert text.count(marker)==1
    variant=text.replace(marker,HELPER+marker)
    before='''            uint first = bound(rowOffsets[group], rowOffsets[group + 1u], guide.x, shift, radius, false);
            uint past = bound(first, rowOffsets[group + 1u], guide.x, shift, radius, true);'''
    after='''            uint2 endpoints = rangeBounds(rowOffsets[group], rowOffsets[group + 1u], guide.x, shift, radius);
            uint first = endpoints.x, past = endpoints.y;'''
    assert variant.count(before)==1
    variant=variant.replace(before,after)
    shader=dest/'LFEPINominal.slang';shader.write_text(variant)
    (dest/'shared-prefix.patch').write_text(''.join(difflib.unified_diff(text.splitlines(True),variant.splitlines(True),fromfile=str(source),tofile=str(shader))))
    samples=GUIDE_RUN/'ssa/diagnostic/samples.json';meta=json.loads(samples.read_text())[0]['neighbors']
    guidePath=Path(meta['path']+'.epi-guide.f32')
    guides=np.fromfile(guidePath,'<f4').reshape(-1,4)
    offsetPath=TABLE_RUN/'order1.offsets.u32';addressPath=TABLE_RUN/'order1.addresses.u32';viewPath=TABLE_RUN/'order1.views.u32'
    offsets=np.fromfile(offsetPath,'<u4');addresses=np.fromfile(addressPath,'<u2');views=np.fromfile(viewPath,'u1')
    rows=[];digest=hashlib.sha256();groupsChecked=0
    for target,g in zip(np.arange(len(guides))*meta['sampleStride'],guides):
        row,n=divmod(int(target),4320);j0=int(views[target]);h=np.float32(3)*g[3]
        groupCount=emptyCount=rawPopulation=baselineProbes=sharedProbes=selfProbes=0
        for y in range(max(0,row-1),min(2559,row+1)+1):
            for j in range(max(0,j0-4),min(65,j0+4)+1):
                shift=np.float32(h*np.float32(j-j0));begin,end=map(int,(offsets[y*66+j],offsets[y*66+j+1]))
                probes=0
                def residual(i):
                    nonlocal probes
                    probes+=1
                    return np.float32(np.float32(np.float32(addresses[i])-g[0])-shift)
                def bound(lo,hi,upper):
                    while lo<hi:
                        mid=(lo+hi)//2;r=residual(mid)
                        before=(r<=24) if upper else (r< -24)
                        if before:lo=mid+1
                        else:hi=mid
                    return lo
                first=bound(begin,end,False);past=bound(first,end,True);baselineProbes+=probes
                probes=0;lo,hi=begin,end
                while lo<hi:
                    mid=(lo+hi)//2;r=residual(mid)
                    if r< -24:lo=mid+1
                    elif r>24:hi=mid
                    else:
                        sharedFirst=bound(lo,mid,False);sharedPast=bound(mid+1,hi,True);break
                else:sharedFirst=sharedPast=lo
                assert (sharedFirst,sharedPast)==(first,past),(int(target),y,j,first,past,sharedFirst,sharedPast)
                sharedProbes+=probes
                digest.update(np.asarray([target,y,j,first,past,sharedFirst,sharedPast],dtype='<u4').tobytes())
                groupsChecked+=1;groupCount+=1;emptyCount+=past==first;rawPopulation+=past-first
                if y==row and j==j0:
                    lo,hi=first,past
                    while lo<hi:
                        mid=(lo+hi)//2;selfProbes+=1
                        if addresses[mid]<n:lo=mid+1
                        else:hi=mid
                    if lo<past:selfProbes+=1
        rows.append([groupCount,emptyCount,rawPopulation,baselineProbes,sharedProbes,selfProbes])
    data=np.asarray(rows)
    names=['groups','emptyGroups','rawPopulationIncludingSelf','baselineBoundAddressProbes','sharedPrefixBoundAddressProbes','selfRemovalAddressProbes']
    result=dict(complete=True,kind='CPU source-operation replay; GPU validation/performance pending',targetCount=len(guides),groupSlicesChecked=groupsChecked,
        exactEndpointParity=True,comparisonDigest=digest.hexdigest(),band=dict(viewRadius=4,rowRadius=1,residualPixels=8),
        probeStatistics={key:summary(data[:,i]) for i,key in enumerate(names)},
        boundProbeReductionPercent=100*(1-data[:,4].mean()/data[:,3].mean()),
        interpretation='An address probe means executing source address(mid), not a measured memory transaction. Packed loads, caches, coalescing, compiler optimization and GPU execution are not modeled.',
        sourceInputs={str(path):sha(path) for path in (source,guidePath,offsetPath,addressPath,viewPath,samples)},
        shaderSHA256=sha(shader),changes='Only shares the two residual-bound search prefixes. Span storage, exact predicate, self exclusion, rank RNG, decode and final sorting unchanged.',
        proof='Residual is nondecreasing. An outside midpoint removes a common prefix or suffix. An inside midpoint is accepted; lower boundary lies on its left (including its position as a possible result), upper boundary lies strictly right. The original exact bound helper solves both remaining intervals.')
    (dest/'cpu-validation.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))

if __name__=='__main__':main()
