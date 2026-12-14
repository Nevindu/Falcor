import argparse
from pathlib import Path
import numpy as np
import diagnose_textured_ssa_categories as d
from trace_ssa_replay_outliers import instrument as basic
from single_view_equal_time import read,write,rgb

def instrument(s,ids):
    s=basic(s,ids).replace('136u','512u')
    s='import PathTracer;\nimport HybridShiftTraceRays;\n'+s
    helper='''
void traceOutlier(PathReservoir source,uint id,uint base)
{
    float J; PathReservoir identity=shiftLFPath(gLF,gReSTIR,gParams,source,id,source.lfSample.filterZ,false,J);
    gNeighborDiagnostic[base+136u]=asuint(identity.integrand.x);
    gNeighborDiagnostic[base+137u]=asuint(identity.integrand.y);
    gNeighborDiagnostic[base+138u]=asuint(identity.integrand.z);
    gNeighborDiagnostic[base+139u]=asuint(J);
    Ray ray=gLF.rayAt(gLF.center(id),float3(0),false);
    SceneRayQuery<kUseAlphaTest> query; float t; HitInfo hit=query.traceRay(ray,t,RAY_FLAG_NONE,0xff,false);
    if(!hit.isValid()) return;
    ShadingData sd=loadShadingData(hit,ray.origin,ray.dir,false);
    PathState path; generatePathForRandomReplay(hit,sd,path,source.initRandomSeed,source.pathFlags);
    path.restirPTData.primaryRayFootprint=gReSTIR.computePrimaryRayFootprint(sd.faceN,ray.origin,sd.V,sd.posW);
    const IMaterialInstance mi=gScene.materials.getMaterialInstance(sd,ExplicitLodTextureSampler(0),getMaterialInstanceHints(hit,true));
    sampleNext1D(path.sg);sampleNext1D(path.sg);
    gPathTracer.skipLightSampleRandomNumbers(path.sg);
    if(kUseRussianRoulette) sampleNext1D(path.sg);
    bool valid=generateScatterRayRandomReplay(sd,mi,path); path.setPrevFrame(false);
    if(!valid || !path.isActive()) return;
    for(uint step=0;step<8u && path.isActive();++step)
    {
        uint b=base+144u+32u*step;
        for(uint c=0;c<3u;++c) {gNeighborDiagnostic[b+c]=asuint(path.origin[c]);gNeighborDiagnostic[b+3u+c]=asuint(path.dir[c]);gNeighborDiagnostic[b+6u+c]=asuint(path.thp[c]);}
        gNeighborDiagnostic[b+9u]=asuint(path.pdf);gNeighborDiagnostic[b+10u]=path.getVertexIndex();gNeighborDiagnostic[b+11u]=uint(path.isRough());
        ClosestHitQuery chq;nextHit(path,chq,false);
        gNeighborDiagnostic[b+12u]=uint(path.isHit());
        if(path.isHit()) { VisibilityQuery vq;handleHitReplayPath(path,vq); }
        else handleMissReplayPath(path);
        for(uint c=0;c<3u;++c) {gNeighborDiagnostic[b+13u+c]=asuint(path.L[c]);gNeighborDiagnostic[b+16u+c]=asuint(path.thp[c]);}
        gNeighborDiagnostic[b+19u]=uint(path.isActive());gNeighborDiagnostic[b+20u]=path.getVertexIndex();
    }
}
'''
    s=d.once(s,'uint reusePhysicalTarget(uint storageID)',helper+'uint reusePhysicalTarget(uint storageID)')
    s=d.once(s,'gNeighborDiagnostic[epiProbeBase + 15u] = result.initRandomSeed;','gNeighborDiagnostic[epiProbeBase + 15u] = result.initRandomSeed;\n        if(central.pathFlags.rcVertexLength()==255) traceOutlier(central,id,epiProbeBase);')
    return s
def main(out):
    ids=np.sort(np.array(read(out/'plan.json')['topTargets'],dtype='u4'));folder=out/'identity-v3';folder.mkdir(exist_ok=True)
    d.instrument=lambda s:instrument(s,ids)
    e=d.Experiment(folder);f=e.launch('glossy',e.cfg('glossy',[27497006]));row=read(f/'samples.json')[0]
    old=next(x for x in read(d.RUNS['glossy']/'analysis/full-scores.json')['arms']['SSA']['perSeed'] if x['seed']==27497006)
    assert np.array_equal(rgb(f/row['image']),rgb(old['source']['path'])),'Identity probe image parity'
    capacity=row['neighbors']['sampleCount']*6
    a=np.fromfile(row['neighbors']['path'],dtype='<u4').reshape(3,capacity)[:,:len(ids)*512].reshape(3,len(ids),512)
    np.savez_compressed(folder/'trace.npz',targets=ids,words=a)
    results=[]
    for i,id in enumerate(ids):
        z=a[0,i].view('f4');steps=[]
        for step in range(8):
            b=144+32*step
            if a[0,i,b+10]==0:break
            steps.append(dict(origin=z[b:b+3].tolist(),direction=z[b+3:b+6].tolist(),throughput=z[b+6:b+9].tolist(),pdf=float(z[b+9]),vertex=int(a[0,i,b+10]),rough=bool(a[0,i,b+11]),hit=bool(a[0,i,b+12]),L=z[b+13:b+16].tolist(),afterThroughput=z[b+16:b+19].tolist(),active=bool(a[0,i,b+19])))
        results.append(dict(target=int(id),stored=z[4:7].tolist(),identity=z[136:139].tolist(),J=float(z[139]),steps=steps))
    write(out/'identity-results.json',results);write(folder/'verified.json',dict(HDRBitwise=True));print(results,flush=True)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--out',type=Path,required=True);main(a.parse_args().out)
