"""Isolated LF execution experiments. Never overwrite archived benchmark runtimes."""
import argparse, copy, hashlib, json, os, shutil, statistics, subprocess
from pathlib import Path
import numpy as np
import diagnose_lf_joint_gap as d

ROOT=d.ROOT
OUT=ROOT/'build/lf-execution-audit/20261014'
BASE=ROOT/'build/epi-stratified/20261014/campaign-v2'
DEPLOY=ROOT/'build/windows-ninja-msvc/bin/Release'
MODULE=Path('Source/Modules/ReSTIRPathTracing')
FILES=['ReSTIRPathTracing.h','ReSTIRPathTracingLF.cpp','LFReuse.cs.slang','LFShift.slang','LFInitial.cs.slang']
MODES={'baseline':0,'split':1,'diagnostic':2,'late':4,'cached':8,'init':16,'combined':20,'production':0,'original':0}

def replace(s,a,b):
    assert s.count(a)==1,(a,s.count(a))
    return s.replace(a,b)

def prepare():
    if (OUT/'manifest.json').exists():return
    OUT.mkdir(parents=True,exist_ok=True)
    assert shutil.disk_usage(OUT).free>15*2**30
    shutil.copytree(BASE/'runtime',OUT/'runtime',ignore=d.j.b.IGNORE)
    shutil.copy2(BASE/'worker.py',OUT/'worker.py')
    (OUT/'original').mkdir();(OUT/'experimental').mkdir()
    for f in FILES:shutil.copy2(ROOT/MODULE/f,OUT/'original'/f)
    d.write(OUT/'manifest.json',dict(source=str(BASE),sourceHashes={f:d.sha(OUT/'original'/f) for f in FILES},
        runtimeHashes={str(p.relative_to(OUT/'runtime')):d.sha(p) for p in d.j.b.files(OUT/'runtime')},matchedPTRun=False))

def generate():
    prepare()
    for f in FILES:
        current=(ROOT/MODULE/f).read_text()
        allowed=[(OUT/'original'/f).read_text()]
        if (OUT/'experimental'/f).exists():allowed.append((OUT/'experimental'/f).read_text())
        assert current in allowed, 'Unrelated source changes; refusing overwrite: '+f
    h=(OUT/'original/ReSTIRPathTracing.h').read_text()
    h=replace(h,'ref<ComputePass> mpLFSelectNeighbors, mpLFShiftReuse, mpLFGatherReuse;',
        'ref<ComputePass> mpLFSelectNeighbors, mpLFShiftReuse, mpLFGatherReuse;\n        ref<ComputePass> mpLFReplayPrefix, mpLFFinishReplay;\n        ref<Buffer> mpLFReplayData, mpLFReplayStats;')
    s=(OUT/'original/ReSTIRPathTracingLF.cpp').read_text()
    s=replace(s,'#include <fstream>','#include <fstream>\n#include <cstdlib>')
    s=replace(s,'constexpr uint32_t kLFBatchSize = 262144;',
        'int lfProbe() { const char* v = std::getenv("FALCOR_LF_PROBE"); return v ? std::atoi(v) : 0; }\nconstexpr uint32_t kLFBatchSize = 262144;')
    s=replace(s,'const uint32_t reuseQueueBytes = direct ? 0u :',
        'const uint32_t reuseQueueBytes = (lfProbe() & 1) ? mLFReuseBatch * mLFReuseSlots * 8u : direct ? 0u :')
    s=replace(s,'const bool fused = mpLightField->getOptions().reuseSchedule == "Fused";',
        'if (lfProbe() & 1) {\n        FALCOR_CHECK(lfDirectReuse(*mpLightField) && !mpLightField->getOptions().repurposing && useLFPointPrimaryHitCache() && mOptions.shiftMapping == ReSTIRPT::ShiftMapping::Hybrid, "Replay probe requires full-sampling Point Hybrid Direct");\n        const uint32_t records = mLFReuseBatch * mLFReuseSlots * 2u;\n        if (!mpLFReplayData || mpLFReplayData->getElementCount() != records) mpLFReplayData = mpDevice->createStructuredBuffer(48, records, ResourceBindFlags::ShaderResource | ResourceBindFlags::UnorderedAccess);\n    }\n    if (lfProbe() & 2) createOrDestroyRawBuffer(mpLFReplayStats, 3u * 2u * 32u * 4u, true);\n    const bool fused = mpLightField->getOptions().reuseSchedule == "Fused";')
    s=replace(s,'createComputePass(mpLFSelectAnchors, file, defines, desc, "selectAnchors");',
        'DefineList probeDefines = defines; probeDefines.add("LF_PROBE", std::to_string(lfProbe()));\n    createComputePass(mpLFSelectAnchors, file, probeDefines, desc, "selectAnchors");')
    for entry in ['queueAnchorShifts','cacheAnchorShifts','initializeTargets','validateTransport']:
        s=s.replace('file, defines, desc, "'+entry+'"','file, probeDefines, desc, "'+entry+'"')
    s=s.replace('DefineList reuseDefines = defines;', 'DefineList reuseDefines = probeDefines;')
    s=replace(s,'createComputePass(mpLFShiftReuse, reuse, reuseDefines, desc, "shiftReuse");',
        'createComputePass(mpLFShiftReuse, reuse, reuseDefines, desc, "shiftReuse");\n    if (lfProbe() & 1) {\n        createComputePass(mpLFReplayPrefix, reuse, reuseDefines, desc, "replayPrefix");\n        createComputePass(mpLFFinishReplay, reuse, reuseDefines, desc, "finishReplay");\n    }')
    s=replace(s,'root["gForward"] = mpLFForwardResults;',
        'root["gForward"] = mpLFForwardResults;\n    if (lfProbe() & 1) root["gReplayData"] = mpLFReplayData;\n    if (lfProbe() & 2) root["gReplayStats"] = mpLFReplayStats;')
    s=replace(s,'FALCOR_PROFILE(context, "LF spatial angular reuse");',
        'FALCOR_PROFILE(context, "LF spatial angular reuse");\n    if (lfProbe() & 2) context->clearUAV(mpLFReplayStats->getUAV().get(), uint4(0));')
    s=replace(s,'bindLightFieldReuse(context, mpLFGatherReuse, round, 0, 0);',
        'bindLightFieldReuse(context, mpLFGatherReuse, round, 0, 0);\n        if (lfProbe() & 1) { bindLightFieldReuse(context, mpLFReplayPrefix, round, 0, 0); bindLightFieldReuse(context, mpLFFinishReplay, round, 0, 0); }')
    s=replace(s,'if (!lfDirectReuse(*mpLightField)) context->clearUAV', 'if (!lfDirectReuse(*mpLightField) || (lfProbe() & 1)) context->clearUAV')
    s=replace(s,'dispatch(fused ? "LF fused shifts gather" : "LF reservoir gather", mpLFGatherReuse, count);',
        'if (lfProbe() & 1) {\n                dispatch("LF prefix replay", mpLFReplayPrefix, count * mLFReuseSlots * 2u);\n                dispatch("LF replay connection", mpLFFinishReplay, count * mLFReuseSlots * 2u);\n            }\n            dispatch(fused ? "LF fused shifts gather" : "LF reservoir gather", mpLFGatherReuse, count);')
    s=replace(s,'result["targets"] = mpLightField->targetCount();',
        'if (lfProbe() & 2) { std::vector<uint32_t> bins(192); mpLFReplayStats->getBlob(bins.data(), 0, bins.size() * sizeof(uint32_t)); for (uint32_t i = 0; i < bins.size(); ++i) result["replayBin" + std::to_string(i)] = bins[i]; }\n    result["targets"] = mpLightField->targetCount();')
    s=replace(s,'FALCOR_PROFILE(context, "LF initialize targets");\n    for',
        'FALCOR_PROFILE(context, "LF initialize targets");\n    if (!(lfProbe() & 16))\n    for')
    shift=(OUT/'original/LFShift.slang').read_text()
    shift=replace(shift,'bool usePointPrimaryHitCache = false)','bool usePointPrimaryHitCache = false, bool allowReplay = true)')
    shift=replace(shift,'if (source.pathFlags.rcVertexLength() > 1)','if (allowReplay && source.pathFlags.rcVertexLength() > 1)')
    initial=(OUT/'original/LFInitial.cs.slang').read_text()
    initial=replace(initial,'PathReservoir shifted = gShifts[id];\n    float J = shifted.weight;',
        '#if (LF_PROBE & 16)\n    PathReservoir shifted = source;\n    float J = 1.f;\n#else\n    PathReservoir shifted = gShifts[id];\n    float J = shifted.weight;\n#endif')
    reuse=(OUT/'original/LFReuse.cs.slang').read_text()
    reuse=replace(reuse,'import LFShift;', 'import LFShift;\n#if (LF_PROBE & 1)\nimport Shift;\n#endif')
    reuse=replace(reuse,'RetraceWorkQueue gQueue;', '''RetraceWorkQueue gQueue;
#if (LF_PROBE & 1)
struct LFReplayRecord { uint4 hit; float3 wo; float factor; float3 throughput; float footprint; };
RWStructuredBuffer<LFReplayRecord> gReplayData;
#endif
#if (LF_PROBE & 2)
RWByteAddressBuffer gReplayStats;
#endif''')
    old='    float J;\n    PathReservoir shifted = shiftLFPath(gLF, gReSTIR, gParams, source, reusePhysicalTarget(destinationID), source.lfSample.filterZ, false, J);'
    new='''#if (LF_PROBE & 2)
    uint ignored;
    gReplayStats.InterlockedAdd(4u * ((gRound * 2u + uint(reverse)) * 32u + min(source.pathFlags.rcVertexLength(), 31u)), 1u, ignored);
#endif
#if (LF_PROBE & 1)
    bool needsReplay = source.pathFlags.rcVertexLength() > 1;
    uint queueIndex = gQueue.addCounter(needsReplay ? 1u : 0u);
    if (needsReplay) { gQueue.retraceWorkItems.Store(4 * queueIndex, token); return; }
    float J;
    PathReservoir shifted = shiftLFPathAt(gLF, gReSTIR, gParams, source, reusePhysicalTarget(destinationID), gLF.center(reusePhysicalTarget(destinationID)), source.lfSample.filterZ, false, J, true, false);
#elif (LF_PROBE & 8)
    uint dest = reusePhysicalTarget(destinationID);
    uint2 pixel = gLF.pixel(dest);
    float3 center = float3(3u * pixel.x + gLF.channel(dest), pixel.y, gReSTIR.lfEPIPrimaryGuide[dest].z);
    float J;
    PathReservoir shifted = shiftLFPathAt(gLF, gReSTIR, gParams, source, dest, center, source.lfSample.filterZ, false, J, true);
#else
'''+old+'''
#endif'''
    reuse=replace(reuse,old,new)
    # Exact scalar merge arithmetic; defer payload selection until the winner is known.
    reuse=replace(reuse,'    float centralMIS = 1.f, confidence = central.M;','    float centralMIS = 1.f, confidence = central.M;\n    uint winner = kLFInvalid;')
    reuse=replace(reuse,'        result.merge(shifted.integrand, J, shifted, rng, correction * mis, channel);', '''#if (LF_PROBE & 4)
        float w = lfTarget(shifted.integrand, channel) * J * source.weight * (correction * mis);
        w = (isnan(w) || isinf(w)) ? 0.f : w;
        result.weight += w;
        if (sampleNext1D(rng) * result.weight < w) winner = pair;
#else
        result.merge(shifted.integrand, J, shifted, rng, correction * mis, channel);
#endif''')
    reuse=replace(reuse,'    result.merge(central.integrand, 1.f, central, rng, centralMIS, channel);', '''#if (LF_PROBE & 4)
    float w = lfTarget(central.integrand, channel) * 1.f * central.weight * centralMIS;
    w = (isnan(w) || isinf(w)) ? 0.f : w;
    result.weight += w;
    bool own = sampleNext1D(rng) * result.weight < w;
    float sumWeight = result.weight;
    if (own) result = central;
    else if (winner != kLFInvalid)
    {
        result = gSources[gCandidates[winner].x];
        LFForwardResult forward = gForward[winner];
        result.integrand = forward.integrand;
        result.reconnectionJacobian = forward.reconnectionJacobian;
        result.lfSample.targetID = reusePhysicalTarget(id);
        result.lfSample.filterZ = gLF.params.filter == 0 ? float3(0) : result.lfSample.filterZ;
    }
    result.weight = sumWeight;
#else
    result.merge(central.integrand, 1.f, central, rng, centralMIS, channel);
#endif''')
    reuse+='''
#if (LF_PROBE & 1)
[numthreads(64,1,1)]
void replayPrefix(uint3 tid : SV_DispatchThreadID)
{
    uint index = tid.x + 65536 * tid.y;
    if (index >= gQueue.counters.Load(0)) return;
    uint token = gQueue.retraceWorkItems.Load(4 * index), pair = token >> 1;
    bool reverse = (token & 1u) != 0;
    uint centralID = gBatchBase + pair / kLFCandidateSlots, neighborID = gCandidates[pair].x;
    PathReservoir source = reverse ? gCentral[centralID] : gSources[neighborID];
    uint dest = reverse ? neighborID : centralID;
    Ray ray = gLF.rayAt(gLF.center(dest), float3(0), false);
    HitInfo hit = HitInfo(gReSTIR.lfPointPrimaryHits[gReSTIR.lfPrimaryHitIndex(dest)]);
    ReconnectionData rc = ReconnectionData(hit, -ray.dir, hit.isValid() ? float3(1) : float3(0), 0.f);
    float footprint = 0.f;
    if (hit.isValid())
    {
        ShadingData sd = loadShadingData(hit, ray.origin, ray.dir, false);
        footprint = gReSTIR.computePrimaryRayFootprint(sd.faceN, ray.origin, ray.dir, sd.posW);
        rc.rcPrevHit = HitInfo(); rc.rcPrevWo = 0.f;
        rc.pathThroughput = TraceReplayedPath(hit, sd, source.pathFlags, source.initRandomSeed,
            rc.rcPrevHit, rc.rcPrevWo, rc.rcFootprintFactor, false, ray.origin, true);
    }
    LFReplayRecord data = {rc.rcPrevHit.data, rc.rcPrevWo, rc.rcFootprintFactor, rc.pathThroughput, footprint};
    gReplayData[index] = data;
}
[numthreads(64,1,1)]
void finishReplay(uint3 tid : SV_DispatchThreadID)
{
    uint index = tid.x + 65536 * tid.y;
    if (index >= gQueue.counters.Load(0)) return;
    uint token = gQueue.retraceWorkItems.Load(4 * index), pair = token >> 1;
    bool reverse = (token & 1u) != 0;
    uint centralID = gBatchBase + pair / kLFCandidateSlots, neighborID = gCandidates[pair].x;
    uint sourceID = reverse ? centralID : neighborID, dest = reverse ? neighborID : centralID;
    PathReservoir source = reverse ? gCentral[sourceID] : gSources[sourceID], shifted = source;
    shifted.lfSample.targetID = dest; shifted.lfSample.filterZ = 0.f;
    LFReplayRecord data = gReplayData[index];
    ReconnectionData rc = ReconnectionData(HitInfo(data.hit), data.wo, data.throughput, data.factor);
    float J = 1.f;
    shifted.integrand = shiftPath(gReSTIR, gParams, J, shifted, rc, data.footprint, false);
    if (isJacobianInvalid(J) || isIntegrandInvalid(shifted.integrand)) { J = 0.f; shifted.integrand = 0.f; }
    validateReuseShift(source, shifted, sourceID, dest, J);
#if LF_MEASURE_REUSE_SUCCESS
    bool positive = J > 0.f && lfTarget(shifted.integrand, reverse && gFreshSources ? PathRISState::initialTargetChannel(dest) : reuseTargetChannel(dest)) > 0.f;
    lfCountWave(gReSTIR.lfStatistics, 72, uint(!reverse && positive));
    lfCountWave(gReSTIR.lfStatistics, 76, uint(reverse && positive));
#endif
    if (!reverse) { LFForwardResult result = {shifted.integrand, J, shifted.reconnectionJacobian}; gForward[pair] = result; }
    else gCandidates[pair].z = asuint(lfTarget(shifted.integrand, gFreshSources ? PathRISState::initialTargetChannel(dest) : reuseTargetChannel(dest)) * J);
}
#endif
'''
    for name,body in zip(FILES,[h,s,reuse,shift,initial]):
        (OUT/'experimental'/name).write_text(body,encoding='utf-8')
        (ROOT/MODULE/name).write_text(body,encoding='utf-8')

def build(snapshot='experimental'):
    script='@echo off\ncall "C:\\Program Files\\Microsoft Visual Studio\\18\\Community\\VC\\Auxiliary\\Build\\vcvars64.bat" >nul\n'
    script+=f'"C:\\packman-repo\\chk\\cmake\\3.24.1+nv3-windows-x86_64\\bin\\cmake.exe" --build "{ROOT / "build/windows-ninja-msvc"}" --config Release --target PathTracer -j 8\n'
    (OUT/'build.cmd').write_text(script)
    with (OUT/'build.log').open('w') as log:
        p=subprocess.run(['cmd','/c',str(OUT/'build.cmd')],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
    assert p.returncode==0,'see build.log'
    for rel in ['Falcor.dll','plugins/PathTracer.dll']:shutil.copy2(DEPLOY/rel,OUT/'runtime'/rel)
    for f in FILES:
        if f.endswith('.slang'):shutil.copy2(OUT/snapshot/f,OUT/'runtime/shaders/ReSTIRPathTracing'/f)

def launch(kind,case,phase,repeat=0):
    folder=OUT/f'{case}/{phase}/{kind}-{repeat}'
    if (folder/'completion.json').exists():return folder
    assert not folder.exists(),folder
    c=copy.deepcopy(d.read(ROOT/'build/lf-hardware-profile/20261014/baseline/settings.json'))
    c.update(phase=phase,seeds=d.SEEDS if case=='native' else d.SEEDS[:2])
    c['options']['lightFieldOptions'].update(neighborDiagnosticSamples=8192 if phase=='quality' else 0,measureReuseSuccess=phase=='quality',profileReuseStages=phase=='profile')
    if phase=='profile':c['seeds']=[]
    if case!='native':c['dimensions']=[144,256]
    if case=='glass':c['scene']=str(ROOT/'data/light_field/validation_glass.pyscene')
    if case=='gaussian':c['options']['lightFieldOptions']['filter']='Gaussian'
    if case=='reconnection':c['options']['reSTIRPathTracingOptions']['shiftMapping']='Reconnection'
    if case=='three':c['options']['lightFieldOptions']['epiNeighbors']=3
    if case=='ssat':c['options']['lightFieldOptions'].update(jointPoolBuilder='SSAT',ssatSampler='PrunedRace',ssatPrunedViewCutoff=2,spatialNeighbors=3,angularNeighbors=3)
    assert shutil.disk_usage(OUT).free>5*2**30
    folder.mkdir(parents=True);d.write(folder/'settings.json',c)
    env={k:v for k,v in os.environ.items() if not k.startswith(('LF_','SV_EQUAL_TIME','FALCOR_LF_'))}
    env.update(FALCOR_LF_PROBE=str(MODES[kind]),LF_EQUAL_TIME_OUTPUT=str(folder),LF_EQUAL_TIME_SETTINGS=str(folder/'settings.json'),FALCOR_DEVMODE='0',PYTHONDONTWRITEBYTECODE='1')
    print('START',kind,case,phase,repeat,flush=True)
    with (folder/'process.log').open('w') as log:
        p=subprocess.run([str(OUT/'runtime/Mogwai.exe'),'--headless','--device-type','d3d12','--script',str(OUT/'worker.py')],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=1200)
    d.write(folder/'exit.json',dict(returncode=p.returncode))
    assert p.returncode==0 and (folder/'completion.json').exists(),folder
    assert '(Error)' not in (folder/'process.log').read_text(errors='replace'),folder
    d.j.b.subset(d.read(folder/'effective-properties.json'),{k:v for k,v in c['options'].items() if k!='fixedSeed'})
    print('DONE',folder,flush=True)
    return folder

def compare(kind,case):
    a=OUT/f'{case}/quality/baseline-0';b=OUT/f'{case}/quality/{kind}-0';rows=[]
    for x,y in zip(d.read(a/'samples.json'),d.read(b/'samples.json')):
        ix=d.rgb(a/x['image']);iy=d.rgb(b/y['image'])
        rows.append(dict(seed=x['seed'],imageBitwise=bool(np.array_equal(ix.view('u1'),iy.view('u1'))),
            maxAbs=float(np.max(abs(ix-iy))),banksBitwise=x['sidecarHashes']==y['sidecarHashes'],
            neighborsBitwise=(a/Path(x['neighbors']['path']).name).read_bytes()==(b/Path(y['neighbors']['path']).name).read_bytes()))
    d.write(OUT/f'{case}/{kind}-parity.json',rows)
    assert len(rows)==(8 if case=='native' else 2)
    assert all(r['imageBitwise'] and r['banksBitwise'] and r['neighborsBitwise'] for r in rows),(kind,case,rows)
    print('PARITY PASS',kind,case,flush=True)

def report():
    rows=[]
    for kind in MODES:
        profiles=sorted((OUT/'native/profile').glob(kind+'-*'))
        if not profiles:continue
        times=[];stages=[]
        for folder in profiles:
            if not (folder/'completion.json').exists():continue
            w=d.read(folder/'wall-times.json');p=d.read(folder/'profile.json')
            assert p['frame_count']==32
            times.append(statistics.median(w['beforeMs']+w['afterMs']))
            stages.append({k:statistics.mean(v['records']) for k,v in p['events'].items() if k.endswith('/gpu_time')})
        if not times:continue
        gpu={k:statistics.mean(s[k] for s in stages) for k in stages[0]}
        def stage(name):return sum(v for k,v in gpu.items() if k.endswith('/'+name+'/gpu_time'))
        rows.append(dict(kind=kind,frameMs=statistics.mean(times),processMedians=times,
            shiftMs=stage('LF path shifts'),prefixMs=stage('LF prefix replay'),finishMs=stage('LF replay connection'),
            gatherMs=stage('LF reservoir gather'),initMs=stage('LF initialize targets')))
    d.write(OUT/'timings.json',rows);print(json.dumps(rows,indent=2),flush=True)
    hist=OUT/'native/quality/diagnostic-0/samples.json'
    if hist.exists():
        summaries=[]
        for sample in d.read(hist):
            for r in range(3):
                for rev in range(2):
                    bins=[sample['statistics']['replayBin'+str((r*2+rev)*32+i)] for i in range(32)]
                    summaries.append(dict(seed=sample['seed'],round=r+1,reverse=bool(rev),bins=bins,active=sum(bins),prefixFraction=sum(bins[2:])/max(1,sum(bins))))
        d.write(OUT/'replay-histogram.json',summaries)

def quality_report():
    refpath=Path(d.read(BASE/'manifest.json')['reference'])
    ref=np.load(refpath).astype('f8');eps=.01*ref.mean()
    baseline=OUT/'native/quality/baseline-0';brows=d.read(baseline/'samples.json')
    results={}
    for kind in MODES:
        folder=OUT/f'native/quality/{kind}-0'
        if not (folder/'completion.json').exists():continue
        rows=[]
        for x,y in zip(d.read(folder/'samples.json'),brows):
            im=d.rgb(folder/x['image']);prev=d.rgb(baseline/y['image'])
            error=im.astype('f8')-ref;delta=im.astype('f8')-prev.astype('f8')
            rows.append(dict(seed=x['seed'],RMSE=float(np.sqrt(np.mean(error**2))),
                relRMSE=float(np.sqrt(np.mean((error/(ref+eps))**2))),MAPE=float(np.mean(abs(error)/(ref+eps))),
                differenceRMSE=float(np.sqrt(np.mean(delta**2))),maxAbs=float(abs(delta).max()),changedValues=int(np.count_nonzero(delta))))
        results[kind]=rows
    d.write(OUT/'errors.json',dict(reference=str(refpath),referenceSHA256=d.sha(refpath),epsilon=eps,results=results))

def activate(snapshot):
    for rel in ['Falcor.dll','plugins/PathTracer.dll']:
        shutil.copy2(OUT/snapshot/Path(rel).name,OUT/'runtime'/rel)
    for f in FILES:
        if f.endswith('.slang'):shutil.copy2(OUT/snapshot/f,OUT/'runtime/shaders/ReSTIRPathTracing'/f)

def integrate():
    assert not (OUT/'production').exists()
    for f in FILES:
        assert (ROOT/MODULE/f).read_text()==(OUT/'experimental'/f).read_text(),f
    for rel in ['Falcor.dll','plugins/PathTracer.dll']:
        shutil.copy2(OUT/'runtime'/rel,OUT/'experimental'/Path(rel).name)
    # Production only retains the exact, validated Point/full-sampling paths.
    bodies={f:(OUT/'original'/f).read_text() for f in FILES}
    original=bodies['LFReuse.cs.slang']
    exp=(OUT/'experimental/LFReuse.cs.slang').read_text()
    marker='[numthreads(64, 1, 1)]\nvoid gatherReuse'
    gather=exp[exp.index(marker):exp.index('\n#if (LF_PROBE & 1)\n[numthreads(64,1,1)]\nvoid replayPrefix')]
    gather=gather.replace('(LF_PROBE & 4)','LF_DEFER_GATHER_PAYLOAD')
    gather=gather.replace('    uint winner = kLFInvalid;', '// Defer path payload copying until the final scalar reservoir choice.\n#if LF_DEFER_GATHER_PAYLOAD\n    uint winner = kLFInvalid;\n#endif')
    bodies['LFReuse.cs.slang']=original[:original.index(marker)]+gather
    s=bodies['ReSTIRPathTracingLF.cpp']
    s=replace(s,'bool lfDirectReuse(const LightField& lf)', '''// Full-sampling Point targets have identity initialization. Keep the general
// path for filtered/repurposed targets and transport-validation diagnostics.
bool lfPointIdentityInitialization(const LightField& lf)
{
    const auto& o = lf.getOptions();
    return lf.interlaced() && !o.repurposing && o.filter == "Point" && !o.validateTransport;
}
bool lfDirectReuse(const LightField& lf)''')
    s=replace(s,'createComputePass(mpLFSelectAnchors, file, defines, desc, "selectAnchors");',
        'DefineList initialDefines = defines;\n    initialDefines.add("LF_IDENTITY_INITIALIZATION", lfPointIdentityInitialization(*mpLightField) && !mOptions.useTemporalResampling ? "1" : "0");\n    createComputePass(mpLFSelectAnchors, file, initialDefines, desc, "selectAnchors");')
    for entry in ['queueAnchorShifts','cacheAnchorShifts','initializeTargets','validateTransport']:
        s=s.replace('file, defines, desc, "'+entry+'"','file, initialDefines, desc, "'+entry+'"')
    s=replace(s,'DefineList reuseDefines = defines;',
        'DefineList reuseDefines = defines;\n    reuseDefines.add("LF_DEFER_GATHER_PAYLOAD", lfDirectReuse(*mpLightField) && lfPointIdentityInitialization(*mpLightField) && !mOptions.useTemporalResampling ? "1" : "0");')
    s=replace(s,'FALCOR_PROFILE(context, "LF initialize targets");\n    for',
        'FALCOR_PROFILE(context, "LF initialize targets");\n    // Avoid writing and rereading an unchanged full reservoir for each singleton.\n    if (!(lfPointIdentityInitialization(*mpLightField) && !mOptions.useTemporalResampling))\n    for')
    bodies['ReSTIRPathTracingLF.cpp']=s
    bodies['LFInitial.cs.slang']=replace(bodies['LFInitial.cs.slang'],
        'PathReservoir shifted = gShifts[id];\n    float J = shifted.weight;',
        '''// The host bypasses the identity-shift scratch pass for this specialization.
    // Still run the original channel conversion, normalization and RNG sequence.
#if LF_IDENTITY_INITIALIZATION
    PathReservoir shifted = source;
    float J = 1.f;
#else
    PathReservoir shifted = gShifts[id];
    float J = shifted.weight;
#endif''')
    (OUT/'production').mkdir()
    for f,body in bodies.items():
        if f in ['ReSTIRPathTracing.h','LFShift.slang']:
            shutil.copy2(OUT/'original'/f,ROOT/MODULE/f);shutil.copy2(OUT/'original'/f,OUT/'production'/f)
            (ROOT/MODULE/f).touch() # Invalidate objects built against the experimental class layout.
        else:
            (ROOT/MODULE/f).write_text(body,encoding='utf-8');(OUT/'production'/f).write_text(body,encoding='utf-8')
    build('production')
    for rel in ['Falcor.dll','plugins/PathTracer.dll']:shutil.copy2(DEPLOY/rel,OUT/'production'/Path(rel).name)
    verify_production()

def verify_production():
    activate('production')
    launch('production','native','quality');compare('production','native')
    for case in ['glass','three','ssat']:
        launch('production',case,'quality');compare('production',case)
    try:
        for snapshot,kind,rep in [('experimental','baseline',2),('production','production',0),('production','production',1),('experimental','baseline',3)]:
            activate(snapshot);launch(kind,'native','profile',rep)
    finally:activate('production')
    report();quality_report()

def original_controls():
    for rel in ['Falcor.dll','plugins/PathTracer.dll']:shutil.copy2(BASE/'runtime'/rel,OUT/'original'/Path(rel).name)
    for f in FILES:
        if f.endswith('.slang'):assert d.sha(OUT/'original'/f)==d.sha(BASE/'runtime/shaders/ReSTIRPathTracing'/f),f
    try:
        for snapshot,kind,rep in [('original','original',0),('production','production',2),('production','production',3),('original','original',1)]:
            activate(snapshot);launch(kind,'native','profile',rep)
    finally:activate('production')
    report()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action');p.add_argument('--kind',default='baseline');p.add_argument('--case',default='point');p.add_argument('--repeat',type=int,default=0);a=p.parse_args()
    if a.action=='build':generate();build()
    elif a.action=='integrate':integrate()
    elif a.action=='verify-production':verify_production()
    elif a.action=='original-controls':original_controls()
    elif a.action=='shaders':
        generate()
        for f in FILES:
            if f.endswith('.slang'):shutil.copy2(OUT/'experimental'/f,OUT/'runtime/shaders/ReSTIRPathTracing'/f)
    elif a.action=='small':
        launch('baseline','point','quality')
        for kind in ['diagnostic','split','late','cached','init']:
            launch(kind,'point','quality')
            try:compare(kind,'point')
            except AssertionError as error:print('PARITY FAILED',error,flush=True)
    elif a.action=='native':
        launch('baseline','native','quality')
        for kind in ['diagnostic','split','late','cached','init']:
            launch(kind,'native','quality')
            try:compare(kind,'native')
            except AssertionError as error:print('PARITY FAILED',error,flush=True)
    elif a.action=='timings':
        for rep,order in enumerate([['baseline','split','late','cached','init'],['init','cached','late','split','baseline']]):
            for kind in order:launch(kind,'native','profile',rep)
        report()
    elif a.action=='checks':
        for case in ['glass','three','ssat']:
            launch('baseline',case,'quality');launch('late',case,'quality');compare('late',case)
    elif a.action=='combined':
        launch('combined','native','quality');compare('combined','native')
        for kind,rep in [('init',2),('combined',0),('combined',1),('init',3)]:launch(kind,'native','profile',rep)
        report()
    elif a.action=='report':report()
    elif a.action=='errors':quality_report()
    elif a.action=='compare':compare(a.kind,a.case)
    else:launch(a.kind,a.case,a.action,a.repeat)
