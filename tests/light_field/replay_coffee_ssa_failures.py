"""Replay the eleven saved positive-forward/zero-inverse maps, privately.

No production shader is edited. Audit copies of transport functions report
termination conditions; production output is required to remain bitwise equal.
The optional suppressed arm rejects precisely these directed map instances as
a sensitivity diagnostic, not an estimator fix or benchmark.
"""
import argparse
import copy
from pathlib import Path
import shutil
import numpy as np
import benchmark_coffee_ssa_rgb as coffee

b=coffee.b
BASE=coffee.OUT
OUT=coffee.ROOT.parent/'output/coffeemaker-ssa-investigation/failure-replay'
OLD=OUT.parent/'map-validation'
CASES=[r for r in b.read(OLD/'results.json')['firstInverseFailures'] if r['inverseJ']==0]
assert len(CASES)==11
WORDS=128
REASONS={1:'source weight nonpositive',2:'replayed throughput zero',4:'missing reconnection predecessor',
    8:'delta before/after reconnection',16:'BSDF indexing mismatch',32:'invalid first BSDF/incoming product',
    64:'inverse prefix footprint',128:'roughness threshold',256:'forward footprint threshold',
    512:'inverse reconnection footprint',1024:'emitter back-facing',2048:'zero/invalid later integrand',
    4096:'invalid geometry ratio/Jacobian',8192:'connection visibility blocked',16384:'invalid final result'}


def once(t,a,z):
    assert t.count(a)==1,(a,t.count(a))
    return t.replace(a,z)


def extract(t,name):
    start=t.index('float3 '+name+'(')
    brace=t.index('{',start);depth=1;end=brace+1
    while depth:
        depth += (t[end]=='{')-(t[end]=='}');end+=1
    return t[start:end]


def audit_shift(t):
    rc=extract(t,'shiftPathReconnection')
    rc=once(rc,'float3 shiftPathReconnection(', 'float3 coffeeAuditReconnection(')
    rc=once(rc,'bool isPrevFrame)', 'bool isPrevFrame, inout uint why, inout float4 measures)')
    rc=once(rc,'if (isDelta1 || isDelta2) return 0.f;', 'if (isDelta1 || isDelta2) { why |= 8u; return 0.f; }')
    rc=once(rc,'if (dstMI.supportBSDFIndexing() != srcReservoir.pathFlags.decodeSupportBSDFIndexingBeforeRcVertex()) return 0.f;',
        'if (dstMI.supportBSDFIndexing() != srcReservoir.pathFlags.decodeSupportBSDFIndexingBeforeRcVertex()) { why |= 16u; return 0.f; }')
    rc=once(rc,'if (isIntegrandInvalid(dstIntegrand) || isJacobianInvalid(Jacobian))\n    {',
        'if (isIntegrandInvalid(dstIntegrand) || isJacobianInvalid(Jacobian))\n    {\n        why |= 32u;')
    marker='    // Single-vertex roughness threshold at x_{k-1}'
    rc=once(rc,marker,'    if (Jacobian == 0.f) why |= 64u;\n'+marker)
    marker='    dstIntegrand *= uint(!rcVertexHitExists || !isRcVertexEmissive || rcVertexSd.frontFacing);'
    rc=once(rc,marker,'    if (rcVertexHitExists && isRcVertexEmissive && !rcVertexSd.frontFacing) why |= 1024u;\n'+marker)
    marker='    // MIS weight to sample emissive x_{k+1}'
    test='''    if (ReSTIRPT::ShiftMapping(restirpt.kShiftMapping) == ReSTIRPT::ShiftMapping::Hybrid && !(isRcVertexEmissive && isLightPathNEE))
    {
        if (violateRoughnessCondition) why |= 128u;
        if (violateDistanceCondition) why |= 256u;
        if (!(isRcVertexEmissive && !rcVertexHitExists) && inverseGeometryTerm / (isRcVertexEmissive && !isLightPathNEE ? restirpt.getDiffusePseudoPdf() : dstPDF2BSDF) < primaryRayFootprint * distanceThreshold) why |= 512u;
    }
    measures = float4(rayFootprint, primaryRayFootprint * distanceThreshold,
        inverseGeometryTerm / (isRcVertexEmissive && !isLightPathNEE ? restirpt.getDiffusePseudoPdf() : dstPDF2BSDF), rcFootprintFactor / dstPDF1BSDF);
'''
    rc=once(rc,marker,test+marker)
    marker='    if (isJacobianInvalid(Jacobian) || isIntegrandInvalid(dstIntegrand))\n    {'
    rc=once(rc,marker,marker+'\n        if (isIntegrandInvalid(dstIntegrand)) why |= 2048u;\n        if (isJacobianInvalid(Jacobian) && (why & (64u|128u|256u|512u)) == 0u) why |= 4096u;')
    rc=once(rc,'    bool invalidShift = !isVisible || isInvalidJacobianOrIntegrand;',
        '    bool invalidShift = !isVisible || isInvalidJacobianOrIntegrand;\n    if (!isVisible) why |= 8192u;')
    prep=extract(t,'shiftPathWithPreparedShading')
    prep=once(prep,'float3 shiftPathWithPreparedShading(', 'float3 coffeeAuditPrepared(')
    prep=once(prep,'bool isPrevFrame = false, bool temporalUpdateForDynamicScene = false)',
        'bool isPrevFrame, bool temporalUpdateForDynamicScene, inout uint why, inout float4 measures)')
    prep=once(prep,'if (!srcReservoir.pathFlags.isVeryDirectLight()) pathThroughput = 0.f;',
        'if (!srcReservoir.pathFlags.isVeryDirectLight()) { pathThroughput = 0.f; why |= 4u; }')
    prep=once(prep,'shiftPathReconnection( restirpt, params, primaryRayFootprint, rcData.rcFootprintFactor, reconnectionJacobian, dstRcPrevSd, srcReservoir, isPrevFrame)',
        'coffeeAuditReconnection( restirpt, params, primaryRayFootprint, rcData.rcFootprintFactor, reconnectionJacobian, dstRcPrevSd, srcReservoir, isPrevFrame, why, measures)')
    return t+'\n// PRIVATE independent diagnostic copies.\n'+rc+'\n'+prep+'\n'


def audit_lf(t):
    start=t.index('PathReservoir shiftLFPathAt(');end=t.index('\nPathReservoir shiftLFPath(',start)
    f=t[start:end]
    f=once(f,'PathReservoir shiftLFPathAt(', 'PathReservoir coffeeAuditLFPathAt(')
    f=once(f,'bool usePointPrimaryHitCache = false, bool temporalUpdate = false)',
        'bool usePointPrimaryHitCache, bool temporalUpdate, out uint why, out float4 measures)')
    f=once(f,'    PathReservoir shifted = source;', '    why = 0u; measures = 0.f;\n    PathReservoir shifted = source;')
    f=once(f,'if (!(source.weight > 0.f)) return shifted;', 'if (!(source.weight > 0.f)) { why |= 1u; return shifted; }')
    f=once(f,'rc.rcPrevHit, rc.rcPrevWo, rc.rcFootprintFactor, previousScene, ray.origin, true);',
        'rc.rcPrevHit, rc.rcPrevWo, rc.rcFootprintFactor, previousScene, ray.origin, true);\n            if (!any(rc.pathThroughput > 0.f)) why |= 2u;')
    f=once(f,'shiftPathWithPreparedShading(restirpt, params, jacobian, shifted, rc,\n        footprint, preparedSd, hasPreparedSd, previousScene, temporalUpdate)',
        'coffeeAuditPrepared(restirpt, params, jacobian, shifted, rc,\n        footprint, preparedSd, hasPreparedSd, previousScene, temporalUpdate, why, measures)')
    f=once(f,'    if (isJacobianInvalid(jacobian) || isIntegrandInvalid(shifted.integrand))\n    {',
        '    if (isJacobianInvalid(jacobian) || isIntegrandInvalid(shifted.integrand))\n    {\n        if (why == 0u) why |= 16384u;')
    return t+'\n'+f


def instrument(t,suppress=False):
    t=once(t,'gNeighborDiagnostic[(gRound * gNeighborDiagnosticCount + sample) * kLFCandidateSlots + i] = source;',
        '; // PRIVATE targeted replay owns diagnostic buffer.')
    match='int coffeeFailure(uint from, uint to)\n{\n'
    for i,c in enumerate(CASES):
        match+=f"    if (gRound == {c['roundZeroBased']}u && from == {c['sourceID']}u && to == {c['destinationID']}u) return {i};\n"
    match+='    return -1;\n}\n'
    t=once(t,'void validateReuseShift(',match+'\nvoid validateReuseShift(')
    marker='    validateReuseShift(source, shifted, reusePhysicalTarget(sourceID), reusePhysicalTarget(destinationID), J);'
    code='''
    int coffeeCase = coffeeFailure(sourceID, destinationID);
    if (coffeeCase >= 0 && J > 0.f)
    {
        uint p = uint(coffeeCase) * 128u;
        uint why; float4 measures; float inverseJ;
        PathReservoir inverse = coffeeAuditLFPathAt(gLF, gReSTIR, gParams, shifted, sourceID,
            gLF.center(sourceID), source.lfSample.filterZ, false, inverseJ, true, false, why, measures);
        float ordinaryJ;
        PathReservoir ordinary = shiftLFPath(gLF, gReSTIR, gParams, shifted, sourceID, source.lfSample.filterZ, false, ordinaryJ);
        gNeighborDiagnostic[p] = 0x434f4646u;
        gNeighborDiagnostic[p+1] = sourceID; gNeighborDiagnostic[p+2] = destinationID;
        gNeighborDiagnostic[p+3] = gRound; gNeighborDiagnostic[p+4] = uint(reverse);
        gNeighborDiagnostic[p+5] = centralID; gNeighborDiagnostic[p+6] = neighborID;
        gNeighborDiagnostic[p+7] = why;
        gNeighborDiagnostic[p+8] = asuint(J); gNeighborDiagnostic[p+9] = asuint(inverseJ);
        gNeighborDiagnostic[p+10] = asuint(ordinaryJ);
        gNeighborDiagnostic[p+11] = uint(all(asuint(inverse.integrand)==asuint(ordinary.integrand)) && asuint(inverseJ)==asuint(ordinaryJ));
        gNeighborDiagnostic[p+12] = asuint(source.weight); gNeighborDiagnostic[p+13] = source.initRandomSeed;
        gNeighborDiagnostic[p+14] = source.pathFlags.flags; gNeighborDiagnostic[p+15] = asuint(source.M);
        for (uint c=0;c<3;++c) {
            gNeighborDiagnostic[p+16+c]=asuint(source.integrand[c]);
            gNeighborDiagnostic[p+19+c]=asuint(shifted.integrand[c]);
            gNeighborDiagnostic[p+22+c]=asuint(inverse.integrand[c]);
        }
        for (uint c=0;c<4;++c) gNeighborDiagnostic[p+25+c]=asuint(measures[c]);
        gNeighborDiagnostic[p+29]=pair % kLFCandidateSlots;
    }
'''
    if suppress: code+='    if (coffeeCase >= 0 && J > 0.f) { J=0.f; shifted.integrand=0.f; } // Sensitivity only, not a fix.\n'
    t=once(t,marker,marker+code)
    marker='        shifted.weight = source.weight;'
    code='''
        int coffeeCase = coffeeFailure(candidate.x, id);
        if (coffeeCase < 0) coffeeCase = coffeeFailure(id, candidate.x);
        if (coffeeCase >= 0)
        {
            uint p=uint(coffeeCase)*128u;
            gNeighborDiagnostic[p+32]=id; gNeighborDiagnostic[p+33]=candidate.x;
            gNeighborDiagnostic[p+34]=slot; gNeighborDiagnostic[p+35]=count;
            gNeighborDiagnostic[p+36]=asuint(source.weight); gNeighborDiagnostic[p+37]=asuint(J);
            gNeighborDiagnostic[p+38]=asuint(correction); gNeighborDiagnostic[p+39]=asuint(mis);
            gNeighborDiagnostic[p+40]=asuint(reverseHat);
            float rev=correction * lfPairReverseCompensation(lfTarget(central.integrand, channel), reverseHat, count);
            gNeighborDiagnostic[p+41]=asuint(rev);
            float3 donorTerm=shifted.integrand*J*source.weight*(correction*mis)/float(count+1);
            float3 centralTerm=central.integrand*central.weight*rev/float(count+1);
            for(uint c=0;c<3;++c) {
                gNeighborDiagnostic[p+42+c]=asuint(donorTerm[c]);
                gNeighborDiagnostic[p+45+c]=asuint(centralTerm[c]);
            }
            gNeighborDiagnostic[p+48]=source.initRandomSeed;
            gNeighborDiagnostic[p+49]=central.initRandomSeed;
            gNeighborDiagnostic[p+50]=asuint(central.weight);
        }
'''
    t=once(t,marker,code+marker)
    marker='    gOutput[id] = result;'
    code='''
    for(uint slot=0;slot<gNeighbors.requestedCount();++slot) {
        uint pair=local*kLFCandidateSlots+slot;
        uint neighbor=gCandidates[pair].x;
        int ci=coffeeFailure(neighbor,id); if(ci<0) ci=coffeeFailure(id,neighbor);
        if(ci>=0) {
            uint p=uint(ci)*128u;
            gNeighborDiagnostic[p+51]=asuint(centralMIS);
            gNeighborDiagnostic[p+52]=asuint(result.weight);
            gNeighborDiagnostic[p+53]=result.initRandomSeed;
            gNeighborDiagnostic[p+54]=uint(gShadeFinalRound);
#if LF_DEFER_GATHER_PAYLOAD
            gNeighborDiagnostic[p+55]=uint(!own && winner==pair);
            gNeighborDiagnostic[p+56]=uint(own);
#endif
            for(uint c=0;c<3;++c) gNeighborDiagnostic[p+57+c]=asuint(result.integrand[c]*result.weight);
        }
    }
'''
    t=once(t,marker,code+marker)
    return t


def config():
    c=coffee.config('ssa','quality',diagnostic=True)
    c['seeds']=[b.read(OLD/'results.json')['seed']]
    return c


def prepare():
    OUT.mkdir(parents=True,exist_ok=True)
    if (OUT/'manifest.json').exists():
        m=b.read(OUT/'manifest.json')
        for arm in ('audit','suppressed'):assert b.hashes(OUT/arm/'runtime')==m['runtimeHashes'][arm]
        return
    parent=b.read(BASE/'manifest.json');assert b.hashes(BASE/'runtime')==parent['runtimeHashes']
    assert shutil.disk_usage(OUT).free>16*2**30
    h={}
    for arm in ('audit','suppressed'):
        rt=OUT/arm/'runtime';shutil.copytree(BASE/'runtime',rt,ignore=b.IGNORE)
        sd=rt/'shaders/ReSTIRPathTracing'
        for name,fn in [('Shift.slang',audit_shift),('LFShift.slang',audit_lf),('LFReuse.cs.slang',lambda t:instrument(t,arm=='suppressed'))]:
            p=sd/name;p.write_text(fn(p.read_text()))
        h[arm]=b.hashes(rt)
    shutil.copy2(BASE/'worker.py',OUT/'worker.py');shutil.copy2(__file__,OUT/'controller.py')
    b.write(OUT/'manifest.json',dict(camera=parent['camera'],cases=CASES,reasonBits=REASONS,runtimeHashes=h,
        parent=str(BASE),parentRuntimeHashes=parent['runtimeHashes'],controllerSHA256=b.sha(__file__),
        note='Audit copies + targeted gather export only. Suppressed rejects eleven directed instances for image sensitivity; not a valid fix or performance arm.'))


def analyze():
    saved=b.read(BASE/'ssa/quality/samples.json')[0];original=b.rgb(BASE/'ssa/quality'/saved['image'])
    ar=b.read(OUT/'audit/capture/samples.json')[0];ai=b.rgb(OUT/'audit/capture'/ar['image'])
    assert np.array_equal(original.view('u4'),ai.view('u4')), 'Diagnostic changed image'
    words=np.fromfile(ar['neighbors']['path'],dtype='<u4')[:11*WORDS].reshape(11,WORDS);f=words.view('<f4')
    assert np.all(words[:,0]==0x434f4646) and np.all(words[:,11]==1), 'Missing case or audit math differs'
    records=[]
    for i,c in enumerate(CASES):
        w=words[i];v=f[i];assert (w[1],w[2],w[3])==(c['sourceID'],c['destinationID'],c['roundZeroBased'])
        assert v[9]==0 and v[10]==0
        cid=int(w[32]);channel=cid%3
        records.append(dict(case=i,sourceID=int(w[1]),destinationID=int(w[2]),round=int(w[3])+1,
            isReverse=bool(w[4]),centralID=int(w[5]),neighborID=int(w[6]),slot=int(w[29]),
            inverseReasonBits=int(w[7]),inverseReasons=[s for k,s in REASONS.items() if w[7]&k],
            forwardJ=float(v[8]),auditInverseJ=float(v[9]),normalInverseJ=float(v[10]),auditInverseBitwise=True,
            sourceWeight=float(v[12]),sourceSeed=int(w[13]),pathFlags=int(w[14]),sourceM=float(v[15]),
            sourceIntegrand=v[16:19].tolist(),shiftedIntegrand=v[19:22].tolist(),inverseMeasures=v[25:29].tolist(),
            gatherCentralID=cid,gatherNeighborID=int(w[33]),gatherSlot=int(w[34]),count=int(w[35]),
            gatherSourceWeight=float(v[36]),gatherJ=float(v[37]),correction=float(v[38]),forwardMIS=float(v[39]),
            reverseHat=float(v[40]),reverseCompensation=float(v[41]),donorRGBTerm=v[42:45].tolist(),
            centralRGBCompensationTerm=v[45:48].tolist(),physicalChannel=channel,
            donorPhysicalTerm=float(v[42+channel]),centralCompensationPhysicalTerm=float(v[45+channel]),
            resultSeed=int(w[53]),finalRound=bool(w[54]),donorSelected=bool(w[55]),centralSelected=bool(w[56]),
            resultRGB=v[57:60].tolist()))
    result=dict(imageBitwiseIdentical=True,auditInverseParity=True,records=records,
        interpretation='Per-round conditional terms include count+1 normalization. Early-round terms are not direct final image contributions; selection flags and suppressed-image experiment measure their effects.')
    sr=b.read(OUT/'suppressed/capture/samples.json')[0];si=b.rgb(OUT/'suppressed/capture'/sr['image'])
    suppressedWords=np.fromfile(sr['neighbors']['path'],dtype='<u4')[:11*WORDS].reshape(11,WORDS)
    assert np.array_equal(words[:,:30],suppressedWords[:,:30]), 'Intervention no longer encounters the same eleven map instances'
    d=si.astype('f8')-original.astype('f8');ref=np.load(b.read(BASE/'reference.json')['path']);e=original.astype('f8')-ref;es=si.astype('f8')-ref
    result['suppressionSensitivity']=dict(changedSubpixels=int(np.count_nonzero(d)),maxAbsImageChange=float(abs(d).max()),
        allElevenSuppressedTransportInputsMatchOriginalBitwise=True,
        reference=b.read(BASE/'reference.json'),
        imageRMSEDifference=float(np.sqrt(np.mean(d*d))),originalMSE=float(np.mean(e*e)),suppressedMSE=float(np.mean(es*es)),
        netMSEChange=float(np.mean(es*es-e*e)),note='All eleven accepted directed map instances zeroed. Includes downstream reservoir changes. This is a counterfactual sensitivity, not a correctness repair or unbiased estimator.')
    def finite(x):
        if isinstance(x,float) and not np.isfinite(x):return str(x)
        if isinstance(x,dict):return {k:finite(v) for k,v in x.items()}
        if isinstance(x,list):return [finite(v) for v in x]
        return x
    b.write(OUT/'results.json',finite(result))
    print(result['suppressionSensitivity'],flush=True)
    for r in records:print(r['case'],r['isReverse'],r['inverseReasons'],r['donorPhysicalTerm'],r['centralCompensationPhysicalTerm'],r['donorSelected'],flush=True)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--run',action='store_true');ap.add_argument('--prepare',action='store_true');ap.add_argument('--analyze',action='store_true');a=ap.parse_args();b.OUT=OUT
    if a.analyze:analyze();return
    if not(a.run or a.prepare):ap.error('Explicit --run or --prepare required')
    prepare()
    if a.run:
        for arm in ('audit','suppressed'):b.launch(arm+'/capture',config(),runtime=OUT/arm/'runtime')
        analyze()

if __name__=='__main__':main()
