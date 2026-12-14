"""Private, untimed reservoir trace. Production source/runtime are never patched."""
import difflib
import shutil
from pathlib import Path
import numpy as np
from compare_discrete_nominal import IGNORE,read,write,rgb,sha
from investigate_discrete_nominal_firefly import PARENT,OUT,config,launch

REUSE='shaders/ReSTIRPathTracing/LFReuse.cs.slang'
HELPER=r'''
// Investigation-only dense trace: [round][local target][8 records][40 float32].
// Focus is x=[512,544), y=[432,444), RGB. Existing opt-in diagnostic storage.
bool traceFocus(uint id)
{
    uint2 p = gLF.pixel(id);
    return p.x >= 512u && p.x < 544u && p.y >= 432u && p.y < 444u;
}
uint traceBase(uint id, uint slot)
{
    uint2 p = gLF.pixel(id);
    uint local = ((p.y - 432u) * 32u + p.x - 512u) * 3u + gLF.channel(id);
    return ((gRound * 1152u + local) * 8u + slot) * 40u;
}
void traceValue(uint id, uint slot, uint field, float value)
{
    if (traceFocus(id)) gNeighborDiagnostic[traceBase(id, slot) + field] = asuint(value);
}
void traceReservoir(uint id, uint slot, uint sourceID, PathReservoir r)
{
    if (!traceFocus(id)) return;
    uint b = traceBase(id, slot);
    gNeighborDiagnostic[b + 0] = asuint(float(sourceID));
    gNeighborDiagnostic[b + 1] = asuint(r.weight);
    gNeighborDiagnostic[b + 2] = asuint(r.M);
    gNeighborDiagnostic[b + 3] = asuint(r.integrand.x);
    gNeighborDiagnostic[b + 4] = asuint(r.integrand.y);
    gNeighborDiagnostic[b + 5] = asuint(r.integrand.z);
    gNeighborDiagnostic[b + 6] = asuint(r.reconnectionJacobian);
    gNeighborDiagnostic[b + 7] = asuint(r.lightPdf);
    gNeighborDiagnostic[b + 8] = asuint(r.reconnectionIncidentRadiance.x);
    gNeighborDiagnostic[b + 9] = asuint(r.reconnectionIncidentRadiance.y);
    gNeighborDiagnostic[b + 10] = asuint(r.reconnectionIncidentRadiance.z);
    gNeighborDiagnostic[b + 11] = asuint(r.reconnectionWi.x);
    gNeighborDiagnostic[b + 12] = asuint(r.reconnectionWi.y);
    gNeighborDiagnostic[b + 13] = asuint(r.reconnectionWi.z);
    gNeighborDiagnostic[b + 14] = asuint(float(r.initRandomSeed & 65535u));
    gNeighborDiagnostic[b + 15] = asuint(float(r.initRandomSeed >> 16u));
    gNeighborDiagnostic[b + 16] = asuint(float(r.rcNextVertexBounceSeed & 65535u));
    gNeighborDiagnostic[b + 17] = asuint(float(r.rcNextVertexBounceSeed >> 16u));
    gNeighborDiagnostic[b + 18] = asuint(float(r.pathFlags.pathLength()));
    gNeighborDiagnostic[b + 19] = asuint(float(r.pathFlags.rcVertexLength()));
    gNeighborDiagnostic[b + 20] = asuint(r.pathFlags.isVeryDirectLight() ? 1.f : 0.f);
}
'''

def replace(s,a,b):
    assert s.count(a)==1,a
    return s.replace(a,b)

def instrument(s):
    s=replace(s,'uint reusePhysicalTarget(uint storageID)',HELPER+'\nuint reusePhysicalTarget(uint storageID)')
    # Dedicate the opt-in selection output to the dense trace, with no competing stores.
    s=replace(s,'gNeighborDiagnostic[(gRound * gNeighborDiagnosticCount + sample) * kLFCandidateSlots + i] = source;',
                '{ } // Private trace writes this diagnostic buffer in gatherReuse().')
    s=replace(s,'    PathReservoir central = gCentral[id];','''    PathReservoir central = gCentral[id];
    traceReservoir(id, 0u, id, central);
    if (traceFocus(id))
    {
        float4 guide = gNeighbors.epiPrimaryGuide[id];
        traceValue(id, 0u, 21u, guide.x); traceValue(id, 0u, 22u, guide.y);
        traceValue(id, 0u, 23u, guide.z); traceValue(id, 0u, 24u, guide.w);
        for (uint slot = 1u; slot <= 6u; ++slot) traceValue(id, slot, 0u, -1.f);
    }''')
    s=replace(s,'    if (count == 0) { gOutput[id] = central; return; }',
                '    if (count == 0) { traceReservoir(id, 7u, id, central); gOutput[id] = central; return; }')
    s=replace(s,'        shifted.weight = source.weight;','''        shifted.weight = source.weight;
        if (traceFocus(id))
        {
            uint t = slot + 1u;
            traceReservoir(id, t, candidate.x, source);
            traceValue(id, t, 21u, shifted.integrand.x); traceValue(id, t, 22u, shifted.integrand.y);
            traceValue(id, t, 23u, shifted.integrand.z); traceValue(id, t, 24u, J);
            traceValue(id, t, 25u, sourceHat); traceValue(id, t, 26u, destinationHat);
            traceValue(id, t, 27u, mis); traceValue(id, t, 28u, correction);
            traceValue(id, t, 29u, reverseHat); traceValue(id, t, 30u, centralMIS);
            traceValue(id, t, 31u, lfTarget(shifted.integrand, channel) * J * source.weight * (correction * mis));
            traceValue(id, t, 32u, centralHat); traceValue(id, t, 33u, float(count));
            traceValue(id, t, 34u, shifted.reconnectionJacobian);
            traceValue(id, t, 38u, gFreshSources ? 1.f : 0.f);
        }''')
    s=replace(s,'    gOutput[id] = result;','''    traceReservoir(id, 7u, id, result);
    traceValue(id, 7u, 21u, centralMIS);
    traceValue(id, 7u, 22u, lfTarget(central.integrand, channel) * central.weight * centralMIS);
    traceValue(id, 7u, 23u, float(count));
    gOutput[id] = result;''')
    return s

def prepare():
    runtime=OUT/'runtime'
    if not runtime.exists():
        shutil.copytree(PARENT/'runtime',runtime,ignore=IGNORE)
        original=(runtime/REUSE).read_text()
        (OUT/'LFReuse.original.slang').write_bytes((runtime/REUSE).read_bytes())
        changed=instrument(original)
        (OUT/'LFReuse.trace.slang').write_text(changed)
        (OUT/'trace-only.patch').write_text(''.join(difflib.unified_diff(original.splitlines(True),changed.splitlines(True),fromfile=REUSE,tofile='private-trace/'+REUSE)))
    shutil.copy2(OUT/'LFReuse.trace.slang',runtime/REUSE)
    worker=(PARENT/'render_discrete_nominal_comparison.py').read_text()
    worker=replace(worker,"        rows.append(row)\n        save('samples.json', rows)",
                   "        row['trace'] = renderer.writeLightFieldNeighborSelections(str(out / f'trace-{i:02d}.u32'))\n        rows.append(row)\n        save('samples.json', rows)")
    (OUT/'trace-worker.py').write_text(worker)
    write(OUT/'trace-layout.json',dict(shape=[3,1152,8,40],origin=[512,432],size=[32,12],
        layout='float32 reinterpreted from diagnostic uint32 output; local target=((y-432)*32+x-512)*3+c',
        records='0 central and guide; 1..6 selected source and shift/MIS; 7 final reservoir and central weight',
        fields={'0':'sourceID','1':'reservoir weight','2':'M','3:6':'integrand RGB','6':'reconnectionJacobian','7':'lightPdf',
                '8:11':'reconnectionIncidentRadiance','11:14':'reconnectionWi','14:18':'seed low/high halves',
                '18':'path length','19':'rc vertex length','20':'primary emission flag','21:24':'shifted integrand (source record); guide stripe,row,view (central record)',
                '24':'shift J or guide shear','25':'sourceHat','26':'destinationHat/count','27':'pair MIS','28':'correction',
                '29':'reverseHat','30':'centralMIS cumulative','31':'candidate weight contribution','32':'centralHat/count',
                '33':'neighbor count','34':'shifted reconnectionJacobian','38':'fresh-source flag'}))
    return runtime

def run():
    runtime=prepare()
    checks={}
    try:
        for mode,label in [('DiscreteNominal','discrete'),('Continuous','continuous')]:
            cfg=config(interlacedViewMode=mode,neighborDiagnosticSamples=65536)
            folder=launch('trace/'+label,cfg,runtime,OUT/'trace-worker.py')
            row=read(folder/'samples.json')[0]
            actual=rgb(folder/row['image'])
            expected=rgb(PARENT/'quality'/(label+'-point')/'sample-02.PathTracer.color.0.exr')
            checks[label]=bool(np.array_equal(actual.view('u4'),expected.view('u4')))
            assert checks[label], 'Instrumentation altered '+label
            assert (folder/'trace-00.u32').stat().st_size>=3*1152*8*40*4
            print('BITWISE_TRACE_REPLAY',label,flush=True)
    finally:
        shutil.copy2(OUT/'LFReuse.original.slang',runtime/REUSE)
    write(OUT/'trace-replay.json',checks)
    print('TRACE_COMPLETE',checks,flush=True)

if __name__=='__main__': run()
