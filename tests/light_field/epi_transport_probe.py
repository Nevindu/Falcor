"""Private, untimed LFReuse instrumentation; never patch the production runtime.

Rich mode repurposes the existing uint neighbor diagnostic allocation to export
112 words per sampled *target*, at a fixed target-ID stride of 4883 (257*19).
Configure neighborDiagnosticSamples=65_300 at 4092x4092, six slots, one round.
Falcor allocates ceil(N/257)*6 words, exceeding ceil(N/4883)*112. This stays
within the host's 65,536 requested-sample cap. The ordinary dump's
sampleCount/stride describe allocation capacity, NOT this custom record layout.

Every rich record contains a 16-word target header and six 16-word donor records.
All floating-point words are raw IEEE float32 bits. The shader records existing
values after transport, before merge; it does not advance RNG or alter arithmetic
used by the renderer. Always verify captured HDR against the uninstrumented arm.

The result enables a CPU reconstruction of the pre-resampling conditional mean:
  (central.rgb*central.weight*centralMIS +
   sum(shifted.rgb*J*source.weight*correction*MIS)) / 7.
This is an analysis of the existing estimator, not an alternative estimator.
Keep primary emission separate when comparing this expression with image data.
"""
from pathlib import Path
import argparse
import json


STRIDE = 257 * 19
MAGIC = 0x45504950
HEADER_WORDS = 16
SLOT_WORDS = 16
SLOTS = 6
RECORD_WORDS = HEADER_WORDS + SLOT_WORDS * SLOTS
NATIVE_REQUESTED_SAMPLES = 65_300

HEADER = [
    ('magic', 'u4'), ('targetID', 'u4'), ('centralWeight', 'f4'), ('centralM', 'f4'),
    ('centralR', 'f4'), ('centralG', 'f4'), ('centralB', 'f4'), ('centralSeed', 'u4'),
    ('centralFlags', 'u4'), ('centralMIS', 'f4'), ('resultWeight', 'f4'),
    ('resultR', 'f4'), ('resultG', 'f4'), ('resultB', 'f4'), ('resultM', 'f4'), ('reserved', 'u4'),
]
DONOR = [
    ('sourceID', 'u4'), ('sourceSeed', 'u4'), ('sourceFlags', 'u4'), ('sourceWeight', 'f4'),
    ('sourceR', 'f4'), ('sourceG', 'f4'), ('sourceB', 'f4'), ('jacobian', 'f4'),
    ('shiftedR', 'f4'), ('shiftedG', 'f4'), ('shiftedB', 'f4'), ('reverseHat', 'f4'),
    ('forwardMIS', 'f4'), ('correction', 'f4'), ('reconnectionJacobian', 'f4'), ('sourceM', 'f4'),
]

SCALAR_METRICS = {
    'jacobian': 'J',
    'source_target': 'sourceHat',
    'destination_target': 'lfTarget(shifted.integrand, channel) * J',
    'reverse_target': 'reverseHat',
    'forward_mis': 'mis',
    'reverse_compensation': 'correction * lfPairReverseCompensation(lfTarget(central.integrand, channel), reverseHat, count)',
    'effective_weight': 'lfTarget(shifted.integrand, channel) * J * source.weight * correction * mis',
    'source_weight': 'source.weight',
    'source_seed': 'asfloat(source.initRandomSeed)',
    'source_id': 'asfloat(candidate.x)',
}


def _once(source, old, new):
    assert source.count(old) == 1, (old, source.count(old))
    return source.replace(old, new)


def instrument(source, mode='rich', stride=STRIDE):
    """Return a privately instrumented LFReuse.cs.slang string.

    Rich mode uses constant stride; scalar modes use Falcor's exported stride,
    one raw float32 word per donor slot (invalid donors are quiet NaNs).
    Only one round, six-slot Quilt/Direct reuse is supported by this audit.
    """
    assert mode == 'rich' or mode in SCALAR_METRICS
    assert stride > 0
    source = _once(source,
        'gNeighborDiagnostic[(gRound * gNeighborDiagnosticCount + sample) * kLFCandidateSlots + i] = source;',
        '; // PRIVATE EPI PROBE: gatherReuse owns the diagnostic buffer.')
    # No per-batch select write may overlap a rich record from an earlier batch.
    # This helper bounds the entire record against the actual allocated capacity.
    if mode == 'rich':
        helper = f'''
#if LF_CAPTURE_NEIGHBORS
bool epiProbeRecordBase(uint id, out uint base)
{{
    base = 0u;
    if (id % {stride}u != 0u) return false;
    uint sample = id / {stride}u;
    uint roundWords = gNeighborDiagnosticCount * kLFCandidateSlots;
    if ((sample + 1u) * {RECORD_WORDS}u > roundWords) return false;
    base = gRound * roundWords + sample * {RECORD_WORDS}u;
    return true;
}}
#endif

'''
        source = _once(source, 'uint reusePhysicalTarget(uint storageID)', helper + 'uint reusePhysicalTarget(uint storageID)')
        begin = f'''
#if LF_CAPTURE_NEIGHBORS
    uint epiProbeBase = 0u;
    bool epiProbeCapture = epiProbeRecordBase(id, epiProbeBase);
    if (epiProbeCapture)
    {{
        for (uint word = 0u; word < {RECORD_WORDS}u; ++word) gNeighborDiagnostic[epiProbeBase + word] = 0u;
        gNeighborDiagnostic[epiProbeBase] = {MAGIC}u;
        gNeighborDiagnostic[epiProbeBase + 1u] = id;
        gNeighborDiagnostic[epiProbeBase + 2u] = asuint(central.weight);
        gNeighborDiagnostic[epiProbeBase + 3u] = asuint(central.M);
        gNeighborDiagnostic[epiProbeBase + 4u] = asuint(central.integrand.r);
        gNeighborDiagnostic[epiProbeBase + 5u] = asuint(central.integrand.g);
        gNeighborDiagnostic[epiProbeBase + 6u] = asuint(central.integrand.b);
        gNeighborDiagnostic[epiProbeBase + 7u] = central.initRandomSeed;
        gNeighborDiagnostic[epiProbeBase + 8u] = central.pathFlags.flags;
        for (uint slot = 0u; slot < 6u; ++slot)
            gNeighborDiagnostic[epiProbeBase + 16u + 16u * slot] = kLFInvalid;
    }}
#endif
'''
        slot = '''
#if LF_CAPTURE_NEIGHBORS
        if (epiProbeCapture)
        {
            uint p = epiProbeBase + 16u + 16u * slot;
            gNeighborDiagnostic[p] = candidate.x;
            gNeighborDiagnostic[p + 1u] = source.initRandomSeed;
            gNeighborDiagnostic[p + 2u] = source.pathFlags.flags;
            gNeighborDiagnostic[p + 3u] = asuint(source.weight);
            gNeighborDiagnostic[p + 4u] = asuint(source.integrand.r);
            gNeighborDiagnostic[p + 5u] = asuint(source.integrand.g);
            gNeighborDiagnostic[p + 6u] = asuint(source.integrand.b);
            gNeighborDiagnostic[p + 7u] = asuint(J);
            gNeighborDiagnostic[p + 8u] = asuint(shifted.integrand.r);
            gNeighborDiagnostic[p + 9u] = asuint(shifted.integrand.g);
            gNeighborDiagnostic[p + 10u] = asuint(shifted.integrand.b);
            gNeighborDiagnostic[p + 11u] = asuint(reverseHat);
            gNeighborDiagnostic[p + 12u] = asuint(mis);
            gNeighborDiagnostic[p + 13u] = asuint(correction);
            gNeighborDiagnostic[p + 14u] = asuint(shifted.reconnectionJacobian);
            gNeighborDiagnostic[p + 15u] = asuint(source.M);
        }
#endif
'''
        end = '''
#if LF_CAPTURE_NEIGHBORS
    if (epiProbeCapture)
    {
        gNeighborDiagnostic[epiProbeBase + 9u] = asuint(centralMIS);
        gNeighborDiagnostic[epiProbeBase + 10u] = asuint(result.weight);
        gNeighborDiagnostic[epiProbeBase + 11u] = asuint(result.integrand.r);
        gNeighborDiagnostic[epiProbeBase + 12u] = asuint(result.integrand.g);
        gNeighborDiagnostic[epiProbeBase + 13u] = asuint(result.integrand.b);
        gNeighborDiagnostic[epiProbeBase + 14u] = asuint(result.M);
    }
#endif
'''
    else:
        begin = '''
#if LF_CAPTURE_NEIGHBORS
    bool epiProbeCapture = id % gNeighborDiagnosticStride == 0u && id / gNeighborDiagnosticStride < gNeighborDiagnosticCount;
    uint epiProbeBase = (gRound * gNeighborDiagnosticCount + id / gNeighborDiagnosticStride) * kLFCandidateSlots;
    if (epiProbeCapture)
        for (uint probeSlot = 0u; probeSlot < kLFCandidateSlots; ++probeSlot)
            gNeighborDiagnostic[epiProbeBase + probeSlot] = 0x7fc00000u;
#endif
'''
        slot = f'''
#if LF_CAPTURE_NEIGHBORS
        if (epiProbeCapture) gNeighborDiagnostic[epiProbeBase + slot] = asuint({SCALAR_METRICS[mode]});
#endif
'''
        end = ''
    source = _once(source, '    PathReservoir central = gCentral[id];', '    PathReservoir central = gCentral[id];\n' + begin)
    source = _once(source, '        shifted.weight = source.weight;', slot + '        shifted.weight = source.weight;')
    source = _once(source, '    gOutput[id] = result;', end + '    gOutput[id] = result;')
    return source


def metadata(target_count=4092*4092, stride=STRIDE):
    return dict(mode='rich', targetCount=target_count, targetStride=stride,
                sampledTargets=(target_count+stride-1)//stride, wordsPerTarget=RECORD_WORDS,
                header=HEADER, donor=DONOR, donors=SLOTS, magic=MAGIC,
                nativeRequestedSamples=NATIVE_REQUESTED_SAMPLES,
                layout='uint32 LE [round capacity][sample target][16 header words, 6 x 16 donor words]; interpret float fields as raw f32 bits',
                unusedCapacity='Ignore capacity after sampledTargets*wordsPerTarget in each round',
                required='Quilt, six slots, Direct, one round; capture and statistics outside timing; verify HDR parity')


def read_rich(path, target_count=4092*4092, stride=STRIDE):
    """Read one round. Returns dictionaries of typed arrays and checks record IDs."""
    import numpy as np
    count=(target_count+stride-1)//stride
    data=np.fromfile(path,dtype='<u4',count=count*RECORD_WORDS).reshape(count,RECORD_WORDS)
    assert np.all(data[:,0] == MAGIC), 'Missing record or insufficient diagnostic allocation'
    assert np.array_equal(data[:,1],np.arange(count,dtype='u4')*stride)
    def field(a, index, kind):
        v=a[...,index].copy()
        return v.view('<f4') if kind=='f4' else v
    header={name:field(data,i,kind) for i,(name,kind) in enumerate(HEADER)}
    slots=data[:,HEADER_WORDS:].reshape(count,SLOTS,SLOT_WORDS)
    donors={name:field(slots,i,kind) for i,(name,kind) in enumerate(DONOR)}
    return header,donors


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--mode',choices=['rich']+list(SCALAR_METRICS),default='rich')
    args=p.parse_args()
    assert args.source.resolve()!=args.output.resolve(), 'Always write a separate private shader'
    assert not args.output.exists(), 'Preserve existing shader/artifacts'
    args.output.write_text(instrument(args.source.read_text(),args.mode),encoding='utf-8')
    args.output.with_suffix(args.output.suffix+'.probe.json').write_text(json.dumps(metadata(),indent=2),encoding='utf-8')
