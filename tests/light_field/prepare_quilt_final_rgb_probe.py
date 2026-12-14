"""Prepare a private final-round conditional RGB diagnostic; never render.

The real reservoir, RNG consumption and recursive history are unchanged.
Only the displayed final RGB estimator is replaced by its conditional mean
over the original six-neighbor-plus-canonical selection, at reuse round 2.
Use only three-round Point quilts. No production or parent runtime is edited.
"""
import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import shutil

from benchmark_quilt_tssa_motion import OUT, RUNTIME
from benchmark_quilt_pure_epi import runtime_hashes
from single_view_equal_time import IGNORE, read, write, sha

INV=OUT/'analysis/red-speckle-investigation'
DEST=Path(__file__).resolve().parents[2]/'build/quilt-rgb-probe-20261029/runtime'
MANIFEST=INV/'conditional-runtime-manifest.json'
GATHER=Path('shaders/ReSTIRPathTracing/LFReuse.cs.slang')
RESOLVE=Path('shaders/RenderPasses/PathTracer/ResolveLightField.cs.slang')


def once(source, old, new):
    assert source.count(old)==1,old
    return source.replace(old,new)


def patch_gather(source):
    source=once(source,'import LFShift;', 'import LFShift;\nimport PathTracer; // PRIVATE probe: existing bound lfTargetColor UAV.')
    source=once(source,
        '    float centralMIS = 1.f, confidence = central.M;',
        '''    float centralMIS = 1.f, confidence = central.M;
    // PRIVATE RGB diagnostic. The canonical reservoir and all RNG operations
    // below remain the original ones, including the final selected path.
    bool conditionalRGBOutput = gLF.params.representation == 2u && gRound == 2u;
    float3 conditionalRGBSum = float3(0.f);''')
    source=once(source,
        '        shifted.weight = source.weight;\n#if LF_DEFER_GATHER_PAYLOAD',
        '''        shifted.weight = source.weight;
        if (conditionalRGBOutput)
        {
            float h = lfTarget(shifted.integrand, channel);
            float selectionWeight = h * J * source.weight * (correction * mis);
            // Match PathReservoir.merge's exact scalar sanitization. No
            // threshold, rejection retry, weight clamp or confidence divisor.
            selectionWeight = (isnan(selectionWeight) || isinf(selectionWeight)) ? 0.f : selectionWeight;
            if (selectionWeight > 0.f && h > 0.f)
                conditionalRGBSum += (shifted.integrand / h) * selectionWeight;
        }
#if LF_DEFER_GATHER_PAYLOAD''')
    source=once(source,
        '        confidence += source.M; // Confidence never divides the estimator.\n    }\n#if LF_DEFER_GATHER_PAYLOAD',
        '''        confidence += source.M; // Confidence never divides the estimator.
    }
    if (conditionalRGBOutput)
    {
        float h = lfTarget(central.integrand, channel);
        float selectionWeight = h * 1.f * central.weight * centralMIS;
        selectionWeight = (isnan(selectionWeight) || isinf(selectionWeight)) ? 0.f : selectionWeight;
        if (selectionWeight > 0.f && h > 0.f)
            conditionalRGBSum += (central.integrand / h) * selectionWeight;
    }
#if LF_DEFER_GATHER_PAYLOAD''')
    source=once(source,
        '    gOutput[id] = result;\n#if LF_FUSED_REUSE',
        '''    gOutput[id] = result;
    if (conditionalRGBOutput)
    {
        // RGB residual holds retained primary emission (or separate DI).
        // Fresh tracing resets this buffer and alpha=1 each frame. Alpha=2
        // marks that only the DISPLAY estimator includes the conditional sum.
        // The selected reservoir above is untouched and remains the history.
        float4 residual = gPathTracer.lfTargetColor[id];
        gPathTracer.lfTargetColor[id] = float4(residual.xyz + conditionalRGBSum / float(count + 1u), 2.f);
    }
#if LF_FUSED_REUSE''')
    return source


def patch_resolve(source):
    return once(source,'    PathReservoir r = gReservoirs[id];',
        '''    // PRIVATE diagnostic: final gather already added the conditional RGB
    // sum to the retained residual. Do not add the random selected path again.
    // Sentinel fallback preserves the ordinary output when no probe ran.
    if (gLF.params.representation == 2u && gTargetColor[id].w == 2.f)
        return gTargetColor[id].xyz;
    PathReservoir r = gReservoirs[id];''')


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--resume-copy',action='store_true',help='Complete this helper\'s unmodified partial copy after a copy failure.')
    parser.add_argument('--finish-preparation',action='store_true',help='Finish manifest after verifying this helper\'s already-patched private runtime.')
    args=parser.parse_args()
    INV.mkdir(parents=True,exist_ok=True)
    parent_before=runtime_hashes(RUNTIME)
    assert parent_before==read(OUT/'manifest.json')['runtimeHashes']
    if MANIFEST.exists():
        saved=read(MANIFEST)
        assert saved['helperSHA256']==sha(Path(__file__))
        assert runtime_hashes(DEST)==saved['runtimeHashes']
        assert saved['parentRuntimeHashes']==parent_before
        print('Existing private runtime verified:',DEST);return
    if DEST.exists():
        assert (args.resume_copy or args.finish_preparation) and not DEST.is_symlink(),'Use explicit recovery only for this helper\'s private runtime.'
        assert DEST.resolve().parent==DEST.parent.resolve()
        for rel,patch in [(GATHER,patch_gather),(RESOLVE,patch_resolve)]:
            if args.finish_preparation:assert (DEST/rel).read_text()==patch((RUNTIME/rel).read_text())
            else:assert sha(DEST/rel)==sha(RUNTIME/rel),'Partial copy was already modified'
    # This deeply nested experiment exceeds traditional MAX_PATH for some
    # bundled Python/NRD assets. Extended paths keep the copy complete.
    native=lambda p: '\\\\?\\'+str(p.resolve()) if os.name=='nt' else str(p)
    if not args.finish_preparation:
        shutil.copytree(native(RUNTIME),native(DEST),ignore=IGNORE,dirs_exist_ok=args.resume_copy)
        for rel,patch in [(GATHER,patch_gather),(RESOLVE,patch_resolve)]:
            source=(DEST/rel).read_text()
            (DEST/rel).write_text(patch(source),encoding='utf-8')
    hashes=runtime_hashes(DEST)
    changed=[key for key in hashes if hashes[key]!=parent_before.get(key)]
    assert set(changed)=={str(GATHER),str(RESOLVE)},changed
    assert runtime_hashes(RUNTIME)==parent_before,'Parent runtime changed during preparation'
    manifest=dict(createdUTC=datetime.now(timezone.utc).isoformat(),status='prepared-unvalidated',
        runtime=str(DEST),runtimeHashes=hashes,parentRuntime=str(RUNTIME),parentRuntimeHashes=parent_before,
        helperSHA256=sha(Path(__file__)),changedFiles=changed,
        requirements=dict(representation='Quilt',filter='Point',rounds=3,neighbors='QuiltEPIDisk',slots=6),
        formula='h_j = shader scalar target of mapped RGB f_j; w_j = exact existing sanitized scalar selection weight. conditionalRGB = sum_{w_j>0,h_j>0} ((f_j/h_j)*w_j)/(K+1). Include all six requested slots through K=6 and existing canonical compensation. Add retained primary emission/direct residual exactly once.',
        neighborWeight='h_j * J_j * source.weight * (correction_j * pairForwardMIS_j)',
        canonicalWeight='h_0 * 1 * central.weight * centralMIS; centralMIS retains standalone 1 and all reverse/invalid-slot compensation.',
        unchanged=['All original merge/RNG calls and their order','Selected reservoir payload, weight normalization and M','Temporal history bank and recursive selection','Sampling, transport, MIS, support and failed-neighbor handling','Production and frozen parent runtime'],
        resource='Uses existing bound gPathTracer.lfTargetColor float4 UAV; last gather adds conditional RGB and tags alpha=2. Fresh tracing resets alpha=1 each frame; Resolve bypasses selected-path add only for tagged quilt pixels. No new buffer or host changes.',
        limitations=['Private three-round diagnostic, not a general feature','Structural preservation does not prove bitwise shader/compiler parity; validate reservoir/history or scalar target parity before interpreting results','Not yet compiled or run; parent must validate binding and barriers','Does not remove initial-tree or earlier-round selection variance; no unbiasedness proof for the full upstream estimator'])
    write(MANIFEST,manifest)
    shutil.copy2(Path(__file__),INV/Path(__file__).name)
    print('Prepared private conditional-RGB runtime:',DEST)
    print('Manifest:',MANIFEST)


if __name__=='__main__':main()
