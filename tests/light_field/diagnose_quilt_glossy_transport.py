"""Isolated shader ablations for the glossy quilt transport-check failures."""
import argparse, copy, json, shutil, sys
from pathlib import Path
import benchmark_quilt_glossy_ssa as bench
from benchmark_quilt_pure_epi import runtime_hashes
from single_view_equal_time import read, write, sha

OUT = bench.ROOT / 'build/lf-quilt-glossy/20261029-r020-transport-diagnosis'
RUNTIME = OUT / 'runtime'
SHIFT = Path('shaders/ReSTIRPathTracing/Shift.slang')

def prepare():
    OUT.mkdir(exist_ok=True)
    if not RUNTIME.exists():
        shutil.copytree(bench.RUNTIME, RUNTIME, ignore=shutil.ignore_patterns('.shadercache', '*.log', '*.pdb'))
    for n in ['worker.py', 'cornell_box.pyscene', 'calibration.json', 'native-device-camera.json']:
        if not (OUT/n).exists(): shutil.copy2(bench.OUT/n, OUT/n)
    assert (RUNTIME/SHIFT).exists()

def shader(variant):
    for n in ['ReSTIRPT.slang','LFInitial.cs.slang']:
        rel=Path('shaders/ReSTIRPathTracing')/n
        shutil.copy2(bench.RUNTIME/rel,RUNTIME/rel)
    text = (bench.RUNTIME/SHIFT).read_text(encoding='utf-8')
    if variant != 'baseline':
        needle = '    shiftedDisp = rcVertexSd.posW - dstPrimarySd.posW;\n'
        assert text.count(needle) == 1
        patch = '''#if USE_LIGHT_FIELD
    // Diagnostic ablation: match the unoffset emitter-sampling direction.
    if (rcVertexHitExists && isRcVertexEmissive && isLightPathNEE && srcReservoir.pathFlags.lightType() == (uint)LightType::Emissive)
    {
        TriangleHit triangle = rcVertexHit.getTriangleHit();
        uint lightIndex = gScene.lightCollection.getTriangleIndex(triangle.instanceID, triangle.primitiveIndex);
        EmissiveTriangle light = gScene.lightCollection.getTriangle(lightIndex, isPrevFrame);
        shiftedDisp = light.getPosition(triangle.getBarycentricWeights()) - dstUnoffsetPosition;
    }
#endif
'''
        if variant in ['nee-match-sampler','nee-match-visibility','visibility-bypass-control','rejection-stage-probe','threshold-value-probe']:
            text = 'import Utils.Geometry.GeometryHelpers;\n'+text
            patch = patch.replace('light.getPosition(triangle.getBarycentricWeights()) - dstUnoffsetPosition',
                'computeRayOrigin(light.getPosition(triangle.getBarycentricWeights()), light.normal) - dstPrimarySd.posW')
        text = text.replace(needle, needle+patch)
        if variant in ['nee-match-visibility','visibility-bypass-control','rejection-stage-probe','threshold-value-probe']:
            needle = '    float3 shadowDestination = rcVertexHitExists ? rcVertexSd.posW : rcVertexWi;\n'
            text=text.replace(needle,needle+'''#if USE_LIGHT_FIELD
    if (rcVertexHitExists && isRcVertexEmissive && isLightPathNEE && srcReservoir.pathFlags.lightType() == (uint)LightType::Emissive)
    {
        TriangleHit triangle = rcVertexHit.getTriangleHit();
        uint lightIndex = gScene.lightCollection.getTriangleIndex(triangle.instanceID, triangle.primitiveIndex);
        EmissiveTriangle light = gScene.lightCollection.getTriangle(lightIndex, isPrevFrame);
        shadowDestination = computeRayOrigin(light.getPosition(triangle.getBarycentricWeights()), light.normal);
    }
#endif
''')
        if variant == 'visibility-bypass-control':
            needle='    bool isVisible = evalSegmentVisibility(isPrevFrame, dstPrimarySd.posW, shadowDestination, !rcVertexHitExists, restirpt.settings.additionalShadowRayOffset);'
            assert text.count(needle)==1
            text=text.replace(needle,'    bool isVisible = true; // DIAGNOSTIC ONLY: isolate visibility rejection; never use for quality.')
        if variant in ['rejection-stage-probe','threshold-value-probe']:
            needle='    if (isIntegrandInvalid(dstIntegrand) || isJacobianInvalid(Jacobian))\n    {\n'
            assert text.count(needle)==1
            text=text.replace(needle,needle+'''        srcReservoir.reconnectionWi = float3(3.f, dstPDF1BSDF, lightPDF1);
        srcReservoir.reconnectionIncidentRadiance = dstF1;
''')
            needle='    if (isJacobianInvalid(Jacobian) || isIntegrandInvalid(dstIntegrand))\n    {\n'
            assert text.count(needle)==1
            text=text.replace(needle,needle+'''        // Instrument only failed proposals; encode rejection evidence in unused returned payload.
        srcReservoir.reconnectionWi = float3(4.f, rayFootprint / (primaryRayFootprint * distanceThreshold),
            inverseGeometryTerm / (isRcVertexEmissive && !isLightPathNEE ? restirpt.getDiffusePseudoPdf() : dstPDF2BSDF) / (primaryRayFootprint * distanceThreshold));
        srcReservoir.reconnectionIncidentRadiance = float3(float(violateRoughnessCondition),
            rcFootprintFactor / dstPDF1BSDF / (primaryRayFootprint * distanceThreshold), dstPDF2BSDF);
''')
        if variant == 'threshold-value-probe':
            needle='        srcReservoir.reconnectionJacobian = dstJacobian;\n        Jacobian = 0.f;'
            text=text.replace(needle,'        srcReservoir.reconnectionJacobian = primaryRayFootprint * distanceThreshold;\n        Jacobian = 0.f;')
            p=RUNTIME/'shaders/ReSTIRPathTracing/ReSTIRPT.slang';t=p.read_text(encoding='utf-8')
            marker='        path.restirPTData.pathRcInfo.rcNextVertexBounceSeed = canConnect ? getCurrentSeed(path.sg) : path.restirPTData.pathRcInfo.rcNextVertexBounceSeed;'
            assert t.count(marker)==1
            t=t.replace(marker,'''#if USE_LIGHT_FIELD
        if (canConnect && (path.lfSample.targetID == 1161468u || path.lfSample.targetID == 7893154u))
        {
            uint debugSlot = path.lfSample.targetID == 1161468u ? 240u : 241u;
            float threshold = path.restirPTData.primaryRayFootprint * path.restirPTData.distanceThreshold;
            lfDiagnostics[debugSlot] = float4(ps.inverseGeometryFactor / path.pdf / threshold, path.pdf, ps.inverseGeometryFactor, threshold);
        }
#endif
'''+marker);p.write_text(t,encoding='utf-8')
            p=RUNTIME/'shaders/ReSTIRPathTracing/LFInitial.cs.slang';t=p.read_text(encoding='utf-8')
            marker='            gReSTIR.lfDiagnostics[d + 6] = float4(source.reconnectionWi, float(source.initRandomSeed));'
            assert t.count(marker)==1
            t=t.replace(marker,'            gReSTIR.lfDiagnostics[d + 6] = gReSTIR.lfDiagnostics[anchor == 1161468u ? 240u : 241u];')
            p.write_text(t,encoding='utf-8')
    (RUNTIME/SHIFT).write_text(text, encoding='utf-8')

class Experiment(bench.Experiment):
    def __init__(self): self.out=OUT; self.expected=runtime_hashes(RUNTIME)
    def check_runtime(self): assert runtime_hashes(RUNTIME)==self.expected
    def launch(self,label,cfg):
        bench.base.DEPLOY=RUNTIME
        return bench.base.Campaign.launch(self,label,cfg)
    def progress(self,msg): print(msg,flush=True)

def run(variant, full=False, extended=False, full_validation=False):
    assert variant not in ['visibility-bypass-control','rejection-stage-probe','threshold-value-probe'] or not full, 'Diagnostic-only control must never be a quality render'
    prepare();shader(variant);e=Experiment()
    full=full or full_validation
    seeds=list(range(715,725)) if extended else bench.SEEDS[:3] if full and not full_validation else bench.SEEDS[:1] if full else [713,714]
    cfg=e.cfg('SSA','quality' if full and not full_validation else 'validation',seeds=seeds,small=not full)
    cfg['scene']=str(OUT/'cornell_box.pyscene')
    cfg['options']['lightFieldOptions']['calibrationProfile']=str(OUT/'calibration.json')
    label=variant+('/full-validation' if full_validation else '/full' if full else '/extended' if extended else '/small')
    write(OUT/(variant+'-runtime.json'),dict(hashes=e.expected,shiftSHA256=sha(RUNTIME/SHIFT)))
    folder=e.launch(label,cfg)
    rows=read(folder/'samples.json')
    keys=['identityTests','identityFailures','repeatedIdentityFailures','reuseInverseTests','reuseInverseFailures','reuseIdentityFailures']
    summary=[dict(seed=r['seed'],**{k:r.get('statistics',{}).get(k) for k in keys}) for r in rows]
    write(folder/'transport-summary.json',summary)
    print(json.dumps(summary,indent=2),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('variant',choices=['baseline','nee-unoffset','nee-match-sampler','nee-match-visibility','visibility-bypass-control','rejection-stage-probe','threshold-value-probe']);p.add_argument('--full',action='store_true')
    p.add_argument('--extended',action='store_true');p.add_argument('--full-validation',action='store_true')
    a=p.parse_args();run(a.variant,a.full,a.extended,a.full_validation)
