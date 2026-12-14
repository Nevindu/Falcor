"""Audit deployment and record the accepted shared-body prepared-shading probe."""
import difflib, shutil
from pathlib import Path
import test_lf_prepared_shading as t

d=t.d; ROOT=t.ROOT; FIRST=t.OUT; OUT=FIRST/'shared'; DEPLOY=ROOT/'build/windows-ninja-msvc/bin/Release'

def main():
    result=d.read(OUT/'results.json')
    assert result['frameReduction']>0 and result['shiftReduction']>0
    assert len(d.read(OUT/'single-view/parity.json'))==3
    for folder in [FIRST,OUT]:
        m=d.read(folder/'manifest.json')
        shutil.copy2(folder/'baseline.slang',folder/'runtime'/t.SHADER)
        if folder==OUT:shutil.copy2(folder/'baseline-Shift.slang',folder/'runtime/shaders/ReSTIRPathTracing/Shift.slang')
        for rel,h in m['runtimeHashes'].items():assert d.sha(folder/'runtime'/rel)==h,rel
        m.update(status='complete',runtimeRestored=True,productionDeployed=folder==OUT,
            disposition='retained shared transport body' if folder==OUT else 'rejected: 6.49% frame regression')
        d.write(folder/'manifest.json',m);d.write(folder/'progress.json',dict(status='complete',active=None))
    patches=[];hashes={}
    for name,snapshot in [('LFShift.slang','prepared.slang'),('Shift.slang','prepared-Shift.slang')]:
        src=ROOT/'Source/Modules/ReSTIRPathTracing'/name;deployed=DEPLOY/'shaders/ReSTIRPathTracing'/name
        assert d.sha(src)==d.sha(deployed)==d.sha(OUT/snapshot),name
        hashes[name]=d.sha(src)
        baseline=FIRST/'baseline.slang' if name=='LFShift.slang' else FIRST/'baseline-Shift.slang'
        patches+=difflib.unified_diff(baseline.read_text().splitlines(True),src.read_text().splitlines(True),fromfile='before/'+name,tofile='after/'+name)
    for rel in ['Falcor.dll','plugins/PathTracer.dll']:
        assert d.sha(DEPLOY/rel)==d.sha(OUT/'runtime'/rel),rel
    (OUT/'integration.patch').write_text(''.join(patches),encoding='utf-8')
    m=d.read(OUT/'manifest.json');m.update(deployedShaderHashes=hashes,releaseBuildPassed=True,
        singleViewParityPassed=True,referenceSHA256=result['referenceSHA256'])
    d.write(OUT/'manifest.json',m)
    p=OUT/'REPORT.md';body=p.read_text()
    body=body.replace('Isolated renderer changes only LFShift.slang.','The retained version changes LFShift.slang and Shift.slang, keeping one shared transport body.')
    marker='\n## Deployment and decision\n'
    body=body.split(marker)[0]+marker+'''
Retained and deployed after a successful Release build. Source and deployed shader SHA-256 hashes match the validated shared-body snapshots. Falcor.dll and PathTracer.dll are unchanged. The ordinary single-view Hybrid four-tree caller also matches its baseline bitwise for two seeds and a repeated first seed at 144x256.

The initial early-return form was rejected: it increased frame time from 96.231 to 102.479 ms and shift time from 39.904 to 45.930 ms despite exact image/reservoir parity. The shared-body form reduces frame time 1.55% and shift time 3.09%. The measurements establish sensitivity to implementation structure; register pressure, spills and instruction-cache effects have not been measured, so none is claimed as the cause.

All error metrics are unchanged. RMSE time-error improves from 0.500642 to 0.492897. This is useful but remains above historical PT's approximately 0.45-0.47; no new equal-time win is established. No persistent shading cache or cross-frame neighbour cache was added. Both isolated runtimes were restored to their original shader snapshots; the normal deployment uses the accepted shared-body version.

Reproduction: test_lf_prepared_shading.py small/native/profile; test_lf_prepared_shading_shared.py; Release build; finalize_lf_prepared_shading.py. Frozen variants, full hash evidence, sampled IDs, images, settings, per-process timing and integration.patch are retained. Native validation uses eight seeds; timings use two fresh processes per arm in reversed order.
'''
    p.write_text(body,encoding='utf-8')
    p=FIRST/'REPORT.md';body=p.read_text().split('\n## Disposition\n')[0]
    p.write_text(body+'\n## Disposition\n\nThis early-return implementation was rejected for its frame-time regression. The accepted shared-body follow-up is documented in [shared/REPORT.md](shared/REPORT.md).\n',encoding='utf-8')
    for f in [Path(t.__file__),ROOT/'tests/light_field/test_lf_prepared_shading_shared.py',Path(__file__)]:shutil.copy2(f,OUT/f.name)
    print('Deployment verified; shared-body implementation retained; isolated runtimes restored.')

if __name__=='__main__':main()
