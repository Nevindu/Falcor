"""Endpoint-consistent glossy UV-grid gate probe and five-arm SSA experiment.

All renderer assets and captures are private to a catalog-allocated D: run.
Historical runs and production shaders are read-only inputs.
"""
import argparse, copy, json, os, shutil, sys
from pathlib import Path
import numpy as np
import benchmark_textured_cornell_ssa8 as p
import benchmark_uv_glossy_cornell_ssa8 as uv
import trace_uv_glossy_replay_identity as tr
from benchmark_quilt_pure_epi import runtime_hashes
from single_view_equal_time import read, write, sha, rgb, IGNORE

SOURCE=Path('D:/Falcor9-Benchmarks/cornell-uv-glossy-ssa8-matched-pt/20261109T180552028621Z')
ENDPOINT=Path('D:/Falcor9-Benchmarks/cornell-uv-glossy-ssa-diagnosis/20261109T185747297202Z/endpoint')
SEEDS=[510000011+104729*i for i in range(16)]
IDS=np.array([1978635,2367477,5188287,5336784,10688868,13575976,16317996,16332823],dtype='u4')

class Experiment(p.Experiment):
    def __init__(self,root,name='gate',trees=1,rough=.20,foot=.020):
        self.root=root;self.name=name;self.trees=trees;self.rough=rough;self.foot=foot
        self.out=root/name;self.out.mkdir(parents=True,exist_ok=True);p.OUT=self.out
        if not (root/'manifest.json').exists():
            assert root.drive.upper()=='D:' and shutil.disk_usage(root).free>20*2**30
            expected=read(ENDPOINT/'manifest.json')['runtimeHashes']
            assert runtime_hashes(ENDPOINT/'runtime')==expected
            shutil.copytree(ENDPOINT/'runtime',root/'runtime',ignore=IGNORE)
            shutil.copytree(SOURCE/'scenes',root/'scenes')
            shutil.copy2(SOURCE/'calibration.json',root/'calibration.json')
            shutil.copy2(__file__,root/'controller.py')
            write(root/'manifest.json',dict(runtimeHashes=runtime_hashes(root/'runtime'),parent=str(ENDPOINT),
                controllerSHA256=sha(Path(__file__)),workerSHA256=sha(SOURCE/'worker.py'),
                sourceReference=str(SOURCE/'reference-level.json'),protocolSHA256=sha(Path(p.__file__))))
        self.manifest=read(root/'manifest.json')
        self.runtime=root/'runtime';p.b.DEPLOY=self.runtime
        for name in ['analysis','scratch']:(self.out/name).mkdir(exist_ok=True)
        if not (self.out/'worker.py').exists():shutil.copy2(SOURCE/'worker.py',self.out/'worker.py')
        if not (self.out/'reference-level.json').exists():
            prior=root/'shared-reference-level.json'
            shutil.copy2(prior if prior.exists() else SOURCE/'reference-level.json',self.out/'reference-level.json')
        os.environ.update(TEMP=str(self.out/'scratch'),TMP=str(self.out/'scratch'),PYTHONDONTWRITEBYTECODE='1')
        self.expected=self.manifest['runtimeHashes']
        self.check_runtime()
        write(self.out/'plan.json',dict(name=self.name,trees=trees,roughnessGate=rough,footprintGate=foot,
            materialRoughness=.20,footprintRelativeSigma=.20,schedule='SSA',neighbors=6,angularOtherViews=8,
            spatialRadius=10,decoupled=True,temporal=False,seeds=SEEDS,primaryEmission='Excluded; full quilt denominator',
            metrics='RGB and Rec709 MSE and relMSE; relMSE=mean(((I-R)/(R+.01*mean(R)))^2)',
            timing='3 rotated processes,24 warmup,16 fenced frames,2s preconditioning; pre/post drift <=5%; independently matched integer PT and upper bracket',
            sourceRuntime=str(ENDPOINT),reference=str(SOURCE/'reference-level.json'),tolerancesUnchanged=True))
    def check_runtime(self):
        assert runtime_hashes(self.runtime)==self.expected
        assert sha(self.out/'worker.py')==self.manifest['workerSHA256']
    def progress(self,msg):
        print(self.name+': '+msg,flush=True);write(self.root/'progress.json',dict(arm=self.name,message=msg))
    def cfg(self,arm,phase,n=1,seeds=None,small=False,decoupled=True):
        c=super().cfg(arm,phase,n,seeds,small,decoupled)
        c.update(scene=str(self.root/'scenes/cornell_uv_glossy.pyscene'),materialKind='glossy')
        c['options']['lightFieldOptions']['calibrationProfile']=str(self.root/'calibration.json')
        if arm=='SSA':
            c['options']['samplesPerPixel']=self.trees
            c['options']['reSTIRPathTracingOptions']['shiftMappingSettings']=dict(
                specularRoughnessThreshold=self.rough,nearFieldDistanceThreshold=self.foot,
                specularRoughnessSigma=0.,nearFieldDistanceSigma=.20)
        return c
    def launch(self,label,c):
        assert shutil.disk_usage(self.root).free>4*2**30
        # PT is independent of the reuse gates/initial-tree count. Reuse only
        # captures whose complete saved request matches, never timing samples.
        if c['phase']=='quality' and c['method']=='pt' and self.name!='baseline':
            for sibling in self.root.iterdir():
                candidate=sibling/label
                if sibling!=self.out and (candidate/'completion.json').exists() and (candidate/'settings.json').exists():
                    if read(candidate/'settings.json')==c:
                        self.check_runtime()
                        write(self.out/'reused-inputs'/Path(label).with_suffix('.json'),dict(source=str(candidate),
                            settingsSHA256=sha(candidate/'settings.json'),samplesSHA256=sha(candidate/'samples.json'),
                            reason='Identical PT request and shared immutable runtime; timing is always measured again'))
                        return candidate
        return super().launch(label,c)

def gate_instrument(s):
    s='import LFGeometry;\n'+tr.instrument(s,IDS)
    needle='gNeighborDiagnostic[b+12u]=uint(path.isHit());'
    extra='''
        gNeighborDiagnostic[b+21u]=asuint(path.restirPTData.primaryRayFootprint);
        gNeighborDiagnostic[b+22u]=asuint(path.restirPTData.distanceThreshold);
        gNeighborDiagnostic[b+23u]=asuint(path.restirPTData.roughnessThreshold);
        gNeighborDiagnostic[b+30u]=path.getSampledBSDFComponent();
        gNeighborDiagnostic[b+31u]=uint(path.supportSimpleRoughnessThreshold());
        if(path.isHit()) {
            ShadingData gateSd=loadShadingData(path.hit,path.origin,path.dir,false);
            float gateD=length(gateSd.posW-path.origin);
            float gateInv=gateD*gateD/abs(dot(path.normal,gateSd.V));
            float gateFwd=1.f/(lfGeometryFactor(path.origin,gateSd.posW,gateSd.faceN)*path.pdf);
            gNeighborDiagnostic[b+24u]=asuint(gateFwd);
            gNeighborDiagnostic[b+25u]=asuint(gateInv/path.pdf);
            gNeighborDiagnostic[b+26u]=asuint(gateInv/gPathTracer.restirpt.getDiffusePseudoPdf());
            gNeighborDiagnostic[b+27u]=asuint(gateD);
            gNeighborDiagnostic[b+28u]=asuint(dot(path.normal,gateSd.V));
            gNeighborDiagnostic[b+29u]=asuint(dot(gateSd.faceN,gateSd.V));
        }
'''
    assert s.count(needle)==1
    return s.replace(needle,needle+extra)

def gate(root):
    e=Experiment(root)
    if (e.out/'completion.json').exists():return
    cfg=e.cfg('SSA','quality',seeds=[28334838])
    control=e.launch('control',cfg)
    rel=tr.REUSE;original=(e.runtime/rel).read_bytes()
    (e.out/'LFReuse-original.slang').write_bytes(original)
    try:
        (e.runtime/rel).write_text(gate_instrument(original.decode()))
        e.expected=runtime_hashes(e.runtime);write(e.out/'instrumented-hashes.json',e.expected)
        cfg=e.cfg('SSA','diagnostics',seeds=[28334838]);cfg['captureHDR']=True
        cfg['options']['lightFieldOptions'].update(neighborDiagnosticSamples=65300,measureReuseSuccess=True,validateTransport=False)
        folder=e.launch('probe-v2',cfg)
        row=read(folder/'samples.json')[0];cr=read(control/'samples.json')[0]
        assert np.array_equal(rgb(folder/row['image']),rgb(control/cr['image'])),'Probe changed image'
        capacity=row['neighbors']['sampleCount']*6
        a=np.fromfile(row['neighbors']['path'],dtype='<u4').reshape(3,capacity)[:,:len(IDS)*512].reshape(3,len(IDS),512)
        np.savez_compressed(e.out/'analysis/gate-records.npz',targets=IDS,words=a)
        results=[]
        for i,target in enumerate(IDS):
            w=a[0,i];f=w.view('<f4');steps=[]
            for step in range(8):
                k=144+32*step
                if w[k+10]==0:break
                primary=float(f[k+21]);threshold=float(f[k+22]);forward=float(f[k+24]);inverse=float(f[k+25]);lightinverse=float(f[k+26])
                steps.append(dict(vertex=int(w[k+10]),rough=bool(w[k+11]),hit=bool(w[k+12]),
                    pdf=float(f[k+9]),primaryFootprint=primary,sampledFootprintThreshold=threshold,
                    sampledRoughnessThreshold=float(f[k+23]),forwardFootprint=forward,inverseFootprint=inverse,
                    lightInverseFootprint=lightinverse,regularNormalizedFootprint=min(forward,inverse)/primary,
                    lightNormalizedFootprint=min(forward,lightinverse)/primary,
                    regularFootprintPass=min(forward,inverse)>=primary*threshold,
                    lightFootprintPass=min(forward,lightinverse)>=primary*threshold,
                    sampledComponent=int(w[k+30]),simpleRoughness=bool(w[k+31]),radiance=f[k+13:k+16].tolist()))
            results.append(dict(target=int(target),storedRGB=f[4:7].tolist(),identityRGB=f[136:139].tolist(),J=float(f[139]),steps=steps))
        write(e.out/'analysis/gates.json',results)
        assert all(np.allclose(r['storedRGB'],r['identityRGB'],rtol=2e-5,atol=2e-6) and r['J']==1 for r in results)
        write(e.out/'completion.json',dict(complete=True,fullHDRBitwise=True,identityPassed=True,targets=len(IDS),
            caveat='Targeted known outliers, not a representative frequency estimate; footprint components evaluated on the explicitly replayed path using the production formulas. Counterfactual gates are predictions, not altered-shift success rates.'))
        print(json.dumps(results,indent=2),flush=True)
    finally:
        (e.runtime/rel).write_bytes(original);e.expected=e.manifest['runtimeHashes'];e.check_runtime()
        write(e.out/'runtime-restored.json',dict(restored=True))

def report(results,t,n,gate):
    # Preserve the proven metric/CI implementation, replace inaccurate legacy labels.
    p_original_report(results,t,n,gate)
    out=p.OUT;plan=read(out/'plan.json');path=out/'analysis/report.html';s=path.read_text(encoding='utf8')
    s=s.replace('Textured diffuse Cornell','Glossy UV-grid Cornell '+plan['name'])
    s=s.replace('One tree,SSA',f"{plan['trees']} initial tree(s),SSA")
    s=s.replace('Lambertian reflectors,emission-only light','Glossy roughness0.20 reflectors,emission-only light')
    s=s.replace('href="../manifest.json"','href="../../manifest.json"')
    s=s.replace('<h2>RGB</h2>',f"<p>Hybrid roughness gate {plan['roughnessGate']}; footprint gate {plan['footprintGate']}. Endpoint-consistent private runtime. Material roughness unchanged.</p><h2>RGB</h2>")
    path.write_text(s,encoding='utf8')

p_original_report=p.report

def consolidate(root):
    rows=[]
    for name in ['baseline','trees4','rough015','footprint','both']:
        dest=root/name
        if not (dest/'completion.json').exists():continue
        summary=read(dest/'analysis/summary.json');plan=read(dest/'plan.json')
        rows.append(dict(name=name,plan=plan,**summary))
    write(root/'analysis/summary.json',dict(arms=rows,complete=len(rows)==5))
    s='<html><meta charset="utf-8"><title>Glossy UV-grid reconnection ablation</title><style>body{font:16px system-ui;max-width:1300px;margin:30px auto}td,th{padding:8px;border-bottom:1px solid #ccc;text-align:right}</style><h1>Glossy UV-grid SSA: reconnection ablation</h1><p>Endpoint-consistent runtime. Material roughness0.20 unchanged. SSA8,six neighbors,decoupled shading,temporal off.16 fresh paired seeds. Primary emission excluded. Separate integer PT match per arm.</p>'
    for key in ['RGB','Rec709']:
        s+=f'<h2>{key}</h2><table><tr><th>Configuration</th><th>Trees</th><th>Rough gate</th><th>Foot gate</th><th>ms</th><th>MSE</th><th>relRMSE</th><th>ms×MSE</th><th>PT spp</th><th>PT MSE</th><th>MSE vs PT</th></tr>'
        for a in rows:
            r,pt=a['rows'][:2];pl=a['plan']
            s+=f'<tr><td><a href="../{a["name"]}/analysis/report.html">{a["name"]}</a></td><td>{pl["trees"]}</td><td>{pl["roughnessGate"]}</td><td>{pl["footprintGate"]}</td><td>{r["ms"]:.3f}</td><td>{r["MSE"][key]:.7f}</td><td>{r["RMSE"][key+"Relative"]:.6f}</td><td>{r["timeMSE"][key]:.6f}</td><td>{pt["arm"]}</td><td>{pt["MSE"][key]:.7f}</td><td>{100*(r["MSE"][key]/pt["MSE"][key]-1):+.2f}%</td></tr>'
        s+='</table>'
    s+='<p>All rows retain their strict validation results; passing reduced-resolution checks does not establish all-estimator correctness. <a href="../gate/analysis/gate-evaluation.json">Gate measurements (outgoing-PDF evaluation)</a> · <a href="summary.json">Full metrics and uncertainty</a></p>'
    (root/'analysis/report.html').write_text(s,encoding='utf8')

def matrix(root,low):
    assert read(root/'gate/completion.json')['complete']
    p.SEEDS=SEEDS;p.validate=uv.validate;p.report=report
    (root/'analysis').mkdir(exist_ok=True)
    write(root/'matrix-plan.json',dict(seeds=SEEDS,lowerFootprint=low,arms=[['baseline',1,.20,.020],['trees4',4,.20,.020],['rough015',1,.15,.020],['footprint',1,.20,low],['both',1,.15,low]],
        diagnostics='Separate untimed gate and replay-component diagnostics; timing workers uninstrumented',confirmation='Independent confirmation for a promising arm will follow screening; screening alone is exploratory'))
    for name,trees,rough,foot in read(root/'matrix-plan.json')['arms']:
        e=Experiment(root,name,trees,rough,foot)
        if not (e.out/'completion.json').exists():p.run(e)
        shutil.copy2(e.out/'reference-level.json',root/'shared-reference-level.json')
        consolidate(root)
    write(root/'screening-completion.json',dict(complete=True,arms=5,seeds=16))

if __name__=='__main__':
    arg=argparse.ArgumentParser();arg.add_argument('--out',required=True,type=Path);arg.add_argument('--stage',choices=['gate','matrix'],required=True);arg.add_argument('--low-footprint',type=float,default=.005);a=arg.parse_args()
    if a.stage=='gate':gate(a.out.resolve())
    else:matrix(a.out.resolve(),a.low_footprint)
