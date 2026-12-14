"""Untimed private gather probes for the spatial / broad / near angular controls."""
from datetime import datetime, timezone
from pathlib import Path
import shutil
import numpy as np
import benchmark_quilt_view_ablation as b
from benchmark_quilt_pure_epi import runtime_hashes
from single_view_equal_time import read, write, sha, rgb, IGNORE
from investigate_quilt_epi_distance import OUT as EXP, PARENT
from epi_transport_probe import instrument, metadata, read_rich, NATIVE_REQUESTED_SAMPLES

OUT=EXP/'transport-probes'
SEEDS=[27182819+104729*i for i in range(16)]
ARMS=['spatial','all','near6']

def prepare():
    assert read(EXP/'render-completion.json')['complete'], 'Wait for distance renders to finish'
    if (OUT/'manifest.json').exists():
        m=read(OUT/'manifest.json');assert m['controllerSHA256']==sha(Path(__file__))
        assert m['probeGeneratorSHA256']==sha(Path(__file__).with_name('epi_transport_probe.py'))
        return m
    OUT.mkdir(parents=True,exist_ok=False)
    assert shutil.disk_usage(OUT).free>7*2**30
    runtime={};hashes={}
    for name,src in [('all',PARENT/'runtime'),('near6',EXP/'runtime-near6')]:
        dst=OUT/('runtime-'+name)
        shutil.copytree(src,dst,ignore=IGNORE)
        shader=dst/'shaders/ReSTIRPathTracing/LFReuse.cs.slang'
        shader.write_text(instrument(shader.read_text()),encoding='utf-8')
        runtime[name]=str(dst);hashes[name]=runtime_hashes(dst)
    for f in ('calibration.json','cornell_box.pyscene'):
        shutil.copy2(PARENT/f,OUT/f)
    worker=(PARENT/'worker.py').read_text()
    old="if cfg['phase'] != 'diagnostics' or cfg.get('captureHDR', False):"
    assert worker.count(old)==1
    worker=worker.replace(old,"if cfg['phase'] != 'diagnostics' or (cfg.get('captureHDR', False) and i == 0):")
    (OUT/'worker.py').write_text(worker,encoding='utf-8')
    m=dict(createdUTC=datetime.now(timezone.utc).isoformat(),controllerSHA256=sha(Path(__file__)),
        probeGeneratorSHA256=sha(Path(__file__).with_name('epi_transport_probe.py')),
        runtimes=runtime,runtimeHashes=hashes,seeds=SEEDS,arms=ARMS,record=metadata(),
        inputs={f:sha(OUT/f) for f in ('worker.py','calibration.json','cornell_box.pyscene')},
        purpose='Read-only per-donor diagnostics outside timing; production estimator and source runtime unchanged.')
    write(OUT/'manifest.json',m);shutil.copy2(Path(__file__),OUT/'controller.py')
    shutil.copy2(Path(__file__).with_name('epi_transport_probe.py'),OUT/'probe-generator.py')
    return m

class Experiment(b.Campaign):
    def __init__(self,m):self.out=OUT;self.manifest=m;self.runtime='all'
    def check_runtime(self):
        assert runtime_hashes(Path(self.manifest['runtimes'][self.runtime]))==self.manifest['runtimeHashes'][self.runtime]
        for f,h in self.manifest['inputs'].items():assert sha(OUT/f)==h
    def launch(self,label,cfg):
        self.runtime='near6' if cfg['arm']=='near6' else 'all'
        b.DEPLOY=Path(self.manifest['runtimes'][self.runtime])
        return super().launch(label,cfg)
    def cfg(self,arm):
        c=super().cfg('quilt1' if arm=='spatial' else 'quilt66','diagnostics',seeds=SEEDS)
        c['arm']=arm;c['captureHDR']=True
        c['options']['lightFieldOptions'].update(separatePrimaryEmission=True,
            quiltPureEPI=arm!='spatial',neighborDiagnosticSamples=NATIVE_REQUESTED_SAMPLES)
        c['options']['reSTIRPathTracingOptions']['temporalUpdateForDynamicScene']=False
        return c
    def run(self):
        parity=[]
        for arm in ARMS:
            folder=self.launch(arm,self.cfg(arm))
            rows=read(folder/'samples.json')
            assert len(rows)==16 and [r['seed'] for r in rows]==SEEDS
            normal=EXP/'quality/near6' if arm=='near6' else PARENT/('quality/spatial' if arm=='spatial' else 'quality/inbounds')
            normalrow=read(normal/'samples.json')[0]
            image=rgb(folder/rows[0]['image']);original=rgb(normal/normalrow['image'])
            equal=bool(np.array_equal(image,original))
            entry=dict(arm=arm,bitwiseEqual=equal,maxAbsoluteDifference=float(abs(image-original).max()))
            parity.append(entry);write(OUT/'parity.json',parity)
            assert equal,('Instrumentation changed HDR',entry)
            for i in range(16):read_rich(folder/f'neighbors-{i:02d}.u32')
        write(OUT/'completion.json',dict(complete=True,arms=ARMS,seeds=16,HDRBitwiseParity=True))
        self.progress('Transport probes complete')

if __name__=='__main__':Experiment(prepare()).run()
