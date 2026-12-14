"""Glossy counterpart of diffuse combined-SA 3+3, using identical frozen samplers."""
import argparse,shutil
from pathlib import Path
import benchmark_quilt_combined_sa as m
import benchmark_quilt_glossy_short_schedules as g
import diagnose_quilt_combined_sa_winners as d
from single_view_equal_time import read,write,sha,IGNORE
from benchmark_quilt_pure_epi import runtime_hashes
SOURCE=m.OUT
OUT=m.ROOT/'build/lf-quilt-glossy/20261031-r020-combined-sa-3plus3';A=OUT/'analysis';RT=OUT/'runtime'
OriginalExperiment=m.Experiment

def prepare():
 if (OUT/'manifest.json').exists():return read(OUT/'manifest.json')
 assert shutil.disk_usage(m.ROOT).free>8*2**30
 OUT.mkdir(parents=True);A.mkdir()
 original=read(SOURCE/'manifest.json');assert runtime_hashes(SOURCE/'runtime')==original['runtimeHashes']
 diagnostic=read(SOURCE/'diagnostic-runtime-manifest.json');assert runtime_hashes(SOURCE/'diagnostic-runtime')==diagnostic['runtimeHashes']
 for folder in ['runtime','diagnostic-runtime']:
  shutil.copytree(SOURCE/folder,OUT/folder,ignore=IGNORE)
  for name in ['StandardMaterial.slang','StandardMaterialInstance.slang']:
   shutil.copy2(g.RUNTIME/'shaders/Rendering/Materials'/name,OUT/folder/'shaders/Rendering/Materials'/name)
 for n in ['worker.py','cornell_box.pyscene','calibration.json','reference-level.json','native-device-camera.json']:shutil.copy2(g.PRIOR/n,OUT/n)
 for n in ['pairs.npz','pairs.json']:shutil.copy2(SOURCE/'analysis'/n,A/n)
 shutil.copy2(SOURCE/'diagnostic-layout.json',OUT/'diagnostic-layout.json')
 plan=read(SOURCE/'plan.json');plan.update(scene='Glossy Cornell roughness0.20, metallic0, IOR1.5; emission-only light',referenceSPP=16384,note='Exact diffuse combined-SA sampler/runtime with only two glossy material shaders restored. Known glossy transport failures retained; provisional implementation comparison.')
 write(OUT/'plan.json',plan)
 write(OUT/'diagnostic-runtime-manifest.json',dict(runtimeHashes=runtime_hashes(OUT/'diagnostic-runtime'),note='Frozen corrected diffuse diagnostic hook; glossy material shaders. No RNG additions.'))
 manifest=dict(runtimeHashes=runtime_hashes(RT),inputs={n:sha(OUT/n) for n in ['worker.py','cornell_box.pyscene','calibration.json','reference-level.json','plan.json']},diffuseParent=str(SOURCE))
 write(OUT/'manifest.json',manifest);return manifest
class Experiment(OriginalExperiment):
 def cfg(self,*args,**kwargs):
  c=super().cfg(*args,**kwargs);c['analyzer']=str(Path(__file__).resolve());return c

def bind():
 m.OUT=OUT;m.A=A;m.RT=RT;m.prepare=prepare;m.Experiment=Experiment;m.bind()
 g.OUT=OUT;g.A=A;m.c.core.reference=g.reference
 d.RT=OUT/'diagnostic-runtime'

def finalize():
 p=A/'report.html';h=p.read_text(encoding='utf8')
 h=h.replace('Diffuse Cornell: combined SA rounds','Glossy Cornell: combined SA rounds — provisional').replace('existing32,768spp reference','existing16,384spp reference')
 h=h.replace('reduced-resolution strict transport identity/inverse and scalar-conservation checks passed for both configurations with unchanged tolerances. Reference noise is below3% of RGB RMSE; both independent reference halves preserve the comparison. Timings vary by less than1% between processes.',
 'Known glossy identity/inverse transport checks failed; counts retained with unchanged tolerances. Coupled/decoupled scalar conservation passed. See quality.json for reference-noise fractions and timings.json for timing variation.')
 h=h.replace('diagnostic-on/off differences are measured: one round is bitwise identical; three rounds differ by RGB MSE1.04e-11 (minor shader FP effects). Quality/timing use diagnostics disabled.',
 'diagnostic-on/off image differences are measured in diagnostic-parity.json. Quality/timing use diagnostics disabled.')
 h=h.replace('</h1>','</h1><p style="background:#fff0ce;padding:16px"><b>Provisional implementation results:</b> glossy StandardMaterial surfaces, roughness0.20, metallic0, IOR1.5; emission-only light. Known strict transport failures remain, so this benchmark does not establish estimator correctness. <a href="../../20261029-r020-transport-diagnosis/analysis/report.html">Transport investigation</a>.</p>',1)
 p.write_text(h,encoding='utf8')
 q=read(A/'summary.json');q.update(status='provisional-current-implementation',scene=read(OUT/'plan.json')['scene']);write(A/'summary.json',q)
 qa=read(A/'report-qa.json');qa.update(strictValidationPassed=False,referenceSPP=16384,diagnosticBitwiseParityPassed=read(OUT/'diagnostic-parity.json')['bitwiseParityPassed'],artifactChecksPassed=True);qa.pop('passed',None);write(A/'report-qa.json',qa)
 shutil.copy2(__file__,OUT/Path(__file__).name)
 write(OUT/'completion.json',dict(complete=True,status='provisional-current-implementation',report=str(p)))

def run():
 e=Experiment();g.validate(e);m.c.core.prepare()
 for arm in m.ARMS:
  for label,seeds in [('pilot',m.SEEDS[:1]),('quality',m.SEEDS[1:])]:
   cfg=e.cfg(arm,'quality',seeds);cfg.update(compactQuality=True,analysisPython=__import__('sys').executable);e.launch(label+'/'+arm,cfg)
 if not (OUT/'timings.json').exists():
  for i in range(3):
   for arm in list(m.ARMS)[::1 if i%2==0 else -1]:e.launch(f'timing/{arm}/{i}',e.cfg(arm,'timing',[]))
  ts={arm:m.c.base.summarize([read(OUT/f'timing/{arm}/{i}/timing.json')['samplesMs'] for i in range(3)]) for arm in m.ARMS}
  assert all(v['processMedianCV']<=.05 for v in ts.values());write(OUT/'timings.json',ts)
 e.check_runtime();d.run();finalize();print('Glossy combined SA complete',flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--server',action='store_true');args=p.parse_args();bind()
 if args.server:m.c.core.server()
 else:run()
