"""Final-round category counts using only counters exported by the frozen host."""
import argparse,shutil,os,copy
from pathlib import Path
import numpy as np
from capture_textured_ssa_components import Experiment as Base,COUNTER_FIELDS
from diagnose_textured_ssa_categories import RUNS,SEEDS,REUSE,once
from benchmark_quilt_pure_epi import runtime_hashes
from single_view_equal_time import read,write,sha,rgb,IGNORE
import benchmark_quilt_view_ablation as b
FIELDS=COUNTER_FIELDS[:9]+['reuseInverseTests','reuseIdentityFailures','rejectedDeltaConnectionTests']
class Counts(Base):
    def __init__(self,base):
        self.out=base/'final-counts';o=self.out;o.mkdir(exist_ok=True);parent=base/'full/category0'
        if not(o/'manifest.json').exists():
            shutil.copytree(parent/'runtime',o/'runtime',ignore=IGNORE);p=o/'runtime'/REUSE;s=p.read_text()
            s=once(s,'48u, 96u, 100u, 104u','48u, 52u, 60u, 64u')
            s=once(s,'bool probeMember = probeCategory(source) == 0u;','bool probeMember = gRound == 2u;')
            s=s.replace('counterAddress[gRound * 4u','counterAddress[probeCategory(source) * 4u')
            s=once(s,'float4(probeSum / float(count + 1), 1.f)','float4(colorSum / float(count + 1), 1.f)');p.write_text(s)
            worker=(parent/'worker.py').read_text();worker=once(worker,"if cfg['phase'] != 'diagnostics' or (cfg.get('captureHDR', False) and i == 0):","if i == 0:")
            (o/'worker.py').write_text(worker);(o/'scratch').mkdir()
            write(o/'manifest.json',dict(runtimeHashes=runtime_hashes(o/'runtime'),workerSHA256=sha(o/'worker.py'),controllerSHA256=sha(Path(__file__)),counterFields=FIELDS,meaning='[category][forwardAttempt,forwardPositive,reverseAttempt,reversePositive] final round only. Repurposed keys, NOT validation outcomes. Necessary because frozen host does not export counters24-26 used in previous diagnostic pass.',originalColorOutput=True))
            shutil.copy2(__file__,o/'capture.py')
        self.manifest=read(o/'manifest.json');b.DEPLOY=o/'runtime';os.environ.update(TEMP=str(o/'scratch'),TMP=str(o/'scratch'),PYTHONDONTWRITEBYTECODE='1')
def main(base):
    e=Counts(base)
    for scene,run in RUNS.items():
        f=e.launch(scene,e.cfg(scene));s=read(f/'samples.json');old=read(run/'analysis/full-scores.json')['arms']['SSA']['perSeed'][0]
        assert np.array_equal(rgb(f/s[0]['image']),rgb(old['source']['path'])),'Counter-only full HDR parity'
    write(base/'final-counts/completion.json',dict(complete=True,firstSeedBitwiseParityBothScenes=True))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);main(p.parse_args().out.resolve())
