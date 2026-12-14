"""Exact36-word histogram, uniform wave-reduction address; RGB unchanged."""
import argparse,shutil,os,copy
from pathlib import Path
import numpy as np
import benchmark_quilt_view_ablation as b
from benchmark_quilt_pure_epi import runtime_hashes
from single_view_equal_time import read,write,sha,rgb,IGNORE
from diagnose_textured_ssa_categories import RUNS,SEEDS,REUSE,once
from capture_textured_ssa_components import Experiment as Base

class Counters(Base):
    def __init__(self,base):
        self.out=base/'wave-counters';o=self.out;o.mkdir(exist_ok=True);parent=RUNS['glossy']
        if not(o/'manifest.json').exists():
            shutil.copytree(parent/'runtime',o/'runtime',ignore=IGNORE);p=o/'runtime'/REUSE;s=p.read_text()
            s=once(s,'gNeighborDiagnostic[(gRound * gNeighborDiagnosticCount + sample) * LF_REUSE_SLOTS + i] = source;','; // PRIVATE: the diagnostic allocation holds a36-word exact histogram.')
            s=once(s,'    bool centralActive = gCentral[id].weight > 0.f;','''    bool centralActive = gCentral[id].weight > 0.f;
    if (gRound == 0u && id == 0u) for (uint word = 0u; word < 36u; ++word) gNeighborDiagnostic[word] = 0u;''')
            helper='''void categoryCount(uint address, uint value)
{ uint total = WaveActiveSum(value); if (WaveIsFirstLane() && total > 0u) { uint unused; InterlockedAdd(gNeighborDiagnostic[address], total, unused); } }
'''
            s=once(s,'uint reusePhysicalTarget(uint storageID)',helper+'uint reusePhysicalTarget(uint storageID)')
            mark='    validateReuseShift(source, shifted, reusePhysicalTarget(sourceID), reusePhysicalTarget(destinationID), J);'
            s=once(s,mark,mark+'''
    uint kind = source.pathFlags.rcVertexLength() == 255 ? 2u : (source.pathFlags.rcVertexLength() == source.pathFlags.pathLength() + 1 ? 1u : 0u);
    bool ok = J > 0.f && any(shifted.integrand > 0.f);
    [unroll] for (uint cat = 0u; cat < 3u; ++cat)
    {
        // Every call has a wave-uniform address. Reverse/kind only affect predicates.
        uint base = gRound * 12u + cat * 4u;
        categoryCount(base, uint(kind == cat && !reverse));
        categoryCount(base + 1u, uint(kind == cat && !reverse && ok));
        categoryCount(base + 2u, uint(kind == cat && reverse));
        categoryCount(base + 3u, uint(kind == cat && reverse && ok));
    }''');p.write_text(s)
            shutil.copy2(parent/'worker.py',o/'worker.py');(o/'scratch').mkdir()
            write(o/'manifest.json',dict(runtimeHashes=runtime_hashes(o/'runtime'),workerSHA256=sha(o/'worker.py'),controllerSHA256=sha(Path(__file__)),layout='First36 uint32 words [round][category][forwardAttempt,forwardPositive,reverseAttempt,reversePositive]. All remaining allocation ignored. Initialized by target0 first selection dispatch. Uniform-address wave sums. Replaces invalid earlier dynamically addressed wave counters; do not use those earlier counters.',categoryNames=['regular','light','full replay']))
            shutil.copy2(__file__,o/'capture.py')
        self.manifest=read(o/'manifest.json');b.DEPLOY=o/'runtime';os.environ.update(TEMP=str(o/'scratch'),TMP=str(o/'scratch'),PYTHONDONTWRITEBYTECODE='1')
    def cfg(self,scene):
        c=super().cfg(scene);c.update(phase='diagnostics',captureHDR=True);c['options']['lightFieldOptions']['neighborDiagnosticSamples']=65300;return c
def main(base):
    e=Counters(base);allcounts={}
    for scene,run in RUNS.items():
        f=e.launch(scene,e.cfg(scene));rows=read(f/'samples.json');counts=[]
        old=read(run/'analysis/full-scores.json')['arms']['SSA']['perSeed'][0]
        assert np.array_equal(rgb(f/rows[0]['image']),rgb(old['source']['path']))
        for row in rows:
            a=np.fromfile(row['neighbors']['path'],dtype='<u4',count=36).reshape(3,3,4).astype('u8');s=row['statistics']
            assert np.array_equal(a.sum((0,1)),[s[k] for k in ['reuseForwardShifts','reuseForwardPositive','reuseReverseShifts','reuseReversePositive']]),('Exact histogram partition',scene,row['seed'])
            counts.append(a.transpose(1,0,2).tolist())
        allcounts[scene]=counts;write(base/'analysis/exact-wave-counts.json',allcounts)
    write(e.out/'completion.json',dict(complete=True,all32CounterPartitionsPassed=True,firstSeedHDRBitwiseBothScenes=True))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);main(p.parse_args().out.resolve())
