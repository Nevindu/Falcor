"""Full-quilt final-color path-category decomposition and exact shift counters. Untimed."""
import argparse,copy,os,shutil
from pathlib import Path
import numpy as np
import benchmark_quilt_view_ablation as b
from benchmark_quilt_pure_epi import runtime_hashes
from single_view_equal_time import read,write,sha,rgb,IGNORE
from diagnose_textured_ssa_categories import RUNS,SEEDS,REUSE,once
COUNTER_FIELDS=['anchorShifts','failedAnchorShifts','identityTests','inverseTests','inverseFailures','repeatedIdentityFailures','temporalDomains','temporalForwardShifts','temporalReverseShifts','temporalForwardPositive','temporalReversePositive','temporalInverseTests']
ADDRESSES=[4,8,12,20,24,28,40,44,48,96,100,104]

def instrument(s,cat):
    s=once(s,'uint reusePhysicalTarget(uint storageID)',f'''uint probeCategory(PathReservoir r)
{{ return r.pathFlags.rcVertexLength() == 255 ? 2u : (r.pathFlags.rcVertexLength() == r.pathFlags.pathLength() + 1 ? 1u : 0u); }}
uint reusePhysicalTarget(uint storageID)''')
    marker='    validateReuseShift(source, shifted, reusePhysicalTarget(sourceID), reusePhysicalTarget(destinationID), J);'
    s=once(s,marker,marker+f'''
    // PRIVATE counters: repurpose dormant validation/temporal counters, never read by transport.
    uint counterAddress[12] = {{ {', '.join(str(i)+'u' for i in ADDRESSES)} }};
    bool probeMember = probeCategory(source) == {cat}u;
    bool probePositive = J > 0.f && any(shifted.integrand > 0.f);
    lfCountWave(gReSTIR.lfStatistics, counterAddress[gRound * 4u + (reverse ? 2u : 0u)], uint(probeMember));
    lfCountWave(gReSTIR.lfStatistics, counterAddress[gRound * 4u + (reverse ? 2u : 0u) + 1u], uint(probeMember && probePositive));''')
    s=once(s,'    float3 colorSum = 0.f;','    float3 colorSum = 0.f;\n    float3 probeSum = 0.f;')
    mark='            colorSum += lfDecoupledContribution(shifted.integrand, h, h * J * source.weight * (correction * mis));'
    s=once(s,mark,mark+f'\n            if (probeCategory(source) == {cat}u) probeSum += lfDecoupledContribution(shifted.integrand, h, h * J * source.weight * (correction * mis));')
    mark='        colorSum += lfDecoupledContribution(central.integrand, h, h * 1.f * central.weight * centralMIS);'
    s=once(s,mark,mark+f'\n        if (probeCategory(central) == {cat}u) probeSum += lfDecoupledContribution(central.integrand, h, h * 1.f * central.weight * centralMIS);')
    s=once(s,'float4(colorSum / float(count + 1), 1.f)','float4(probeSum / float(count + 1), 1.f)')
    return s

class Experiment:
    def __init__(self,base,cat):
        self.out=base/'full'/f'category{cat}';self.out.mkdir(parents=True,exist_ok=True);o=self.out;parent=RUNS['glossy'];self.cat=cat
        if not (o/'manifest.json').exists():
            expected=read(parent/'manifest.json')['runtimeHashes'];assert runtime_hashes(parent/'runtime')==expected
            shutil.copytree(parent/'runtime',o/'runtime',ignore=IGNORE);p=o/'runtime'/REUSE;p.write_text(instrument(p.read_text(),cat))
            worker=(parent/'worker.py').read_text();worker=once(worker,"if cfg['method'] == 'reuse' and cfg['phase'] in ('diagnostics', 'validation'):","if cfg['method'] == 'reuse':")
            (o/'worker.py').write_text(worker);(o/'scratch').mkdir()
            write(o/'manifest.json',dict(category=cat,sourceRuns=RUNS,parentRuntimeHashes=expected,runtimeHashes=runtime_hashes(o/'runtime'),workerSHA256=sha(o/'worker.py'),controllerSHA256=sha(Path(__file__)),counterFields=COUNTER_FIELDS,counterAddresses=ADDRESSES,counterMeaning='[round0..2][forward attempts,forward positive,reverse attempts,reverse positive]; original field names are repurposed, NOT validation or temporal counts',output='Final weighted contributions from neighbor and own paths whose stored shift category matches, divided by7; primary emission still added by original resolve and masked out offline. Reservoir selection/transport unchanged.'))
            shutil.copy2(__file__,o/'capture.py')
        self.manifest=read(o/'manifest.json');b.DEPLOY=o/'runtime';os.environ.update(TEMP=str(o/'scratch'),TMP=str(o/'scratch'),PYTHONDONTWRITEBYTECODE='1')
    def check_runtime(self):assert runtime_hashes(self.out/'runtime')==self.manifest['runtimeHashes']
    def progress(self,msg):print(msg,flush=True);write(self.out/'progress.json',dict(message=msg))
    def cfg(self,scene):
        c=copy.deepcopy(read(RUNS[scene]/'quality/SSA/settings.json'));c.update(seeds=SEEDS,phase='quality')
        c['options']['lightFieldOptions'].update(neighborDiagnosticSamples=0,measureReuseSuccess=True,validateTransport=False,profileReuseStages=False)
        return c
    def launch(self,label,c):return b.Campaign.launch(self,label,c)

def main(base):
    write(base/'full-decomposition-plan.json',dict(reason='Sparse cohort underestimated glossy MSE and reversed the whole-quilt ranking; require full-quilt contribution decomposition rather than extrapolate cohort variance.',categoryNames=['regular','light','full replay'],seeds=SEEDS,dimensions=[4092,4092],checks='Sum all3 full-quilt components per seed and compare original SSA; counters sum to original exact attempts and positives; original runtime/input hashes frozen.',timing='Untimed; diagnostic overhead ignored'))
    for cat in range(3):
        e=Experiment(base,cat)
        for scene in RUNS:e.launch(scene,e.cfg(scene))
    write(base/'full/capture-completion.json',dict(complete=True,scenes=list(RUNS),seeds=16,categories=3))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);main(p.parse_args().out.resolve())
