"""Add EPI-8 to the frozen Falcor 9 Lambertian quilt experiment."""
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
from benchmark_quilt_lambertian_support import OUT, Experiment
from benchmark_quilt_view_ablation import SEEDS, FAILURES, summarize
from benchmark_quilt_donor_correlation import SEEDS as PROBE_SEEDS
from epi_transport_probe import read_rich
from single_view_equal_time import read, write, rgb, sha

DEST=OUT/'epi8-extension'
ARMS=['spatial_r10','epi_6','epi_8','epi_12','epi_32','epi_65']


class EPI8Experiment(Experiment):
    def cfg(self,arm,phase,spp=1,seeds=None,small=False):
        c=super().cfg('epi_6' if arm=='epi_8' else arm,phase,spp,seeds,small)
        if arm=='epi_8':
            c['arm']=arm
            # This parameter counts the target view as well as other views.
            c['options']['lightFieldOptions']['quiltViewCount']=9
        return c

    def progress(self,message):
        print(message,flush=True)
        write(DEST/'progress.json',dict(message=message,timeUTC=datetime.now(timezone.utc).isoformat()))


def main():
    DEST.mkdir(parents=True,exist_ok=True)
    e=EPI8Experiment(read(OUT/'manifest.json'))
    plan=dict(arm='epi_8',eligibleOtherViews=8,neighborsPerRound=6,selection='Uniform without replacement; EPI projection only',
        quiltViewCountIncludingTarget=9,qualitySeeds=SEEDS,probeSeeds=PROBE_SEEDS,
        timingArms=ARMS,timingRepetitions=3,reference=str(OUT/'reference.exr'),referenceSPP=4096,
        comparisons=['epi_8/spatial_r10','epi_8/epi_6','epi_8/epi_12'],
        statistics='Paired seed MSE differences, Bonferroni over three extension contrasts; post-original-study follow-up, not part of original preregistration.',
        originalManifestSHA256=sha(OUT/'manifest.json'),controllerSHA256=sha(Path(__file__)),
        renderer=str(OUT/'runtime/Mogwai.exe'),probeRenderer=str(OUT/'probe-runtime/Mogwai.exe'))
    if (DEST/'plan.json').exists():assert read(DEST/'plan.json')==plan
    else:write(DEST/'plan.json',plan)
    c=e.cfg('epi_8','validation',seeds=[713,714],small=True)
    f=e.launch('epi8-extension/validation/epi_8',c)
    for row in read(f/'samples.json'):
        assert all(row['statistics'][k]==0 for k in FAILURES)
        assert row['statistics']['reuseInverseTests']>0
    write(DEST/'validation.json',dict(strictTransportPassed=True,tolerancesUnchanged=True))
    e.launch('epi8-extension/quality/epi_8',e.cfg('epi_8','quality'))
    for rep in range(3):
        for arm in ARMS[rep:]+ARMS[:rep]:
            e.launch(f'epi8-extension/timing/{arm}/{rep}',e.cfg(arm,'timing',seeds=[]))
    timings={arm:summarize([read(DEST/f'timing/{arm}/{i}/timing.json')['samplesMs'] for i in range(3)]) for arm in ARMS}
    write(DEST/'timings.json',timings)
    e.launch('epi8-extension/neighbors/epi_8',e.cfg('epi_8','diagnostics',seeds=SEEDS[:2]))
    c=e.cfg('epi_8','diagnostics',seeds=PROBE_SEEDS);c.update(richProbe=True,captureHDR=True)
    f=e.launch('epi8-extension/probes/epi_8',c)
    rows=read(f/'samples.json');q=DEST/'quality/epi_8'
    assert np.array_equal(rgb(f/rows[0]['image']),rgb(q/read(q/'samples.json')[0]['image']))
    for i in range(len(PROBE_SEEDS)):read_rich(f/f'neighbors-{i:02d}.u32')
    write(DEST/'probe-parity.json',dict(bitwiseHDRParity=True,probeFrames=len(PROBE_SEEDS)))
    e.check_runtime()
    write(DEST/'render-completion.json',dict(complete=True,qualityFrames=8,timingProcesses=18,
        plainNeighborFrames=2,richProbeFrames=16,referenceReused=True))
    (DEST/Path(__file__).name).write_bytes(Path(__file__).read_bytes())
    e.progress('EPI-8 renders, refreshed timings and neighbor diagnostics complete')


if __name__=='__main__':main()
