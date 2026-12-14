"""Extend only the saved rich probes for the frozen Lambertian benchmark."""
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
from benchmark_quilt_lambertian_support import OUT, ARMS, Experiment
from epi_transport_probe import read_rich, RECORD_WORDS, STRIDE
from single_view_equal_time import read, write, sha

DEST = OUT/'analysis/donor-correlation'
SEEDS = [27182819+104729*i for i in range(16)]


class ProbeExperiment(Experiment):
    def progress(self, message):
        print(message, flush=True)
        write(DEST/'progress.json', dict(message=message, timeUTC=datetime.now(timezone.utc).isoformat()))


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    plan = dict(seeds=SEEDS, existingSeeds=SEEDS[:2], newSeeds=SEEDS[2:],
        replaySeed=SEEDS[0], arms=ARMS, targetStride=STRIDE,
        note='Existing two rich-probe seeds are reused; add fourteen per arm plus replay of first seed for bitwise parity. No HDR, PT reference or timing rerun.',
        sourceSHA256=sha(Path(__file__)))
    if (DEST/'probe-plan.json').exists():
        assert read(DEST/'probe-plan.json') == plan
    else:
        write(DEST/'probe-plan.json', plan)
    e = ProbeExperiment(read(OUT/'manifest.json')); records={}; parity=[]
    count=(4092*4092+STRIDE-1)//STRIDE
    for arm in ARMS:
        cfg=e.cfg(arm, 'diagnostics', seeds=[SEEDS[0]]+SEEDS[2:])
        cfg.update(richProbe=True, captureHDR=False)
        folder=e.launch('analysis/donor-correlation/probes/'+arm, cfg)
        previous=OUT/'probes'/arm
        oldrows=read(previous/'samples.json'); rows=read(folder/'samples.json')
        assert [r['seed'] for r in oldrows] == SEEDS[:2]
        assert [r['seed'] for r in rows] == [SEEDS[0]]+SEEDS[2:]
        a=np.fromfile(previous/'neighbors-00.u32', '<u4', count=count*RECORD_WORDS)
        b=np.fromfile(folder/'neighbors-00.u32', '<u4', count=count*RECORD_WORDS)
        assert np.array_equal(a,b), f'Frozen probe replay changed: {arm}'
        parity.append(dict(arm=arm, bitwiseProbeReplay=True, words=int(len(a))))
        paths=[previous/f'neighbors-{i:02d}.u32' for i in range(2)]+[folder/f'neighbors-{i:02d}.u32' for i in range(1,len(rows))]
        records[arm]=[]
        for seed,path in zip(SEEDS,paths):
            read_rich(path)
            records[arm].append(dict(seed=seed,path=str(path),sha256=sha(path)))
        write(DEST/'probe-inputs.json',dict(arms=records,parity=parity))
        print('Probe replay verified '+arm, flush=True)
    write(DEST/'probe-completion.json',dict(complete=True,totalSeeds=16,existingProbeFramesUsed=10,
        newProbeFrames=75,parity=parity,noNewHDR=True))
    (DEST/Path(__file__).name).write_bytes(Path(__file__).read_bytes())


if __name__=='__main__': main()
