"""Give timing-adjusted repeats fresh seeds, then publish the final scoring.

A pilot-selected frame count can miss the timing tolerance. If a whole-run
retry used a frame count derived from that run's timing, score a fresh seed
block at the adjusted count so none of its samples supplied the count estimate.
All earlier captures and selection records remain available for audit.
"""
from pathlib import Path
import numpy as np
from single_view_equal_time import read,write
from single_view_accumulated import OUT,worker,score,progress


def main():
    ledger_path=OUT/'fresh-retry-audit.json'
    if ledger_path.exists():
        ledger=read(ledger_path)
        assert ledger['complete']
        selected=read(OUT/'quality-selection.json')
        for change in ledger['changes']:
            selected[change['arm']][change['trial']]=change['replacementFolder']
        write(OUT/'quality-selection.json',selected)
        rescore()
        return
    selected=read(OUT/'quality-selection.json')
    write(OUT/'quality-selection-before-fresh-retry.json',selected)
    write(OUT/'results-before-fresh-retry.json',read(OUT/'results.json'))
    changes=[]
    for name,folders in selected.items():
        for index,rel in enumerate(folders):
            original=OUT/rel
            cfg=read(original/'settings.json')
            if 'frameCount' not in cfg:
                continue
            original_seed=cfg['seedStart']
            previous=read(original/'result.json')
            cfg['frameCount']=previous['frames']
            # Distinct from the scored prefix and all other trial/reference blocks.
            cfg['seedStart']=original_seed+100000
            folder=worker(f'quality/fresh-timing-repeats/{name}-trial{index}',cfg)
            r=read(folder/'result.json')
            assert abs(r['renderMs']/5000-1)<=.05, 'Fresh timing repeat outside tolerance; retain and review'
            selected[name][index]=str(folder.relative_to(OUT))
            changes.append(dict(arm=name,trial=index,previousFolder=rel,
                replacementFolder=selected[name][index],previousSeedStart=original_seed,
                newSeedStart=cfg['seedStart'],frames=r['frames'],renderMs=r['renderMs'],
                reason='Adjusted count came from a separate seed block; no final-image seeds used for calibration'))
            write(OUT/'fresh-retry-audit-pending.json',dict(changes=changes,complete=False))
    write(OUT/'quality-selection.json',selected)
    rescore()
    write(ledger_path,dict(complete=True,changes=changes,
        note='Trials still have independent seed blocks. A replaced arm no longer shares the PT trial prefix; paired-by-trial intervals include that variation.'))
    progress('Final accumulated results scored, including fresh-seed timing repeats')


def rescore():
    spp=read(OUT/'results.json')['reference']['totalSPP']
    folder=OUT/f'reference/{spp}'
    result=score(spp,*[np.load(folder/(name+'.npy')) for name in ('reference','half0','half1')])
    write(OUT/'results.json',result)


if __name__=='__main__':
    main()
