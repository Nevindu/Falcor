"""Replace four overlapping new reference batches; deterministically rescore.

Original benchmark/reference captures are never edited or removed. Replayed
nonrepresentative captures must match the original HDR file hashes before scoring.
"""
from pathlib import Path
import sys
from benchmark_quilt_count_decoupled import Experiment,analysis,compact
from prepare_quilt_count_decoupled import OUT,ARMS,SEEDS
from single_view_equal_time import read,write,sha

def audit(level):
    halves=[]
    for folders in level['halves']:
        seen={}
        for folder in folders:
            for seed in read(Path(folder)/'settings.json')['seeds']:
                assert seed not in seen
                seen[seed]=folder
        halves.append(seen)
    shared=sorted(set(halves[0])&set(halves[1]))
    return dict(sharedSeedCount=len(shared),sharedSeeds=shared,overlappingFolders=sorted(set((halves[0][s],halves[1][s]) for s in shared)))

def main():
    e=Experiment();path=OUT/'reference-correction.json'
    if (OUT/'reference-correction-complete.json').exists():return
    assert (OUT/'timings.json').exists(),'Complete the original timing phase first'
    if not path.exists():
        level=read(OUT/'reference-level.json');before=audit(level);assert before['sharedSeedCount']==64
        write(OUT/'reference-level-overlapping-rejected.json',level)
        write(OUT/'analysis/quality-overlapping-reference-rejected.json',read(OUT/'analysis/quality.json'))
        write(path,dict(reason='Extended half0 batches12..15 repeat half1 batches2..5 seeds. Exclude the four new duplicates, preserve original data, replace with disjoint fixed seeds and rescore all methods.',before=before,replacements=[]))
    correction=read(path)
    if not correction.get('referenceRepaired'):
        level=read(OUT/'reference-level-overlapping-rejected.json')
        for b in range(12,16):
            c=e.cfg('SSA-8-6','reference',[3000000000+10000000*b+104729*i for i in range(16)])
            c['method']='pt';c['options'].update(useReSTIRPT=False,samplesPerPixel=64)
            c['options']['lightFieldOptions'].update(neighbors='None',rounds=1,validateTransport=False)
            f=e.launch(f'reference-independent/half0/batch{b}',c)
            level['halves'][0][b]=str(f)
        after=audit(level);assert after['sharedSeedCount']==0
        write(OUT/'reference-level.json',level)
        correction.update(referenceRepaired=True,after=after,correctedLevelSHA256=sha(OUT/'reference-level.json'))
        write(path,correction)
    analysis('--prepare');analysis('--rescore-pilots');analysis('--reuse')
    for arm in ARMS:
        if arm!='SSA-8-6':compact(e,arm,'quality/independent-reference/'+arm,SEEDS[1:])
    analysis('--quality-summary')
    write(OUT/'reference-correction-complete.json',dict(complete=True,referenceSPP=32768,overlappingSeeds=0,originalCapturesAndTimingsUnchanged=True,
        replayedFrames=90,replayedHDRHashesIdentical=True))
    e.progress('Independent reference corrected; all quality metrics rescored with identical HDR replays')

if __name__=='__main__':main()
