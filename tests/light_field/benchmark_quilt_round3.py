"""Three-round extension of the frozen Falcor 9 Lambertian quilt experiment."""
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
from benchmark_quilt_epi8_extension import EPI8Experiment
from benchmark_quilt_lambertian_support import OUT
from benchmark_quilt_view_ablation import SEEDS, FAILURES, summarize
from benchmark_quilt_donor_correlation import SEEDS as PROBE_SEEDS
from epi_transport_probe import STRIDE, MAGIC, HEADER, DONOR, HEADER_WORDS, SLOT_WORDS, RECORD_WORDS
from single_view_equal_time import read, write, rgb, sha
import benchmark_quilt_view_ablation as base_campaign
from benchmark_quilt_pure_epi import runtime_hashes

DEST=OUT/'round3'
ARMS=['spatial_r10','epi_8','epi_12','epi_32','epi_65']
ROUNDS=3


def read_rounds(path,meta):
    """Decode each rich round using the allocation stride, including padding."""
    assert meta['rounds']==ROUNDS and meta['slots']==6
    capacity=meta['sampleCount']*meta['slots']
    count=(meta['targetCount']+STRIDE-1)//STRIDE
    assert count*RECORD_WORDS<=capacity
    raw=np.fromfile(path,dtype='<u4')
    assert raw.size==capacity*ROUNDS
    result=[]
    for r in range(ROUNDS):
        data=raw[r*capacity:r*capacity+count*RECORD_WORDS].reshape(count,RECORD_WORDS)
        assert np.all(data[:,0]==MAGIC),(r,'Missing rich record')
        assert np.array_equal(data[:,1],np.arange(count,dtype='u4')*STRIDE)
        def field(a,i,kind):
            v=a[...,i].copy()
            return v.view('<f4') if kind=='f4' else v
        h={n:field(data,i,k) for i,(n,k) in enumerate(HEADER)}
        slots=data[:,HEADER_WORDS:].reshape(count,6,SLOT_WORDS)
        d={n:field(slots,i,k) for i,(n,k) in enumerate(DONOR)}
        if r:
            previous=result[-1][0]
            for a,b in [('centralWeight','resultWeight'),('centralM','resultM'),
                        ('centralR','resultR'),('centralG','resultG'),('centralB','resultB')]:
                assert np.array_equal(h[a],previous[b]),(r,a,'Round bank continuity')
        result.append((h,d))
    return result


class Round3Experiment(EPI8Experiment):
    def check_runtime(self):
        m=read(DEST/'private-build.json')
        assert runtime_hashes(DEST/self.runtime)==m['runtimeHashes'][self.runtime]
        for name,digest in self.manifest['inputs'].items():assert sha(OUT/name)==digest
    def launch(self,label,cfg):
        self.runtime='probe-runtime' if cfg.get('richProbe') else 'runtime'
        base_campaign.DEPLOY=DEST/self.runtime
        return base_campaign.Campaign.launch(self,label,cfg)
    def cfg(self,*args,**kwargs):
        c=super().cfg(*args,**kwargs)
        c['options']['lightFieldOptions']['rounds']=ROUNDS
        assert not c['options']['reSTIRPathTracingOptions']['useTemporalResampling']
        assert c['options']['lightFieldOptions']['separatePrimaryEmission']
        return c
    def progress(self,message):
        print(message,flush=True)
        write(DEST/'progress.json',dict(message=message,timeUTC=datetime.now(timezone.utc).isoformat()))


def check_stats(rows,native=False):
    for row in rows:
        if 'statistics' not in row:continue  # Quality captures intentionally disable diagnostics.
        s=row['statistics']
        assert s['reuseCandidateSlots']==6 and s['temporalDomains']==0
        assert s['temporalDispatchesThisFrame']==0
        if native:assert s['reuseDispatchesThisFrame']==3*288
        if 'neighbors' in row:assert row['neighbors']['rounds']==ROUNDS


def main():
    DEST.mkdir(parents=True,exist_ok=True)
    plan=dict(arms=ARMS,rounds=ROUNDS,neighborsPerRound=6,temporalReuse=False,
        spatialRadius=10,eligibleOtherViewSupport=[8,12,32,65],
        qualitySeeds=SEEDS,probeSeeds=PROBE_SEEDS,timingRepetitions=3,
        primaryEmissionSeparated=True,scene='Fully Lambertian Cornell; emission-only light',
        reference=str(OUT/'reference.exr'),referenceSPP=4096,
        primaryErrorComparison='Four paired-seed arm-versus-spatial contrasts; Bonferroni t(7).',
        neighborCorrelation='Per target/slot seed-centered six-neighbor covariance; 16 seeds; capture all three rounds. Primary comparison round 3 after shift and before MIS; four contrasts. Earlier rounds and other stages are diagnostic.',
        outputCorrelation='Exact prior geometric pair sets; per-pixel seed-centered luminance and RGB covariance; 8 seeds; angular and within-view lags. Primary angular-1 and spatial-1/same-plane; eight arm-versus-spatial contrasts.',
        timing='3 separate processes per arm, rotating order; 2 s preconditioning, 24 warmup, 16 measured frames; median of process medians; no capture/profiling during timing.',
        originalManifestSHA256=sha(OUT/'manifest.json'),controllerSHA256=sha(Path(__file__)),
        privateBuildSHA256=sha(DEST/'private-build.json'),
        renderer=str(DEST/'runtime/Mogwai.exe'),probeRenderer=str(DEST/'probe-runtime/Mogwai.exe'))
    if (DEST/'plan.json').exists():
        previous=read(DEST/'plan.json')
        assert {k:v for k,v in previous.items() if k!='controllerSHA256'}=={k:v for k,v in plan.items() if k!='controllerSHA256'}
        if previous['controllerSHA256']!=plan['controllerSHA256']:
            write(DEST/'controller-revision.json',dict(originalSHA256=previous['controllerSHA256'],currentSHA256=plan['controllerSHA256'],
                reason='Quality captures disable statistics; validate counters on diagnostic captures. Experimental configuration and initial plan unchanged.'))
    else:write(DEST/'plan.json',plan)
    e=Round3Experiment(read(OUT/'manifest.json'))
    parity=[]
    for arm in ARMS:
        c=e.cfg(arm,'quality',seeds=SEEDS[:1]);c['options']['lightFieldOptions']['rounds']=1
        f=e.launch('round3/build-parity/'+arm,c)
        old=OUT/('epi8-extension/quality/epi_8' if arm=='epi_8' else 'quality/'+arm)
        assert np.array_equal(rgb(f/read(f/'samples.json')[0]['image']),rgb(old/read(old/'samples.json')[0]['image'])),arm
        parity.append(dict(arm=arm,oneRoundBitwiseHDRParity=True))
        write(DEST/'build-parity.json',parity)
    validation=[]
    for arm in ARMS:
        f=e.launch('round3/validation/'+arm,e.cfg(arm,'validation',seeds=[713,714],small=True))
        rows=read(f/'samples.json');check_stats(rows)
        for row in rows:
            assert all(row['statistics'][k]==0 for k in FAILURES),(arm,row['statistics'])
            assert row['statistics']['reuseInverseTests']>0
        validation.append(dict(arm=arm,strictTransportPassed=True,tolerancesUnchanged=True))
    write(DEST/'validation.json',validation)
    for arm in ARMS:
        f=e.launch('round3/quality/'+arm,e.cfg(arm,'quality'))
        check_stats(read(f/'samples.json'),True)
    for rep in range(3):
        for arm in ARMS[rep:]+ARMS[:rep]:
            e.launch(f'round3/timing/{arm}/{rep}',e.cfg(arm,'timing',seeds=[]))
    write(DEST/'timings.json',{a:summarize([read(DEST/f'timing/{a}/{i}/timing.json')['samplesMs'] for i in range(3)]) for a in ARMS})
    parity=[]
    for arm in ARMS:
        f=e.launch('round3/neighbors/'+arm,e.cfg(arm,'diagnostics',seeds=SEEDS[:2]))
        check_stats(read(f/'samples.json'),True)
        c=e.cfg(arm,'diagnostics',seeds=PROBE_SEEDS);c.update(richProbe=True,captureHDR=True)
        f=e.launch('round3/probes/'+arm,c);rows=read(f/'samples.json');check_stats(rows,True)
        q=DEST/'quality'/arm
        assert np.array_equal(rgb(f/rows[0]['image']),rgb(q/read(q/'samples.json')[0]['image'])),arm
        for i,row in enumerate(rows):read_rounds(f/f'neighbors-{i:02d}.u32',row['neighbors'])
        parity.append(dict(arm=arm,bitwiseHDRParity=True,roundBankContinuityPassed=True,probeFrames=len(rows)))
        write(DEST/'probe-parity.json',parity)
    e.check_runtime()
    write(DEST/'render-completion.json',dict(complete=True,qualityFrames=40,timingProcesses=15,
        plainNeighborFrames=10,richProbeFrames=80,referenceReused=True))
    (DEST/Path(__file__).name).write_bytes(Path(__file__).read_bytes())
    e.progress('Three-round renders and diagnostics complete')


if __name__=='__main__':main()
