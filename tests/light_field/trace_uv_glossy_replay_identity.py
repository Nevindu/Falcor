"""Targeted identity/per-bounce replay of the current UV-grid glossy outliers.

Untimed, private shader copy; one render, full HDR parity required. No production
transport or tolerances changed. First-round own paths are explicitly classified.
"""
import argparse
import copy
import os
import shutil
from pathlib import Path
import numpy as np
import benchmark_quilt_view_ablation as b
import epi_transport_probe as probe
from benchmark_quilt_pure_epi import runtime_hashes
from single_view_equal_time import read, write, sha, rgb, IGNORE
from trace_ssa_replay_identity import instrument as previous_instrument
from diagnose_uv_glossy_replay_component import SOURCE, REUSE, RESERVE, Y, clone_runtime


def instrument(s, ids):
    s = previous_instrument(s, ids)
    old='if(central.pathFlags.rcVertexLength()==255) traceOutlier(central,id,epiProbeBase);'
    assert s.count(old)==1
    # All extra words are deterministic even for skipped own paths. Rich header
    # and neighbor records remain available in all three rounds.
    return s.replace(old, '''for(uint uvWord=136u;uvWord<512u;++uvWord) gNeighborDiagnostic[epiProbeBase+uvWord]=0u;
        if(gRound==0u && central.pathFlags.rcVertexLength()==255)
        {
            traceOutlier(central,id,epiProbeBase);
            gNeighborDiagnostic[epiProbeBase+140u]=0x54524143u;
        }''')


class Experiment:
    def __init__(self, out, summary):
        self.out=out.resolve(); assert self.out.drive.upper()=='D:'
        self.out.mkdir(parents=True,exist_ok=True);o=self.out
        self.summary=summary.resolve(); d=read(self.summary)
        assert Path(d['sourceRun']).resolve()==SOURCE.resolve()
        worst=max(d['top'],key=lambda r:r['Y']);self.seed=worst['seed']
        rr=next(r for r in d['perSeed'] if r['seed']==self.seed)
        self.top=sorted(rr['top'],key=lambda r:r['Y'],reverse=True)[:8]
        self.ids=np.sort(np.array([r['targetID'] for r in self.top],dtype='u4'))
        assert len(self.ids)==8 and len(np.unique(self.ids))==8
        parent=read(SOURCE/'manifest.json')['runtimeHashes']
        if not (o/'manifest.json').exists():
            assert shutil.disk_usage(o).free > RESERVE+.20*2**30
            assert runtime_hashes(SOURCE/'runtime')==parent
            write(o/'runtime-clone.json',clone_runtime(SOURCE/'runtime',o/'runtime',parent))
            shutil.copy2(SOURCE/'worker.py',o/'worker.py')
            assert not os.path.samefile(SOURCE/'runtime'/REUSE,o/'runtime'/REUSE)
            s=(o/'runtime'/REUSE).read_text();(o/'runtime'/REUSE).write_text(instrument(s,self.ids))
            (o/'scratch').mkdir();(o/'analysis').mkdir();shutil.copy2(__file__,o/'controller.py')
            for script in ('trace_ssa_replay_identity.py','trace_ssa_replay_outliers.py','diagnose_textured_ssa_categories.py','epi_transport_probe.py'):
                shutil.copy2(Path(__file__).with_name(script),o/script)
            write(o/'plan.json',dict(sourceRun=str(SOURCE),componentSummary=str(self.summary),seed=self.seed,top=self.top,
                targetIDs=self.ids.tolist(),purpose='Trace first-round own rc255 identity and explicit per-bounce path at eight largest replay-component pixels in maximum-Y seed',
                handling='Non-rc255 own paths explicitly skipped; full-replay neighbors can still explain their final replay component',
                parity='Full HDR bitwise against original same-seed SSA required; sample layout512uint/target/round',
                limitations='Existing transport implementation retraced, not independent renderer. A finite sample does not certify all tails. Initial-RIS NEE terms not individually traced.',
                estimatedStorageGiB=.20,storage='Immutable non-shader runtime assets hardlinked; shaders/settings/logs private; original runtime hashes checked before/after every worker; preserve4GiB plus0.17GiB estimated capture headroom',timing='Untimed; no performance conclusion'))
            write(o/'manifest.json',dict(parentRuntimeHashes=parent,runtimeHashes=runtime_hashes(o/'runtime'),
                workerSHA256=sha(o/'worker.py'),controllerSHA256=sha(Path(__file__)),summarySHA256=sha(self.summary),
                helperHashes={x.name:sha(x) for x in o.glob('*.py')}))
        self.manifest=read(o/'manifest.json');assert self.manifest['summarySHA256']==sha(self.summary)
        b.DEPLOY=o/'runtime';os.environ.update(TEMP=str(o/'scratch'),TMP=str(o/'scratch'),PYTHONDONTWRITEBYTECODE='1')

    def check_runtime(self):
        assert runtime_hashes(self.out/'runtime')==self.manifest['runtimeHashes']
        assert sha(self.out/'worker.py')==self.manifest['workerSHA256']
        assert runtime_hashes(SOURCE/'runtime')==self.manifest['parentRuntimeHashes']

    def progress(self,msg):
        print(msg,flush=True);write(self.out/'progress.json',dict(message=msg))

    def cfg(self):
        c=copy.deepcopy(read(SOURCE/'quality/SSA/settings.json'))
        c.update(phase='diagnostics',seeds=[self.seed],captureHDR=True)
        c['options']['lightFieldOptions'].update(neighborDiagnosticSamples=65300,
            measureReuseSuccess=True,validateTransport=False,profileReuseStages=False)
        return c


def decode(e, folder):
    row=read(folder/'samples.json')[0];assert row['seed']==e.seed
    source=next(x for x in read(SOURCE/'analysis/full-scores.json')['arms']['SSA']['perSeed'] if x['seed']==e.seed)
    original=rgb(source['source']['path'])
    full_hdr_performed='image' in row
    if full_hdr_performed:
        assert np.array_equal(rgb(folder/row['image']),original), 'Identity probe altered HDR'
    else:
        assert getattr(e,'records_only',False), 'Missing full HDR without explicit records-only mode'
    original_targets=original.reshape(-1,3)[e.ids].copy();del original
    capacity=row['neighbors']['sampleCount']*6
    a=np.fromfile(row['neighbors']['path'],dtype='<u4').reshape(3,capacity)[:,:len(e.ids)*512].reshape(3,len(e.ids),512)
    assert np.all(a[:,:,0]==probe.MAGIC) and np.all(a[:,:,1]==e.ids)
    np.savez_compressed(e.out/'analysis/trace.npz',targets=e.ids,words=a)
    results=[];peak_by_id={r['targetID']:r for r in e.top}
    for i, target in enumerate(e.ids):
        w=a[0,i];f=w.view('<f4');flags=int(w[8]);rc=(flags>>8)&255
        rounds=[]
        for r in range(3):
            h=a[r,i];z=h.view('<f4')
            own=z[4:7].astype('f8')*float(z[2])*float(z[9])/7
            neighbors=[];neighbor_replay=np.zeros(3);neighbor_total=np.zeros(3)
            for k in range(6):
                v=h[16+20*k:36+20*k];q=v.view('<f4');srcrc=(int(v[2])>>8)&255
                contribution=q[8:11].astype('f8')*float(q[7])*float(q[3])*float(q[13])*float(q[12])/7
                if v[0]!=0xffffffff:neighbor_total+=contribution
                if srcrc==255 and v[0]!=0xffffffff:neighbor_replay+=contribution
                neighbors.append(dict(slot=k,sourceID=int(v[0]),rc=srcrc,sourceSeed=int(v[1]),J=float(q[7]),
                    reverseHat=float(q[11]),sourceWeight=float(q[3]),forwardMIS=float(q[12]),Y=float(contribution@Y)))
            ownrc=(int(h[8])>>8)&255;replay=neighbor_replay+(own if ownrc==255 else 0)
            rounds.append(dict(round=r+1,centralSeed=int(h[7]),centralRC=ownrc,centralFlags=int(h[8]),
                centralWeight=float(z[2]),centralMIS=float(z[9]),centralRGB=z[4:7].tolist(),ownY=float(own@Y),
                replayOwnY=float(own@Y) if ownrc==255 else 0.,replayNeighborY=float(neighbor_replay@Y),
                replayTotalY=float(replay@Y),totalRGB=(own+neighbor_total).tolist(),neighbors=neighbors,resultSeed=int(h[15]),resultWeight=float(z[10])))
        expected=peak_by_id[int(target)]['Y'];observed=rounds[-1]['replayTotalY']
        assert np.isclose(observed,expected,rtol=3e-5,atol=3e-6),('Replay component reconstruction',int(target),observed,expected)
        reconstructed=np.array(rounds[-1]['totalRGB']);saved=original_targets[i].astype('f8')
        assert np.allclose(reconstructed,saved,rtol=3e-5,atol=3e-6),('Target output reconstruction',int(target),reconstructed,saved)
        result=dict(targetID=int(target),seed=e.seed,initialOwnRC=rc,initialOwnPathLength=flags&255,
            initialOwnSeed=int(w[7]),initialOwnRGB=f[4:7].tolist(),initialOwnWeight=float(f[2]),
            initialOwnWeightedY=float((f[4:7].astype('f8')@Y)*f[2]),finalReplayY=expected,rounds=rounds,
            targetOutputParity=True,targetOutputMaxAbsError=float(np.max(np.abs(reconstructed-saved))),savedOriginalRGB=saved.tolist())
        if rc!=255:
            assert w[140]==0
            result.update(skipped=True,reason='First-round own path is not rc255; no own full-replay identity or per-bounce attribution is made')
        else:
            assert w[140]==0x54524143
            steps=[]
            for step in range(8):
                k=144+32*step
                if w[k+10]==0:break
                steps.append(dict(origin=f[k:k+3].tolist(),direction=f[k+3:k+6].tolist(),throughput=f[k+6:k+9].tolist(),
                    pdf=float(f[k+9]),vertex=int(w[k+10]),rough=bool(w[k+11]),hit=bool(w[k+12]),
                    L=f[k+13:k+16].tolist(),afterThroughput=f[k+16:k+19].tolist(),active=bool(w[k+19]),afterVertex=int(w[k+20])))
            stored=f[4:7].astype('f8');identity=f[136:139].astype('f8')
            relative=float(np.max(np.abs(identity-stored)/np.maximum(np.abs(stored),1e-9)))
            result.update(skipped=False,identityRGB=identity.tolist(),identityJ=float(f[139]),identityMaxRelativeError=relative,
                identityAllclose=bool(np.allclose(identity,stored,rtol=2e-5,atol=2e-6)),steps=steps,
                sameOwnSeedAcrossRounds=all(x['centralSeed']==int(w[7]) for x in rounds))
        results.append(result)
    write(e.out/'analysis/identity-results.json',results)
    summary=dict(seed=e.seed,targets=len(results),ownFullReplayTraced=sum(not r['skipped'] for r in results),
        skippedTargets=[r['targetID'] for r in results if r['skipped']],fullHDRParityPerformed=full_hdr_performed,
        fullHDRBitwise=True if full_hdr_performed else None,
        fullHDRParityNote='Full HDR bitwise passed' if full_hdr_performed else 'NOT PERFORMED: records-only mode; RGB reconstruction checked at eight targeted pixels only, not the entire image',
        targetRGBReconstructionPassed=True,targetRGBMaxAbsError=max(r['targetOutputMaxAbsError'] for r in results),finalReplayComponentReconstruction=True,
        maxIdentityRelativeError=max((r['identityMaxRelativeError'] for r in results if not r['skipped']),default=None),
        allIdentityChecksPass=all(r['identityAllclose'] and r['identityJ']==1 for r in results if not r['skipped']),
        results='identity-results.json',provisional=True)
    write(e.out/'analysis/summary.json',summary);write(e.out/'completion.json',dict(complete=True,diagnostic=True,**summary))
    print(summary,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--summary',type=Path,required=True);args=p.parse_args()
    e=Experiment(args.out,args.summary)
    if not (e.out/'identity/completion.json').exists():assert shutil.disk_usage(e.out).free>RESERVE+.17*2**30
    folder=b.Campaign.launch(e,'identity',e.cfg());decode(e,folder)
