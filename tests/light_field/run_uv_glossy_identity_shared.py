"""One targeted outlier identity render using the restored private endpoint runtime."""
import argparse
import os
import shutil
import subprocess
from pathlib import Path
import numpy as np
import run_uv_glossy_replay_shared as shared
import trace_uv_glossy_replay_identity as trace
from single_view_equal_time import read,write,sha
from benchmark_quilt_pure_epi import runtime_hashes


def prepare(out,summary,records_only=False):
    # Reuse shared runtime verification/restoration methods without its replay
    # startup storage estimate. Identity needs one full HDR plus tiny records.
    e=shared.Experiment.__new__(shared.Experiment)
    e.out=out.resolve();assert e.out.drive.upper()=='D:'
    e.out.mkdir(parents=True,exist_ok=True)
    e.records_only=records_only;e.capture_headroom=(.02 if records_only else .17)*2**30
    assert shutil.disk_usage(e.out).free>trace.RESERVE+e.capture_headroom
    e.runtime=shared.ENDPOINT/'runtime'
    assert read(shared.ENDPOINT/'completion.json')['complete']
    e.endpoint_expected=read(shared.ENDPOINT/'manifest.json')['runtimeHashes']
    e.original_expected=read(trace.SOURCE/'manifest.json')['runtimeHashes']
    assert runtime_hashes(e.runtime)==e.endpoint_expected
    assert runtime_hashes(trace.SOURCE/'runtime')==e.original_expected
    busy=subprocess.run(['powershell','-NoProfile','-Command','@(Get-Process Mogwai,FalcorTest -ErrorAction SilentlyContinue).Id'],capture_output=True,text=True)
    assert not busy.stdout.strip(),'A renderer is active; private runtime cannot be changed'
    e.summary=summary.resolve();s=read(e.summary);assert Path(s['sourceRun']).resolve()==trace.SOURCE.resolve()
    e.seed=max(s['top'],key=lambda r:r['Y'])['seed']
    e.top=sorted(next(r for r in s['perSeed'] if r['seed']==e.seed)['top'],key=lambda r:r['Y'],reverse=True)[:8]
    e.ids=np.sort(np.array([r['targetID'] for r in e.top],dtype='u4'));assert len(np.unique(e.ids))==8
    if not (e.out/'manifest.json').exists():
        for name in ['analysis','scratch','shader-backups']:(e.out/name).mkdir()
        for rel in [shared.SHIFT,trace.REUSE]:
            (e.out/'shader-backups'/rel.name).write_bytes((e.runtime/rel).read_bytes())
            assert sha(e.out/'shader-backups'/rel.name)==e.endpoint_expected[str(rel)]
        shutil.copy2(trace.SOURCE/'worker.py',e.out/'worker.py')
        shutil.copy2(__file__,e.out/'controller.py');shutil.copy2(trace.__file__,e.out/'identity-controller-snapshot.py')
        write(e.out/'manifest.json',dict(borrowedPrivateRuntime=str(e.runtime),borrowedRuntimeHashes=e.endpoint_expected,
            parentRuntimeHashes=e.original_expected,workerSHA256=sha(e.out/'worker.py'),controllerSHA256=sha(Path(__file__)),
                identityHelperSHA256=sha(Path(trace.__file__)),sharedHelperSHA256=sha(Path(shared.__file__)),summarySHA256=sha(e.summary),recordsOnly=records_only))
        write(e.out/'plan.json',dict(seed=e.seed,top=e.top,sourceRun=str(trace.SOURCE),componentSummary=str(e.summary),
            purpose='First-round ownrc255 identity and explicit per-bounce traces at eight maximum replay-component pixels; skip nonrc255 own paths explicitly',
            runtime='Borrow completed private endpoint runtime, original Shift restored during probe, both shaderbytes restored in finally; original benchmark untouched',
            storage='No runtime copy;4GiB+0.02GiB records-only guard or4GiB+0.17GiB fullHDR guard. Only a new SHA+RGB-identical output duplicate can be released after metadata redirects to original.',
            recordsOnly=records_only,parity='Eight targeted pixels reconstructed from own+all six weighted neighbor records and checked against saved original; replay component checked independently. FullHDR parity NOT PERFORMED in records-only mode.',
            limitations='Targeted transport replay is not an independent physical renderer or proof of all-estimator correctness; strict glossy failures remain',timing='Untimed'))
    e.manifest=read(e.out/'manifest.json');assert e.manifest['summarySHA256']==sha(e.summary)
    assert e.manifest.get('recordsOnly',False)==records_only
    for rel in [shared.SHIFT,trace.REUSE]:assert sha(e.out/'shader-backups'/rel.name)==e.endpoint_expected[str(rel)]
    trace.b.DEPLOY=e.runtime
    os.environ.update(TEMP=str(e.out/'scratch'),TMP=str(e.out/'scratch'),PYTHONDONTWRITEBYTECODE='1')
    return e


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--summary',type=Path,required=True);p.add_argument('--records-only',action='store_true');a=p.parse_args()
    e=prepare(a.out,a.summary,a.records_only)
    try:
        (e.runtime/shared.SHIFT).write_bytes((trace.SOURCE/'runtime'/shared.SHIFT).read_bytes())
        (e.runtime/trace.REUSE).write_text(trace.instrument((trace.SOURCE/'runtime'/trace.REUSE).read_text(),e.ids))
        e.expected=dict(e.original_expected);e.expected[str(trace.REUSE)]=sha(e.runtime/trace.REUSE)
        e.check_runtime();write(e.out/'identity-runtime-hashes.json',e.expected)
        assert shutil.disk_usage(e.out).free>trace.RESERVE+e.capture_headroom
        cfg=trace.Experiment.cfg(e);cfg['captureHDR']=not e.records_only
        folder=trace.b.Campaign.launch(e,'identity',cfg)
        trace.decode(e,folder)
        row=read(folder/'samples.json')[0]
        source=next(r for r in read(trace.SOURCE/'analysis/full-scores.json')['arms']['SSA']['perSeed'] if r['seed']==e.seed)
        if 'image' in row:
            shared.release_verified_duplicate(folder/row['image'],source['source']['path'],e.out)
            if (e.out/'smoke-storage.json').exists():
                write(e.out/'identity-storage.json',read(e.out/'smoke-storage.json'))
        assert shutil.disk_usage(e.out).free>trace.RESERVE
    finally:e.restore()
