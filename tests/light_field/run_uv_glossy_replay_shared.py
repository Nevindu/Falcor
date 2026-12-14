"""Low-storage replay attribution borrowing only a completed private diagnostic runtime.

Original benchmark runtime/captures are never modified. Two borrowed private
shader files are backed up byte-for-byte and restored in finally, hash checked.
"""
import argparse
import os
import shutil
import subprocess
from pathlib import Path
import numpy as np
import diagnose_uv_glossy_replay_component as d
from single_view_equal_time import read,write,sha,rgb
from benchmark_quilt_pure_epi import runtime_hashes

ENDPOINT=Path('D:/Falcor9-Benchmarks/cornell-uv-glossy-ssa-diagnosis/20261109T185747297202Z/endpoint')
SHIFT=Path('shaders/ReSTIRPathTracing/Shift.slang')


def release_verified_duplicate(capture,original,out):
    capture=capture.resolve();original=Path(original).resolve();out=out.resolve()
    # Resuming an already redirected first-seed smoke uses the original path.
    if capture==original:
        assert (out/'smoke-storage.json').exists()
        return
    assert capture.is_relative_to(out) and capture.drive.upper()=='D:'
    digest=sha(capture);same=digest==sha(original)
    record=dict(capture=str(capture),original=str(original),SHA256=digest,byteIdentical=same,
                releasedNewDuplicate=False,mechanism='Redirect samples.json to byte-identical existing original; no hardlinks supported')
    if same:
        assert np.array_equal(rgb(capture),rgb(original))
        p=capture.parent/'samples.json';rows=read(p);matches=[]
        for row in rows:
            if (capture.parent/row['image']).resolve()==capture:
                row['image']=str(original);matches.append(row['seed'])
        assert len(matches)==1
        record.update(releasedNewDuplicate=True,releasedBytes=capture.stat().st_size,seeds=matches)
        write(out/'smoke-storage.json',record)
        write(p,rows)
        # Only this newly rendered exact duplicate is removed, after evidence
        # points to the verified original. Original capture is untouched.
        capture.unlink()
        assert sha(original)==digest
    else:
        write(out/'smoke-storage.json',record)


class Experiment(d.Experiment):
    def __init__(self,out):
        self.out=out.resolve();assert self.out.drive.upper()=='D:'
        self.out.mkdir(parents=True,exist_ok=True);o=self.out
        self.runtime=ENDPOINT/'runtime'
        assert read(ENDPOINT/'completion.json')['complete']
        self.endpoint_expected=read(ENDPOINT/'manifest.json')['runtimeHashes']
        self.original_expected=read(d.SOURCE/'manifest.json')['runtimeHashes']
        assert runtime_hashes(self.runtime)==self.endpoint_expected, 'Borrowed private runtime not in completed endpoint state'
        assert runtime_hashes(d.SOURCE/'runtime')==self.original_expected
        busy=subprocess.run(['powershell','-NoProfile','-Command','@(Get-Process Mogwai,FalcorTest -ErrorAction SilentlyContinue).Id'],capture_output=True,text=True)
        assert not busy.stdout.strip(),'A renderer is active; borrowed runtime cannot be changed'
        self.scores=read(d.SOURCE/'analysis/full-scores.json')['arms']
        self.seeds=[r['seed'] for r in self.scores['SSA']['perSeed']];assert len(self.seeds)==16
        self.pt='PT-'+str(read(d.SOURCE/'matching.json')['spp'])
        if not (o/'manifest.json').exists():
            assert shutil.disk_usage(o).free>d.RESERVE+.22*2**30
            for name in ['shader-backups','shader-variants','analysis','scratch']:(o/name).mkdir()
            for rel in [SHIFT,d.REUSE]:
                p=o/'shader-backups'/rel.name;p.write_bytes((self.runtime/rel).read_bytes())
                assert sha(p)==self.endpoint_expected[str(rel)]
            s=(d.SOURCE/'runtime'/d.REUSE).read_text()
            for mode in ['total','replay','complement']:(o/'shader-variants'/f'{mode}.slang').write_text(d.instrument(s,mode))
            shutil.copy2(d.SOURCE/'worker.py',o/'worker.py')
            shutil.copy2(__file__,o/'controller.py');shutil.copy2(d.__file__,o/'replay-controller-snapshot.py')
            write(o/'manifest.json',dict(sourceRun=str(d.SOURCE),parentRuntimeHashes=self.original_expected,
                borrowedPrivateRuntime=str(self.runtime),borrowedRuntimeHashes=self.endpoint_expected,
                endpointManifestSHA256=sha(ENDPOINT/'manifest.json'),controllerSHA256=sha(Path(__file__)),
                workerSHA256=sha(o/'worker.py'),sourceScoresSHA256=sha(d.SOURCE/'analysis/full-scores.json'),
                variants={m:sha(o/'shader-variants'/f'{m}.slang') for m in ['total','replay','complement']},
                backupHashes={rel.name:sha(o/'shader-backups'/rel.name) for rel in [SHIFT,d.REUSE]}))
            write(o/'plan.json',dict(sourceRun=str(d.SOURCE),seeds=self.seeds,matchedPT=self.pt,
                runtime='Temporarily borrow completed endpoint diagnostic private runtime only; back up and restore Shift.slang/LFReuse.cs.slang in finally with full endpoint hash verification',
                attribution='FullRGB/Rec709 Cov(replay-category,total), includes own rc255 contributions; original transport restored before diagnostic',
                parity='First-seed fullHDR bitwise; independent complement reconstruction only if disk allows, otherwise explicitly NOT PERFORMED; all16 component sanity checks',
                storage='No runtime copy/hardlinks;4GiB reserve; only newly created SHA+RGB-identical total-smoke duplicate can be released after samples.json redirects to existing source. All component captures preserved.',
                timing='Untimed diagnostic; no performance claims',provisional='Strict glossy transport failures remain unresolved'))
        self.manifest=read(o/'manifest.json');assert self.manifest['borrowedRuntimeHashes']==self.endpoint_expected
        assert self.manifest['parentRuntimeHashes']==self.original_expected
        for rel in [SHIFT,d.REUSE]:assert sha(o/'shader-backups'/rel.name)==self.endpoint_expected[str(rel)]
        d.b.DEPLOY=self.runtime
        os.environ.update(TEMP=str(o/'scratch'),TMP=str(o/'scratch'),PYTHONDONTWRITEBYTECODE='1')

    def select(self,mode):
        src=self.out/'shader-variants'/f'{mode}.slang'
        assert sha(src)==self.manifest['variants'][mode]
        # Only two files in another *private diagnostic* runtime change.
        (self.runtime/SHIFT).write_bytes((d.SOURCE/'runtime'/SHIFT).read_bytes())
        (self.runtime/d.REUSE).write_bytes(src.read_bytes())
        self.expected=dict(self.original_expected);self.expected[str(d.REUSE)]=sha(src)
        self.check_runtime();write(self.out/f'runtime-{mode}-hashes.json',self.expected)

    def check_runtime(self):
        assert runtime_hashes(self.runtime)==self.expected
        assert runtime_hashes(d.SOURCE/'runtime')==self.original_expected
        assert sha(self.out/'worker.py')==self.manifest['workerSHA256']

    def restore(self):
        for rel in [SHIFT,d.REUSE]:
            src=self.out/'shader-backups'/rel.name
            assert sha(src)==self.endpoint_expected[str(rel)]
            (self.runtime/rel).write_bytes(src.read_bytes())
        assert runtime_hashes(self.runtime)==self.endpoint_expected
        assert runtime_hashes(d.SOURCE/'runtime')==self.original_expected
        write(self.out/'runtime-restored.json',dict(restored=True,endpointRuntimeHashesMatch=True,sourceRuntimeUnchanged=True))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    e=Experiment(a.out);d.deduplicate_verified_smoke=release_verified_duplicate
    try:d.run(e)
    finally:e.restore()
