"""Untimed whole-quilt replay-category attribution; private frozen-runtime shaders only.

Run with analysis Python: --out D:/.../allocated-run/replay. Reuses existing
16-seed SSA/PT captures and reference. No benchmark timings are measured here.
"""
import argparse
import copy
import os
import shutil
from pathlib import Path

import numpy as np
import benchmark_quilt_view_ablation as b
from benchmark_quilt_pure_epi import runtime_hashes
from single_view_equal_time import read, write, sha, rgb, IGNORE

SOURCE = Path('D:/Falcor9-Benchmarks/cornell-uv-glossy-ssa8-matched-pt/20261109T180552028621Z')
REUSE = Path('shaders/ReSTIRPathTracing/LFReuse.cs.slang')
Y = np.array([.2126, .7152, .0722], dtype='f8')
RESERVE = 4 * 2**30
# Hardlinks are permitted only for these immutable runtime assets. Settings,
# logs, caches and every shader remain separate files in the private runtime.
IMMUTABLE_EXTENSIONS = {'.dll', '.exe', '.pyd', '.py', '.png', '.jpg', '.jpeg', '.dds', '.exr', '.hdr', '.tga'}


def linkable_runtime_file(relative):
    return ('shaders' not in {p.lower() for p in relative.parts}
            and relative.suffix.lower() in IMMUTABLE_EXTENSIONS)


def clone_runtime(source, destination, expected):
    """Same-volume immutable hardlinks; never hardlink anything we modify."""
    source=source.resolve();destination=destination.resolve()
    assert source.drive.upper()==destination.drive.upper()=='D:' and not destination.exists()
    assert runtime_hashes(source)==expected
    linked=[];copied=[];linked_bytes=0;copied_bytes=0
    for directory, dirs, names in os.walk(source):
        directory=Path(directory);ignored=set(IGNORE(str(directory),dirs+names))
        dirs[:]=[d for d in dirs if d not in ignored]
        target=destination/directory.relative_to(source);target.mkdir(parents=True,exist_ok=True)
        for name in names:
            if name in ignored:continue
            original=directory/name;relative=original.relative_to(source);dest=destination/relative
            assert not original.is_symlink() and dest.resolve().is_relative_to(destination)
            if linkable_runtime_file(relative):
                os.link(original,dest);assert os.path.samefile(original,dest)
                linked.append(str(relative));linked_bytes+=original.stat().st_size
            else:
                shutil.copy2(original,dest);assert not os.path.samefile(original,dest)
                copied.append(str(relative));copied_bytes+=original.stat().st_size
    assert runtime_hashes(source)==expected and runtime_hashes(destination)==expected
    assert not os.path.samefile(source/REUSE,destination/REUSE)
    return dict(source=str(source),hardlinkedFiles=linked,copiedFiles=copied,
                hardlinkedLogicalBytes=linked_bytes,copiedBytes=copied_bytes,
                originalHashesUnchanged=True,policy='No writes to linked immutable files; all shaders/settings/logs/cache private; source hashes checked before and after workers')


def deduplicate_verified_smoke(capture, original, out):
    """Replace only an exactly identical new smoke file, retaining its path."""
    capture=capture.resolve();original=Path(original).resolve();out=out.resolve()
    assert capture.is_relative_to(out) and capture.drive.upper()==original.drive.upper()=='D:'
    digest=sha(capture);same_bytes=digest==sha(original)
    record=dict(capture=str(capture),original=str(original),SHA256=digest,byteIdentical=same_bytes,deduplicated=False)
    if same_bytes:
        assert np.array_equal(rgb(capture),rgb(original))
        if not os.path.samefile(capture,original):
            temp=capture.with_suffix(capture.suffix+'.verified-link')
            assert temp.resolve().is_relative_to(out) and not temp.exists()
            os.link(original,temp)
            # Atomic replacement of the verified new duplicate; source intact.
            os.replace(temp,capture)
        assert os.path.samefile(capture,original) and sha(capture)==digest
        record.update(deduplicated=True,logicalBytesShared=capture.stat().st_size)
    write(out/'smoke-storage.json',record)


def once(s, old, new):
    assert s.count(old) == 1, (old, s.count(old))
    return s.replace(old, new)


def instrument(s, mode):
    assert mode in ('total', 'replay', 'complement')
    # Selection, weights, transport and original total-color additions stay intact.
    s = once(s, '    float3 colorSum = 0.f;',
             '    float3 colorSum = 0.f;\n    float3 uvReplaySum = 0.f;\n    float3 uvComplementSum = 0.f;')
    for who, term in [
        ('source', 'lfDecoupledContribution(shifted.integrand, h, h * J * source.weight * (correction * mis))'),
        ('central', 'lfDecoupledContribution(central.integrand, h, h * 1.f * central.weight * centralMIS)'),
    ]:
        marker = 'colorSum += ' + term + ';'
        s = once(s, marker, marker + '\n' +
                 f'        if ({who}.pathFlags.rcVertexLength() == 255) uvReplaySum += {term};\n' +
                 f'        else uvComplementSum += {term};')
    chosen = {'total': 'colorSum', 'replay': 'uvReplaySum', 'complement': 'uvComplementSum'}[mode]
    return once(s, 'float4(colorSum / float(count + 1), 1.f)',
                f'float4({chosen} / float(count + 1), 1.f)')


class Experiment:
    def __init__(self, out):
        self.out = out.resolve()
        assert self.out.drive.upper() == 'D:', 'All diagnostic output must be on D:'
        self.out.mkdir(parents=True, exist_ok=True)
        o = self.out
        self.scores = read(SOURCE/'analysis/full-scores.json')['arms']
        self.seeds = [r['seed'] for r in self.scores['SSA']['perSeed']]
        assert len(self.seeds) == 16 and len(set(self.seeds)) == 16
        self.pt = 'PT-' + str(read(SOURCE/'matching.json')['spp'])
        expected = read(SOURCE/'manifest.json')['runtimeHashes']
        if not (o/'manifest.json').exists():
            assert shutil.disk_usage(o).free > RESERVE + .22*2**30, 'Need4GiB reserve plus0.22GiB for copied shaders and replay components; stage estimates enforced separately'
            assert runtime_hashes(SOURCE/'runtime') == expected
            write(o/'runtime-clone.json',clone_runtime(SOURCE/'runtime',o/'runtime',expected))
            shutil.copy2(SOURCE/'worker.py', o/'worker.py')
            (o/'scratch').mkdir(); (o/'analysis').mkdir(); (o/'shader-variants').mkdir()
            s = (SOURCE/'runtime'/REUSE).read_text()
            for mode in ('total', 'replay', 'complement'):
                (o/'shader-variants'/f'{mode}.slang').write_text(instrument(s, mode))
            shutil.copy2(__file__, o/'controller.py')
            write(o/'manifest.json', dict(sourceRun=str(SOURCE), sourceManifestSHA256=sha(SOURCE/'manifest.json'),
                parentRuntimeHashes=expected, workerSHA256=sha(o/'worker.py'), controllerSHA256=sha(Path(__file__)),
                variants={m:sha(o/'shader-variants'/f'{m}.slang') for m in ('total','replay','complement')},
                sourceScoresSHA256=sha(SOURCE/'analysis/full-scores.json')))
            write(o/'plan.json', dict(seeds=self.seeds, sourceRun=str(SOURCE), matchedPT=self.pt,
                purpose='Full RGB replay-category final-contribution extraction, not a new timing benchmark',
                classification='rcVertexLength()==255; includes retained own/canonical contribution plus shifted neighbors',
                settings='Exact saved glossy UV-grid SSA8 settings, one tree, three rounds, six neighbors, decoupled, no temporal',
                intervention='Only final color output selected; reservoir/RNG/transport/MIS unchanged; original summed color retained in shader',
                parity='First-seed total-mode HDR bitwise required. Independent first-seed replay+complement sum performed only with reserve+0.17GiB available, otherwise explicitly NOT PERFORMED. All16 components checked nonnegative and no larger than saved total.',
                covariance='Across 16 seeds, Cov(C_replay,F) allocated to replay; sum with complementary allocation equals Var(F). Not causal effect of removing replay.',
                reference='Existing same-scene benchmark references and native quality captures; no new reference/PT render',
                storage='D only; immutable non-shader runtime assets hardlinked, all shaders/settings private (~0.031GiB copied); startup4GiB+0.22GiB. Reserve plus estimated captures checked before each launch. Only byte-identical new total-smoke capture may be replaced with hardlink; every path retained. Complement smoke may be skipped explicitly to preserve reserve.',
                limitations='Strict glossy transport failures unresolved; diagnostic does not establish estimator correctness'))
        self.manifest = read(o/'manifest.json')
        assert self.manifest['parentRuntimeHashes'] == expected
        assert self.manifest['sourceScoresSHA256'] == sha(SOURCE/'analysis/full-scores.json')
        b.DEPLOY = o/'runtime'
        os.environ.update(TEMP=str(o/'scratch'), TMP=str(o/'scratch'), PYTHONDONTWRITEBYTECODE='1')

    def select(self, mode):
        src = self.out/'shader-variants'/f'{mode}.slang'
        assert sha(src) == self.manifest['variants'][mode]
        assert not os.path.samefile(SOURCE/'runtime'/REUSE,self.out/'runtime'/REUSE)
        shutil.copy2(src, self.out/'runtime'/REUSE)
        self.expected = dict(self.manifest['parentRuntimeHashes'])
        self.expected[str(REUSE)] = sha(src)
        # Keys use native Windows separators in runtime_hashes().
        self.check_runtime()
        write(self.out/f'runtime-{mode}-hashes.json', self.expected)

    def check_runtime(self):
        assert runtime_hashes(self.out/'runtime') == self.expected, 'Private runtime drift'
        assert sha(self.out/'worker.py') == self.manifest['workerSHA256']
        assert runtime_hashes(SOURCE/'runtime')==self.manifest['parentRuntimeHashes'], 'Original linked runtime was changed'

    def progress(self, message):
        print(message, flush=True); write(self.out/'progress.json', dict(message=message))

    def cfg(self, seeds):
        c = copy.deepcopy(read(SOURCE/'quality/SSA/settings.json'))
        c.update(phase='quality', seeds=seeds)
        c['options']['lightFieldOptions'].update(neighborDiagnosticSamples=0, measureReuseSuccess=False,
                                                validateTransport=False, profileReuseStages=False)
        return c

    def launch(self, label, seeds):
        # Historical replay component16-seed capture is0.155GiB; reserve0.25.
        # Full smoke/complement need~0.145GiB each; reserve0.17.
        required=(.25 if label=='component' else .17)*2**30
        if not (self.out/label/'completion.json').exists():
            assert shutil.disk_usage(self.out).free > RESERVE+required, 'D: insufficient headroom above4GiB for upcoming capture'
        result=b.Campaign.launch(self, label, self.cfg(seeds))
        assert shutil.disk_usage(self.out).free>RESERVE, 'D reserve exhausted by unexpectedly large capture; stop before further work'
        return result


def image(folder, row):
    return rgb(folder/row['image']).astype('f8')


def emitter_mask():
    return np.load(b.ROOT/'build/lf-quilt-lambertian-support/20261028/analysis/primary-emitter-mask.npz')['mask'].reshape(4092,4092)


def analyze(e):
    out = e.out; mask = emitter_mask()
    rows = read(out/'component/samples.json')
    assert [r['seed'] for r in rows] == e.seeds
    original = e.scores['SSA']['perSeed']; ptrows = e.scores[e.pt]['perSeed']
    sumC = sumF = sumP = None
    squareF = np.zeros(2); squareP = np.zeros(2); squareC = np.zeros(2); crossCF = np.zeros(2)
    perseed = []; peaks = []; max_component_excess = 0.
    def moments(a, z):
        return np.array([np.mean(a*z), np.mean((a@Y)*(z@Y))])
    for i, (row, old, pt) in enumerate(zip(rows, original, ptrows)):
        e.progress(f'Analyzing full-quilt replay covariance {i+1}/16')
        assert row['seed'] == old['seed'] == pt['seed']
        c = image(out/'component', row); f = rgb(old['source']['path']).astype('f8'); p = rgb(pt['source']['path']).astype('f8')
        for a in (c, f, p):
            assert np.isfinite(a).all(); a[mask] = 0
        assert np.min(c) >= -1e-9
        excess = float(np.max(c-f)); max_component_excess = max(max_component_excess, excess)
        assert np.all(c <= f + 2e-6 + 2e-5*np.abs(f)), 'Component exceeds total'
        if sumC is None:
            sumC = np.zeros_like(c); sumF = np.zeros_like(f); sumP = np.zeros_like(p)
        sumC += c; sumF += f; sumP += p
        squareF += moments(f,f); squareP += moments(p,p); squareC += moments(c,c); crossCF += moments(c,f)
        cy = c@Y; fy = f@Y; positive = cy[cy>0]
        ids = np.argpartition(cy.ravel(), -8)[-8:]; ids = ids[np.argsort(cy.ravel()[ids])[::-1]]
        tops = [dict(seed=row['seed'], targetID=int(j), Y=float(cy.ravel()[j]), RGB=c.reshape(-1,3)[j].tolist(),
                     totalY=float(fy.ravel()[j])) for j in ids]
        peaks += tops
        perseed.append(dict(seed=row['seed'], positivePixelFraction=float(np.mean(cy>0)),
            meanReplayY=float(cy.mean()), meanTotalY=float(fy.mean()), positiveYQuantiles=dict(zip(
                ['p50','p90','p99','p999','p9999','max'], np.quantile(positive,[.5,.9,.99,.999,.9999,1]).tolist())) if positive.size else {},
            top=tops, sourceSHA256=sha(out/'component'/row['image'])))
        if i==0:
            sl=(slice((5-32//11)*682,(6-32//11)*682),slice(32%11*372,(32%11+1)*372))
            np.savez_compressed(out/'analysis/view32-components.npz', replay=c[sl], total=f[sl], pt=p[sl])
    n=len(rows); varF=(squareF-moments(sumF,sumF)/n)/(n-1); varP=(squareP-moments(sumP,sumP)/n)/(n-1)
    varC=(squareC-moments(sumC,sumC)/n)/(n-1); allocation=(crossCF-moments(sumC,sumF)/n)/(n-1)
    metrics={}
    for j,k in enumerate(['RGB','Rec709']):
        metrics[k]=dict(SSAVariance=float(varF[j]), matchedPTVariance=float(varP[j]),
            excessVariance=float(varF[j]-varP[j]), replayCovarianceAllocation=float(allocation[j]),
            otherAllocation=float(varF[j]-allocation[j]), replayStandaloneVariance=float(varC[j]),
            replayShareOfSSAVariance=float(allocation[j]/varF[j]),
            replayAllocationOverExcessVariance=float(allocation[j]/(varF[j]-varP[j])) if varF[j]!=varP[j] else None)
    result=dict(sourceRun=str(SOURCE), seeds=n, matchedPT=e.pt, metrics=metrics,
        meanReplayY=float((sumC@Y).mean()/n), meanTotalY=float((sumF@Y).mean()/n),
        replayMeanLuminanceShare=float((sumC@Y).sum()/(sumF@Y).sum()),
        maxComponentExcess=max_component_excess, perSeed=perseed, top=sorted(peaks,key=lambda x:x['Y'],reverse=True)[:32],
        parity=read(out/'parity.json'), definition='Unbiased sample covariance across seeds, averaged over full quilt and RGB channels. Primary emission zeroed. Own rc255 paths included. Allocation/excess is accounting, not the causal benefit of disabling replay.',
        provisional=True)
    write(out/'analysis/summary.json', result)
    write(out/'completion.json',dict(complete=True, diagnostic=True, seeds=n, provisional=True,
        summary=str(out/'analysis/summary.json'), parity=result['parity']))
    print(metrics,flush=True)


def run(e):
    seed=e.seeds[0]; old=rgb(e.scores['SSA']['perSeed'][0]['source']['path'])
    e.select('total'); f=e.launch('total-smoke',[seed]); r=read(f/'samples.json')[0]
    assert np.array_equal(rgb(f/r['image']),old), 'Instrumented total output differs from saved HDR'
    deduplicate_verified_smoke(f/r['image'],e.scores['SSA']['perSeed'][0]['source']['path'],e.out)
    e.select('replay'); f=e.launch('component',e.seeds); c=image(f,read(f/'samples.json')[0])
    parity=dict(seed=seed,totalHDRBitwise=True,componentComplementPerformed=False,
        componentComplementPassed=None,componentComplementMaxAbsError=None,
        primaryEmissionMasked=True,rtol=2e-5,atol=2e-6)
    if (e.out/'complement-smoke/completion.json').exists() or shutil.disk_usage(e.out).free>RESERVE+.17*2**30:
        e.select('complement'); f=e.launch('complement-smoke',[seed]); complement=image(f,read(f/'samples.json')[0])
        mask=emitter_mask(); c[mask]=0; complement[mask]=0; old=old.astype('f8');old[mask]=0
        err=np.abs(c+complement-old)
        assert np.allclose(c+complement,old,rtol=2e-5,atol=2e-6), ('Component parity',err.max())
        parity.update(componentComplementPerformed=True,componentComplementPassed=True,componentComplementMaxAbsError=float(err.max()))
    else:
        parity['reason']='Independent complement reconstruction NOT PERFORMED: insufficient headroom above4GiB reserve. Total-output bitwise parity and all16 nonnegative/component<=total sanity checks retained.'
        e.progress(parity['reason'])
    write(e.out/'parity.json',parity)
    analyze(e)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--analyze-only',action='store_true');a=p.parse_args()
    e=Experiment(a.out)
    analyze(e) if a.analyze_only else run(e)
