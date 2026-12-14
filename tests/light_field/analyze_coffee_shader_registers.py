"""Analyze saved Nsight Shader Pipelines CSVs; never launches a renderer."""
import argparse
import csv
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

STALLS = ['SELECT', 'NOTSEL', 'THDBAR', 'SLEEP', 'BRANCH', 'WAIT', 'NOINST',
          'DISPCH', 'MATHTH', 'SHRTSB', 'MIOT', 'DRAIN', 'MEMBAR', 'LGSB',
          'TEXTHR', 'LGTHR', 'MISC']
ARMS = ['lf-hardware-debug-1', 'lf-static-hardware-debug-1', 'sv-hardware-0']

def parse_source(path, shader):
    """Use only HLSL self samples; the following DXIL section repeats attribution."""
    with path.open(encoding='utf-8-sig', newline='') as f:
        raw = list(csv.reader(f))
    header = raw[0]
    assert 'Total Samples' in header and 'Samples' in header, header
    filename = ''
    lines = []
    for fields in raw[1:]:
        if fields and fields[0] == '#':
            break  # Second language header: do not double-count DXIL/inlined source.
        row = dict(zip(header, fields))
        if not row.get('#') and row.get('Source'):
            filename = row['Source']
            continue
        if not row.get('Samples'):
            continue
        lines.append(dict(file=filename, line=int(row['#']), source=row['Source'],
            samples=int(row['Samples']), liveRegisters=row.get('Live Registers', ''),
            dependencyAttributedSamples=row.get('Dependency-Attributed Samples', ''),
            topStalls=[dict(type=row[f'Top Stall #{i} (Type)'],
                samples=row[f'Top Stall #{i} (Samples)']) for i in (1, 2, 3)]))
    total = sum(row['samples'] for row in lines)
    assert total == shader['samples'], (path, total, shader['samples'])
    files = Counter()
    for row in lines:
        files[row['file']] += row['samples']
        row['percentOfShaderSamples'] = 100 * row['samples'] / total
    return dict(csv=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        shader=shader['name'], hash=shader['hash'], selfSamples=total,
        shaderSampleTotalMatches=True,
        byFile=[dict(file=k, samples=v, percentOfShaderSamples=100*v/total)
                for k, v in files.most_common()],
        sourceLines=sorted(lines, key=lambda row: -row['samples']),
        limitation='Source self-sample attribution, not milliseconds or a producer-specific causal cost; DXIL and inclusive Total Samples are not added.')

def parse(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        reader=csv.DictReader(f);rows=list(reader)
        assert all(k in reader.fieldnames for k in STALLS),reader.fieldnames
    totals=[sum(int(r[k]) for k in STALLS) for r in rows]
    total=sum(totals);assert total>0
    entries=[]
    for r,n in zip(rows,totals):
        assert math.isclose(float(r['Samples'])*total,n,abs_tol=.05),(r['Name'],r['Samples'],n,total)
        entries.append(dict(name=r['Name'],file=r['File Name'],type=r['Type'],hash=r['Hash'],
            correlation=r['Correlation'],registersPerThread=r['# Reg'],maxTheoreticalWarpsPerSM=r['# Warp'],
            sharedMemoryBytesPerGroup=r['Smem'],threadGroup=r['CTA Dim'],samples=n,
            fractionOfTraceSamples=n/total,stallCounts={k:int(r[k]) for k in STALLS},
            samplePercentByState={k:100*int(r[k])/n if n else 0 for k in STALLS}))
    return dict(csv=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        totalSamples=total,shaders=entries)

def main(out):
    cases={};missing=[];sources={}
    for arm in ARMS:
        path=out/arm/'shader-pipelines.csv'
        if not path.exists():missing.append(str(path));continue
        cases[arm]=parse(path)
        (out/arm/'shader-summary.json').write_text(json.dumps(cases[arm],indent=2))
        for source in sorted((out/arm).glob('*-source.csv')):
            entry=source.name.removesuffix('-source.csv')
            matches=[s for s in cases[arm]['shaders'] if s['name']==entry]
            assert len(matches)==1, (source,entry,len(matches))
            sources[f'{arm}/{entry}']=parse_source(source,matches[0])
    comparisons=[]
    if all(arm in cases for arm in ARMS[:2]):
        private={(s['name'],s['file'],s['type']):s for s in cases[ARMS[1]]['shaders']}
        for base in cases[ARMS[0]]['shaders']:
            key=(base['name'],base['file'],base['type'])
            variant=private.get(key)
            if variant and base['file'].endswith('.slang'):
                comparisons.append(dict(name=base['name'],file=base['file'],
                    hashIdentical=base['hash']==variant['hash'],
                    base={k:base[k] for k in ['hash','registersPerThread','maxTheoreticalWarpsPerSM','sharedMemoryBytesPerGroup']},
                    private={k:variant[k] for k in ['hash','registersPerThread','maxTheoreticalWarpsPerSM','sharedMemoryBytesPerGroup']}))
    result=dict(arms=cases,sourceAttribution=sources,privateResourceComparison=comparisons,missing=missing,complete=not missing,
        method='Recompute shader sample fractions from named raw stall-count columns; validate against exported Samples. Ignore the known misaligned summary/Instruction Mix columns.',
        limitations=['PC sample fractions measure sampled warp states, not wall-time fractions.',
          'SELECT and NOTSEL remain in each shader denominator.',
          'Registers and theoretical warp limits do not by themselves prove compiler spilling.',
          'LF retains optimized debug information; SV uses ordinary shaders because debug-enabled SV changed output.',
          'Parity validates the checked images, not binary identity or static resources of debug and ordinary code.',
          'Without source or range mapping, distinct SV main shader hashes must not be assigned to passes by sample share.'])
    (out/'shader-register-analysis.json').write_text(json.dumps(result,indent=2))
    for arm,case in cases.items():
        print(arm,case['totalSamples'],'samples')
        for s in case['shaders']:
            if s['samples'] and (s['fractionOfTraceSamples']>=.01 or any(k in s['name'].lower() for k in ['shift','history','resampl','retrace','raygen'])):
                print(s['name'],s['file'],s['registersPerThread'],s['maxTheoreticalWarpsPerSM'],
                    'share',round(100*s['fractionOfTraceSamples'],2),
                    'longSB',round(s['samplePercentByState']['LGSB'],2),
                    'lgThrottle',round(s['samplePercentByState']['LGTHR'],2))
    if missing:print('Pending:',missing)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args();main(a.out)
