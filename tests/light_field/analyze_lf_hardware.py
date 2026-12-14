"""Join Nsight's tab-separated range metrics to matching GPU marker durations."""
import argparse
import csv
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'build/lf-hardware-profile/20261014'
STAGES = {'LF path shifts', 'LF reservoir gather', 'LF weighted neighbor preselection',
          'LF neighbor selection', 'raytraceScene', 'LF merge initialized targets'}
STALL_COLUMNS = ['SELECT', 'NOTSEL', 'THDBAR', 'SLEEP', 'BRANCH', 'WAIT', 'NOINST',
                 'DISPCH', 'MATHTH', 'SHRTSB', 'MIOT', 'DRAIN', 'MEMBAR', 'LGSB',
                 'TEXTHR', 'LGTHR', 'MISC']


def analyze_shaders(run):
    """Read the GUI's raw export, validating every shader against the sample total."""
    folder = OUT / run
    log = (folder / 'stdout.log').read_text(errors='replace')
    warnings = [line for line in log.splitlines() if 'TARGET WARNING:' in line or 'TARGET ERROR:' in line]
    assert not warnings, warnings
    with (folder / 'shader-pipelines.csv').open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    totals = [sum(int(row[k]) for k in STALL_COLUMNS) for row in rows]
    total = sum(totals)
    assert total > 0
    shaders = []
    for row, count in zip(rows, totals):
        assert math.isclose(float(row['Samples']) * total, count, abs_tol=0.01)
        shaders.append({
            'name': row['Name'], 'type': row['Type'], 'hash': row['Hash'],
            'correlation': row['Correlation'], 'file': row['File Name'],
            'registersPerThread': row['# Reg'], 'maximumTheoreticalWarpsPerSM': row['# Warp'],
            'sharedMemoryBytesPerGroup': row['Smem'], 'threadGroup': row['CTA Dim'],
            'sampleCount': count, 'fractionOfTraceSamples': float(row['Samples']),
            'stallCounts': {k: int(row[k]) for k in STALL_COLUMNS},
            'stallPercentWithinShader': {k: 100 * int(row[k]) / count if count else 0 for k in STALL_COLUMNS},
        })
    result = {
        'run': run, 'totalSamples': total, 'warnings': warnings, 'shaders': shaders,
        'method': 'Raw Shader Pipelines GUI export. Recompute stall fractions from named per-state count columns. Each row is checked against the exported Samples fraction and the summed total.',
        'limitations': [
            'Nsight 2026.1 CSV summary columns between Instruction Mix and Top Stall #3 are misaligned; they are deliberately ignored.',
            'Samples measure warp residency/latency, not wall-time fractions. SELECT and NOTSEL are included in the denominator.',
            'Static resources come from optimized shaders compiled with source debug information. Image parity alone does not prove binary identity with non-debug shaders.',
            'Function-level source attribution and a confirmed compiler-spill count were not obtained.',
        ],
    }
    (folder / 'shader-summary.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print('Validated samples:', total)
    for row in shaders[:6]:
        print(row['name'], 'registers:', row['registersPerThread'],
              'maximum warps:', row['maximumTheoreticalWarpsPerSM'],
              sorted(row['stallPercentWithinShader'].items(), key=lambda kv: -kv[1])[:3])


def main(run):
    folder = OUT / run
    log = (folder / 'stdout.log').read_text(errors='replace')
    warnings = [line for line in log.splitlines() if 'TARGET WARNING:' in line or 'TARGET ERROR:' in line]
    assert not warnings, warnings
    exports = folder / 'capture/BASE_UNLOCKED'
    totals = {}
    with (exports / 'GPUTRACE_REGIMES.xls').open() as mf, (exports / 'D3DPERF_EVENTS.xls').open() as tf:
        metrics = csv.DictReader(mf, delimiter='\t')
        times = list(csv.DictReader(tf, delimiter='\t'))
        for i, row in enumerate(metrics):
            t = times[i]
            name = row['flattened_event_name'].split('/')[-1]
            assert name == t['event_text'].strip(), (i, row['flattened_event_name'], t['event_text'])
            if name not in STAGES:
                continue
            duration = float(t['time_ms'])
            entry = totals.setdefault(name, {'rangeCount': 0, 'profiledDurationMs': 0., 'weightedSums': {}, 'validDurationMs': {}})
            entry['rangeCount'] += 1
            entry['profiledDurationMs'] += duration
            for key, value in row.items():
                if key == 'flattened_event_name':
                    continue
                try:
                    number = float(value)
                except (ValueError, TypeError):
                    continue
                if not math.isfinite(number):
                    continue
                entry['weightedSums'][key] = entry['weightedSums'].get(key, 0.) + duration * number
                entry['validDurationMs'][key] = entry['validDurationMs'].get(key, 0.) + duration
        assert i + 1 == len(times)
    for entry in totals.values():
        entry['metrics'] = {k: v / entry['validDurationMs'][k] for k, v in entry.pop('weightedSums').items() if entry['validDurationMs'][k] > 0}
        entry['metricCoverage'] = {k: v / entry['profiledDurationMs'] for k, v in entry.pop('validDurationMs').items()}
    result = {'run': run, 'warnings': warnings, 'stages': totals,
              'method': 'Time-weighted mean of each exported range metric. Duration and metric rows match in count and event name. Partial frame ranges allowed; aggregate stage metrics, not frame timing. No attribution of forward/reverse lanes.',
              'limitations': 'Periodic metric samples overlap short marker boundaries. In triage-6, the approximately 99us PM interval exceeds many individual gather/selection spans. Do not interpret mixed RT activity as ray tracing in these shaders. Prefer shader-attributed PC samples for stall fractions; no exact wall-time decomposition.'}
    (folder / 'hardware-summary.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    selected = ['GPUTrace.sm__throughput.avg.pct_of_peak_sustained_elapsed',
                'GPUTrace.l1tex__throughput.avg.pct_of_peak_sustained_elapsed',
                'GPUTrace.lts__throughput.avg.pct_of_peak_sustained_elapsed',
                'dram__sectors.avg.pct_of_peak_sustained_elapsed',
                'rtcore__cycles_executed.avg.pct_of_peak_sustained_elapsed',
                'tpc__warps_active_shader_cs_queue_sync_realtime.avg.pct_of_peak_sustained_elapsed',
                'tpc__sm_rf_registers_allocated_shader_cs_queue_sync_realtime.avg.pct_of_peak_sustained_elapsed']
    for stage, entry in totals.items():
        print(stage, entry['rangeCount'], round(entry['profiledDurationMs'], 3))
        for key in selected:
            if key in entry['metrics']:
                print(' ', key, round(entry['metrics'][key], 3))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run')
    parser.add_argument('--shaders', action='store_true')
    args = parser.parse_args()
    (analyze_shaders if args.shaders else main)(args.run)
