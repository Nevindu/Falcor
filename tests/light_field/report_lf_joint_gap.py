"""Reduce native LF diagnostic captures; no new equal-time winner claims."""
import statistics as st
import numpy as np
import diagnose_lf_joint_gap as c

def main():
    out=c.OUT; ancestry=c.read(out/'ancestry.json');result={}
    for arm in c.ARMS:
        for depth in [1,2,3]:
            key=f'{arm}-r{depth}';a=c.read(out/f'quality/{key}/analysis.json')
            times=[];gpu=[];on=[]
            for rep in range(2):
                f=out/f'profile/{key}-{rep}';w=c.read(f/'wall-times.json');times.append(st.median(w['beforeMs']+w['afterMs']));on.append(st.mean(w['profiledMs']))
                p=c.read(f/'profile.json');assert p['frame_count']==32
                gpu.append({k[:-9]:st.mean(v['records']) for k,v in p['events'].items() if k.endswith('/gpu_time')})
            a['wallMs']=st.mean(times);a['processWallMediansMs']=times;a['profiledWallMs']=st.mean(on)
            a['gpuMs']={k:st.mean(g[k] for g in gpu) for k in gpu[0]}
            a['timeError']={k:a['wallMs']*st.mean(r[k]**2 for r in a['rows']) for k in ['RMSE','relRMSE','MAPE']}
            ar=[v for v in ancestry if v['arm']==arm and v['depth']==depth]
            a['neighbors']={k:st.mean(r[k] for r in ar) for k in ['selected','active','distinctAncestryProxy']}
            prev=c.read(out/(f'quality/{arm}-r{depth-1}/analysis.json' if depth>1 else 'quality/initial/analysis.json'))
            total={k:st.mean(r['statistics'][k] for r in a['rows']) for k in ['reuseForwardShifts','reuseForwardPositive','reuseReverseShifts','reuseReversePositive']}
            prior={k:st.mean(r['statistics'][k] for r in prev['rows']) if depth>1 else 0 for k in total}
            a['lastRoundCounters']={k:total[k]-prior[k] for k in total}
            result[key]=a
    c.write(out/'results.json',result)
    lines=['# LF one-tree reuse gap diagnostics','',
      'Cornell native 1440x2560, Point, full sampling, Hybrid, six neighbors, temporal off, primary emission separate and DI reused. Eight paired historical seeds, two fresh profile processes per method/depth. Diagnostic quality exports are untimed. Production sources are unchanged.','',
      '| Method | Rounds | Wall ms (profiler off) | RMSE | relRMSE | MAPE % | t RMSE² | t relRMSE² | t MAPE² |',
      '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for key,a in result.items():
        e=a['mean'];t=a['timeError'];lines.append(f"| {a['arm']} | {a['depth']} | {a['wallMs']:.3f} | {e['RMSE']:.6f} | {e['relRMSE']:.6f} | {100*e['MAPE']:.3f} | {t['RMSE']:.6f} | {t['relRMSE']:.6f} | {t['MAPE']:.6f} |")
    ini=c.read(out/'quality/initial/analysis.json');lines+=['',f"Initial-state diagnostic RMSE {ini['mean']['RMSE']:.6f}; relRMSE {ini['mean']['relRMSE']:.6f}; MAPE {100*ini['mean']['MAPE']:.3f}%. Initial-state bypass is not timed as a production zero-reuse configuration.",'',
      '| Method | Rounds | Direct variance | Indirect variance | Twice covariance | Full variance |','|---|---:|---:|---:|---:|---:|']
    for a in [ini,*result.values()]:
        v=a['variance'];lines.append(f"| {a['arm']} | {a['depth']} | {v['D']:.7f} | {v['I']:.7f} | {2*a['covariance']:.7f} | {v['F']:.7f} |")
    lines+=['','Direct includes retained primary emission and selected path length zero; indirect includes longer selected paths. This is a decomposition of the actual selected-reservoir estimator. Component variances contain final selection noise and are strongly anticorrelated; they must not be interpreted as independent DI/indirect noise floors. The sample-variance identity Var(F)=Var(D)+Var(I)+2Cov(D,I) is checked.','',
      '| Method | Round | Selected addresses / target | Active sources / target | Distinct ancestry proxy / target | Positive forward / active shifts |','|---|---:|---:|---:|---:|---:|']
    for a in result.values():
        n=a['neighbors'];s=a['lastRoundCounters'];lines.append(f"| {a['arm']} | {a['depth']} | {n['selected']:.3f} | {n['active']:.3f} | {n['distinctAncestryProxy']:.3f} | {s['reuseForwardPositive']/s['reuseForwardShifts']:.4f} |")
    lines+=['','Ancestry uses the initial RNG seed and path-length/NEE flags. It is a proxy, not a collision-free identity or a measure of all statistical dependence. Neighbor-prefix equality between shorter and three-round runs is checked for every captured seed.','',
      '| Method | Rounds | Initial trace GPU ms | Preselection GPU ms | Neighbor dispatch GPU ms | Shifts GPU ms | Gather GPU ms | Profiled wall ms |','|---|---:|---:|---:|---:|---:|---:|---:|']
    for a in result.values():
        g=a['gpuMs'];get=lambda suffix:sum(v for k,v in g.items() if k.endswith('/'+suffix))
        lines.append(f"| {a['arm']} | {a['depth']} | {get('tracePass'):.3f} | {get('LF weighted neighbor preselection'):.3f} | {get('LF neighbor selection'):.3f} | {get('LF path shifts'):.3f} | {get('LF reservoir gather'):.3f} | {a['profiledWallMs']:.3f} |")
    lines+=['','GPU stage scopes are instrumented and do not sum to the uninstrumented wall time; missing work includes initialization, resolve, barriers and dispatch gaps. They do not separate hardware memory stalls from computation or ray tracing. Full raw event records are retained.','',
       'All three-round diagnostic images replay the saved EPI/disk benchmark bitwise. Every quality output passes a CPU reservoir-plus-primary-emission resolve oracle. Errors use the existing 16,384-SPP Point reference, all physical LF channels, epsilon=.01*mean(reference). These paired diagnostic seeds are not held-out tuning validation. Historical PT time-MSE is about 0.45–0.47; any promising shorter-round configuration needs a new strict matched-PT benchmark before claiming a win.','']
    if (out/'conditional-components.json').exists():
        components=c.read(out/'conditional-components.json')
        lines+=['','## Conditional final-gather component check','',
            'Partitioning each weighted contribution by path length before final selection removes the artificial anticorrelation from the selected-path label. This is diagnostic output only; earlier reservoirs, proposals and RNG draws remain unchanged. The full conditional sum must reconstruct the ordinary scalar output within floating-point tolerance.','',
            '| Method | Direct variance | Indirect variance | Twice covariance | Full variance | Max full reconstruction error |','|---|---:|---:|---:|---:|---:|']
        for name,a in components.items():lines.append(f"| {name} | {a['directVariance']:.8f} | {a['indirectVariance']:.8f} | {2*a['covariance']:.8f} | {a['fullVariance']:.8f} | {a['maxReconstructionError']:.3g} |")
    (out/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8')
    print('\n'.join(lines[:14]))

if __name__=='__main__':main()
