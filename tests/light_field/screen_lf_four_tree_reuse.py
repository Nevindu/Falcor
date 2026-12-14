"""Conditional four-tree reuse-budget screen, historical tuning seeds only."""
import copy,statistics as st
from pathlib import Path
import numpy as np
import benchmark_lf_current_equal_time as b
R=b.R;O=R/'build/lf-four-tree-reuse-screen/20261014';EQ=b.O
SEEDS=[100000+104729*i for i in range(4)]

def run():
 b.O=O;O.mkdir(parents=True,exist_ok=True)
 if not (O/'configs.json').exists():
  base=b.read(EQ/'configs.json')['epi'];configs={}
  for name,k,rounds in [('k6-r3',6,3),('k6-r2',6,2),('k3-r3',3,3)]:
   c=copy.deepcopy(base);c['options']['lightFieldOptions'].update(epiNeighbors=k,rounds=rounds);configs[name]=c
  b.write(O/'configs.json',configs);(O/'worker.py').write_bytes((EQ/'worker.py').read_bytes())
  m=b.read(EQ/'manifest.json');m.update(status='screening',heldOut=False,seeds=SEEDS,screen='Four-tree EPI k6r3 vs k6r2 vs k3r3. Four historical tuning seeds. Two reversed-order timing processes per arm, no new PT matching.');b.write(O/'manifest.json',m)
 arms=['k6-r3','k6-r2','k3-r3']
 for a in arms:b.timer(a,'screen',0)
 for a in arms:b.launch('quality/'+a,b.cfg(a,seeds=SEEDS+[SEEDS[0]]))
 for a in arms[::-1]:b.timer(a,'screen',1)
 m=b.read(O/'manifest.json');ref=np.load(m['reference']).astype('f8');eps=.01*ref.mean();res={}
 historic=R/'build/lf-shift-sharing/20261014/native/quality/production-0';historicrows=b.read(historic/'samples.json')
 for a in arms:
  f=O/'quality'/a;samples=b.read(f/'samples.json');assert len(samples)==5
  assert np.array_equal(b.rgb(f/samples[0]['image']).view('u4'),b.rgb(f/samples[-1]['image']).view('u4'))
  rows=[]
  for i,s in enumerate(samples[:-1]):
   im=b.rgb(f/s['image'])
   if a=='k6-r3':assert np.array_equal(im.view('u4'),b.rgb(historic/historicrows[i]['image']).view('u4'))
   err=im.astype('f8')-ref;rows.append(dict(seed=s['seed'],RMSE=float(np.sqrt(np.mean(err**2))),relRMSE=float(np.sqrt(np.mean((err/(ref+eps))**2))),MAPE=float(np.mean(abs(err)/(ref+eps)))))
  times=[b.timer(a,'screen',i) for i in range(2)];t=st.mean(times)
  res[a]=dict(frameMs=t,processMedians=times,errors=rows,means={k:st.mean(r[k] for r in rows) for k in b.METRICS},timeError={k:t*st.mean(r[k]**2 for r in rows) for k in b.METRICS})
 for a in arms:res[a]['timeErrorRatioToBaseline']={k:res[a]['timeError'][k]/res['k6-r3']['timeError'][k] for k in b.METRICS}
 for p,h in m['runtimeHashes'].items():assert b.sha(b.BASE/'runtime'/p)==h,p
 b.write(O/'results.json',res);m.update(status='complete',runtimeUnchanged=True,baselineHistoricalBitwise=True);b.write(O/'manifest.json',m)
 lines=['Four-tree EPI reuse-budget screening','',m['screen'],'','Native Cornell Point/Hybrid, full sampling, uniform eight-bin/three-row EPI, primary emission separated and direct lighting reused. Temporal off. Four historical seeds used for screening, not new held-out confirmation.','', '| Configuration | Frame ms | RMSE | relRMSE | MAPE % | t RMSE² | t relRMSE² | t MAPE² |','|---|---:|---:|---:|---:|---:|---:|---:|']
 for a,x in res.items():
  e=x['means'];t=x['timeError'];lines.append(f"| {a} | {x['frameMs']:.3f} | {e['RMSE']:.6f} | {e['relRMSE']:.6f} | {100*e['MAPE']:.3f} | {t['RMSE']:.6f} | {t['relRMSE']:.6f} | {t['MAPE']:.6f} |")
 lines+=['','Full-illumination physical-subpixel formulas and reference unchanged. Deterministic first-seed replay passed every arm; baseline images match all four archived production seeds bitwise. Effective configuration, camera and device audited. Timing excludes profiler/captures/statistics readback. No production edits or additional matched-PT claims.','',str({a:x['timeErrorRatioToBaseline'] for a,x in res.items()})]
 (O/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8');print('\n'.join(lines),flush=True)
if __name__=='__main__':run()
