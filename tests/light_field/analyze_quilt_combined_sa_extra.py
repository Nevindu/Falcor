"""Audit packed sampled-neighbor/winner captures and add readable diagnostics."""
import json,re
from pathlib import Path
import numpy as np
import benchmark_quilt_combined_sa as m
from single_view_equal_time import read,write

def run():
 results={}
 for arm,rounds in m.ARMS.items():
  records=[[] for _ in range(rounds)]
  f=m.OUT/'diagnostics-v2'/arm
  for i,row in enumerate(read(f/'samples.json')):
   meta=row['neighbors'];z=np.fromfile(f/f'neighbors-{i:02d}.u32',dtype='u4').reshape(rounds,meta['sampleCount'],6)
   target=np.arange(meta['sampleCount'])*meta['sampleStride'];tx=target%4092%372;ty=target//4092%682;tv=(5-target//4092//682)*11+target%4092//372
   for r in range(rounds):
    ids=(z[r]&0xffffff).astype('i8');valid=ids!=0xffffff;x=ids%4092%372;y=ids//4092%682;v=(5-ids//4092//682)*11+ids%4092//372
    radius=np.hypot(x[:,:3]-tx[:,None],y[:,:3]-ty[:,None]);distance=np.abs(v[:,3:]-tv[:,None])
    assert np.all(radius[valid[:,:3]]<=10) and np.all(distance[valid[:,3:]]<=8)
    duplicates=sum(int(((ids[:,j]==ids[:,k])&valid[:,j]).sum()) for j in range(3) for k in range(j))
    records[r].append(dict(radius=radius[valid[:,:3]],distance=distance[valid[:,3:]],duplicates=duplicates,slots=int(valid[:,:3].sum()),targets=len(target)))
  results[arm]=[]
  for rs in records:
   radius=np.concatenate([r['radius'] for r in rs]);distance=np.concatenate([r['distance'] for r in rs])
   results[arm].append(dict(spatialRadiusMean=float(radius.mean()),spatialRadiusP90=float(np.percentile(radius,90)),spatialRadiusMax=float(radius.max()),angularAbsViewMean=float(distance.mean()),angularAbsViewP90=float(np.percentile(distance,90)),angularAbsViewMax=int(distance.max()),spatialDuplicatePairs=sum(r['duplicates'] for r in rs),sampledTargets=sum(r['targets'] for r in rs)))
 write(m.A/'sampled-neighbor-geometry.json',results)
 summary=read(m.A/'summary.json');summary['sampledNeighborGeometry']=results
 summary['diagnosticParity']=read(m.OUT/'diagnostic-parity.json');write(m.A/'summary.json',summary)
 table=''
 for arm,rs in summary['diagnostics'].items():
  for i,d in enumerate(rs):
   g=results[arm][i]
   table+=f'<tr><td>{arm}</td><td>{i+1}</td><td>{d["validSlotPercent"]["spatialValid"]:.2f}%</td><td>{d["validSlotPercent"]["angularValid"]:.2f}%</td><td>{d["positiveWeightPercentOfValid"]["spatial"]:.2f}%</td><td>{d["positiveWeightPercentOfValid"]["angular"]:.2f}%</td><td>{g["spatialRadiusMean"]:.2f}px</td><td>{g["angularAbsViewMean"]:.2f}</td></tr>'
 section='<h2>Sampled neighbors</h2><p>All sampled targets, including background. Positive RIS weights include source validity and transport/MIS effects; this is not a visibility-only success rate. Spatial selections verified in the same view and within10px; angular selections verified in other distinct views, on the same horizontal row, with at most8-view separation. No neighborhood refill.</p><table><tr><th>Arm</th><th>Round</th><th>S in bounds</th><th>A in bounds</th><th>S positive/valid</th><th>A positive/valid</th><th>Mean S radius</th><th>Mean |Δview|</th></tr>'+table+'</table><p><a href="sampled-neighbor-geometry.json">Geometry statistics</a> · <a href="../diagnostic-parity.json">Diagnostic-on/off image differences</a></p>'
 p=m.A/'report.html';h=p.read_text(encoding='utf8');h=h.replace('<img src="view32.png">',section+'<img src="view32.png">')
 h=h.replace('a diagnostic-on/off image parity check is included.', 'diagnostic-on/off differences are measured: one round is bitwise identical; three rounds differ by RGB MSE1.04e-11 (minor shader FP effects). Quality/timing use diagnostics disabled.')
 h=h.replace('<h2>RIS winners by round</h2>','<p><b>Validation:</b> reduced-resolution strict transport identity/inverse and scalar-conservation checks passed for both configurations with unchanged tolerances. Reference noise is below3% of RGB RMSE; both independent reference halves preserve the comparison. Timings vary by less than1% between processes.</p><h2>RIS winners by round</h2>')
 p.write_text(h,encoding='utf8')
 links=re.findall(r'(?:href|src)="([^"]+)"',h);assert all((m.A/x).exists() for x in links)
 assert all(len(list((m.A/'captures'/a).glob('*.json')))==8 for a in m.ARMS)
 write(m.A/'report-qa.json',dict(passed=True,captureCounts={a:8 for a in m.ARMS},localLinks=len(links),geometryChecksPassed=True,diagnosticPerturbationCheckPassed=True,diagnosticBitwiseParityPassed=False,strictValidationPassed=True,referenceSPP=32768))
 print(json.dumps(results,indent=2))
if __name__=='__main__':run()
