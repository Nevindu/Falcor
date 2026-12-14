"""Consolidate saved quilt benchmark results without rendering or pooling runs."""
import json,html,os,hashlib
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'build/lf-quilt-lambertian-support';GLOSS=ROOT/'build/lf-quilt-glossy'
OUT=ROOT/'build/lf-quilt-consolidated/20261031';OUT.mkdir(parents=True,exist_ok=True)
SOURCES={}
def read(p):
 p=Path(p);j=json.loads(p.read_text(encoding='utf8'));SOURCES[str(p)]=dict(sha256=hashlib.sha256(p.read_bytes()).hexdigest(),data=j);return j
def link(p):return os.path.relpath(p,OUT).replace('\\','/')
def load(rel,gloss=False):
 p=(GLOSS if gloss else BASE)/rel/'analysis/summary.json';return read(p),p

def normalize(r,p,scene='Diffuse',seeds=16):
 label=r.get('schedule',r.get('arm',r.get('label',r.get('key','?'))))
 rgb=r.get('RGBMSE',r.get('MSE'));y=r.get('YMSE',r.get('luminanceMSE'))
 time=r.get('timeMs',r.get('medianMs',r.get('timing',{}).get('medianMs')))
 if time is None and 'meanSeconds' in r:time=r['meanSeconds']*1000
 return dict(configuration=label,timeMs=time,RGBMSE=rgb,YMSE=y,timeRGBMSE=time*rgb if time is not None and rgb is not None else None,timeYMSE=time*y if time is not None and y is not None else None,seeds=seeds,scene=scene,source=str(p),report=str(p.parent/'report.html'))
main=[]
for rel,keep in [('20261031/short-schedules-decoupled',None),('20261029/schedule-decoupled',None),('20261029/double-angular-decoupled',{'SAA','SSAA'}),('20261031/combined-sa-3plus3',None)]:
 j,p=load(rel)
 for r in j['rows']:
  v=normalize(r,p,seeds=8 if 'combined' in rel else 16);key=v['configuration']
  if keep and key not in keep:continue
  combined=key.startswith('SAx');schedule=('M' if key=='SAx1' else 'MMM') if combined else key
  v.update(configuration=schedule,rounds=len(schedule),angularSupport=8 if 'A' in schedule or combined else 0,neighborsPerRound='3S + 3A' if combined else '6',spatialRadiusPx=10,decoupled=True,referenceSPP=32768)
  main.append(v)
main.sort(key=lambda v:(v['rounds'],v['configuration']))
j,p=load('20261029/angular-support-decoupled');support=[]
for r in j['rows']:
 v=normalize(r,p);v.update(rounds=3,angularSupport=r['N'],angularNeighbors=r['K'] if r['N'] else 0,spatialNeighbors=6,neighborsPerRound='6,6,'+str(r['K']),referenceSPP=j['referenceSPP']);support.append(v)
gloss=[]
for rel in ['20261031-r020-short-schedules-decoupled','20261029-r020-ssa8-matched-pt','20261031-r020-combined-sa-3plus3']:
 j,p=load(rel,True)
 for r in j['rows']:
  if r.get('arm','').startswith('PT'):continue
  combined='combined-sa' in rel
  v=normalize(r,p,'Glossy r0.20',seeds=8 if combined else 16)
  if combined:v['configuration']='M' if r['arm']=='SAx1' else 'MMM'
  v.update(rounds=len(v['configuration']),angularSupport=8 if 'A' in v['configuration'] or combined else 0,neighborsPerRound='3S + 3A' if combined else '6',referenceSPP=j.get('referenceSPP',j.get('quality',{}).get('referenceSPP')),status=j['status']);gloss.append(v)
matched=[]
for rel,g in [('20261029/ssa8-decoupled-matched-pt',False),('20261029/sss-decoupled-matched-pt',False),('20261029-r020-ssa8-matched-pt',True)]:
 j,p=load(rel,g)
 for r in j['rows']:
  v=normalize(r,p,'Glossy r0.20' if g else 'Diffuse');v['configuration']=r.get('label',v['configuration']).replace('\ufffd','—');v['campaign']=rel;v['referenceSPP']=j['referenceSPP'];matched.append(v)
archive=[]
for p in (BASE/'20261028').rglob('summary.json'):
 if p.parent.name!='analysis':continue
 j=read(p)
 if 'rows' in j:
  for r in j['rows']:
   v=normalize(r,p,seeds=None);v['campaign']=str(p.relative_to(BASE).parent.parent);v['protocol']='Offline accumulated 32-tree; time is total render ms' if 'offline5s' in str(p) else 'Historical coupled shading; see source protocol';archive.append(v)
# Full inventory keeps diagnostic/correlation reports and early material/sampler experiments accessible.
inventory=[]
for folder in sorted((ROOT/'build').glob('*quilt*')):
 if folder==OUT.parent:continue
 for p in list(folder.rglob('report.html'))+list(folder.rglob('report.md')):
  inventory.append(dict(path=str(p),label=str(p.relative_to(ROOT/'build'))))
# Temporal motion summaries have a different aggregation and are preserved in their native form.
early=[]
for folder in sorted((ROOT/'build').glob('*quilt*')):
 if folder in [BASE,GLOSS,OUT.parent]:continue
 for p in folder.glob('*/summary.json'):
  early.append(dict(source=str(p),data=read(p)))
temporal=read(BASE/'20261028/tssa8-motion-1tree/analysis/summary.json')
result=dict(createdDate='2026-10-31',mainDiffuse=main,supportSweep=support,glossy=gloss,matchedPT=matched,historicalCoupledRows=archive,temporalMotionSummary=temporal,reportInventory=inventory,earlyNativeSummaries=early,sources=SOURCES,notes=['No rendering, no averaging across campaigns, no new cross-campaign significance tests.','M denotes one combined 3S+3A merge; SA denotes two sequential six-neighbor rounds.','Main diffuse rows: one tree, decoupled on, temporal off, R10, 4092-square quilt,66 views,18.409167mm/view, separated emission,32k reference.','Main combined rows use8 seeds; other main rows16. Runtime variants and timing sessions differ.','SSA duplicates use the schedule campaign in the main table; alternate timing measurements remain in their original tables.','Glossy reuse results remain provisional due failed strict transport checks.'])
(OUT/'results.json').write_text(json.dumps(result,indent=2),encoding='utf8')

def fmt(v):
 if v is None:return '—'
 if isinstance(v,float):return f'{v:.6f}'
 return html.escape(str(v))
def table(rows,extra=()):
 cols=[('configuration','Configuration'),*extra,('timeMs','Time ms'),('RGBMSE','RGB MSE'),('YMSE','Y MSE'),('timeRGBMSE','ms × RGB MSE'),('timeYMSE','ms × Y MSE')]
 t='<div class="scroll"><table><thead><tr>'+''.join('<th>'+b+'</th>' for a,b in cols)+'<th>Source</th></tr></thead><tbody>'
 for r in rows:
  t+='<tr>'+''.join('<td>'+fmt(r.get(k))+'</td>' for k,_ in cols)+f'<td><a href="{html.escape(link(r["report"]))}">report</a></td></tr>'
 return t+'</tbody></table></div>'
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
fig,axes=plt.subplots(1,2,figsize=(13,5),layout='constrained')
for ax,key,title in zip(axes,['RGBMSE','YMSE'],['RGB error','Rec.709 luminance error']):
 for r in main:
  color='#c43a39' if 'M' in r['configuration'] else '#2166a5'
  ax.scatter(r['timeMs'],r[key],color=color,s=45)
  positions={'RGBMSE':{'ASS':(90,.0098),'MMM':(73,.0093),'SAA':(89,.0114),'SAS':(90,.0088)},'YMSE':{'ASS':(90,.0039),'MMM':(72,.0035),'SAA':(92,.0034),'SAS':(89,.0029)}}
  if r['configuration'] in positions[key]:ax.annotate(r['configuration'],(r['timeMs'],r[key]),xytext=positions[key][r['configuration']],textcoords='data',fontsize=9,arrowprops=dict(arrowstyle='-',color='#888',lw=.6))
  else:ax.annotate(r['configuration'],(r['timeMs'],r[key]),xytext=(4,5),textcoords='offset points',fontsize=9)
 ax.set_yscale('log');ax.set_xlabel('Frame time (ms)');ax.set_ylabel('MSE (log scale)');ax.set_title(title);ax.grid(alpha=.2)
fig.savefig(OUT/'diffuse-cost-error.png',dpi=160);plt.close(fig)
nav=' · '.join(f'<a href="#{k}">{t}</a>' for k,t in [('main','Diffuse schedules'),('support','Support / count'),('glossy','Glossy'),('matched','Matched PT'),('historical','Coupled history'),('inventory','All reports')])
h=f'''<!doctype html><html><head><meta charset="utf-8"><title>Quilt reuse — consolidated results</title><style>body{{font:16px/1.55 system-ui;margin:30px auto;max-width:1550px;padding:0 24px;color:#203044}}h1{{font-size:32px}}table{{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums;font-size:14px}}th,td{{padding:9px;text-align:right;border-bottom:1px solid #ddd;white-space:nowrap}}td:first-child,th:first-child{{text-align:left}}thead{{background:#edf2f6}}.scroll{{overflow:auto}}.note{{background:#fff3d9;padding:14px}}img{{max-width:100%}}nav{{position:sticky;top:0;background:white;padding:12px 0;border-bottom:1px solid #ddd}}input{{padding:10px;width:min(600px,90%)}}section{{margin-top:35px}}a{{color:#17649b}}</style></head><body><h1>Quilt reuse: consolidated results</h1><p>Saved results through31 October2026. No new rendering. <a href="results.json">Complete data and source snapshots</a> · <a href="diffuse-cost-error.png">Cost/error plot</a></p><nav>{nav}</nav><p><b>S</b>: one same-view disk round. <b>A</b>: one pure-EPI angular round. <b>M</b>: one combined round with3 spatial+3 angular neighbors. <b>SA</b> means two sequential rounds; <b>MMM</b> means three combined rounds.</p><p class="note">These are reported campaign means, not one jointly randomized experiment. Do not interpret small differences between campaigns as statistically established. Timings come from separate sessions; seed counts/runtime variants can differ. Time×MSE is an efficiency diagnostic, not a new matched-time rendering. Existing paired tests remain in their source reports.</p><input id="filter" placeholder="Filter table rows or report links…" aria-label="Filter results">
<section id="main"><h2>Diffuse Cornell — schedule and round comparison</h2><p>One tree, decoupled shading on, temporal/denoising/accumulation off.4092×4092 quilt,66 views,18.409167mm/view; Lambertian non-light surfaces and emission-only light. Spatial radius10px; angular support8 other eligible views. S/A use6 neighbors per round; M uses3+3. Linear HDR errors exclude primary emission; full-quilt denominator. Existing32,768spp reference. Main SSA/SSS rows use schedule-campaign timings, not averages of repeated measurements.</p>{table(main,[('rounds','Rounds'),('angularSupport','Angular support'),('neighborsPerRound','Neighbors / round'),('seeds','Seeds')])}<img src="diffuse-cost-error.png" alt="Diffuse cost versus RGB and luminance MSE"><p>Descriptively, MMM sits between SSS and SSA in error at similar frame time. This does not establish a paired advantage: MMM used8 seeds and a newer sampler implementation. SSAA has lower luminance MSE than SSA but higher RGB MSE and costs a fourth round.</p></section>
<section id="support"><h2>Diffuse Cornell — angular support and count sweep</h2><p>Three rounds. SSA keeps6 neighbors in each spatial round; the last angular round uses K neighbors from support N. SSS is the spatial control. Rows reused across campaigns are not independent replications.</p>{table(support,[('angularSupport','N: other views'),('angularNeighbors','K: angular neighbors'),('neighborsPerRound','Neighbors by round')])}</section>
<section id="glossy"><h2>Glossy Cornell — schedule comparison</h2><p class="note">Roughness0.20, metallic0, IOR1.5; emission-only light. Decoupled shading on,1 tree, temporal off,16 seeds for S/A/SS/SA/SSA and8 seeds for M/MMM,16,384spp reference. Reuse results are provisional: known strict transport identity/inverse failures remain. Do not merge these with diffuse results.</p>{table(gloss,[('rounds','Rounds'),('angularSupport','Angular support'),('neighborsPerRound','Neighbors / round'),('seeds','Seeds')])}</section>
<section id="matched"><h2>Matched-PT comparisons</h2><p>Each source report defines its timing bracket and reference. The coupled SSA row is retained only as an explicitly labeled shading control. Reference refinements can make repeated SSA/SSS error values differ slightly from the schedule tables.</p>{table(matched,[('scene','Scene'),('referenceSPP','Reference spp')])}</section>
<section id="historical"><h2>Historical coupled-shading results</h2><p>Preserved separately. These earlier runs differ in reference quality, seeds, timing sessions, and sometimes number of trees/accumulation. Missing luminance metrics are left blank rather than inferred. Repeated rows can reuse the same quality captures with freshly measured timings. Offline rows show total render milliseconds, not single-frame time.</p>{table(archive,[('campaign','Campaign'),('protocol','Protocol')])}<p><a href="{link(BASE/'20261028/tssa8-motion-1tree/analysis/report.html')}">Temporal moving-camera experiment</a> uses trajectory/checkpoint aggregation and is retained separately in results.json. <a href="{link(BASE/'20261028/non-temporal-luminance-analysis/report.html')}">Historical non-temporal luminance reanalysis</a>.</p></section>
<section id="inventory"><h2>All saved quilt reports</h2><p>Includes earlier disk×views/pure-EPI experiments, correlation, geometry/transport investigations, temporal validation and qualitative images. Their original materials, sampling rules and protocols remain authoritative.</p><ul>'''
for item in inventory:h+=f'<li class="entry"><a href="{html.escape(link(item["path"]))}">{html.escape(item["label"])}</a></li>'
h+='</ul><h3>Earlier native summary data</h3><p>Preserved with original metric names and units; these include earlier materials and sampler policies. Do not pool with the diffuse decoupled tables.</p>'+''.join('<details><summary>'+html.escape(str(Path(e['source']).relative_to(ROOT/'build')))+'</summary><pre style="white-space:pre-wrap">'+html.escape(json.dumps(e['data'],indent=2))+'</pre></details>' for e in early)
h+='''</section><script>document.querySelector('#filter').addEventListener('input',e=>{const q=e.target.value.toLowerCase();document.querySelectorAll('tbody tr,.entry').forEach(r=>r.hidden=!r.textContent.toLowerCase().includes(q));});</script></body></html>'''
(OUT/'report.html').write_text(h,encoding='utf8')
# Local artifacts and arithmetic audit.
import re
links=re.findall(r'(?:href|src)="([^"]+)"',h)
for x in links:
 if not x.startswith('#'):assert (OUT/x).exists(),x
assert len(main)==12 and len(support)==12 and len(gloss)==7
for row in main+support+gloss+matched:
 assert row['timeMs']>0 and row['RGBMSE']>=0
 assert abs(row['timeRGBMSE']-row['timeMs']*row['RGBMSE'])<1e-12
qa=dict(passed=True,mainConfigurations=len(main),supportRows=len(support),glossyConfigurations=len(gloss),matchedRows=len(matched),historicalRows=len(archive),reportsIndexed=len(inventory),sourceJSONs=len(SOURCES),localLinksChecked=len(links),noNewRendering=True)
(OUT/'qa.json').write_text(json.dumps(qa,indent=2));print(json.dumps(qa,indent=2))
print(json.dumps(main,indent=2))
