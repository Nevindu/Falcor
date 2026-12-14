import json,hashlib,shutil,subprocess,statistics
from pathlib import Path
R=Path(__file__).resolve().parents[2];O=R.parent/'benchmark_runs/interlaced-restir-overhead-quick/20261209T140406824435Z'
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
m=read(O/'manifest.json');checks={}
files={k:v for k,v in m['runtimeHashes'].items() if Path(k).suffix in ['.exe','.dll','.slang','.slangh']}
checks['runtimeFilesVerified']=len(files);checks['runtimeUnchanged']=all(sha(O/'runtime'/k)==v for k,v in files.items());assert checks['runtimeUnchanged']
checks['inputs']={n:sha(O/n) for n in ['cornell_box.pyscene','calibration.json']}
assert all(sha(Path(m['source'])/n)==v for n,v in checks['inputs'].items())
arms=['SV-native','SV-equal-targets','LF-TSSA6','LF-TSA3']
for a in arms:
 for r in range(3):
  j=O/f'{a}-{r}';c=read(j/'settings.json');p=read(j/'effective-properties.json');assert read(j/'completion.json')['complete']
  assert p['samplesPerPixel']==1 and p['maxSurfaceBounces']==6 and p['reSTIRPathTracingOptions']['useTemporalResampling']
  if a.startswith('LF'):
   lf=p['lightFieldOptions'];assert lf['interlacedViewMode']=='DiscreteNominal' and lf['interlacedReuseTarget']=='OwningChannel' and not lf['repurposing']
   assert lf['rounds']==(3 if a.endswith('6') else 2) and lf['epiNeighbors']==(6 if a.endswith('6') else 3)
  else:assert p['lightFieldOptions']['representation']=='Disabled' and p['reSTIRPathTracingOptions']['spatialNeighborCount']==3
  assert read(j/'camera.json')['aspectRatio']==.5625
checks['rechecks']={}
for a in arms[:2]:
 j=O/(a+'-recheck');assert read(j/'completion.json')['complete']
 checks['rechecks'][a]={c:statistics.median(read(j/(c+'-timing.json'))['ms'][16:56]) for c in ['static','moving']}
checks['workerNotes']=['Superseded initial worker attempts retained and excluded.','Full LF settings preserved when toggling profiling.','Single-view module recreated on sequence reset; LF history reset explicitly.','Later LF workers skip redundant same-value property assignment to avoid rebuilding programs; history reset and measured algorithms unchanged.','Native SV CV 7.6%/10.9%; large SV moving CV5.1%. One extra baseline replay retained separately; original three-repeat statistics remain headline.']
checks['scripts']={}
for p in Path(__file__).parent.glob('*quick_overhead.py'):
 shutil.copy2(p,O/p.name);checks['scripts'][p.name]=sha(p)
checks['gpu']=read(O/'SV-native-0/device.json')
checks['driver']=subprocess.check_output(['nvidia-smi','--query-gpu=name,driver_version','--format=csv,noheader'],text=True).strip()
(O/'audit.json').write_text(json.dumps(checks,indent=2))
with (O/'REPORT.md').open('a',encoding='utf-8') as f:
 f.write('\n\n## Validation and timing sensitivity\n\nRuntime binary/shader hashes and input hashes verified unchanged. Twelve planned timing jobs and eight 40-frame GPU captures completed. GPU: '+checks['driver']+'.\n\nBaseline variation exceeds the 5% gate for native SV (both conditions) and equal-target SV motion. Extra checks below are sensitivity runs, not replacements for inconvenient original measurements. Ratios should be treated as approximate; LF process CV is below1.2%.\n\n| Additional baseline check | Static ms | Moving ms |\n|---|---:|---:|\n')
 for a,x in checks['rechecks'].items():f.write(f"| {a} | {x['static']:.3f} | {x['moving']:.3f} |\n")
 f.write('\nOnly affected baselines were repeated to keep the benchmark short; this was not a second full paired campaign. See audit.json for provenance and worker corrections.\n')
print(json.dumps(checks['rechecks'],indent=2))
