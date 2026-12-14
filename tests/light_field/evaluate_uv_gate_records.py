"""Evaluate gates in their actual order: incoming forward, outgoing inverse PDF."""
import argparse,json
from pathlib import Path
import numpy as np
from single_view_equal_time import read,write

def run(root):
    data=np.load(root/'gate/analysis/gate-records.npz');rows=[]
    for target,arr in zip(data['targets'],data['words'][0]):
        f=arr.view('<f4');steps=[]
        for step in range(8):
            k=144+32*step
            if not arr[k+10]:break
            primary=float(f[k+21]);threshold=float(f[k+22]);incoming=float(f[k+9]);forward=float(f[k+24])
            invgeom=float(f[k+25])*incoming;last=not bool(arr[k+19])
            outgoing=float(f[k+32+9]) if not last and step<7 else None
            regular=min(forward,invgeom/outgoing)/primary if outgoing and outgoing>0 else None
            light=min(forward,float(f[k+26]))/primary
            steps.append(dict(vertex=int(arr[k+10]),previousRough=bool(arr[k+11]),incomingPDF=incoming,outgoingPDF=outgoing,
                normalizedForward=forward/primary,normalizedRegularInverse=invgeom/outgoing/primary if outgoing else None,
                normalizedRegularMinimum=regular,normalizedLightMinimum=light,sampledThreshold=threshold,
                regularFootprintPass=regular>=threshold if regular is not None else None,
                roughnessPass=bool(arr[k+11]),lightFootprintPass=light>=threshold,
                maximumConfiguredRegularThreshold=.020*regular/threshold if regular is not None else None,
                maximumConfiguredLightThreshold=.020*light/threshold,
                radiance=f[k+13:k+16].tolist()))
        rows.append(dict(target=int(target),steps=steps))
    result=dict(rows=rows,selectedLowerFootprint=.0001,baselineConfiguredFootprint=.020,
        units='Configuration is a percentage; host divides by100 before shader jitter. Sigma remains20% relative.',
        correction='Initial gates.json logged inverse footprint using incoming PDF. Regular reconnection is evaluated AFTER scattering and uses outgoing PDF. This file supersedes those regularFootprintPass/regularNormalizedFootprint fields. Light fallback correctly uses diffuse pseudo-PDF.',
        reason='Largest bright target13575976 needs configured footprint below approximately0.0002 for ordinary reconnection.0.005 would not open that gate.0.0001 is the diagnostic lower setting, not an asserted optimal/default setting.',
        evidence='Outgoing PDFs are read from the next recorded segment on the exact identity-replayed path. Full HDR parity and path identity passed. This predicts path eligibility, not success at a different target.')
    write(root/'gate/analysis/gate-evaluation.json',result)
    page='<html><meta charset="utf-8"><title>Glossy outlier reconnection gates</title><style>body{font:16px system-ui;margin:30px auto;max-width:1150px}td,th{padding:8px;border-bottom:1px solid #ccc;text-align:right}</style><h1>Why the bright paths use full replay</h1><p>Eight known outliers, seed28334838. Instrumented HDR matches the endpoint-consistent control bitwise; identity replay matches the stored path. These are selected outliers, not a population-frequency estimate.</p><p>Regular reconnection checks the incoming segment forward footprint and the inverse geometry factor divided by the newly sampled <b>outgoing</b> PDF. The previous lobe must also qualify as rough. Light reconnection instead uses a diffuse pseudo-PDF for the inverse term.</p><p>Configured baseline footprint0.020 is divided by100 before20% relative jitter. The largest outlier requires a configured value below0.000198;0.005 would still reject it. The exploratory lower setting is0.0001. Materials stay at roughness0.20.</p><table><tr><th>Target</th><th>Segment</th><th>Previous rough?</th><th>Outgoing PDF</th><th>Max configured footprint for regular reconnection</th><th>Max configured footprint for light reconnection</th></tr>'
    for row in rows:
        for s in row['steps']:
            outgoing='—' if s['outgoingPDF'] is None else f"{s['outgoingPDF']:.5g}"
            regular='—' if s['maximumConfiguredRegularThreshold'] is None else f"{s['maximumConfiguredRegularThreshold']:.7g}"
            page+=f'<tr><td>{row["target"]}</td><td>{s["vertex"]}</td><td>{s["roughnessPass"]}</td><td>{outgoing}</td><td>{regular}</td><td>{s["maximumConfiguredLightThreshold"]:.7g}</td></tr>'
    page+='</table><p>Light-gate values are diagnostic hypothetical tests at every hit; only the terminal emissive hit actually uses that fallback. A threshold prediction does not establish that shifting to another target succeeds or has low variance.</p><p><a href="gate-evaluation.json">Evaluated gates</a> · <a href="gate-records.npz">Raw GPU records</a> · <a href="../completion.json">Parity evidence</a></p>'
    (root/'gate/analysis/report.html').write_text(page,encoding='utf8')
    for r in rows:print(r['target'],[(s['maximumConfiguredRegularThreshold'],s['roughnessPass'],s['maximumConfiguredLightThreshold']) for s in r['steps']],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);run(p.parse_args().out)
