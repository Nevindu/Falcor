"""Focused Compact/Fused comparison: ownership, quilt slots, and recursive glass.

Uses the existing transport tolerance; shader fusion may change FP32 rounding.
This is not a convergence or complete acceptance campaign.
"""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import numpy as np
import OpenEXR

root = Path(__file__).resolve().parents[2]
out = root / 'build/lf-validation' / ('reuse-compare-' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ'))
out.mkdir(exist_ok=False)
print('REUSE_COMPARE_DIRECTORY', out, flush=True)
cases = {
    'unequal-joint': dict(REPURPOSE=1, ANCHOR_WEIGHTS='[1,3,7]', NEIGHBORS='JointSpatioAngular', ROUNDS=3),
    'quilt16': dict(REPRESENTATION='Quilt', WIDTH=88, HEIGHT=48, REPURPOSE=0, ROUNDS=1,
        NEIGHBORS='CombinedSpatioAngular', SPATIAL_NEIGHBORS=8, ANGULAR_NEIGHBORS=8),
    'recursive-glass': dict(REPURPOSE=0, ROUNDS=3, NEIGHBORS='CombinedSpatioAngular', FRAMES=12,
        SCENE='light_field/validation_glass.pyscene'),
}
report=[]
for case, overrides in cases.items():
    captures=[]
    frame_stats=[]
    for schedule in ['Compact', 'Fused']:
        directory=out/case/schedule
        directory.mkdir(parents=True)
        settings=dict(RESTIR=1, FILTER='Gaussian', SHIFT='Hybrid', VALIDATE_TRANSPORT=1,
            ADVANCE_SEED=1, FRAMES=3, TEMPORAL=1, WIDTH=64, HEIGHT=32, REUSE_SCHEDULE=schedule, OUTPUT=str(directory))
        settings.update(overrides)
        env={k:v for k,v in os.environ.items() if not k.startswith('LF_')}
        env.update({'LF_'+k: str(v) for k,v in settings.items()})
        (directory/'configuration.json').write_text(json.dumps(settings,indent=2))
        with (directory/'process.log').open('w') as log:
            result=subprocess.run([str(root/'build/windows-ninja-msvc/bin/Release/Mogwai.exe'), '--headless',
                '--device-type','vulkan','--script',str(root/'tests/light_field/render_validation.py')],
                cwd=root,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=300)
        assert result.returncode == 0, directory/'process.log'
        image=next(iter(OpenEXR.File(str(next(directory.glob('*PathTracer.color*.exr')))).channels().values())).pixels
        assert np.isfinite(image).all() and np.any(image>0) and np.all(image>=0)
        captures.append(image)
        frame_stats.append(json.loads((directory/'frame-statistics.json').read_text()))
        print(case,schedule,'transport PASS',flush=True)
    error=np.abs(captures[1]-captures[0])
    tolerance=1e-5+1e-3*np.abs(captures[0])
    assert np.all(error<=tolerance), (case,float(np.max(error/tolerance)))
    assert len(frame_stats[0])==len(frame_stats[1])
    for a,b in zip(*frame_stats):
        for key,value in a.items():
            if key.endswith('Bytes') or key=='queueCapacity' or 'Dispatches' in key: continue
            assert b[key]==value, (case,key,value,b[key])
    report.append(dict(case=case,passed=True,exactHDR=bool(np.array_equal(*captures)),
        maximumError=float(error.max()), maximumToleranceFraction=float(np.max(error/tolerance)),
        exactEventCounters=True,transportPassedBothSchedules=True,processesReaped=True))
    (out/'report.json').write_text(json.dumps(report,indent=2))
    print(case,'COMPARE PASS',flush=True)
