"""Held-out confirmation of the historically screened 4-tree/6-neighbor/2-round EPI candidate."""
import copy,shutil
from pathlib import Path
import numpy as np
import benchmark_lf_current_equal_time as b
PARENT=b.O;SCREEN=b.R/'build/lf-four-tree-reuse-screen/20261014';b.O=PARENT/'two-round-confirmation';O=b.O
O.mkdir(parents=True,exist_ok=True)
if not (O/'manifest.json').exists():
 c=b.read(PARENT/'configs.json');c['epi']['options']['lightFieldOptions']['rounds']=2;c.pop('disk');b.write(O/'configs.json',c)
 shutil.copy2(PARENT/'worker.py',O/'worker.py');m=b.read(PARENT/'manifest.json');m.update(status='prepared',arms=['epi'],ptPilotSPP=20,settings='Native Cornell1440x2560;4trees;2rounds;6neighbors;uniformEPI8x3;Point/Hybrid;fullsampling;primaryemissionseparate;DIreused;temporaloff.',selection='Chosen on four historical screening seeds, then confirmed on the eight held-out seeds from the three-round campaign. No tuning on this candidate holdout.',parent=str(PARENT));b.write(O/'manifest.json',m)
if not (O/'validation.json').exists():
 f=b.launch('validation/epi',b.cfg('epi',seeds=[100000]));x=b.read(f/'samples.json')[0];old=SCREEN/'quality/k6-r2';y=b.read(old/'samples.json')[0]
 assert np.array_equal(b.rgb(f/x['image']).view('u4'),b.rgb(old/y['image']).view('u4'))
 assert b.read(PARENT/'validation.json')['passed'];b.write(O/'validation.json',dict(passed=True,twoRoundScreenReplayBitwise=True,ptReferenceValidation=str(PARENT/'validation.json')))
b.run()
