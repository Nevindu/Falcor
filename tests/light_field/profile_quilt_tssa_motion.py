"""Prepare or explicitly run diagnostic GPU scopes for the frozen TSSA trajectory.

Default is prepare only. Never used for clean equal-time matching; no images.
"""
import argparse
from datetime import datetime, timezone
from pathlib import Path
import shutil

from benchmark_quilt_tssa_motion import OUT as CAMPAIGN, RUNTIME, Experiment, SEEDS
from single_view_equal_time import read, write, sha

OUT=CAMPAIGN/'analysis/red-speckle-investigation/profiles'
MARKER='\nif reference:\n    pose('
TAIL='''
# Diagnostic timestamp scopes only. The exact benchmark camera/seed sequence
# follows disposable warmup and a reservoir reset. No image/readback is made
# inside the capture interval.
assert cfg['phase']=='profile' and cfg['arm']=='TSSA-8'
assert cfg['options']['samplesPerPixel']==1
assert cfg['options']['lightFieldOptions']['rounds']==3
m.profiler.enabled=True
started=time.perf_counter();i=0
while time.perf_counter()-started<2 or i<24:
    estimate(700000+7919*i,1+i%24);i+=1
seed=cfg['seeds'][0]
pose(0);renderer.reset();times=[];positions=[]
for frame in range(93):
    if frame==60:m.profiler.start_capture(33)
    times.append(estimate(frame_seed(seed,frame),offset(frame)))
    positions.append(xyz(camera.position))
profile=m.profiler.end_capture()
m.profiler.enabled=False
assert profile['frame_count']==32,profile['frame_count']
save('profile.json',profile)
save('profile-protocol.json',dict(seed=seed,trajectoryFrames=list(range(93)),
    cameraPositions=positions,profilerCaptureInvocations=[60,92],GPURecordFrames=[60,91],
    expectedRecords=32,actualRecords=profile['frame_count'],warmupFrames=i,
    perFrameInstrumentedWallMs=times,
    note='GPU queries arrive one frame late. First callback is skipped and frame 92 drains frame 91. GPU scopes are inclusive/nested; do not add parent and child times. Instrumented wall times are NOT the matched-time benchmark. No images, statistics readback, or scoring during capture.'))
save('statistics-after-capture.json',renderer.readLightFieldStatistics())
save('completion.json',dict(complete=True));print('TSSA_PROFILE_DONE',flush=True);exit()
'''


def prepare():
    parent=read(CAMPAIGN/'manifest.json')
    Experiment(parent).check_runtime()
    source=(CAMPAIGN/'worker.py').read_text()
    assert source.count(MARKER)==1
    worker=source.split(MARKER)[0]+'\n'+TAIL
    compile(worker,'profile-worker.py','exec')
    OUT.mkdir(parents=True,exist_ok=True)
    manifest_path=OUT/'manifest.json'
    if manifest_path.exists():
        manifest=read(manifest_path)
        assert manifest['helperSHA256']==sha(Path(__file__))
        assert (OUT/'worker.py').read_text()==worker
        for name,digest in manifest['inputs'].items():assert sha(OUT/name)==digest
        return parent,manifest
    (OUT/'worker.py').write_text(worker,encoding='utf-8')
    for name in ['cornell_box.pyscene','calibration.json']:shutil.copy2(CAMPAIGN/name,OUT/name)
    manifest=dict(createdUTC=datetime.now(timezone.utc).isoformat(),helperSHA256=sha(Path(__file__)),
        inputs={name:sha(OUT/name) for name in ['worker.py','cornell_box.pyscene','calibration.json']},
        parentWorkerSHA256=sha(CAMPAIGN/'worker.py'),runtime=str(RUNTIME),runtimeHashes=parent['runtimeHashes'],
        scope='Diagnostic inclusive GPU scopes only; immutable parent runtime and clean timing results untouched.',
        camera='Exact baseline offset(frame)=clamp(frame-29,0,90) millimeters along world X, position and target together.',
        seed='Exact baseline frame_seed(seed,frame)=(seed+15485863*frame) modulo 2^32.',
        capture='Enable profiler before disposable warmup, reset history, replay frames0..92. Capture 33 calls at frames60..92 yields 32 GPU records for frames60..91.',
        profileReuseStages=True,images=False)
    write(manifest_path,manifest)
    shutil.copy2(Path(__file__),OUT/Path(__file__).name)
    return parent,manifest


class ProfileExperiment(Experiment):
    def __init__(self,parent,manifest):
        super().__init__(parent);self.out=OUT;self.profile_manifest=manifest
    def check_runtime(self):
        super().check_runtime()
        for name,digest in self.profile_manifest['inputs'].items():assert sha(OUT/name)==digest
    def progress(self,message):
        print(message,flush=True)
        write(OUT/'progress.json',dict(message=message,timeUTC=datetime.now(timezone.utc).isoformat()))


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--phase',choices=['prepare','run'],default='prepare')
    parser.add_argument('--repeats',type=int,default=1);args=parser.parse_args()
    parent,manifest=prepare()
    if args.phase=='prepare':print('Prepared without launching GPU:',OUT);return
    assert 1<=args.repeats<=3
    e=ProfileExperiment(parent,manifest)
    for repeat in range(args.repeats):
        cfg=e.cfg('TSSA-8','profile',seeds=SEEDS[:1])
        cfg['options']['lightFieldOptions'].update(profileReuseStages=True,measureReuseSuccess=False,neighborDiagnosticSamples=0)
        folder=e.launch(f'TSSA-8/{repeat}',cfg)
        assert read(folder/'profile.json')['frame_count']==32
    e.check_runtime()
    print('Profiles complete; use clean matching.json for wall-time comparisons.',flush=True)


if __name__=='__main__':main()
