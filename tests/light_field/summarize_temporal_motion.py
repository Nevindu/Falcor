"""Reproducible report and pose/settings audit for the temporal motion campaign."""
import json
from pathlib import Path
import numpy as np
import benchmark_interlaced_temporal_motion as c


def main():
    root = c.OUT
    result = c.b.read(root / 'render-results.json')
    names = {'off': 'SSA (temporal off)', 'profile18': 'TSSA / Profile18',
             'sa30': 'TSSA / SpatialAngular30'}
    lines = [
        '# Interlaced horizontal-motion temporal reuse', '',
        'Implemented and measured in Falcor 9. The arithmetic lookups construct a bounded shortlist from calibration, '
        'score coordinates, and fetch only the selected history reservoir. They do not gather history reservoirs to find the address. '
        'The existing moving-camera localization still traces a deterministic primary hit before address lookup; '
        'the temporal pass also retains forward/reverse path shifting and MIS.', '',
        '## Configuration and interpretation', '',
        '- Native Go 1440 x 2560; Continuous point sampling; full sampling; one initial RIS tree; S6/S6/A6. '
        'S uses the same-view radius-8 spatial table with its normal/depth gate; A is ungated optimized EPIDirect '
        '(4-view, 1-row, 8-pixel residual radii), with uniform enumeration sampling.',
        '- Common RGB/luminance reservoir targets throughout initialization, temporal reuse and SSA; final shading '
        'resolves each physical subpixel channel. Camera-visible emission is separated; direct lighting remains reused. '
        'All reported image metrics operate on physical R/G/B subpixel values, without luminance conversion.',
        '- Hybrid shifts, six surface/diffuse/specular/transmission bounces. Cornell is strictly diffuse with its '
        'emission-only light material override and Russian roulette enabled. CoffeeMaker retains original materials '
        'and Russian roulette disabled. Each scene uses the same settings for its PT control.',
        '- Four independent 36-frame trajectories. Frames 0-3 are stationary; frames 4-35 translate along camera right '
        'by 1 mm per frame. Static geometry and lighting, history cap 20, no output image accumulation. '
        'Checkpoints are frame 4 (1 mm) and frame 35 (32 mm).',
        '- Cornell view spacing is 18.409167 mm (1.215005022 m total under the N-times-spacing convention). '
        'CoffeeMaker spacing is 12.3660208999 mm (0.8161573793934 m total). CoffeeMaker motion follows its '
        'rotated camera-right vector, not world X. Earlier world-X validation is archived and excluded.',
        '- Frame time is the median of three process medians, each measured over 32 moving, device-fenced frames '
        'after warmup. Profiling, diagnostic readback and captures are disabled in timing runs. PT uses the largest '
        'integer SPP within this median frame budget; the next integer SPP is also timed. This is not a per-checkpoint match.', '',
        '## Address lookup and validation', '',
        '| Lookup | Max checks in replay | Isolated lookup ms | Selection behavior |',
        '|---|---:|---:|---|',
    ]
    noise_fraction = max(v for scene in result.values() for row in scene['rows']
                         for v in row['referenceNoiseFraction'].values())
    lines[2:2] = [f'Reference quality: maximum estimated noise/error fraction across all scored metrics and arms '
                  f'is **{100*noise_fraction:.2f}%**. '
                  + ('The planned 5% threshold is met.' if noise_fraction <= .05 else
                     'The planned 5% threshold is not met; treat close comparisons as reference-limited.'), '']
    gpu = c.b.read(root / 'offline/gpu-results.json')
    for key, label, behavior in [
        ('exhaustive', 'Existing exhaustive', 'Original profile metric'),
        ('profile18', 'ArithmeticProfile', 'Original profile metric; IDs match exhaustive in the replay'),
        ('diagonal-exhaustive', 'ExhaustiveSpatialAngular', 'Explicit spatial/angular metric oracle'),
        ('diagonal30', 'ArithmeticSpatialAngular', 'Bounded approximate minimizer of explicit metric')]:
        g = gpu[key]
        lines.append(f'| {label} | {g["maxChecks"]} | {g["profileMS"]["median"]:.3f} | {behavior} |')
    lines += ['', 'The isolated GPU replay processes 11,059,200 lookups from a repeated saved/stress query fixture. '
              'These are lookup-kernel timings, not total temporal-pass or frame timings. All 134,743 replay IDs '
              'match their CPU implementations; Profile18 also matches the exhaustive GPU IDs. Native six-frame '
              'tests on both scenes give bitwise-identical exhaustive/Profile18 images. First-frame images match '
              'temporal-off SSA, horizontal motion retains history, and the unsupported vertical-motion test resets it.', '',
              'SpatialAngular30 uses `temporalSpatialSigma=3` logical pixels and `temporalAngularSigma=0.5` continuous views:', '',
              '`score = (deltaStripe/(3*3))^2 + (deltaRow/3)^2 + (deltaView/0.5)^2`', '',
              'Its maximum 30 checks cover five rows, three local lens periods and two same-channel columns. '
              'It has no additional no-address failures in the offline replay, but is not an exact global metric minimizer. '
              'The offline geometry proxy improves markedly; rendered quality below is the decisive test. '
              'Both modes retain the existing same-channel history restriction. No angular wrap is introduced.', '',
              'The word "Profile" denotes the existing calibration-derived localization metric; primary ray sampling '
              'remains Point in every arm. It does not enable a Gaussian pixel filter.', '',
              '## Full-render results', '',
              'Errors are means of four per-seed image errors. Let epsilon = 0.01 * mean(reference). '
              'RMSE = sqrt(mean(error^2)); relRMSE = sqrt(mean((error/(reference+epsilon))^2)); '
              'MAPE = mean(abs(error)/(reference+epsilon)). Time-error columns use milliseconds times '
              '**the square of the mean per-seed error**. The distinct milliseconds-times-mean-squared-error '
              'quantity is also retained in render-results.json.', '']
    audit = [];reference_audits=[]
    for scene, data in result.items():
        lines += [f'### {scene.title()}', '']
        for frame in c.CHECKPOINTS:
            meta = c.b.read(root / 'campaign' / scene / 'references' / f'frame-{frame}.json')
            ref = np.load(meta['path'])
            ref_inputs = meta['inputs']
            ref_positions = [];reference_seeds=[];reference_spp=0
            for item in ref_inputs:
                r = c.b.read(Path(item['path']).parent / 'reference.json')
                setting = c.b.read(Path(item['path']).parent / 'settings.json')
                expected = c.config(scene,'pt','reference',spp=64)
                expected['poseMM']=frame-3;expected['seeds']=setting['seeds']
                assert setting==expected, (scene,frame,'reference settings mismatch')
                reference_spp+=r['spp'];reference_seeds.extend(setting['seeds'])
                assert c.b.sha(Path(item['path']))==item['sha256']
                if 'cameraPosition' in r:
                    ref_positions.append(r['cameraPosition'])
            planned_seeds=[600000000+100000000*half+1000000*frame+1000000*chunk+7919*i
                           for half in range(2) for chunk in range(meta['spp']//4096) for i in range(32)]
            assert sorted(reference_seeds)==sorted(planned_seeds)
            assert len(set(reference_seeds))==len(reference_seeds)
            assert reference_spp==meta['spp']
            reference_audits.append(dict(scene=scene,frame=frame,spp=reference_spp,
                                         uniqueFrameSeeds=len(reference_seeds),plannedSeedSetMatches=True,
                                         imageHashesMatch=True,settingsMatch=True))
            lines += [f'**Frame {frame}, camera displacement {frame-3} mm; reference {meta["spp"]:,} SPP.**', '',
                      '| Method | Frame ms | RMSE | relRMSE | MAPE | t x RMSE^2 | t x relRMSE^2 | t x MAPE^2 |',
                      '|---|---:|---:|---:|---:|---:|---:|---:|']
            rows = [r for r in data['rows'] if r['frame'] == frame]
            for row in rows:
                arm = row['arm']; name = names.get(arm, f'PT {arm[2:]} SPP')
                vals = [row['mean'][k] for k in c.KEYS]
                te = [row['timeErrorMeanSquared'][k] for k in c.KEYS]
                lines.append(f'| {name} | {row["ms"]:.3f} | ' + ' | '.join(f'{v:.6f}' for v in vals + te) + ' |')
                folder = root / 'campaign' / scene / arm / 'quality'
                settings = c.b.read(folder / 'effective-properties.json')
                assert settings['lightFieldOptions']['filter'] == 'Point'
                assert settings['samplesPerPixel'] == (int(arm[2:]) if arm.startswith('pt') else 1)
                assert settings['maxSurfaceBounces'] == 6
                biases = []
                for run in c.b.read(folder / 'trajectories.json'):
                    rr = next(x for x in run['frames'] if x['frame'] == frame)
                    assert rr['poseMM'] == frame-3
                    if 'cameraPosition' in rr and ref_positions:
                        assert all(rr['cameraPosition'] == p for p in ref_positions), (scene, arm, frame, 'camera mismatch')
                    im = c.b.rgb(folder / rr['image'])
                    assert np.isfinite(im).all()
                    biases.append(float(np.mean(im.astype('f8')-ref)/ref.mean()))
                audit.append(dict(scene=scene,arm=arm,frame=frame,finiteImages=True,
                                  recordedCameraPositionsMatch=bool(ref_positions),
                                  meanRelativeSignedImageBias= float(np.mean(biases))))
            lines += ['', '| Reuse arm / matched PT | RMSE ratio [paired 95% interval] | relRMSE ratio | MAPE ratio | RMSE time-error ratio |',
                      '|---|---:|---:|---:|---:|']
            for comp in data['comparisons']:
                if comp['frame'] != frame: continue
                m = comp['metrics']; rr = m['RMSE']; ci = rr['pairedSeed95']
                lines.append(f'| {names[comp["arm"]]} / PT {comp["ptSPP"]} | '
                             f'{rr["ratio"]:.4f} [{ci[0]:.4f}, {ci[1]:.4f}] | '
                             f'{m["relRMSE"]["ratio"]:.4f} | {m["MAPE"]["ratio"]:.4f} | {rr["timeErrorRatio"]:.4f} |')
            max_noise = {k:max(r['referenceNoiseFraction'][k] for r in rows) for k in c.KEYS}
            lines += ['', 'Ratios below 1 favor reuse. Bootstrap intervals use four paired trajectories and exclude '
                      'reference and timing uncertainty; frames within a trajectory are correlated.', '',
                      'Reference split-half noise estimate: ' + ', '.join(f'{k} {meta["noise"][k]:.6g}' for k in c.KEYS) + '. '
                      'Largest noise/error fraction across the table: ' + ', '.join(f'{k} {100*max_noise[k]:.2f}%' for k in c.KEYS) + '.', '']
    lines += ['## Transport diagnostics and limitations', '',
              'The forward and reverse shifts and temporal MIS are retained. Common RGB/luminance targets are used '
              'for every temporal target/normalization, and the first spatial round reads the post-temporal bank '
              'only when temporal reuse actually dispatched.', '',
              '| Scene | Lookup | Inverse tests | Inverse tolerance failures | Affected temporal contribution fraction | Maximum affected contribution |',
              '|---|---|---:|---:|---:|---:|']
    transport = c.b.read(root / 'transport-contribution-audit.json')
    for a in transport['records']:
        lines.append(f'| {a["scene"]} | {a["arm"]} | {a["inverseTests"]:,} | {a["inverseFailures"]:,} | '
                     f'{a["affectedContributionFraction"]:.8g} | {a["maximumAffectedContribution"]:.8g} |')
    lines += ['', 'These rare inverse-replay tolerance failures remain. The affected contribution is measured at '
              'the temporal merge before SSA; it is not a bound on final-image error or a proof of unbiasedness. '
              'Instrumentation leaves native validation images bitwise unchanged.', '',
              'This implementation supports horizontal camera translation with static geometry and lighting. '
              'It does not validate arbitrary camera rotations, dynamic geometry, Gaussian primary filters or '
              'repurposing. Motion sequences are short (36 frames) and only four seeds are used. '
              'A low reference-noise estimate is also an empirical diagnostic, not a guarantee against rare specular tails.', '',
              '### Moving-frame transport observations', '',
              'One diagnostic seed, separate from timing. Positive means positive Jacobian and at least one positive '
              'RGB component; it does not classify disocclusion or establish a useful variance reduction.', '',
              '| Scene | Lookup | Frame | Forward shifts | Forward positive | Reverse shifts | Reverse positive | Temporal inverse failures / tests | Affected contribution fraction |',
              '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for scene in result:
        for arm in ['profile18', 'sa30']:
            diagnostic = c.b.read(root / 'campaign' / scene / arm / 'diagnostics/trajectories.json')[0]
            for row in diagnostic['frames']:
                d = row['statistics']
                lines.append(f'| {scene} | {arm} | {row["frame"]} | {d["temporalForwardShifts"]:,} | '
                             f'{100*d["temporalForwardPositive"]/max(1,d["temporalForwardShifts"]):.2f}% | '
                             f'{d["temporalReverseShifts"]:,} | '
                             f'{100*d["temporalReversePositive"]/max(1,d["temporalReverseShifts"]):.2f}% | '
                             f'{d["temporalInverseFailures"]:,} / {d["temporalInverseTests"]:,} | '
                             f'{d["temporalFailureContributionSum"]/max(1e-30,d["temporalContributionSum"]):.8g} |')
    lines += ['', '## Measured conclusion', '']
    for scene, data in result.items():
        rows = {r['arm']:r for r in data['rows'] if r['frame']==35}
        lines.append(f'**{scene.title()}, frame 35:**')
        lines.append('')
        for arm in ['off', 'profile18', 'sa30']:
            comp = next(x for x in data['comparisons'] if x['frame']==35 and x['arm']==arm)
            differences = ', '.join(f'{k} {100*(comp["metrics"][k]["ratio"]-1):+.2f}%' for k in c.KEYS)
            lines.append(f'- {names[arm]} versus matched PT {comp["ptSPP"]} SPP: {differences}.')
        a, b = rows['sa30'], rows['off']
        changes = ', '.join(f'{k} {100*(a["mean"][k]/b["mean"][k]-1):+.2f}%' for k in c.KEYS)
        lines += [f'- SpatialAngular30 versus temporal-off SSA: frame time {100*(a["ms"]/b["ms"]-1):+.2f}%; {changes}.', '']
    lines += ['Improved temporal correspondence and lower per-frame relative/absolute-average error do not by themselves '
              'establish an equal-time RMSE win. The tables expose the added time and the resulting higher-SPP PT control.', '',
              '## What remains worth investigating', '',
              '- Separate lookup and transport costs in a full temporal-pass profile before more algorithm changes. '
              'Existing point-primary/point-view and identity-initialization shortcuts remain disabled by temporal guards; '
              'enabling any requires its own validity and image-parity tests. Audit whether the moving-camera localizer '
              'can reuse the existing current-frame primary-hit guide without changing its numerical result.',
              '- The common RGB target makes an all-channel history lookup worth testing. Current selection remains '
              'same-channel to preserve the prior oracle. A denser physical-subpixel shortlist may improve correspondence '
              'without increasing the number of address checks; this has not been implemented or measured.',
              '- Extend trajectories and inspect disocclusion/specular tails before treating this as production temporal reuse.', '',
              '## Reproduction and artifacts', '',
              '- `campaign-manifest.json`: frozen runtime/scene hashes, calibration, settings, trajectory and seeds.',
              '- `offline/gpu-results.json`, `offline/gpu-profile.csv`: GPU replay correctness and lookup timing.',
              '- `integration-validation.json`, `transport-contribution-audit.json`: native image/state and transport controls.',
              '- `render-results.json`: all seeds, standard deviations, timing brackets, paired ratios and both time-error conventions.',
              '- `consistency-audit.json`: final settings, finite-image, recorded pose and signed-mean-image checks.',
              '- `campaign/<scene>/`: exact settings, effective renderer properties, logs, EXRs and reference chunks.',
              '- `Falcor/tests/light_field/benchmark_interlaced_temporal_motion.py`: orchestration; `--phase analyze` recomputes metrics, '
              '`--phase refine` extends independently split references where needed (up to 65,536 SPP).', '',
              '- `Falcor/tests/light_field/refine_temporal_motion_batched.py`: completes the same planned reference seed sets '
              'using longer jobs. Existing chunks are retained; remaining chunks in each independent half are double-accumulated '
              'in one process and combined by SPP. A group rounds to EXR once instead of once per original chunk.', '',
              'Production defaults retain the existing exhaustive lookup. New opt-in values are '
              '`lightFieldOptions.temporalLookup="ArithmeticProfile"` or `"ArithmeticSpatialAngular"`; '
              'the latter uses `temporalSpatialSigma` and `temporalAngularSigma`.', '']
    c.b.write(root / 'consistency-audit.json', dict(passed=True,rows=audit,references=reference_audits,
              note='Signed mean image bias is a descriptive sample statistic, not an estimator bias proof.'))
    (root / 'REPORT.md').write_text('\n'.join(lines), encoding='utf-8')
    print(root / 'REPORT.md')


if __name__ == '__main__':
    main()
