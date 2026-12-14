"""Implementation documentation and saved one/three-round comparisons."""
from pathlib import Path
import html
import numpy as np
import matplotlib.pyplot as plt
from single_view_equal_time import write, sha


def sections(base, destination, old, current):
    original={r['arm']:r for r in old['rows']}
    paired=[]
    for r in current:
        o=original[r['arm']]
        assert abs(o['incomingNeighborCorrelation']-r['neighborRhoByRound'][0])<1e-12
        paired.append(dict(arm=r['arm'],label=r['label'],oneRound=o,threeRounds=r,
            mseReductionPercent=100*(1-r['MSE']/o['MSE']),timeRatio=r['timing']['medianMs']/o['medianMs']))
    provenance=dict(oneRoundSummary=str(base/'epi8-extension/analysis/summary.json'),
        oneRoundSummarySHA256=sha(base/'epi8-extension/analysis/summary.json'),
        note='Saved one-round quality/correlation results and refreshed EPI-8-extension timings; no new rendering. Three-round results are from this report. Timings are separate campaigns, not interleaved one-versus-three trials.',
        comparisons=paired,oneRoundOnly=[o for a,o in original.items() if a not in {r['arm'] for r in current}],
        documentationSourceSHA256=sha(Path(__file__)))
    sources=[('Selector used in benchmark',base/'runtime/shaders/ReSTIRPathTracing/LFQuiltDisk.slang'),
        ('Round-specific selection and reservoir gather',base/'runtime/shaders/ReSTIRPathTracing/LFReuse.cs.slang'),
        ('Pairwise weighting functions',base/'runtime/shaders/ReSTIRPathTracing/LFEstimator.slang'),
        ('Light-field shift adapter',base/'runtime/shaders/ReSTIRPathTracing/LFShift.slang'),
        ('Private multi-round build manifest',destination.parent/'private-build.json')]
    provenance['implementationSources']=[dict(label=label,path=str(p),sha256=sha(p)) for label,p in sources]
    write(destination/'one-vs-three-rounds.json',provenance)
    x=np.arange(len(paired));labels=[r['label'] for r in paired]
    fig,axes=plt.subplots(3,2,figsize=(14,12),layout='constrained')
    metrics=[('MSE','Emission-separated RGB MSE',lambda o:o['MSE'],lambda r:r['MSE']),
        ('relative','MSE versus spatial-only at the same round count (%)',lambda o:o['MSEChangePercent'],lambda r:r['relativeMSEPercent']),
        ('time','Complete-quilt frame time (ms; separate campaigns)',lambda o:o['medianMs'],lambda r:r['timing']['medianMs']),
        ('incoming','Incoming-neighbor correlation at final round',lambda o:o['incomingNeighborCorrelation'],lambda r:r['neighborRhoByRound'][2]),
        ('angular','Adjacent-view output noise correlation',lambda o:o['angularOutputCorrelation'],lambda r:r['angularOutputRho']),
        ('spatial','Within-view adjacent-pixel output noise correlation',lambda o:o['withinViewOutputCorrelation'],lambda r:r['spatialOutputRho'])]
    for ax,(_,title,first,last) in zip(axes.flat,metrics):
        ax.bar(x-.19,[first(r['oneRound']) for r in paired],.38,label='1 round',color='#71a9c7')
        ax.bar(x+.19,[last(r['threeRounds']) for r in paired],.38,label='3 rounds',color='#245575')
        ax.axhline(0,color='#677681',lw=.7);ax.set_xticks(x,labels,rotation=15);ax.set_title(title,fontsize=11)
    axes[0,0].legend();fig.suptitle('Same Lambertian quilt and six neighbors per round · temporal reuse off',fontsize=16)
    fig.savefig(destination/'one-vs-three-rounds.png',dpi=160);plt.close(fig)
    old_table=''.join(f"<tr><td>{'Spatial-only' if o['arm']=='spatial_r10' else o['arm'].upper().replace('_','-')}</td><td>{o['MSE']:.7f}</td><td>{o['MSEChangePercent']:+.2f}%</td><td>{o['medianMs']:.2f}</td><td>{o['incomingNeighborCorrelation']:+.5f}</td><td>{o['varianceEquivalentNeighbors']:.2f}</td><td>{o['angularOutputCorrelation']:.4f}</td><td>{o['withinViewOutputCorrelation']:.4f}</td></tr>" for o in old['rows'])
    compare_table=''.join(f"<tr><td>{r['label']}</td><td>{r['oneRound']['MSE']:.7f}</td><td>{r['threeRounds']['MSE']:.7f}</td><td>{r['mseReductionPercent']:.1f}%</td><td>{r['oneRound']['MSEChangePercent']:+.2f}%</td><td>{r['threeRounds']['relativeMSEPercent']:+.2f}%</td><td>{r['timeRatio']:.2f}×</td></tr>" for r in paired)
    links=' · '.join(f'<a href="{html.escape(p.as_uri(),quote=True)}">{html.escape(label)}</a>' for label,p in sources)
    implementation='''
<section id="implementation"><h2>How the quilt reuse algorithms work</h2>
<p>This section describes the exact frozen implementation used for these measurements. Spatial-only and Pure EPI use the <code>QuiltEPIDisk</code> selector and the same shift/gather machinery. They are alternative neighbor-selection policies for each reuse round; the benchmark does not run a spatial pass followed by an angular pass.</p>
<h3>Coordinates and EPI projection</h3>
<p>The 4092×4092 atlas contains an 11×6 grid of 372×682 view images. Selection works in local view pixels (x,y) and view index v; atlas coordinates are reconstructed only after selecting the neighbor. The target's nominal primary hit supplies a depth-derived horizontal EPI slope s, in pixels per view step, using the calibrated camera geometry. Projection to view v′ is:</p>
<pre>x′ = floor(x + s · (v′ − v) + 0.5)
y′ = y</pre>
<p>The calibrated reversed-view option flips the view-step sign. The implementation uses nearest-pixel projection, with no interpolation. A projected address being in bounds does not prove it sees the target's surface: occluders and pixel rounding can change the first hit. Selection does not inspect other-view depth to enforce surface agreement. Surface-plane tests used in the correlation analysis are diagnostic masks, not selection filters.</p>
<h3>Spatial-only: six samples from the same-view disk</h3>
<ol><li>Use <code>quiltPureEPI=false</code>, <code>quiltViewCount=1</code> and radius R=10 local-view pixels. The view window then contains only the target view.</li>
<li>Choose a pseudorandom starting index in Falcor's precomputed 8,192-entry unit-disk offset sequence. The six slots use consecutive entries, wrapping around the sequence.</li>
<li>For slot i, form <code>(x,y) + trunc(R × offset[(start+i) mod 8192])</code>. Truncation is componentwise toward zero. These are six sequence samples with a randomized start, not six independent continuous uniform disk draws.</li>
<li>Reject addresses outside that view tile. Preserve integer-coordinate duplicates, self hits and unavailable slots; do not refill or filter by radiance, shift success or visibility. The sequence start is randomized again next round.</li></ol>
<h3>Pure EPI: six distinct other views</h3>
<ol><li>Compute the contiguous interval of views in which the target's projected pixel is in bounds. Two binary searches use the exact projection-and-bounds predicate, avoiding a disagreement between an analytic bound and FP32 pixel rounding. This is an address test, not a visibility-ray test.</li>
<li>For the support ablation EPI-N, take a centered window of at most N+1 views within that interval, then clamp its start so the window stays in bounds and contains the target. Exclude the target view: N counts other eligible views. Thus EPI-8 uses an internal total-window parameter of nine. If the interval is smaller, all its other views remain eligible.</li>
<li>Draw up to six view ranks uniformly without replacement. At draw i, draw an integer from the remaining count, skip the sorted ranks already selected, insert the selected rank, and map it to a view index while skipping the target. This has bounded O(6²) work and no rejection/retry loop.</li>
<li>Use that view's single EPI-projected pixel, with no disk offset. The sampling is without replacement, not angular stratification. Six distinct views are guaranteed when at least six are eligible. With fewer, use each available other view once and leave the unused slots null; there is no same-view fallback.</li></ol>
<p><b>Production versus benchmark:</b> the production Pure EPI selector currently uses the entire in-bounds other-view interval and ignores the disk-mode view-count limit. The frozen benchmark adds the centered/clamped support cap described above for EPI-6/8/12/32/65. Production also retains a one-round quilt configuration guard; the private three-round build removes that guard. The same existing round loop and reservoir transport are used, and one-round images match the frozen original bit for bit. These are benchmark-local extensions, not a claim that all these settings are exposed by the production build.</p>
<h3>Existing disk × views option</h3>
<p>With <code>quiltPureEPI=false</code> and a total view count V greater than one, the selector forms a centered view window, shifted at array endpoints. It divides the continuous view interval into six strata, jitters one view coordinate per stratum, and applies a random cyclic assignment of strata to the six disk offsets. Each selected view gets an EPI-aligned disk sample: nearest EPI projection plus the truncated R-pixel offset. Discrete view indices may repeat across strata. This mode preserves invalid slots and self hits rather than refilling. Spatial-only is its V=1 special case. Disk × views is implemented, but no multi-view disk × views results are part of this one-versus-three-round comparison.</p>
<h3>Randomization and reservoir flow between rounds</h3>
<pre>Trace one fresh path tree at every quilt pixel → reservoir bank A
For round r = 0 … rounds−1:
    select six neighbor addresses per target from A
    evaluate forward and reverse path shifts
    combine six neighbor proposals and the target's own reservoir → B
    finish all batches; swap A and B
Resolve A; add the separated primary emission</pre>
<p>All targets in a round read the same immutable input bank. Writes go to a separate output bank, so an earlier batch's results do not become neighbors within that same round. In quilt mode the target's own reservoir and its neighbors both come from the current input bank. Round 2 therefore reuses round-1 reservoirs, not a fresh set of initial paths.</p>
<p>The dedicated quilt-selection RNG is keyed by global target ID and <code>frameSeed + 0x9e3779b9 × r</code>, with a separate stream tag from reservoir-choice RNG. Both policies resample every round. Pure EPI forbids repeats within one round, but keeps no exclusion history across rounds. With six draws from N eligible other views, independent round selections share 36/N views on average. If N≤6, membership is fixed and only its ordering can change. Even when selected addresses differ, their reservoirs can share inherited path ancestry.</p>
<h3>Path transport and weighting shared by both policies</h3>
<p>Neighbor selection only chooses a source reservoir. The source path is then shifted to the actual target camera ray using Falcor 9's configured <b>Hybrid</b> mapping through the light-field adapter. It prepares the destination primary hit (using the point-primary cache here), replays the path prefix when required by the stored reconnection state, and calls the shared path-shift machinery. Material response, connection visibility, roulette and invertibility are evaluated there. The shift returns a target integrand and Jacobian; invalid shifts yield zero contribution. EPI alignment is not a substitute for this transport step.</p>
<p>The following equations document the existing quilt gather with K=6 and singleton-source correction equal to one. Let T be the luminance target function, W the source reservoir's finalized weight, f the path integrand, and J the corresponding shift Jacobian. For neighbor i, define a source target Sᵢ, its forward-shifted target Dᵢ, and the target's own path shifted back to that neighbor Bᵢ:</p>
<pre>Sᵢ = T(fᵢ)                    Dᵢ = T(fᵢ→t) Jᵢ→t
Bᵢ = T(fₜ→i) Jₜ→i             H = T(fₜ)
mᵢ = Sᵢ / (Sᵢ + Dᵢ/K)        cᵢ = (H/K) / (H/K + Bᵢ)
aᵢ = Dᵢ Wᵢ mᵢ
a₀ = H Wₜ [1 + Σ(valid slots) cᵢ + number of null slots]
Select one of the six shifted paths or the own path ∝ a
Wout = (a₀ + Σ aᵢ) / [(K+1) T(fselected)]</pre>
<p>A zero denominator gives mᵢ=0 or cᵢ=1, respectively; zero-total-weight reservoirs remain zero. The output confidence M accumulates source confidences and is capped, but is not another divisor of the estimator. Six slots are retained even at boundaries. The standalone own-path term and pairwise compensation are unchanged between policies and round counts; the selection probabilities therefore need not be 1/7. For seven equally weighted unit-target paths and unit Jacobians, this implementation gives the own path 13/49 and each neighbor 6/49.</p>
<p>For the incoming-neighbor covariance measurements, the sampled quantity before MIS is <code>fᵢ→t × Jᵢ→t × Wᵢ</code>. After-MIS diagnostics also apply mᵢ and the 1/7 normalization. Final-output covariance is measured separately after reservoir selection. The primary emitter contribution is kept outside these reuse weights and subtracted from both method and PT images when computing error.</p>
<p class="sources">Implementation evidence: '''+links+'''</p></section>'''
    comparison=f'''
<section id="one-round"><h2>Saved one-round results</h2>
<p>These are the existing Lambertian one-round measurements, including EPI-8's completed extension. The 4096-spp PT reference, scene, 18.409 mm/view spacing, primary-emission separation, six neighbors, eight quality/output-correlation seeds and sixteen incoming-correlation seeds match the three-round study. Timings come from the refreshed one-round campaign with three processes per method. EPI-6 is retained as historical context; it was not run with three rounds.</p>
<table><tr><th>Method</th><th>MSE</th><th>vs one-round spatial</th><th>ms/frame</th><th>Incoming ρ</th><th>Equivalent count</th><th>Angular output ρ</th><th>Within-view output ρ</th></tr>{old_table}</table>
<h2>One round versus three rounds</h2>
<p>All methods reduce absolute per-frame MSE after three rounds, with greater computation. Their relative ranking changes: EPI-8/12/32 beat spatial-only with one round, whereas spatial-only wins among all five methods with three rounds. EPI-65 has higher whole-quilt MSE than spatial-only at both round counts. Comparisons below use the spatial baseline at the <em>same</em> round count.</p>
<table><tr><th>Method</th><th>MSE, 1 round</th><th>MSE, 3 rounds</th><th>MSE reduction</th><th>vs spatial, 1 round</th><th>vs spatial, 3 rounds</th><th>Time ratio 3/1</th></tr>{compare_table}</table>
<img src="one-vs-three-rounds.png" alt="Paired one-round and three-round error, time, incoming-neighbor and output correlation results">
<p>The before-MIS incoming-neighbor correlations in the first round of the three-round run reproduce the saved one-round values. Correlation builds in later angular rounds even though addresses are redrawn. Wider support reduces that correlation, but the EPI-65 error increase relative to EPI-32 shows that correlation alone does not explain the full error curve. This supports a conclusion about these particular R=10 spatial and Pure EPI policies on this scene; it does not establish that every angular or hybrid reuse scheme is worse.</p>
<p>One-round and three-round timings were collected in separate campaigns. Ratios are descriptive, not a simultaneous equal-time comparison. No equal-time MSE or matched accumulated-image comparison is implied. The existing one-round statistical families and the new three-round comparison family remain separate; no new significance claim is made for cross-round ratios. Primary incoming covariance uses the same 2,786 fixed targets, and output covariance uses the exact same geometric pair sets.</p>
<p><a href="../../epi8-extension/analysis/report.html">Original one-round report</a> · <a href="one-vs-three-rounds.json">Comparison data and source hashes</a></p></section>'''
    (destination/Path(__file__).name).write_bytes(Path(__file__).read_bytes())
    return implementation,comparison
