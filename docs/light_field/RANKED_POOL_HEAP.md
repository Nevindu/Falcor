# Ranked joint pools: bounded heap, one final sort

The existing `jointNeighborSelection="RankedPool"` policy now uses a bounded
25-entry heap during joint enumeration and sorts once after enumeration. No new
configuration option is needed. The selected top 25, score bits, score/ID ordering,
cache layout and subsequent uniform random subset policy are preserved.

## Implementation

`LFNeighborhood.newPool()` enables heap construction for ranked joint pools.
The heap root is the worst retained entry: lowest score, then largest group ID.
Below-cutoff candidates are rejected immediately. An accepted replacement sifts
down at most the heap depth instead of shifting up to 24 sorted entries. Retained
duplicates are still rejected. A repeated group has the same score within a
construction, so an evicted entry cannot return after the cutoff improves.

`finishRanked()` performs an in-place heapsort once, restoring descending scores
and ascending group IDs for ties. Both indexed and analytic builders, including
indexed fallbacks, return finalized pools. Cached and uncached consumers therefore
receive the same ordering as before. No sorting or extra work is added to draws
from the persistent cache.

The old sorted-insertion path remains for non-joint neighborhoods and serves as
an independent GPU reference. The optional weighted sampler is unchanged. No
transport, MIS, precision, support predicate or source-lifetime rule changed.
GPU pool/cache/scratch allocations are unchanged; the heap uses the existing local
25 score and ID entries. Duplicate detection remains a bounded linear scan.

## Matched native measurement

RTX PRO 6000 Blackwell, D3D12, 1440x2560 DirectInterlaced Gaussian Cornell,
**repurposing OFF**, Reconnection, Direct, six joint neighbors over three rounds,
radii 8 pixels / 4 views, temporal OFF, horizontal camera step 0.00025 per frame.
Initial frame plus six warmups excluded; three measured frames and a profiler
drain. Both runs use the same stage profiling and synchronized device waits.

| Measurement | Sorted insertion | Heap + final sort |
| --- | ---: | ---: |
| Whole-frame synchronized wall | 206.934 ms | **152.445 ms** |
| GPU candidate-pool construction | 147.738 ms | **92.568 ms** |
| GPU guidance | 0.966 ms | 0.977 ms |
| GPU cached-neighbor draws, all rounds | 7.176 ms | 7.440 ms |
| GPU forward/reverse shifts, all rounds | 31.149 ms | 30.408 ms |
| GPU gathering, all rounds | 9.232 ms | 9.229 ms |

Frame time falls **26.3%** (about 6.56 FPS); candidate construction falls **37.3%**.
Wall samples are 151.860, 151.744 and 153.730 ms. These are short matched runs, not
a broad performance campaign. Static-camera and repurposing-ON performance were
not remeasured. Pool construction still dominates moving frames.

## Focused validation

- `LightFieldRankedHeap`: 4,096 adversarial streams compare against legacy sorted
  insertion, including empty/partial/full pools, more than 25 candidates, ties,
  ascending/descending order, repeated visits and rejected score values. Checks
  ordered IDs, exact score bits, finalization idempotence, drawn slots and RNG.
- `LightFieldAnalyticJointPool`: heap-based indexed/analytic builders agree with
  exhaustive enumeration using the legacy sorted-insertion reference. Existing
  ON/OFF grouping, unequal weights, fresh/later policies, reversal, cached/direct
  coordinates, partial panels, native width/height strips and miss cases pass.
- Native raw HDR is **bit-identical** to the pre-change ranked render. Fresh paths,
  anchor shifts, forward/reverse reuse counts, changed/retained targets and memory
  statistics match exactly. No existing tolerance was changed.
- Source/deployment SHA256 correspondence verified; render/test processes exited.
  No quilt, broad transport, image-quality or convergence campaign was repeated.

Evidence:

- Baseline: `build/lf-deep-profile/20260927T231203Z/`.
- Final native profile/HDR: `build/lf-deep-profile/20260927T232137Z/`.
- Source backup, build/test logs and verification:
  `build/lf-ranked-heap/20260927T231920Z/`.

The older Reservoir-Splatting checkout remains untouched.
