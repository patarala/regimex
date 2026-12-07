# Measured workflow optimizations

This comparison uses source revision `6627c55` as the baseline and `15531ae` as the implementation. The 80 numbered entries below measure different changes in executable code. Secondary measurements include related applications of the same identity and smaller changes. Timing a second input size or a whole workflow does not add another entry.

Lean 4.8 checks the stated invariants with `sh proofs/check.sh` on the pinned toolchain. Each theorem models the algorithm at the indicated boundary. Floating-point kernels, serializers, library implementations and the Python or JavaScript guard are checked by differential tests. For example, the carry-free sum theorem covers mathematical integers, and the bounded runtime comparison exercises the integer representations used by NumPy. Wall-clock times come from executions.

Times are wall-clock medians in milliseconds per call. Baseline and candidate ran on the same input in alternating order; the last column counts pairs in which the candidate was faster. Setup is outside the measured operation unless included in the workload. Some measurements isolate a single change with the remaining helpers shared by both variants. Ratios apply to their own workloads and cannot be multiplied. [Per-pair timings in milliseconds](workflow-samples.csv)

## Complete operations

| Operation and input | Before | After | Speedup |
|---|---:|---:|---:|
| Linear baseline inference, 2 × 512 steps | 20.29 ms | 17.20 ms | 1.18× |
| Linear baseline inference, 2 × 4,096 steps | 154.45 ms | 143.58 ms | 1.08× |
| TCN inference, 2 × 512 steps | 23.97 ms | 24.60 ms | 0.97× |
| TCN inference, 2 × 4,096 steps | 125.07 ms | 116.17 ms | 1.08× |
| Multiscale forest inference, 2 × 512 steps | 15.62 ms | 15.44 ms | 1.01× |
| Multiscale forest inference, 2 × 4,096 steps | 40.88 ms | 38.01 ms | 1.08× |
| Segment MoE inference, 2 × 512 steps | 10.49 ms | 10.36 ms | 1.01× |
| Segment MoE inference, 2 × 4,096 steps | 43.99 ms | 45.52 ms | 0.97× |
| Evaluate decoded baseline output, 64 experiments, 1,000 bootstrap draws | 9.43 ms | 8.35 ms | 1.13× |
| Evaluate decoded TCN output, 64 experiments, 1,000 bootstrap draws | 9.17 ms | 8.16 ms | 1.12× |
| Reject registered 192-member final-reference import, PostgreSQL transaction, lock, registry read and verification | 19.63 ms | 11.75 ms | 1.67× |

The four loaded bundle manifest SHA-256 prefixes were `b67672081cdc` (linear baseline), `fa222148503c` (TCN), `a55cf11ea377` (forest) and `cbdc951ff514` (Segment MoE). All eight prediction arrays and both evaluation reports matched the baseline byte-for-byte. The two slightly slower inference measurements were repeated with the same inputs in 31 fresh pairs. The TCN on the shorter input measured 1.00×, and the MoE on the longer input measured 1.04×. The archived two-instrument annotation at 4,096 steps took less time in 22 of 31 fresh pairs (median paired speedup 1.058×, bootstrap 95% interval 1.022–1.130×). In the initial nine pairs the ratio of separate medians was 0.96×. The complete generated-fixture workflow, including decoding, showed no stable gain in two series (1.02× and 0.98×).

To reproduce these measurements without saved weights or release assets, run the commands below from this checkout. Repeat them with `PYTHONPATH` set to the absolute path of the baseline checkout's `src`, using the same scripts and interpreter. Dataset construction and input preparation are outside the timed operations. The evaluation check compares the SHA-256 digest of the complete report.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=src
uv run --locked --extra ml python scripts/benchmark_evaluation.py --repeats 13 \
  --expect-report-sha256 5189f66bd67f18de3f254caa18a2723a56d4a9bf000e78dedd05fec7c448bfaf
uv run --locked --extra ml python scripts/benchmark_sparse_segmentation.py --case sparse \
  --expect-cuts-sha256 0e0e0ae8c11508ab6c4d14b83607b333b9d4c3f6f0296d41b0c5bb7a78b1eb80
uv run --locked --extra ml python scripts/benchmark_sparse_segmentation.py --case dense
uv run --locked --extra service python scripts/benchmark_registered_import.py --members 10000
```

The sparse segmentation fixture has 23 visible prices, with at least 16 required per segment. The search for cuts across three scales took 5.028 ms before and 0.666 µs after. Its fully observed control took 6.296 ms before and 4.555 ms after. All cuts matched across revisions in both cases.

Record P75 covers the decision after the registry is loaded. For a first digest match following *k* other records, Lean proves exactly *k* + 1 header comparisons and zero membership-key reads. A miss runs the previous overlap check after reading all headers. On the independent 10,000-member fixture built by the public script, the same rejection took 183.45 ms before and 1.82 µs after. On the 192-member fixture that decision took 3.69 ms before and 1.64 µs after. The PostgreSQL row above includes the substantial work that still occurs before the decision. Fresh imports still undergo their full exposure checks.

## Models and features

| ID | Change | Workload | Lean lemma | Before (ms) | After (ms) | Speedup | Faster pairs |
|---|---|---|---|---:|---:|---:|---:|
| P01 | Evaluate only log1p when it supplies every channel value | Complete 4096-step price series with relative changes in [-0.5, 0.5] | [allSmallLogChanges](../ModelPreparation.lean) | 0.1217 | 0.0446 | 2.729× | 13/13 |
| P02 | Gather per-row fields together and compute imbalances and spreads by column | 4096 market observation rows, including order flow and quotes | [columnFeature](../ModelPreparation.lean) | 18.18 | 8.62 | 2.109× | 13/13 |
| P03 | Accumulate chronological moments directly in their final column storage | 4096-step changing price profile with dense nonzero increments | [scanColumn](../ModelPreparation.lean) | 0.5608 | 0.4925 | 1.139× | 9/13 |
| P04 | Evaluate only the fixed-neighbor cost row and column for a single interior cut | 4096-step price profile, one candidate interior cut, stride eight | [fixedNeighbors](../ModelPreparation.lean) | 0.1604 | 0.1097 | 1.462× | 13/13 |
| P05 | Reuse the refined cut positions for an identical coarse partition | 512-step price with repeated linear trends at three boundary penalties | [reuseRefinement](../ModelPreparation.lean) | 2.527 | 2.274 | 1.111× | 9/13 |
| P06 | Omit the second level-shift fit when no nonnegative residual could be accepted | 512 finite prices in an exact linear trend | [noResidualImprovement](../ModelPreparation.lean) | 0.3326 | 0.06843 | 4.861× | 13/13 |
| P07 | Return the zero lag descriptor for a constant block | 4096 equal prices in one observed block | [flatLag](../ModelPreparation.lean) | 1.18 | 0.008605 | 137.2× | 13/13 |
| P08 | Gather original interval weights only at retained feature rows | 4096 labeled training rows in sixteen feature/label runs | [repeatedWeight](../ModelPreparation.lean) | 0.4561 | 0.2887 | 1.58× | 12/13 |
| P09 | Omit grouping and weighting for an instrument with no supervised labels | 4096 valid feature rows whose direction labels are all unavailable | [missingTrainingRows](../ModelPreparation.lean) | 1.181 | 0.2632 | 4.489× | 13/13 |
| P10 | Reduce labels by segment on contiguous coverage, retaining the prefix algorithm across gaps | 131072 training steps covering 2048 adjacent segments | [sliceCount](../ModelPreparation.lean) | 4.489 | 2.371 | 1.893× | 13/13 |
| P11 | Read centered windows as slices of one padded column-major moment table | 4096 observed rows in four centered residual windows; no admissible split | [paddedEndpoints](../ModelPreparation.lean) | 4.841 | 3.6 | 1.345× | 11/13 |
| P12 | Validate root-only topology together after checking that offsets strictly increase | Forest with 64 leaf-only trees | [rootLeaves](../ModelPreparation.lean) | 4.126 | 0.03328 | 124× | 13/13 |
| P13 | Construct the unsplittable zero-impurity utility forest directly | 64 calibration instruments, 64 trees, zero centered utility for every action | [zeroWeightedTargets](../ModelPreparation.lean) | 70.71 | 0.04364 | 1620× | 13/13 |
| P14 | Expand consecutive segment probabilities with a single repeat operation per batch | 2048 contiguous two-step segments, prediction batches of 128 | [expandContiguous](../ModelPreparation.lean) | 7.434 | 2.328 | 3.194× | 13/13 |
| P15 | Select the earliest best repeat from per-repeat checkpoint records in one scan | Four training repeats with 300 scored epochs each | [groupMaximum](../ModelPreparation.lean) | 1.13 | 0.8645 | 1.308× | 13/13 |
| P16 | Use the exact zero median absolute deviation when unchanged finite returns form a strict majority | 4096-step price block with occasional changes separated by runs of 128 | [majorityMedian](../ModelPreparation.lean) | 0.3203 | 0.1444 | 2.218× | 13/13 |
| P17 | Skip fitting if two segments cannot both satisfy the observation minimum | 4096-step price block with 23 known observations and a minimum of 16 per segment | [twoPieceSupport](../ModelPreparation.lean) | 1.414 | 0.0008713 | 1623× | 13/13 |
| P18 | Restrict dynamic programming to the penalties for which a split may win | 4096-step smooth turning trajectory whose unsplit residual settles two penalties | [settledScale](../ModelPreparation.lean) | 6.731 | 3.895 | 1.728× | 13/13 |
| P19 | Select median ranks in the input precision before widening the middle pair | 256 training rows, 24 feature columns with missing values | [widenRanks](../ModelPreparation.lean) | 0.5844 | 0.2385 | 2.451× | 13/13 |
| P20 | Skip mask accumulation for an observed-only window with no missing channels | 4096 rows, 24 columns, centered width 64, complete observations | [observedFold](../ModelPreparation.lean) | 22.79 | 16.57 | 1.375× | 13/13 |
| P21 | Construct the known masks and zero coverage directly for empty price histories | 4096-step entirely unavailable TCN price and return grid with side slopes | [missingContext](../ModelPreparation.lean) | 2.632 | 0.4183 | 6.293× | 13/13 |
| P22 | Count clipped boundary neighborhoods using start/stop events | Eight 512-step training sequences with random direction changes and gaps | [boundaryMembership](../ModelPreparation.lean) | 7.963 | 0.3571 | 22.3× | 13/13 |
| P23 | Compute scalar powers once per distinct run length before restoring per-step weights | Eight 512-step training sequences with short direction runs and power 0.5 | [cachedRunWeights](../ModelPreparation.lean) | 3.739 | 0.492 | 7.599× | 13/13 |
| P24 | Copy the packed input slice once for a contiguous batch of equal-length sequences | 128 consecutive complete eight-step sequences with 12 features each | [batchOffset](../ModelPreparation.lean) | 0.2746 | 0.02345 | 11.71× | 13/13 |
| P25 | Skip temporal differences at zero smoothing and reuse the normalized weight sum | Four 512-step sequences with class weights, ignored targets and zero smoothing | [unsmoothed](../ModelPreparation.lean) | 0.162 | 0.1119 | 1.448× | 13/13 |
| P26 | Index the checkpoint schedule once for all updates and repeats | One seed with 4000 updates and 1000 designated validation checkpoints | [scheduleSet](../ModelPreparation.lean) | 15.31 | 4.168 | 3.673× | 13/13 |
| P27 | Sum constant direction votes in tree order once and broadcast the result | 64 root-leaf trees scoring 4096 distinct feature vectors | [rootVote](../ModelPreparation.lean) | 5.21 | 0.267 | 19.51× | 13/13 |
| P28 | Reuse a single exact summary across constant-input binary64 inference windows | 4096 identical binary32 rows, 24 features and windows 16, 64 and 256 | [repeatedSignificand](../ModelPreparation.lean) | 103.1 | 5.14 | 20.06× | 13/13 |
| P29 | Skip forward/backward carried support when all adjacent signs disagree | 512 alternating signed segment slopes | [independentSlopes](../ModelPreparation.lean) | 0.3746 | 0.008939 | 41.91× | 13/13 |
| P30 | Normalize three class probabilities with ordered vector additions | 128 variable-length sequences (300 or 317 rows), model returning three logits | [threeClassSum](../ModelPreparation.lean) | 6.551 | 5.856 | 1.119× | 12/13 |

## Evaluation

| ID | Change | Workload | Lean lemma | Before (ms) | After (ms) | Speedup | Faster pairs |
|---|---|---|---|---:|---:|---:|---:|
| P31 | Fill each validated dense label exactly once | One observed span over 4,096 steps | [coveredBuffer](../EvaluationReductions.lean) | 0.005069 | 0.002834 | 1.788× | 13/13 |
| P32 | Validate bounded three-direction score columns using the original binary64 sum order | 49,152 saved TCN probability triples across 64 experiments | [probabilityRange and threeColumns](../EvaluationReductions.lean) | 2.587 | 1.113 | 2.325× | 12/13 |
| P33 | Encode class pairs in one mutable histogram bin vector | 49,152 pairs of point labels including unavailable steps | [jointBin](../EvaluationReductions.lean) | 1.15 | 0.2834 | 4.059× | 13/13 |
| P34 | Resolve identical or mutually out-of-tolerance boundary lists directly | 511 matching boundaries on a 4,096-step grid | [identicalBoundaries and separatedBoundaries](../EvaluationAlignment.lean) | 0.066 | 0.00354 | 18.64× | 13/13 |
| P35 | Limit nearest partners to ranks occurring in an ordered assignment | 500 and 510 displaced boundaries, four-step spacing | [feasibleBand and sumOfMinima](../EvaluationAlignment.lean) | 2.876 | 0.122 | 23.58× | 13/13 |
| P36 | Evaluate all single-skip paths by adjacent differences and preserve latest-partner ties | 400 and 401 boundaries with a colliding nearest partner | [moveSkip and skipTie](../EvaluationAlignment.lean) | 2.018 | 0.07923 | 25.47× | 13/13 |
| P37 | Reduce constant lag summaries to one value and classify signed lags in two bins | 4,096 lags of two steps | [equalExtrema, constantSum, constantQuantile and signTotal](../EvaluationReductions.lean) | 1.291 | 0.06982 | 18.49× | 13/13 |
| P38 | Count strict three-way probability leaders directly | 512-step sideways reference with saved TCN output | [uniqueLeader](../EvaluationReductions.lean) | 0.1049 | 0.0442 | 2.374× | 13/13 |
| P39 | Stop before inspecting predictions when no reference interval is sideways | 1,536 growth/decline reference spans | [noSideways](../EvaluationReductions.lean) | 1.236 | 0.726 | 1.703× | 13/13 |
| P40 | Skip the overlap matching sweep for disjoint grid extents | Two disjoint lists of 512 one-step spans | [outside and zeroPrefix](../EvaluationReductions.lean) | 0.6081 | 0.0003862 | 1575× | 13/13 |
| P41 | Locate just the candidate overlaps for a one-to-many IoU assignment | 1,024 one-step spans against one 100-step span | [interior, zeroPrefix and zeroSuffix](../EvaluationReductions.lean) | 0.05043 | 0.01944 | 2.594× | 13/13 |
| P42 | Pool paired F1 counts in one carry-free integer addition per sampled experiment | Saved baseline and TCN counts, 200 paired draws | [packSum, laneBound and unpackSum](../EvaluationAlignment.lean) | 4.63 | 3.264 | 1.418× | 13/13 |
| P43 | Defer state-string projection and start-time calculation to actual differences | 768 pairs of equal labelled intervals | [projectedState](../EvaluationReductions.lean) | 0.6915 | 0.369 | 1.874× | 13/13 |
| P44 | Index identical endpoints for exact IoU matching | 1,024 equal interval pairs at IoU 1 | [unitRatio and distinctBelowOne](../EvaluationReductions.lean) | 0.708 | 0.4631 | 1.529× | 13/13 |
| P45 | Use the diagonal overlap matrix when complete reference/prediction grids align | 768 common span boundaries with differing labels | [diagonal, outside and unitRatio](../EvaluationReductions.lean) | 3.294 | 0.4319 | 7.627× | 13/13 |
| P46 | Accumulate confusion counts in one row or column for a constant sequence | One prediction against 768 reference intervals | [fixedCells and noFixedTransition](../EvaluationAlignment.lean) | 0.6316 | 0.2489 | 2.538× | 13/13 |
| P47 | Reuse zero paired deltas across all defined internal draws for identical models | 64 heterogeneous experiments, same models, 1,000 draws | [uniformSupport](../EvaluationReductions.lean) | 6.724 | 1.937 | 3.471× | 13/13 |
| P48 | Calculate all score quantiles by columns, reducing one-element samples directly | 64 saved TCN experiment counts, 16 draws | [columnPopulation and constantQuantile](../EvaluationReductions.lean) | 0.9349 | 0.6729 | 1.389× | 10/13 |
| P49 | Project the small per-instrument confusion matrix directly into class counts | 128 instrument confusion tables | [pointProjection](../EvaluationReductions.lean) | 2.019 | 0.7468 | 2.704× | 13/13 |

## Annotations and simulation

| ID | Change | Workload | Lean lemma | Before (ms) | After (ms) | Speedup | Faster pairs |
|---|---|---|---|---:|---:|---:|---:|
| P50 | Skip fitting a second intercept when one line already attains the residual tolerance | 4096 exact linear log prices | [lineWithinTolerance](../AnnotationShortcuts.lean) | 0.2546 | 0.04339 | 5.867× | 13/13 |
| P51 | Choose the unsplit price piece when every execution has the same price | 4096 points at one price | [constantPartition](../AnnotationShortcuts.lean) | 0.2899 | 0.008322 | 34.83× | 13/13 |
| P52 | Calculate eligible starts directly from durations when every price is an execution | 4096 execution prices with complete grid | [denseStart](../AnnotationShortcuts.lean) | 0.2955 | 0.2229 | 1.326× | 13/13 |
| P53 | Apply reversal geometry before estimating adaptive noise for isolated-print removal | 4096 monotone prices | [noIsolatedPrint](../AnnotationShortcuts.lean) | 0.107 | 0.032 | 3.345× | 13/13 |
| P54 | Decode a homogeneous strict winner with a zero or tiny switch penalty without the dynamic program | onehot, zero penalty, 4096 points | [strictWinner](../AnnotationShortcuts.lean) | 0.5745 | 0.03325 | 17.28× | 13/13 |
| P55 | Collect adjacent returns and independent market aggregates in a single traversal | 4096 varying prices/trades | [fusedStats](../AnnotationShortcuts.lean) | 4.614 | 3.882 | 1.188× | 13/13 |
| P56 | Resolve a full inactive instrument without building competing missing-price spans | 4096 inactive steps | [fullPause](../AnnotationShortcuts.lean) | 0.9748 | 0.7503 | 1.299× | 13/13 |
| P57 | Skip field serialization and tolerance checks when recorded and recomputed statistics agree exactly | 8-step recorded interval | [identicalStatistics](../AnnotationShortcuts.lean) | 0.05118 | 0.04296 | 1.191× | 12/13 |
| P58 | Use the last unavailable step to certify permanent full coverage | 4096 steps with one gap every seven, full coverage required | [completeSuffix](../AnnotationShortcuts.lean) | 0.1532 | 0.01785 | 8.585× | 13/13 |
| P59 | Scan the partition just produced by annotation without validating its known grid a second time | 4096 validated steps split into 64 fitted 64-step intervals | [validatedScan](../AnnotationShortcuts.lean) | 1.425 | 0.0123 | 115.9× | 13/13 |
| P60 | Collapse conflicting pause candidates to the first largest gain | 500 mutually conflicting candidate intervals | [singlePause](../PauseCandidates.lean) | 0.1719 | 0.07892 | 2.178× | 13/13 |
| P61 | Screen pause gains before computing drift bounds | 4000 subthreshold candidates | [gainGate](../PauseCandidates.lean) | 0.7492 | 0.08777 | 8.536× | 13/13 |
| P62 | Find the first and last execution prices from the two ends of the selected pause | one selected 1792-step window, minimum duration 1024 | [endpoints](../PauseCandidates.lean) | 0.2332 | 0.003372 | 69.16× | 13/13 |
| P63 | Leave all confirmation policies empty when the scan has no selected windows | 85 nonoverlapping 48-step trends with no pauses | [emptyConfirmation](../PauseCandidates.lean) | 0.01198 | 0.006079 | 1.97× | 13/13 |
| P64 | Reuse centered hinge columns in the zero-middle-slope reference fit | 120 candidate fits x 256 observations | [zeroMiddle](../PauseCandidates.lean) | 0.5889 | 0.07995 | 7.366× | 13/13 |
| P65 | Reuse hinge column moments for boundary pairs sharing an endpoint | 1024-step rising plateau falling path | [hingeReuse](../PauseCandidates.lean) | 2.424 | 1.84 | 1.317× | 13/13 |
| P66 | Resolve unchanged quoted ticks before looking up the exact decimal trend threshold | equal positive prices beyond window | [flatTrend](../MarketShortcuts.lean) | 0.0002886 | 0.0001727 | 1.671× | 13/13 |
| P67 | Round ambiguous order ticks from an exact quotient and remainder | exact 101.5 tick midpoint | [nearestEven](../MarketShortcuts.lean) | 0.002866 | 0.0005447 | 5.261× | 13/13 |
| P68 | Initialize independent RNG streams only for participating owners | short mixed market with 240 passive participants and one active | [streams](../MarketShortcuts.lean) | 4.467 | 1.295 | 3.449× | 13/13 |
| P69 | Keep trend traders dormant when the initial random traders cannot fund the first fill | 128 steps, 4 unfunded random participants and 120 trend participants | [noFirstFill](../MarketShortcuts.lean) | 9.424 | 4.228 | 2.229× | 13/13 |
| P70 | Expand the initial observation grid directly when all events are certain holds | 1024 steps with 241 inactive participants | [replayIdle](../MarketShortcuts.lean) | 5.118 | 2.712 | 1.887× | 13/13 |

## Catalog, reports and operations

| ID | Change | Workload | Lean lemma | Before (ms) | After (ms) | Speedup | Faster pairs |
|---|---|---|---|---:|---:|---:|---:|
| P71 | Project observation scalars directly in canonical field order | 4,096 native rows from one instrument | [normalizedProjection](../CatalogWorkflows.lean) | 20.88 | 18.8 | 1.111× | 12/13 |
| P72 | Validate immutable metadata once before partition reads | 515 members including 512 additional held-out snapshots | [reuseValidation](../CatalogWorkflows.lean) | 57.93 | 28.12 | 2.06× | 13/13 |
| P73 | Validate review provenance without hashing a temporary payload | Saved reference set with 64 members | [reviewProjection](../CatalogWorkflows.lean) | 0.263 | 0.02442 | 10.77× | 13/13 |
| P74 | Skip a deep history projection when reservations already agree | Two independently validated revisions with a 512-member reservation | [equalReservations](../CatalogWorkflows.lean) | 1.995 | 0.6419 | 3.107× | 13/13 |
| P75 | Reject an already registered dataset before indexing every exposure key | 10,000 catalog members, registry in memory, rejection path | [registeredImportReadBound and unregisteredImportFallback](../CatalogWorkflows.lean) | 237.9 | 0.003205 | 74,235× | 13/13 |
| P76 | Reuse the validated registry embedded in a full checkpoint | 192 members, in-memory checkpoint, shared revision encoder on both sides | [reuseCheckpoint](../CatalogWorkflows.lean) | 8.178 | 5.928 | 1.38× | 12/13 |
| P77 | Weight direction counts by interval length | 256 intervals of 16 steps, alternating available and inactive | [weightedLabels](../ReportWorkflows.lean) | 0.8191 | 0.1617 | 5.064× | 13/13 |
| P78 | Find visible intervals by two ordered boundary searches | 37-step window on 1,024 three-step intervals | [visibleWindow](../ReportWorkflows.lean) | 0.07862 | 0.004362 | 18.03× | 13/13 |
| P79 | Calculate native grid boundaries and centers on demand | Construct a 4,096-step report axis and visit every center | [unitCenter](../ReportWorkflows.lean) | 1.083 | 0.04436 | 24.41× | 13/13 |
| P80 | Skip JSON decoding when an unescaped action cannot match | 3,000 unrelated lines plus one child completion | [plainActionFilter](../OperationalReductions.lean) | 13.15 | 2.392 | 5.495× | 13/13 |

## Secondary measurements

| ID | Change | Workload | Lean lemma | Before (ms) | After (ms) | Speedup | Faster pairs |
|---|---|---|---|---:|---:|---:|---:|
| S01 | Derive duration summaries from constant extrema without sorting | 4,096 intervals of 32 steps, pooled | [equalExtrema and constantQuantile](../EvaluationReductions.lean) | 0.5402 | 0.07781 | 6.942× | 13/13 |
| S02 | Skip partition search when there is too little execution evidence for two pieces despite enough carried prices | 4096 grid, 5 executed prices and complete carried prices | [insufficientExecutions](../AnnotationShortcuts.lean) | 0.2189 | 0.00366 | 59.83× | 13/13 |
| S03 | Validate probability ranges and normalization from extrema | 4096 by 3 normalized probabilities | [endpointValidation](../AnnotationShortcuts.lean) | 0.09882 | 0.06788 | 1.456× | 13/13 |
| S04 | Calculate the exact zero dispersion of a constant population without rational variance accumulation | 4096 carried prices | [constantDispersion](../AnnotationShortcuts.lean) | 2.765 | 1.911 | 1.447× | 13/13 |
| S05 | Count possible executions before constructing log prices for an eligible observed block | 34 executions in a 1600-step available block, minimum 50 | [insufficientSlope](../AnnotationShortcuts.lean) | 2.62 | 1.935 | 1.354× | 12/13 |
| S06 | Serialize split members as a collection | 192-member saved manifest | [projectedMembers](../CatalogWorkflows.lean) | 1.793 | 1.521 | 1.179× | 11/13 |
| S07 | Skip a union when the key is first seen | 192-member saved manifest | [unionWithSelf](../CatalogWorkflows.lean) | 0.9074 | 0.8319 | 1.091× | 12/13 |
| S08 | Omit superseded fields from the registry serialization | Replacing 512 added memberships in an attested registry | [skipReplacedFields](../CatalogWorkflows.lean) | 4.615 | 4.201 | 1.099× | 11/13 |
| S09 | Reuse the attestation bound to immutable exposure history | Reserve one new benchmark after adding 512 memberships | [reuseAttestation](../CatalogWorkflows.lean) | 10.15 | 8.426 | 1.205× | 10/13 |
| S10 | Share one encoded revision between checksum and decoding | 192 members in a full revision, isolated in memory | [sharedRevisionBytes](../CatalogWorkflows.lean) | 2.095 | 2.079 | 1.008× | 7/13 |
| S11 | Expand a run of step labels from one direction lookup | Complete observed-series projection of a native 4,096-step snapshot | [repeatedLabel](../ReportWorkflows.lean) | 5.117 | 3.045 | 1.681× | 11/13 |
| S12 | Use the exact zero dispersion of a sorted constant series | 8,192 pooled constant observations including quantile construction | [zeroDispersion](../ReportWorkflows.lean) | 2.963 | 0.1335 | 22.2× | 13/13 |
| S13 | Skip global sorting when selecting an experiment by name | One explicit identifier among 1,000 shuffled names | [namedSample](../ReportWorkflows.lean) | 0.1403 | 0.01291 | 10.87× | 13/13 |
| S14 | Increment missing counts only for absent observations | All observable fields of a native 4,096-row export | [missingOnly](../ReportWorkflows.lean) | 10.63 | 3.718 | 2.86× | 13/13 |
| S15 | Use the exact integer residual for native grid validation | Last bin of a native 2,048-step export | [remainingWidth](../ReportWorkflows.lean) | 0.008802 | 0.001345 | 6.543× | 13/13 |
| S16 | Reuse phase summaries when all rows have one predictor mode | 1,024 completed timing records, all warm | [oneMode](../OperationalReductions.lean) | 3.937 | 2.086 | 1.887× | 13/13 |
| S17 | Scan forbidden object-key characters with one compiled class | A nested object key containing a 64-digit digest | [sameKeyScan](../OperationalReductions.lean) | 0.007094 | 0.001831 | 3.874× | 13/13 |
