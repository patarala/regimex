# Models and interval semantics

Regimex labels sustained price direction in a completed experiment. Its models
can use prices before and after the step they are classifying. The
[backend comparison](#learned-backends) describes how each model scores a step.

## Observations and intervals

An export holds one or two instruments on the same grid, up to 4,096 steps and
16 MiB. Every interval belongs to one instrument. Its start is inclusive and
its stop is exclusive, so `[8, 40)` covers 32 steps. The intervals cover every
step exactly once.

| Interval status | Meaning |
| --- | --- |
| `observed` | The interval has enough price observations to assign `growth`, `decline` or `sideways`. |
| `no_trades` | The observations establish a sustained pause in executions. Direction is null. |
| `insufficient_data` | Too few prices are available to classify this part of the experiment. Direction is null. |

The workspace supports two profiles for new references and training.
`direction-32/2.2` (Standard) and `direction-32/2.3` (Exact) share the same
labeling and coverage rules. A zero trade count, zero volume or a
price state of `carried` or `no_execution` establishes that a step had no
executions. A stretch of 32 or more inactive steps forms a pause even when
prices are missing. A stretch of 32 or more missing prices otherwise marks a
gap. Either rule also applies to a shorter stretch that spans the entire sequence.

The remaining blocks need at least four prices and 80% price coverage. Short
gaps and pauses can fall inside a classified interval. The minimum duration is
32 steps, or the length of the whole available block if shorter. Adjacent
intervals with the same direction merge.

Each analysis uses the profile saved in the selected model's bundle.
Check `analysis.version` and `decoder_version` in the result JSON.
Standard is the default and uses `duration-viterbi/1.0`, as do older
profiles 2.0 and 2.1. Exact uses `duration-viterbi/1.1`. In Python, select
it with `AnalysisConfig(version="2.3")`.

Decoder 1.1 computes `-log(max(p, 1e-12))` on every step of an observed block,
including short gaps, then sums the rounded losses and switch penalties
exactly. At equal cost it prefers fewer changes, then the first final
direction in class order, then the earlier start of the final interval.
It applies the same rule recursively to the preceding intervals. This
avoids artificial boundaries on tied evidence.
Use the same profile to create references, select checkpoints and evaluate a fit.

A sideways interval means the model found no sustained rise or decline in
the available prices. It can contain many trades. The report's **Pauses within
trends** overlay highlights trades that stay near one price inside a predicted
trend. The highlight appears only in the report. Both report formats fit
relative log-price changes and accept a plateau or flank at the
exact minimum price coverage. The overlay measures endpoint change from the
first and last execution prices in the pause. [Reading the report](usage.md#read-a-report)

### Reading interval statistics

New results declare `statistics_version: "1.0"`. A one-tick move at a high
price can be smaller than the difference between adjacent rounded log prices.
This version computes the relative move from the price difference first.
For unversioned results, a single formula must reproduce all intervals across
all instruments in the result.

- **Price change** is the percentage difference between the first and last
  available prices. Their step numbers show which part of the interval the
  calculation covers. A null with two distinct endpoint steps means the
  percentage exceeds the finite numeric range.
- **Return standard deviation** measures the variability of one-step log
  returns. Reports show the population standard deviation multiplied by 100.
  Both steps of each return must have prices. A gap breaks the sequence, and
  fewer than two returns give a null result.
- **Trade count and volume** sum the observations available for each field.
  A total is null if the field is missing throughout. The coverage fractions
  show how much of the interval contributed. A null volume with positive
  coverage means the observed total exceeds the finite numeric range.
- **Active-trade fraction** is the share of steps with a positive count among
  steps with a known count. **Longest no-trade run** counts consecutive steps
  with a known zero count. The offline summary's `steps_without_executions`
  also uses volume and price state, so it can count pauses when the count is
  missing.

Profile `direction-32/2.0` recognizes pauses from trade counts alone and
gives missing prices precedence.
Both 2.0 and 2.1 fit absolute log prices and compare the fitted movement
with its threshold exactly.
To use the current rules for a published model, train and publish a new version.

## Synthetic market

Create a dataset through `POST /api/v1/datasets`. Supply `plan.market` to set
the initial prices and participant profiles. With the default sampler,
experiments alternate between one and two instruments. The seed assigns each
instrument a synthetic symbol such as `BTC/USD`. Each participant shares one
cash balance across its instruments.

Each participant acts once per step in a fixed order, with the separately
configured test participant last. A random trader samples buy, sell or hold
from its profile. A trend follower compares the latest execution price with
the price a configured number of trades earlier. It holds while the history
is too short or the change falls below its threshold.

Orders match at the resting price, best price first and oldest order first at
a given price. An order can fill partially. If it reaches the participant's own
resting order, the exchange cancels the incoming remainder. Prices and quantities
use integer ticks and lots. Generator 4.1 rounds each sampled order price to
the nearest tick, choosing the even tick at an exact midpoint. The default
tick and lot sizes are both 0.01.

After each step the generator records executed trades, accepted orders and the
best bid and ask. An empty book side has a null quote. A step without trades has
zero count and volume and carries forward the last price (initially the starting
price). The sampler draws inactive (5%), one-sided (5%), fixed-price (10%) and
mixed participant configurations (80%). Price directions emerge from the trades.

With **Exchange and controlled drift**, the generation seed fixes which
experiments use the exchange and which use single-instrument drift paths.
Recipe `service-exchange-and-drift/2.0` shuffles each source into the
partitions using a separate split seed. Changing that seed preserves every
export. The two sources differ by at most one experiment in each partition. A drift
path can follow a steady trend, reverse, pause before a reversal, or shift
to a new price level while staying sideways. Tick rounding, intermittent
executions, price noise and occasional gaps obscure the underlying direction.
These paths expose prices and execution counts. They have no order book.

## Automatic reference labels

The exchange policy `retrospective-directions/4.6` fits straight lines to log
prices on each available block. The price and activity columns serve different
purposes. A carried close counts toward price coverage, but contributes no
additional price measurement to the fit. When activity is unknown, the
annotator can still use the published price. A block with fewer than four
independent price measurements cannot establish a trend under the default
profile and receives sideways if its prices otherwise meet the availability rule.
Before fitting any pieces, the annotator checks for at least two changes
between consecutive independent prices in the available block. One change
of level by itself gives sideways, even when it occurs near the first or
last execution. A sustained pause or price gap starts a new block.

An isolated price can obscure a trend when the next independent price returns
to the earlier level. For fitting, the annotator interpolates the middle
log price on the original time grid if both moves exceed six robust noise
scales and their net movement is at most one third of the smaller move.
It requires at least five independent prices in the block and leaves
consecutive reversal candidates untouched. A lasting change of level and a
reversal supported by multiple observations remain visible. A genuine
excursion seen in just one price may also satisfy this rule.

The policy penalizes each additional split according to local noise. Within a
piece it compares a straight line with a trend that allows one abrupt change in
price level. The second fit has an extra parameter and can choose where the
level changes. Starting with policy 4.2, the annotator requires the reduction
in squared error to exceed `3 × log(n) × SSE / n`, where `n` is the number of fitted prices and
`SSE` is the residual sum of squares of the second fit. This helps keep a
noisy trend intact while allowing a one-off move followed by flat prices to
receive sideways. Under the default profile a slope must explain at least half
the price variation. Since policy 4.3, the annotator recomputes the winning
slope and explained fraction from deviations about the mean on each side of the
level change. It uses local log returns within each level unless isolated
prints were filtered. In that case the fit keeps the interpolated prices.
The tolerance at each threshold accounts for price rounding, the spread
of the measured prices and how far apart the executions are in time.

Since policy 4.4, the fit also considers a displaced price at either end of the piece
(at least five measurements) or two abrupt changes (at least six). This
handles a short excursion followed by a return to the original level.
A lone price contributes no slope or duration. On a coarse price grid,
two changes in the same direction can be an ordinary staircase. The fit
normally keeps those changes unless the movement within the levels meets
both trend thresholds.

Since policy 4.5 the annotator handles one exception. Suppose the price rises twice, yet falls
within each of the three levels. If all three net moves oppose both shifts,
their combined log movement reaches the noise floor and the opposing slope
passes the fit threshold, the annotator excludes the shifts before applying
the minimum movement. A small decline then becomes sideways as the threshold
rises. The same rule applies in reverse. Flat steps and tiny fluctuations
keep the staircase interpretation.

For an execution gap of `d` steps, let `r` be the log return and `v` the
median of `r / d` over the piece. Set `e = abs(r - v × d) / sqrt(d)`.
A candidate requires both `abs(r) > 6 × noise_floor` and
`e > 6 × max(noise_floor, 1.4826 × median(e))`. The fit must improve by
one error penalty per extra offset, with at least one penalty for trying
a new fit. For three or more candidates the original comparison stands.

Neighboring slopes of the same sign contribute their movement over the distance
between their first and last supporting observations. A cumulative absolute
log movement of at least `log1p(0.005)` establishes growth or decline.

The annotator also tests for a horizontal stretch lasting one to two minimum
interval durations. Inside a trend, executed prices must support the plateau
and both flanks, and a flat middle must explain the data better than continued
movement. Between opposite trends it compares a sharp turn with a flat top
or bottom. Both fits see the same prices. A plateau needs a gain above the
estimated noise and a middle slope smaller than one quarter of the weaker
flank. Boundaries remain on the original time grid. Interval statistics use the
original rows, including carried prices.

Starting with policy 4.6, the annotator fits one trend on each side of a
proposed plateau, holding its boundaries fixed. Each side must still support
its original direction. For example, a 32-step flank with executions from
step 11 through step 31 has 20 steps of measured movement. Carried closes
before the first execution contribute to coverage only. The annotator checks
pauses in time order, so a second pause must leave enough movement since the
first. At a peak or valley the annotator picks the best fit with a sufficiently
flat middle that still improves on a sharp turn. If either remaining trend
lacks support, the previous boundaries stand. Report pause markers follow
their own policy.

New mixed preparations use `exchange-and-drift/2.6`. Exchange snapshots use
policy 4.6. For a controlled-drift snapshot the service reproduces its latent
path from the seed, checks the export digest and projects the known directions
onto the available grid. The projection preserves duration and price-coverage
constraints and has zero switch penalty. Exchange scores measure agreement
with retrospective labels. Controlled-drift scores measure recovery of a
known synthetic direction.

Saved references retain their policy. Mixed policies 2.5 and 2.4 use exchange
policies 4.5 and 4.4 respectively. Both preserve the parent directions when
inserting a plateau. Mixed policy 2.3 uses exchange policy
4.3, which permits one change with two or more prices on each side.
Mixed policy 2.2 uses exchange policy
4.2, which compares the explained fraction exactly and can fit a trend
across a single price change. Mixed policy 2.1 uses exchange policy
4.1, which accepts a level change on any fit improvement above numerical
roundoff. Mixed policy 2.0 keeps exchange policy
4.0, which fits the original independent prices. Exchange policies 3.0 and 3.1 count
carried closes in the fits. Version 3.0 also uses its original absolute
variance cutoff. Mixed policies 1.0 and 1.1 both use exchange policy 3.1.
Only 1.0 applies the prediction switch penalty to its controlled references.

To prepare an independent review with predictions hidden, run the following
from the checkout with a new output directory.

```sh
uv run --locked --extra viz regimex report --input export.json --output var/blind --blind
```

Open `var/blind/index.html`. The reviewer's template is
`var/blind/annotation-draft.json`. Its `experiment_id` is the export's
`content_sha256`, the digest of its canonical JSON content. Reference import
uses that value to match the completed draft to its snapshot.

### Offline synthetic drift teacher

For experiments with alternative automatic labels, `synthetic-drift-teacher/1.0`
fits 28 randomized trees to the known drift in 768 synthetic paths. Its training
seeds start at 2,992,000,000 and path lengths cycle through 256, 512 and 1,024
steps. On each available block the teacher estimates slopes over five window
sizes, using elapsed time between executions. The shared profile 2.2 decoder
turns the resulting probabilities into direction intervals on the original grid.

From the checkout, fit the teacher into a new directory and apply it to one
completed export. Replace `export.json` with the input file.

```sh
uv run --locked --extra ml python scripts/synthetic_label_teacher.py fit var/synthetic-teacher
uv run --locked --extra ml python scripts/synthetic_label_teacher.py apply \
  var/synthetic-teacher/teacher.npz export.json var/synthetic-teacher/labels.json
```

`fit.json` records the generator and recipe digests, class counts, estimator
settings and library versions. Both commands verify the numeric arrays against
the frozen fit. The output labels identify their source as
`experimental_automatic` and record the policy, weights digest, export content
digest, time grid and analysis profile.

## Learned backends

Each backend returns one probability for each of the three directions at every
original step. A shared decoder chooses intervals using the probabilities, a
penalty for switching direction and the availability and duration rules above.
Checkpoint selection scores the resulting boundaries and directions. Analysis
also computes the price, trading and coverage statistics displayed for each interval.

| Backend | How it scores a step |
| --- | --- |
| Segment MoE | Mixes two predictions for each price segment. One expert follows sustained movement and the other compares patterns in neighboring slopes. |
| Routed TCN + Segment MoE | Chooses one blend of temporal and segment predictions per instrument using its price changes and the agreement between both branches. |
| Adaptive direction forest | Fits trends over price-dependent spans, then averages tree probabilities using the span and its neighboring trends. Fits each side of a sustained availability gap independently. |
| Logistic baseline | Applies fitted linear weights to summaries of price, trades, orders, spread and missingness. [Window settings and gap behavior](baseline-context.md) |
| Temporal convolutional network (TCN) | Learns price patterns from centered windows and whole-instrument statistics using dilated convolutions. [Inputs, network and training](tcn.md) |

Training and validation contain separate experiments. All instruments from one
experiment and all members of a split group stay together. Validation and test
reject snapshots that repeat a complete instrument series from another snapshot,
even when the run and instrument IDs differ. Their references require one
snapshot per source run, split group and generator-scoped seed. When a run has
several revisions, choose the one to evaluate before registering its reference set.
For exports from `regimex generate`, both local catalogs and the API verify the
declared seed against the run ID and generator configuration.

The packaged backends need every direction in their training targets. Learned
weights and preprocessing use training data only. Model selection requires at
least one validation interval with a known direction. When a backend compares
settings or checkpoints, it selects the highest decoded validation interval
macro-F1 and breaks ties with the first result. The administrative workflow
covers benchmark reservation, freezing the model and final evaluation.
[API guide](api.md#administration)

### Segment MoE

**Segment MoE** (`segment-moe` in the API) is a segment-based mixture of
experts. Each expert sees the current price segment and up to four neighboring
segments on each side. The first accumulates movement across consecutive
slopes that point in the same direction. The second learns patterns in the
slopes and their goodness of fit,
evaluating both the original and sign-reversed movements. A third network,
the gate, reads price-change statistics for the whole observed block and sets
the relative weights of the two predictions. Both experts run on every
available segment. Availability gaps reset the context. For new fits, the gate
compares prices 1, 4, 16 and 32 steps apart on the original time grid.
A pair contributes when both endpoints have a price. With fewer than two
pairs at a given lag, its statistics are zero. Segment MoE bundles with
feature layout version 1.0 measure those lags in observed prices, skipping
missing steps. The gate follows the
mixture-of-experts principle described by [Jacobs et al. (1991)](https://www.cs.toronto.edu/~hinton/absps/jjnh91.html).
The segment features and the two expert designs are specific to Regimex.

New fits (`segment-moe/1.7`) choose segment boundaries on the original step
grid by minimizing line-fit error plus a penalty per split. A carried close
counts toward coverage and fixed-lag returns. When a step is known to have
no execution, the experts omit that price from the line fit. They measure
movement from the first to the last price used in the fit, keeping the time
between them. For example, prices at steps 6 and 32 are 26 steps apart even
if there were only three other trades in between.

The boundary search uses the same price-only calculation as the automatic
labeler. It reads no saved labels or reference boundaries. Check
[known-direction scores](quality.md#find-the-score-for-a-model) separately
to see how well the model follows trends specified by the generator.

For each segment, the experts get the slope and goodness of fit of a single
line and a second estimate that allows a change in price level. Starting with
feature layout `segment-moe/1.6`, the second estimate uses a separate intercept
only when the reduction in squared error exceeds `3 log(n) × SSE / n`. Here
`n` counts prices used in the fit and `SSE` is the residual sum of squares with the
extra intercept. This keeps small fluctuations from reversing the fitted
trend. After choosing a split, the extractor recenters prices on each side so
a large level change cannot overwhelm a small slope. Loaded bundles select
their original layout. Routed features 1.3 still use Segment MoE layout 1.5.

The worker starts both experts and the gate from scratch. It fits the block
feature scaling on training experiments, then updates all three networks
together using the cross-entropy of their mixed prediction. A segment’s target
is normally the share of its labeled steps in each direction. Its loss is weighted by
the square root of its labeled step count. Each minibatch uses the same mean
segment weight from the training set, so even a batch of one retains that weight.

With `label_weighting="stability"`, the worker checks automatic exchange
labels on a two-tick price grid and at 90% and 110% of the movement threshold.
Each labeled step contributes `1 / (1 + d)` to its original direction, where
`d` counts the probes that changed that label. The target uses the resulting
class proportions and the segment weight is multiplied by the mean contribution
of its labeled steps. Human and controlled-drift references retain unit weight.
All evaluation scores use the original references and weights.

The default run uses a context width of 32, AdamW and up to 24 epochs, with validation after each
epoch. Six consecutive checks without improvement stop training. The saved
checkpoint has the highest decoded validation interval macro-F1.

The service worker runs on CPU. The
[feature extractor](../src/regimex/backends/segment_moe_features.py) fits
variable-length price segments with NumPy. The
[experts and gate](../src/regimex/backends/segment_moe_network.py) operate
on PyTorch tensors. The [backend](../src/regimex/backends/segment_moe.py)
batches segments and returns the probabilities to the shared interval decoder.

### Routed TCN + Segment MoE

The `routed-experts` backend combines a 32-channel temporal convolutional
network with a segment-based mixture of experts. Its segment branch blends
three estimates based on sustained movement, neighboring segments and the
current segment. Both branches return probabilities for sideways, growth
and decline on the same step grid.

The worker sets aside roughly one fifth of the training groups for
calibration, keeping every direction in the groups used to fit the neural
weights and preprocessing. Related snapshots stay together. The router
orders groups by observation fingerprints so that the same dataset and
seed give the same split across accounts and offline runs.

Both neural branches train with AdamW. At each
validation check, the worker tries temporal weights of 0%, 25%, 50%, 75%
and 100% on each calibration instrument. The segment branch supplies the
remaining weight. It decodes each blend and measures the overlap of matched
intervals with the same direction. A randomized regression forest learns to
predict those scores from price changes and the two branches' confidence and
disagreement. Each calibration group contributes equal total weight.

New fits use `routed-temporal-segment/1.4`. The segment branch uses the
same execution times and price measurements as [Segment MoE](#segment-moe)
layout `1.7`. Routed bundles with layout `1.3` keep the partition and price
measurements from `segment-moe/1.5`.

Since version 1.1 the router computes relative log-price changes directly
so changing price units preserves small movements near its threshold.
Bundles with version `1.0`, including
historical portable imports, retain their original differences of log prices.

A routed model can include a neural correction fitted to a frozen parent.
For each step, it combines the parent's centered log probabilities with
features of nearby execution prices. The features describe the fitted piece, two neighboring
pieces on either side, four centered windows and activity in the available
block. A two-layer network with 48 and 24 hidden units adjusts the three class
logits. The bundle stores its mixing strength, feature scales and weights. The
worker applies the correction before decoding. Fitting the standard routed
architecture in Training produces the temporal and segment branches described
above. [Price-shape correction](../src/regimex/backends/routed_residual.py)

For correction fits, record `residual_feature_version` in the selection receipt.
Version `routed-price-shape-residual/1.1` assigns zero slope, fit and dispersion
to windows with fewer than two distinct execution prices. Their coverage still
counts observed prints. If subtracting cumulative sums would lose precision,
the correction fits the window on locally centered prices instead.
Older receipts without this field use version `1.0`,
which preserves the original floating-point calculations for their weights.

At inference, the forest chooses the highest-scoring blend from observations
and branch predictions alone. The shared decoder then produces the intervals.
The default router uses 96 trees, maximum depth 8 and a minimum leaf size
of 8 calibration instruments for splits. When every tree has a single leaf,
the model uses one fixed mixture for all instruments. At a temporal weight of
0% only the segment branch runs, and at 100% only the temporal branch runs.
The worker selects
the combined checkpoint on separate validation experiments using decoded
interval macro-F1. For a new workspace fit with both exchange and controlled-drift
validation references, the evaluator scores each source separately and selects
the checkpoint with the highest mean of the two scores. With a single source,
it pools the interval counts across validation experiments. [How to compare the scores](quality.md#read-the-metrics)

### Adaptive direction forest

Choose **Adaptive direction forest** in the training workspace. Each run fits
one forest and reports its decoded validation interval macro-F1. The seed
controls the randomized splits. The defaults are 40 trees, maximum depth 12
and seed 173.
The number of split decisions in the fitted forest depends on the training data.

After fitting, the worker measures how the interval score changes as more
trees contribute their votes, in the order they were fitted. It computes
validation features once, averages the class probabilities at each sampled
tree count and applies the usual interval decoder. A smaller memory budget
can reduce the number of measurements. The reported model score uses every tree.

**Price features** controls how the forest reads the observed price path.
The default, **Greedy**, splits a span at the step that most improves its fit,
then considers its two sides separately. **Multiscale** fits a sequence of
spans at three boundary penalties. It measures the slope both with and without
an adjustment for a shift in the price level.

Both forests and the segment expert require enough independent prices to fit
a trend. For example, one execution every 16 steps can fill 48 steps with
three observed prices and 45 carried closes. At the default minimum of four
observations, the block keeps all 48 steps and contributes no directional
evidence. Unknown trade totals alone do
not invalidate a published price. This rule starts with feature versions
1.2 for Greedy, 1.4 for Multiscale, 1.5 for Segment MoE and 1.3 for routed models.

Starting with Multiscale 1.3, Segment MoE 1.4 and routed features 1.2, the
search numbers cuts from the start of each available block. Prepending a gap
leaves the candidates unchanged within that block. For example, a 64-step
reversal with a 32-step minimum retains its only possible cut at step 32.
The search checks every position for up to 192 candidates. For longer blocks
it checks at most 512 positions, including the earliest and latest possible
cuts. If prices are missing, the search moves each candidate to the nearest
step where both sides meet the coverage threshold. It then jointly refines
the cuts within one grid stride. This lets two neighboring cuts move together
while preserving the minimum duration of the span between them.
Earlier feature versions use an absolute grid.

Both the multiscale forest and Segment MoE accept a candidate segment when
its observed price fraction meets the profile's minimum coverage. For example,
55 observed prices across 100 steps qualify at a threshold of 0.55. Multiscale
forest feature layout 1.0 and Segment MoE layouts 1.0 and 1.1 retain a rounding
rule that can exclude a segment exactly at the threshold. A blended forest
uses the version of each parent.

**Training weights** controls how much each labeled step contributes to the
fit. **Per step** weights all steps equally. **Interval** gives more weight
to steps in shorter reference intervals while preserving the total weight
of each direction class. Both settings use the same inference inputs.

For the API, set `architecture_id` to `adaptive`. The following fields configure
the forest and its single fit:

```json
{"parameters":{"trees":40,"max_depth":12},"policy":{"optimizer":"extra_trees","seeds":[173]}}
```

To use the alternative settings, add `"feature_set": "multiscale"` or
`"sample_weighting": "interval"` to `parameters`.

For a saved forest with one history point, the operator can attach a curve
measured on the original validation set. The JSON for
`--forest-validation-curve` contains `bundle_sha256`, `dataset_sha256`
(the validation dataset), `validation_reference_sha256`,
`metric` (`decoded_segment_macro_f1/iou-0.50`) and `points`.
Each point has `trees` and `validation_segment_macro_f1`. Supply at least
two points in increasing tree count. The last count and score must match
the full forest. Regimex stores the measurements with the run's metrics
and preserves the original bundle and fit history.

An imported blended forest bundles both parents. It averages their class
probabilities before decoding. When comparing an ensemble on independent
data, check the training and selection groups of both parents.

## Direction quality reports

The operator can attach interval scores to a completed run with
`regimex service register-model --direction-quality FILE`. Each row covers
one reference and one split. A controlled generator can supply its drift
schedule as an independent reference even when the model trained entirely on
automatic labels. A low score against that schedule can reveal errors that
agreement with the training labeler hides.

| JSON field | Value |
| --- | --- |
| `bundle_sha256` | SHA-256 of the model's verified `manifest.json`. |
| `protocol_sha256` | SHA-256 of the plan defining groups, references, inference and matching. |
| `metric`, `class_names` | `decoded_segment_macro_f1/iou-0.50` and `["sideways","growth","decline"]`. |
| `rows[].reference`, `split` | `simulator` or `known_direction`, and `train`, `validation` or `independent`. |
| `rows[].reference_sha256` | Identity of the reference set used for that measurement. Training and selection references must appear in the bundle's provenance. For independent data use a digest binding the actual reference labels or their reproducible schedule. |
| `rows[].groups[]` | Each group has a stable `group_sha256` and a `counts` array of three `[true_positive,false_positive,false_negative]` triples in class order. |

Match intervals within each instrument and view before pooling counts by
dependence group. For simulator seeds the scoring script hashes the canonical
JSON array `["seed", namespace, decimal_seed_string]`. For an external
group without a seed it hashes `["group", namespace, group_id]`. Use the same
identity across lengths, instruments and views of the same group. The service
rejects group overlap between reported splits. The evaluator must also check
exposure against datasets outside the report before calling a cohort independent.
For an ensemble, this check includes every parent's training and validation
labels. Older ensemble manifests that name additional datasets without their
label hashes can still run inference. To record an independent score, repack
the ensemble from its original parent bundles so those hashes can be verified.

The row for the model's original validation reference set must reproduce the
selection score recorded in the bundle. For a selection that weights simulator
agreement and known direction equally, supply both validation rows and set
`validation_aggregation` to `equal_reference_weight`. Their reference digests
must hash to the bundle's composite reference in the order `simulator`, then
`known_direction`, and their mean must reproduce the selected score.
Within each row the service sums each class's counts
across all groups, computes its F1 and
averages the three classes. An absent class contributes zero. A row with
no reference intervals cannot be scored. When extending a report, include
all previously submitted rows and the same protocol. Re-importing the
same measurements preserves the original history. [Score a saved model](cli.md#compare-training-and-independent-scores)

## Saved models

When importing a bundle with `regimex service register-model`, use
`--runtime-file PATH` to pin its inference settings. For the logistic baseline
and TCN, this configuration limits numerical work to one CPU thread and each
batch to two instrument sequences:

```json
{"device": "cpu", "threads": 1, "max_batch_size": 2}
```

The adaptive forest fits its trees sequentially (`n_jobs=1`) and predicts one
instrument at a time. A larger thread or batch limit keeps that execution order.
For a thread-count change alone the CLI also accepts `--threads N`. Each saved
analysis records its resolved inference policy. Registering an existing model
version with a different policy returns a conflict.

For CPU models using PyTorch, a process-level `OMP_THREAD_LIMIT` must allow
the requested number of threads. For local training, allow enough for both
the fit and the verification prediction. If your environment permits only
one thread, set both runtimes to one before starting the fit. For a
multi-threaded run, leave `OMP_DYNAMIC` unset or set it to `FALSE` so OpenMP
keeps the team size PyTorch requests.

The inference setting `model_cache_budget_bytes` defaults to 512 MiB. Regimex
checks the bundle size at registration. The forest also checks the size of its
decoded tree arrays before inference. The service setting
`REGIMEX_CACHE_BUDGET_BYTES` limits the combined size of bundles in the
local cache and defaults to 512 MiB.

Regimex discovers trusted backends through the `regimex.models` entry point.
The API reads their descriptors. Workers load the scientific libraries and
check device support. The packaged backends run on CPU and use the `ml` extra.
By default a backend runs the same check for fitting and prediction. A backend
can declare an `inference_probe` with the subset of dependencies its saved
predictor needs. The baseline, adaptive forest and routed model use this path
to load numeric weights without importing scikit-learn during analysis.

Each bundle contains weights, preprocessing, configuration, class order,
validation evidence and training history. At the end of training Regimex
reloads the bundle and checks that it reproduces the validation probabilities.
Analyses use the published weights and preprocessing. The baseline stores
its coefficients as numeric arrays. The forest stores tree splits, thresholds
and class probabilities in a numeric NPZ file with a versioned preprocessing
record. Segment MoE stores a fixed layout of little-endian float32 weights
and the training mean and scale for its block features. The TCN stores a restricted Torch state dictionary. Its
`temporal-tcn/2.0` and `temporal-tcn/3.0` codecs share the same inference
procedure and record training by epoch and optimizer update respectively.
