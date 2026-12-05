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

With the current profile, `direction-32/2.2`, a zero trade count, zero volume,
or a price state of `carried` or `no_execution` establishes that a step had no
executions. A stretch of 32 or more inactive steps forms a pause even when
prices are missing. A stretch of 32 or more missing prices otherwise marks a
gap. Either rule also applies to a shorter stretch that spans the entire sequence.

The remaining blocks need at least four prices and 80% price coverage. Short
gaps and pauses can fall inside a classified interval. The minimum duration is
32 steps, or the length of the whole available block if shorter. Adjacent
intervals with the same direction merge.

A sideways interval means the model found no sustained rise or decline in
the available prices. It can contain many trades. The report's **Pauses within
trends** overlay highlights trades that stay near one price inside a predicted
trend. The highlight appears only in the report. Both report formats fit
relative log-price changes and accept a plateau or flank at the
exact minimum price coverage. The overlay measures endpoint change from the
first and last execution prices in the pause. [Reading the report](usage.md#read-a-report)

### Reading interval statistics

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

Saved models use the profile in their bundle. Profile `direction-32/2.0`
recognizes pauses from trade counts alone and gives missing prices precedence.
Both 2.0 and 2.1 fit absolute log prices and use an exact threshold comparison.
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

The exchange policy `retrospective-directions/4.1` fits straight lines to log
prices on each available block. The price and activity columns serve different
purposes. A carried close counts toward price coverage, but contributes no
additional price measurement to the fit. When activity is unknown, the
annotator can still use the published price. A block with fewer than four
independent price measurements cannot establish a trend under the default
profile and receives sideways if its prices otherwise meet the availability rule.

An isolated price can obscure a trend when the next independent price returns
to the earlier level. For fitting, the annotator interpolates the middle
log price on the original time grid if both moves exceed six robust noise
scales and their net movement is at most one third of the smaller move.
It requires at least five independent prices in the block and leaves
consecutive reversal candidates untouched. A lasting change of level and a
reversal supported by multiple observations remain visible. A genuine
excursion seen in just one price may also satisfy this rule.

The policy penalizes each additional split according to local noise. Within a
piece it compares a line with a line that can make one abrupt change in level.
A single move followed by a flat price can therefore receive sideways. A slope
must explain at least half the price variation under the default profile.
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

New mixed preparations use `exchange-and-drift/2.1`. Exchange snapshots use
policy 4.1. For a controlled-drift snapshot the service reproduces its latent
path from the seed, checks the export digest and projects the known directions
onto the available grid. The projection preserves duration and price-coverage
constraints and has zero switch penalty. Exchange scores measure agreement
with retrospective labels. Controlled-drift scores measure recovery of a
known synthetic direction.

Saved references retain their policy. Mixed policy 2.0 keeps exchange policy
4.0, which fits the original independent prices. Exchange policies 3.0 and 3.1 count
carried closes in the fits. Version 3.0 also uses its original absolute
variance cutoff. Mixed policies 1.0 and 1.1 both use exchange policy 3.1.
Only 1.0 applies the prediction switch penalty to its controlled references.
[Reference policy comparison](evaluations/label-stability.md#execution-aware-reference-policy)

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

Keep whole experiments and related seeds together when preparing training
data. For a run with several revisions, choose the revision to evaluate
before registering its references. The dataset checks and registration steps
are in the [API guide](api.md#1-create-observations-and-references).
[Model quality](quality.md#compare-models) explains how validation guides
selection and when to open a reserved benchmark.

### Segment MoE

**Segment MoE** (`segment-moe` in the API) is a segment-based mixture of
experts. Each expert sees the current price segment and up to four neighboring
segments on each side. The first accumulates movement across consecutive
slopes that point in the same direction. The second learns patterns in the
slopes and their goodness of fit,
evaluating both the original and sign-reversed movements. A third network,
the gate, reads price-change statistics for the whole observed block and sets
the relative weights of the two predictions. Both experts run on every
available segment. Availability gaps reset the context. New fits measure
price changes at lags on the original grid. Feature layout 1.0 counts
observed prices at those lags, which changes the gate inputs across gaps.
The gate follows the
mixture-of-experts principle described by [Jacobs et al. (1991)](https://www.cs.toronto.edu/~hinton/absps/jjnh91.html).
The segment features and the two expert designs are specific to Regimex.

A workspace fit trains both experts and the gate together from scratch.
Each segment contributes according to its labeled steps. The
[feature extractor](../src/regimex/backends/segment_moe_features.py),
[expert and gate definitions](../src/regimex/backends/segment_moe_network.py)
and [training backend](../src/regimex/backends/segment_moe.py) give the
feature calculations, loss weights and checkpoint procedure.

The [offline Segment MoE comparison](evaluations/neural-direction.md#segment-moe-on-exchange-prices-and-known-drift)
used a separately fitted exchange expert and a pretrained drift expert.
Its benchmark scores apply to the named offline bundle. A workspace fit
records its own scores.

### Routed TCN + Segment MoE

The `routed-experts` backend combines a 32-channel temporal convolutional
network with a segment-based mixture of experts. Its segment branch blends
three estimates based on sustained movement, neighboring segments and the
current segment. Both branches return probabilities for sideways, growth
and decline on the same step grid.

The model reserves whole training groups for calibration. On these groups
it scores five blends from all-segment to all-temporal. A forest learns to
choose a blend for each instrument using price changes, expert confidence
and disagreement. [Router calibration](../src/regimex/backends/routed_training.py)

New fits use feature version `routed-temporal-segment/1.1`. Its router computes
relative log-price changes directly so changing price units preserves small
movements near the router's threshold. Bundles with version `1.0`, including
historical portable imports, retain their original differences of log prices.

Portable bundles with feature version `routed-price-shape-residual/1.0`
also adjust the frozen parent's predictions using nearby execution prices
before decoding. Standard Training runs fit the two branches and router.
[Price-shape correction](../src/regimex/backends/routed_residual.py)

If every router tree has one leaf, every instrument uses the same blend.
The [training guide](training.md#start-training) explains the calibration
sample needed for a split. See [Model quality](quality.md#read-the-metrics)
for the difference between pooled and equal-source validation scores.

### Adaptive direction forest

Choose **Adaptive direction forest** in the training workspace. Each run fits
one forest and reports its decoded validation interval macro-F1. The seed
controls the randomized splits. The defaults are 40 trees, maximum depth 12
and seed 173. These are the settings used in the [direction model comparison](direction-context.md).
The number of split decisions in the fitted forest depends on the training data.

The validation curve shows how the score changes as more trees contribute.
The saved model uses all its trees. [Forest fitting and scoring](../src/regimex/backends/adaptive.py)

**Price features** controls how the forest reads the observed price path.
The default, **Greedy**, splits a span at the step that most improves its fit,
then considers its two sides separately. **Multiscale** fits a sequence of
spans at three boundary penalties. It measures the slope both with and without
an adjustment for a shift in the price level.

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

For a saved forest with one history point, `--forest-validation-curve`
attaches measurements from its original validation set. The last point must
reproduce the saved full-forest score. See [the import procedure](cli.md#choose-where-training-runs)
and the [ForestValidationCurve contract](../src/regimex/admin_contracts.py)
for the required identities and point fields.

The imported model `direction-blend-500-v3` runs both the released greedy
forest and the larger multiscale forest, then averages their class
probabilities before decoding. Its bundle includes both parents' weights and
training records. [Evaluation and import command](large-direction-forest.md#combining-two-trained-forests)

## Direction quality reports

The operator can attach interval scores to a completed run with
`regimex service register-model --direction-quality FILE`. Each row covers
one reference and one split. A controlled generator can supply its drift
schedule as an independent reference even when the model trained entirely on
automatic labels. A low score against that schedule can reveal errors that
agreement with the training labeler hides.

Use the [scoring and import commands](cli.md#compare-training-and-independent-scores)
to generate a report for saved weights. For a custom evaluator,
`DirectionQualityEvidence` defines the JSON fields, class order, interval
counts and digest checks. The scoring script constructs the group identities.
[Report contract](../src/regimex/direction_quality.py) · [Scoring script](../scripts/measure_direction_quality.py)

Score each instrument and view separately, then pool counts for views that
share a seed. Before calling a split independent, check exposure outside the
report, including every ensemble parent's training and validation data.
An older ensemble missing its parents' label digests needs to be repackaged
from the original bundles before registering independent scores.

Original validation evidence must reproduce the selected score. An
equal-weight selection needs both reference rows and
`validation_aggregation` set to `equal_reference_weight`. To add new
measurements, include the previous rows under the same protocol.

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

Workers load the backend named by the bundle and restore its weights and
preprocessing for analysis. Training checks the saved bundle against its
validation predictions. The manifest identifies the codec and records
training and validation evidence. [Bundle schema](../schemas/model-bundle.schema.json) ·
[Backend discovery](../src/regimex/model_registry.py) · [Installed backends](../src/regimex/backends)

The [reference TCN benchmark](evaluations/reference-releases.md#boundary-sensitivity)
reports agreement with automatic labels at several boundary tolerances.
