# Stability of automatic direction labels

## Fitting a change in price level

We compared exchange policies 4.1 and 4.2 on two held-out populations with
known directions. The fit threshold was fixed on separate validation seeds.
Each population contributed half of the mean interval macro-F1 at IoU 0.5.

| Confirmation population | Independent seeds | Policy 4.1 | Policy 4.2 |
| --- | ---: | ---: | ---: |
| Controlled drift | 192 | 0.95082 | 0.95833 |
| Stress paths with different execution densities | 72 | 0.91431 | 0.91664 |
| Equal-weight mean | | 0.93256 | 0.93749 |

The gain was 0.00492, with a paired 95% bootstrap interval of
0.00051–0.01147. The 4,000 draws resample whole seeds within each population.
On 72 additional exchange simulations, the policies disagreed on 297 of
36,665 classifiable steps (0.81%). These simulations have no independent
direction labels.

We also tested whether the label change improved a fitted model. Both adaptive
forests had 40 trees and a depth limit of 12. They shared an estimator seed and
training exports (96 exchange and 96 controlled-drift experiments). Only the exchange
training targets differed. Against a shared exchange 4.1 reference and the
drift oracle on 96 new experiments per source, equal-source interval macro-F1
was 0.92311 with 4.1 training labels and 0.91269 with 4.2 labels. The paired
95% interval for the difference was −0.03116 to +0.00637. This fit did not
establish a downstream gain.

To reproduce the confirmation from the two versioned policies, supply a new
output file. The script compares the labels and writes each seed's interval
counts.

```sh
uv run --locked --extra ml python scripts/replay_level_fit_comparison.py var/level-fit-confirmation.json
```

## Execution-aware reference policy

We compared retrospective exchange policies 3.1 and 4.0 on fresh paths whose
directions were specified before drawing noise, ticks and execution times.
Each length used 32 independent seeds. Four shapes per seed each had a complete
and a masked view. Another 32 seeds produced eight stress shapes under three
execution densities. The primary metric was one-to-one interval macro-F1 at
IoU 0.5. We averaged the nine length/view scores equally.

| Steps or stress view | Price or execution view | Policy 3.1 | Policy 4.0 |
| --- | --- | ---: | ---: |
| 256 | Complete | 0.8566 | 0.9595 |
| 256 | Masked | 0.8416 | 0.9302 |
| 512 | Complete | 0.7872 | 0.9406 |
| 512 | Masked | 0.8037 | 0.9273 |
| 1,024 | Complete | 0.6915 | 0.9572 |
| 1,024 | Masked | 0.7647 | 0.9707 |
| Stress | Execution every step | 0.8795 | 0.9256 |
| Stress | Dense executions | 0.8737 | 0.9233 |
| Stress | Sparse executions | 0.7373 | 0.8729 |

Across 1,536 views the mean rose from 0.8040 to 0.9341. The paired 95%
bootstrap interval for the gain was 0.101–0.156 (5,000 draws), resampling whole seeds within
length and keeping derived views together. Both rules marked the same steps
unavailable. On 48 fresh order-book simulations the direction changed on
730 of 32,107 classifiable steps (2.27%). Those simulations have no known
underlying direction. Sparse 32-step plateaus remain difficult. Of 32 such
plateaus, policy 3.1 found 13 and added nine false positives. Policy 4.0 found
12 and added one false positive. With executions at every step the same
short-plateau comparison improved from 15 matches to 25.

We also applied both exchange rules to 64 fresh controlled-drift exports with
known directions. The unchanged fitted bundle `routed-experts-20261129` scored
0.9568 interval macro-F1 against the oracle. The weak reference policies scored
0.7528 and 0.9398 respectively. Of 36,293 steps where the model recovered the
oracle direction, the old labels disagreed on 1,687 and the new labels on 630.
The new rule corrected 1,357 such disagreements and introduced 300. These
figures describe this diagnostic population and bundle. The training pipeline
uses the oracle directly when it can verify a native controlled-drift export.

To reproduce the four panels in a fresh directory, run the following from the
checkout. The `all_views` entry contains the equally weighted point estimates
and paired interval.

```sh
out=var/reference-4-comparison
mkdir -p "$out"
old=retrospective-directions/3.1
new=retrospective-directions/4.0
seed=3658410000
for steps in 256 512 1024; do
  uv run --locked --extra ml python scripts/check_execution_label_quality.py \
    "$out/$steps.json" --steps "$steps" --first-seed "$seed" --groups 32 --methods "$old" "$new"
  seed=$((seed + 1000))
done
uv run --locked --extra ml python scripts/check_execution_label_quality.py \
  "$out/stress.json" --steps stress --crossed --first-seed "$seed" --groups 32 --methods "$old" "$new"
uv run --locked --extra ml python scripts/check_label_comparison.py \
  "$out/256.json" "$out/512.json" "$out/1024.json" "$out/stress.json" --method "$new" --reference "$old"
```

## Earlier reference policies

The following measurements and comparisons used the exchange policy available
at the time of each experiment.

The TCN width comparison supplied only 12 sideways intervals
shorter than 64 steps for training and 10 for validation. These intervals came
from 19 of the 126 development experiments. A change of at most one tick to the
published prices preserved 21 of the 22, including both endpoints. The small
number of training examples makes short plateaus a candidate for targeted
sampling. Stability measures agreement with the automatic rule under specific
changes. Human agreement has yet to be measured.
[Development corpus](tcn-widths.md)

## What changes the labels?

Each count shows how many original intervals still had a one-to-one match with
the same direction and an intersection-over-union of at least 0.5. Short means
under 64 steps. The step column counts originally classifiable steps that kept
their direction, including those in intervals that span the scoring cutoff.

| Change | Short sideways | Short growth | Short decline | Sideways ≥64 | Growth ≥64 | Decline ≥64 | Same direction, steps |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Round closes to two ticks | 21/22 | 9/10 | 20/20 | 70/74 | 75/76 | 54/55 | 63,750/64,977 |
| Remove the last 32 steps | 18/18 | 8/8 | 18/18 | 10/10 | 19/19 | 12/12 | 53,503/54,301 |
| Lower the movement threshold from 0.50% to 0.45% | 22/22 | 10/10 | 20/20 | 74/74 | 76/76 | 55/55 | 64,977/64,977 |
| Raise it from 0.50% to 0.55% | 20/22 | 9/10 | 19/20 | 74/74 | 74/76 | 55/55 | 64,725/64,977 |

- **Price precision.** Rounding to the nearest multiple of two ticks changed
  35,721 of 72,448 closes by one tick. Repeated prices stayed equal. One short
  sideways interval changed direction on a majority of its steps. Looking in
  reverse, two of the 23 short sideways intervals on the coarser grid had no
  matching interval on the original grid.
- **Recording length.** After dropping the final 32 steps, scoring also excluded
  the 32 steps immediately before the cut. All 85 original intervals ending by
  that cutoff still matched. Of the 18 short sideways intervals, 17 also kept
  identical endpoints. One short sideways interval on the shortened recording
  lacked a counterpart. An interval extending past the cutoff could still
  match a complete interval on the other timeline.
- **Direction threshold.** At 0.45% all 257 original intervals had identical
  directions and endpoints. At 0.55%, two short sideways intervals lost their
  match, but neither changed direction on a majority of its steps. A change in
  duration or a merge can lose an interval match while keeping its steps sideways.

All four comparisons preserved the availability mask on the scored steps. The
prefix comparison covers 85 complete intervals of the original 257 because it
omits intervals that reach into the excluded tail.

## Can the rule detect a known pause?

We also checked 288 independently specified price paths, each 192 steps long.
The six shapes covered a flat price, a single level shift, a slow trend,
a reversal, and a 32- or 48-step pause inside a continuing trend. Each shape
had 48 examples spanning two noise levels, both signs and 12 repetitions.
The expected directions
and boundaries came from the clean path. The annotator saw prices with
autocorrelated noise, rounded to cents.

| Split penalty | 32-step pauses matched | 48-step pauses matched | False trend intervals on flat paths | False trend intervals on level shifts | Pooled interval macro-F1 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 23/48 | 33/48 | 16 | 9 | 0.7651 |
| 8 (current) | 10/48 | 31/48 | 3 | 2 | 0.7662 |
| 16 | 0/48 | 22/48 | 1 | 0 | 0.6753 |

Halving the penalty recovered 13 more of the shortest pauses and introduced
20 additional false trend intervals across the 96 flat and level-shift paths.
This helps explain how stable labels can still miss a pause shorter than the
surrounding trends. These six shapes use one noise process and an observed
price at every step. Their frequencies and trade-offs can differ on exchange
data. The comparison supports keeping the current default while testing ways
to recognize short pauses without splitting noisy flat periods.

## Looking for a pause inside an existing trend

A second offline annotator revisits each growth or decline interval long
enough for two flanks and a pause. It compares a straight line with a
continuous fit consisting of a slope, a flat section and another slope.
The central section must be substantially flatter than both flanks. Both
outer segments must independently qualify as trends in the original
direction. The method can add one pause per original trend and leaves the
availability boundaries in place. At the 32-step scale it checks pause
widths of 32, 40, 48 and 56 steps.

We chose the detection thresholds on the original 288 diagnostic paths.
Confirmation compared the frozen rule, the current annotator and the
lower split penalty on two fresh suites. The first repeated the original
six shapes with new random draws (384 paths). The second used 512 paths of
224 or 320 steps with variable break positions, heavier-tailed noise and
two tick sizes. Its controls included a trend that slows down but continues
moving and a pause followed by a reversal. Scores use the latent path as
the reference. Both suites record a trade and a price at every step.

| Suite | Method | Interval macro-F1 | Short pauses matched | False trends on flat paths or level shifts | False sideways on trends or reversals |
| --- | --- | ---: | ---: | ---: | ---: |
| Original shapes, new draws | Current rule | 0.7573 | 54/128 | 4 | 20 |
| Original shapes, new draws | Lower split penalty | 0.7949 | 76/128 | 13 | 45 |
| Original shapes, new draws | Second pass | 0.8916 | 96/128 | 4 | 23 |
| Different lengths, shapes and noise | Current rule | 0.8802 | 129/192 | 8 | 17 |
| Different lengths, shapes and noise | Lower split penalty | 0.8656 | 140/192 | 19 | 30 |
| Different lengths, shapes and noise | Second pass | 0.9164 | 157/192 | 8 | 21 |

The second pass gained 0.1343 interval F1 on the first suite (paired 95%
interval +0.1014 to +0.1685) and 0.0362 on the second (+0.0201 to +0.0534).
Intervals use 2,000 paired draws of whole paths within shape. Most of the
gain came from same-direction trends interrupted by a 32-step pause. On
the second suite the method recovered 52/64 such pauses, up from 32/64.
All four additional false sideways intervals on trends in that suite came
from slowdowns. Pause matches before reversals stayed at 50/64.

On 192 exchange-generated training experiments the second pass inserted 51
short sideways intervals across 36 experiments. It relabeled 2,008 of
139,825 classified steps (1.44%) and preserved every unavailable interval.
After rounding observed prices to a two-tick grid, all 51 insertions still
matched a sideways interval, 47 with identical endpoints. Fifty still
counted as new against the current rule on the rounded paths. These are
measurements of stability on the exchange data, where the true directions
are unknown. The candidate has a separate offline policy identifier.
The [training target comparison](pause-supervision.md) measures what a TCN
learns from the additional intervals.

## Do carried prices warrant a different split penalty?

A quiet order book can repeat one execution price for several steps. A median
over grid steps then gives that price several votes. We compared a median over
three consecutive execution prices, a split penalty adjusted for
autocorrelated noise, and the two changes together. In the controlled data execution status is known. On general exports the filter
also admits a known price when execution evidence is missing. The fit
interpolates between filtered prices within each available block. The timeline, availability
and interval statistics still come from the original observations.

We selected the combined rule on 64 development seed groups. Its interval
macro-F1 averaged 0.9344 across the six length/availability combinations and
one stress suite. The execution filter alone scored 0.9152, the penalty alone
0.9321 and the current rule 0.7957. We froze the choice and tested it on
128 independent groups. The reference directions came from the clean paths
before trade sampling, noise and price rounding.

| Fresh diagnostic | Current 2.2 | Nine-step price median | Combined |
| --- | ---: | ---: | ---: |
| 256 steps, complete / missing block | 0.821 / 0.868 | 0.859 / 0.865 | 0.919 / 0.903 |
| 512 steps, complete / missing block | 0.805 / 0.882 | 0.781 / 0.883 | 0.941 / 0.963 |
| 1,024 steps, complete / missing block | 0.673 / 0.752 | 0.754 / 0.815 | 0.985 / 0.993 |
| Eight stress shapes, every step traded | 0.888 | 0.863 | 0.849 |

The mean gain across the six length/availability cells was 0.1504
(paired 95% interval 0.1017 to 0.1948). The improvement on 256-step paths
with a missing block alone was uncertain (−0.0078 to 0.0803). On the eight
stress shapes the rule lost 0.0384, exceeding the 0.015 loss allowed before
scoring. It removed six false sideways intervals on continuous slowdowns but
matched only 10 of 32 short plateaus (current rule 18) and 18 of 32 longer
plateaus (current rule 27). All uncertainty intervals resample whole noise
groups, retaining their shapes and observation views together.

On a separate 48 native simulator validation experiments (72 instrument
series), the combined rule changed 3,036 of 36,983 classified steps (8.21%)
and kept every unavailable interval. The direction interval count fell from
149 to 110. These experiments have automatic references, so the difference
measures churn. The controlled shapes test accuracy against a known direction.

### Scaling the correction by trading activity

We then scaled both corrections by the share of known-price steps confirmed
to have no execution. Blocks with a trade on every step use the current rule.
We tried three slopes on development groups. The least aggressive reached full
strength when 80% of steps carried a price. All three missed the development
threshold for short pauses, so we froze the one with the smallest threshold
violation and checked it on a third, independent set of 128 seed groups.

Each of the eight stress shapes now had three views of the same latent path:
every step traded, or trades sampled with probability 85% or 25%. Sampled
views also trade every 24th step to bound the distance between executions.
There were 1,536 paths and views across the stress and known-drift groups.
The fresh observations had no exact price/trade-count matches among the
3,328 earlier controlled paths checked.

| Stress condition | Profile 2.2 interval macro-F1 | Activity-scaled interval macro-F1 | 32-step pauses matched, original → scaled | 48-step pauses matched, original → scaled |
| --- | ---: | ---: | ---: | ---: |
| Every step traded | 0.8743 | 0.8743 | 16 → 16 of 32 | 20 → 20 of 32 |
| 85% sampling | 0.8606 | 0.8832 | 15 → 15 of 32 | 22 → 21 of 32 |
| 25% sampling | 0.7511 | 0.7673 | 10 → 1 of 32 | 18 → 9 of 32 |

Across the six known-drift conditions, mean interval macro-F1 rose from
0.7866 for profile 2.2 to 0.9358 with activity scaling (gain 0.1492, paired
95% interval 0.1014 to 0.1936).
At 25% sampling, the rule removed 10 false sideways intervals on slowdowns
but lost 28.1 percentage points of 32-step pause recall (paired 95% interval
−46.9 to −9.4 points). We had allowed up to a ten-point loss per sampling
level. On the same native experiments, the rule changed 117 of 36,983 steps
(0.32%) and preserved every unavailable interval. These results support
retaining the current training references. The two filters remain available
for offline comparison.

## Reproduce

Run the checks below at revision `f36c4ac`, which uses automatic reference
policy 3.0. Use `direction-32/2.2` on the locked synthetic corpus with 96 training and 30
validation experiments, 256 or 512 steps long, and 189 instrument sequences.
The script verifies each snapshot against the manifest before relabeling it.

```sh
uv run --locked --extra ml python scripts/check_label_stability.py \
  var/verification/tcn-width-profile22
```

For a fresh checkout, add `--generate` and give the script a new directory.
Generation recreates the original split. The audit reads observations from its
training and validation partitions only. The JSON output includes counts for
exact endpoints and unmatched intervals in each direction and duration group.

The controlled paths use a fixed random seed and require no corpus. Choose a
new file for their scores.

```sh
uv run --locked --extra ml python scripts/check_annotation_penalties.py \
  var/verification/annotation-penalties.json
```

To reproduce the two independent pause checks, use a new directory for the
reservation, the candidate digest and the resulting per-path interval counts.
The exchange audit uses only the training partition of the
[mixed 192-experiment dataset](training-populations.md#reproduce).

```sh
uv run --locked --extra ml python scripts/confirm_trend_pauses.py reserve var/trend-pauses
uv run --locked --extra ml python scripts/confirm_trend_pauses.py freeze var/trend-pauses
uv run --locked --extra ml python scripts/confirm_trend_pauses.py score var/trend-pauses
uv run --locked --extra ml python scripts/audit_pause_refinement.py var/populations/development/mixed-192 var/trend-pauses/exchange.json
```

To run the activity comparison, choose a new output directory. Each file
contains the matched, extra and missed intervals for each direction, grouped
by seed, shape and view. The comparison resamples the groups within each
recording length and prints the paired differences.

```sh
out=var/label-comparison
first=3585700000
for steps in 256 512 1024; do
  uv run --locked --extra ml python scripts/check_execution_label_quality.py \
    "$out/$steps.json" --steps "$steps" --first-seed "$first" --groups 32 \
    --methods current median9 combined activity-80
  first=$((first + 1000))
done
uv run --locked --extra ml python scripts/check_execution_label_quality.py \
  "$out/stress.json" --steps stress --crossed --first-seed 3585800000 --groups 32 \
  --methods current median9 combined activity-80
uv run --locked --extra ml python scripts/check_label_comparison.py \
  "$out/256.json" "$out/512.json" "$out/1024.json" "$out/stress.json" \
  --method activity-80 --reference current
```

For the first confirmation, start the length panels at `3585500000`, use
`3585600000` for stress, omit `--crossed` and compare `combined` with
`current` or `median9`. To inspect the intervals on an individual export,
write them to a separate offline result file.

```sh
uv run --locked --extra ml python scripts/check_execution_labels.py \
  tests/fixtures/experiment-v2.json var/label-example.json --method combined
```
