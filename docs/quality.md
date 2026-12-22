# Model quality

## Find the score for a model

- **A training run.** Open **Training**, select the run and read **Model evaluation**.
  This section shows scores for its saved weights. If a successful workspace run
  has weights but no recorded evaluation, choose **Evaluate model** to score it
  on the run’s validation data.
  [Evaluate a training run](training.md#evaluate-and-publish)
- **An imported run.** Find **Interval macro-F1 by reference** on the run page.
  If the operator registered independent direction scores with the weights, the table has one row
  for agreement with simulator labels and another for known price direction.
  The **Independent** column gives the number of seed groups behind each score.
  Choosing this model as the default uses the verified weights and preserves the
  original measurement. A new workspace fit has its own validation and held-out results.
- **A published model.** Read `active_model_version_id` from
  `GET /api/v1/models?published_only=true`
  to find the installation’s default. For a completed analysis, use
  `model.model_version_id` in its downloaded result. Request
  `GET /api/v1/metrics?model_version_id=ID` for that version’s quality status
  and recorded publication evaluation. If `evaluation_available` is `false`,
  the installation has no evaluation attached to that publication.
  [Model and metrics API](api.md#choose-a-model-or-compare-results)
- **A local fit.** A verified bundle records its training settings, validation
  score and dataset and reference digests. To evaluate the
  same weights on other groups, save a new evaluation report alongside the
  bundle. [Score a saved model](cli.md#compare-training-and-independent-scores)

If a historical PyTorch evaluation ran in a worker limited to one OpenMP
thread while the model requested two or more, its saved score can reflect
incorrect predictions. Re-submitting the same validation request returns the
recorded evaluation. For a fit with automatic exchange references, you can
independently [score the original weights and validation exports offline](cli.md#compare-training-and-independent-scores).

## Read the metrics

**Interval macro-F1** measures whether a model finds whole periods of growth,
decline and sideways movement. Within one instrument and experiment, a prediction
matches a reference interval of the same direction when their intersection covers
at least half their union (IoU ≥ 0.50). The evaluator takes the largest set
of one-to-one matches. A missed reference lowers recall, and an extra predicted
interval lowers precision.

In the comparison report, a dash in the precision column means the model never
predicted that direction. A dash in recall means the reference contains no
intervals or steps of that direction. The displayed counts give the denominator.
All three directions still contribute to macro-F1 under the recorded zero-support policy.

New evaluation reports also score the same predictions at **IoU ≥ 0.75**.
Compare this value (`strict_segment_metrics.macro_f1`) with the primary score
to see how often a direction was found with close agreement on its extent.
A two-step shift gives two ten-step intervals an IoU of 8/12, about 0.67. They
match at 0.50 and miss at 0.75. The same shift on a hundred-step interval gives
an IoU of 98/102, about 0.96. For timing in steps, read the boundary F1 with
its four-step tolerance and the reported early or late transition times.
Training uses the 0.50 score for selection.

**Interval review** first assigns those same matches. Among the remaining
references, a split overlaps several predictions of the correct direction.
A merge overlaps one such prediction that also covers another reference of
that direction. Low overlap means the only candidate fell short of the
threshold or was already matched. Other misses have no prediction of the
right direction. An extra prediction is any classified interval left unmatched.

**Confidence before interval decoding** groups labeled validation steps into
ten equal-width bins by the largest class probability. Within each bin compare
the mean probability with the fraction of correct top choices. Calibration
error averages the absolute gaps, weighted by bin size. The multiclass Brier
score averages the sum of squared differences from a one-hot target across
steps. Lower values are better for both. These pooled diagnostics measure the
raw classifier. The interval decoder can change its decision.

**Interval agreement** gives partial credit for a boundary that lands near the
reference. For each direction, the evaluator pairs intervals within the same
instrument series to maximize their total IoU. Each interval can have one
partner. The score is twice the sum of paired IoUs divided by the number of
reference and predicted intervals combined. A missed or extra interval earns
zero. The report averages the three direction scores equally, with zero for an
absent direction. A score of 0.8 describes average overlap credit. The
fraction of intervals recovered at a particular tolerance is available as
recall in the per-direction F1 results.

The Training view plots interval agreement alongside interval macro-F1 when
the fit records both at validation checkpoints. A rise in agreement between
two checkpoints with equal F1 can show closer interval boundaries. When F1
selects the checkpoint, the first checkpoint with the highest F1 wins.

For example, two predictions can both clear the 0.50 threshold. An overlap
of 0.90 earns more agreement credit than 0.55. Raising the threshold to 0.75
can reverse the ranking of a model that finds most intervals approximately
and one that finds fewer intervals precisely.

**Point macro-F1** scores each step with a known reference direction. Leaving such
a step unclassified counts as a miss. A model can score well by step and still miss
a short interval. The macro scores give equal weight to all three directions. A class
with neither reference cases nor predictions contributes zero. A pooled score uses
counts across the whole population. Some offline reports also give equal weight to
each experiment length or observation condition and label this average separately.

New service fits with exchange and controlled-drift validation references use
`equal-source-interval-f1/1.0`. At each validation check, the evaluator pools
matched, extra and missed intervals within each source, calculates each source’s
three-class macro-F1 at 50% overlap, and averages the two scores. An exchange
score measures agreement with retrospective price analysis. A drift score
measures agreement with the simulated direction schedule.

The run records the selected checkpoint’s two source scores, experiment counts
and pooled macro-F1. **Model evaluation** shows them again for the evaluated
weights and partition. The pooled score weights intervals by their frequency
and can rank models differently. In the evaluation JSON, `primary_metric` identifies the result
used by the protocol. If a source has no reference intervals, its score and
the equal-source mean are unavailable. Single-source and earlier fits retain their original
selection rule.

An imported fit with a verified equal-source selection report also uses that
weighting in new mixed evaluations submitted by the owner of its training run.
The evaluation records the rule at intake so that retries use the same weighting.

Confidence intervals resample whole experiments, keeping their instruments
together. The service requires each experiment in a validation or test
partition to have a distinct run and seed group when creating a dataset.
If a draw contains no labeled steps, per-step F1 is undefined.
Evaluation reports from version 2.5 omit the per-step confidence interval
in that case and record how many draws lacked labels. Predictions that miss
every labeled step still score zero.

For equal-source F1, each draw resamples experiments separately within each
source, preserving the number of experiments from each. The two F1 scores
receive equal weight. The 95% range appears under
`confidence_intervals.equal_source_macro_f1_percentile_interval`.
The pooled range uses a single draw across all experiments.
When both validation evaluations use equal-source scoring, comparisons pair
the same experiments within each source. Both the individual and paired
equal-source ranges require at least two experiments per source and labeled
intervals from both sources in every draw.
Offline comparison reports present the same equal-source difference by default
when both evaluations use it. Choose **Pooled interval macro-F1** to compare
the scores obtained from all interval counts together. Other pairs use the
pooled score. Both interfaces draw the same experiment indices for both models
from their per-experiment counts. Saving marginal bootstrap draws in an
evaluation does not affect the paired interval.

## Compare models

Compare candidates on the same experiments, reference labels, analysis profile
and aggregation. Check the saved reference digest when comparing runs across
versions. For example, a stricter check on the trends beside a plateau can
change the number of reference intervals even when prices and predictions
stay the same. Exchange benchmarks use automatic direction labels. Controlled
price paths can use their independently specified drift. Neither reference measures
agreement with human annotators. [Observations and labels](models.md#observations-and-intervals)

Keep all native exchange runs that share a generator seed in one partition,
including runs with different lengths. Both local fits and service training
check the registered groups before using the data. For older exports with
UUID-only run IDs, keep the original seed with the export.
[Native seed groups and dataset import](api.md#1-create-observations-and-references)

Validation scores guide checkpoint and settings selection. Re-evaluating the saved
weights on those observations checks the selected fit on the same data. A held-out
score measures performance on a separately reserved population after selection
has finished. Freeze the candidate before opening that benchmark.
[Final evaluation procedure](api.md#4-freeze-and-evaluate-final-data)
