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
- **A reference release or offline experiment.** Use the report for the named
  weights and population. The [reference benchmarks](evaluations/reference-releases.md)
  cover specific baseline and TCN fits. The [offline neural comparison](evaluations/neural-direction.md#segment-moe-on-exchange-prices-and-known-drift)
  includes a Segment MoE with a pretrained drift expert. A new
  [workspace fit](models.md#segment-moe) trains both experts and the gate from scratch.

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

**Interval agreement** gives partial credit for how closely paired intervals
overlap. The evaluator pairs intervals of the same direction within each
instrument to maximize total IoU, with zero credit for an extra or missed
interval. It averages the three direction scores equally. An overlap of 0.90
earns more credit than 0.55 even though both clear the 0.50 threshold for F1.
Recall gives the fraction of reference intervals recovered at a chosen threshold.
[Interval pairing](../src/regimex/interval_agreement.py) · [Score calculation](../src/regimex/evaluation.py)

The Training view plots agreement when the fit records it. Between checkpoints
with equal F1, rising agreement can show that the boundaries moved closer.
When F1 selects the checkpoint, a tie keeps the earlier checkpoint.

**Point macro-F1** scores each step with a known reference direction. Leaving such
a step unclassified counts as a miss. A model can score well by step and still miss
a short interval. The macro scores give equal weight to all three directions. A class
with neither reference cases nor predictions contributes zero. A pooled score uses
counts across the whole population. Some offline reports also give equal weight to
each experiment length or observation condition and label this average separately.

In new mixed workspace fits, the selection metric
`equal-source-interval-f1/1.0` is the mean of two interval macro-F1 scores.
Exchange scores measure agreement with retrospective price labels. Controlled
drift scores measure recovery of the simulated direction schedule. The imported
`routed-experts-20261129` selection used this same weighting.

Read `primary_metric` in the evaluation JSON to identify the rule used for
that fit. **Model evaluation** gives the source scores and experiment counts.
The equal-source score is unavailable if a source has no reference intervals.
Pooling both populations weights intervals by frequency and can change the
ranking. The pooled confidence interval describes that pooled score.
[Mixed scoring contract](../src/regimex/mixed_scores.py)

Confidence intervals resample whole experiments with their instruments.
Since evaluation version 2.5, a draw with no labeled steps leaves the per-step
interval unavailable. The report counts those draws. Missing every labeled
step gives a score of zero. [Evaluation and resampling](../src/regimex/evaluation.py)

A paired comparison samples the same experiments for both models. When both
evaluations use equal-source scoring, their difference uses the same weighting
and requires at least two experiments per source to estimate an interval.
Choose **Pooled interval macro-F1** to compare pooled counts instead.
[Paired comparisons](../src/regimex/paired_scores.py)

## Compare models

Compare candidates on the same experiments, reference labels, analysis profile
and aggregation. Exchange benchmarks use automatic direction labels. Controlled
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
[Final evaluation procedure](api.md#4-freeze-and-evaluate-final-data) · [Evaluation reports](evaluations/README.md)
