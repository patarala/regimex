# Release notes

## 0.4.1

- **Analysis.** The logistic baseline reuses summaries across overlapping
  windows and scales aggregate features in smaller batches. This reduces both
  prediction time and peak memory during scoring. A resident analysis worker
  discovers its installed model backends once per process.
- **Evaluation.** Model comparisons compute bootstrap scores in batches. When
  each reference transition has a distinct nearest partner, the evaluator can
  compute boundary lags directly with the same minimum cost and tie ordering.
- **Data preparation and reports.** Exchange simulations skip work for idle
  participants. The automatic annotator reuses interval statistics and can
  finish its search as soon as the optimal partition is known. Offline reports
  validate each source snapshot once and check saved results against that grid.
- **Snapshot uploads.** Compact and indented JSON exports can be validated
  without a second parse when their required fields account for every object
  member. Duplicate fields still fail validation.

Existing model bundles, reference sets and simulator integrations can be used
as they are. Both 0.4 releases use database revision `0020_benchmark_checkpoint`.

## 0.4.0

- **Reference labels.** The exchange annotator now requires stronger evidence
  for an abrupt change in price level. This keeps more noisy sustained trends
  intact. On the held-out controlled paths, interval macro-F1 increased from
  0.9326 to 0.9375. A separate retraining comparison found no clear gain for
  the fitted forest from changing the training labels alone.
  [Label and model comparisons](evaluations/label-stability.md#fitting-a-change-in-price-level)
- **Model comparisons.** Reports generate paired confidence intervals faster.
  Comparisons accept decimal rounding in recomputed F1 scores, preserve exact
  ties across class orderings and handle large interval counts. In Training,
  the comparison distinguishes checkpoint selection from evaluation of fixed
  weights and preserves the sign of narrow confidence intervals.
- **Training data.** Direct training inputs now enforce seed isolation for
  native simulations, including runs with different lengths or upload names.
  A shared seed within one generator must stay in the same partition and
  calibration group.
- **Resuming preparations.** An older browser preparation can resume with its
  original generator and annotation policy across training, validation and
  test sets. The history shows the data source, sizes and step count for each
  preparation, so similar runs can be identified before opening them.

### Upgrading from 0.3.0

Pause new dataset and reference preparations and drain the administrative
workers. Upgrade those workers before reopening submissions through the new
API. New jobs pin `retrospective-directions/4.2` or `exchange-and-drift/2.2`.
Existing references and models retain their IDs. Both releases use database
revision `0020_benchmark_checkpoint`. [Deployment procedure](deployment.md#upgrade-an-existing-deployment)

## 0.3.0

### What changed since 0.2.0

- **Workspace under load.** The API queues short bursts and reuses database connections for reads. A database readiness check can run even when all regular request threads are occupied. When the API asks the browser to retry a read later, that delay also applies to a manual refresh of the same view. [Load test with 100 accounts and measured limits](load-testing.md#can-100-people-use-the-workspace-at-once)
- **Open tabs during an update.** A tab opened on 0.2.0 can load the Training and Connections sections after the API serves the new browser files. [Updating the API while it serves traffic](deployment.md#update-individual-components)
- **Automatic labels.** New exchange references fit trends to independent price observations and discount isolated price reversals. Mixed datasets apply the same exchange rules alongside the known directions of controlled drift. Saved reference sets keep the policy that produced them. Compare models on the same reference set. [How automatic labels are assigned](models.md#automatic-reference-labels)
- **Routed models.** Analysis workers can load routed bundles with a learned price-shape correction. The bundle records the correction weights and feature scales. The standard routed fit in Training still trains the temporal and segment branches and calibrates their router. [Routed model architecture](models.md#routed-tcn--segment-moe)
- **Analysis results.** The CLI exports the result schema alongside the input schemas. Integrations can use it to check downloaded predictions, including the intervals and their original time grid. [Analysis result schema](../schemas/analysis-result.schema.json)

### Upgrade an installation

Pause new dataset and reference preparations, drain the administrative workers
and upgrade them before the new API accepts those jobs. New jobs can request
`retrospective-directions/4.1` or `exchange-and-drift/2.1`. Upgrade analysis
workers before activating a routed model with the price-shape correction.
Both releases use database revision `0020_benchmark_checkpoint`. Existing
models keep their IDs. Prepare a new reference set to try the updated labels.
[Deployment and upgrade procedure](deployment.md#upgrade-an-existing-deployment)

Check the installed package with `regimex --version`. On a running API,
`/openapi.json` reports the package version in `info.x-regimex-version`
and the API contract version in `info.version`.
