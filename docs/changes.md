# Regimex 0.3.0

## What changed since 0.2.0

- **Workspace under load.** The API queues short bursts and reuses database connections for reads. A database readiness check can run even when all regular request threads are occupied. When the API asks the browser to retry a read later, that delay also applies to a manual refresh of the same view. [Load test with 100 accounts and measured limits](load-testing.md#can-100-people-use-the-workspace-at-once)
- **Open tabs during an update.** A tab opened on 0.2.0 can load the Training and Connections sections after the API serves the new browser files. [Updating the API while it serves traffic](deployment.md#update-individual-components)
- **Automatic labels.** New exchange references fit trends to independent price observations and discount isolated price reversals. Mixed datasets apply the same exchange rules alongside the known directions of controlled drift. Saved reference sets keep the policy that produced them. Compare models on the same reference set. [How automatic labels are assigned](models.md#automatic-reference-labels)
- **Routed models.** Analysis workers can load routed bundles with a learned price-shape correction. The bundle records the correction weights and feature scales. The standard routed fit in Training still trains the temporal and segment branches and calibrates their router. [Routed model architecture](models.md#routed-tcn--segment-moe)
- **Analysis results.** The CLI exports the result schema alongside the input schemas. Integrations can use it to check downloaded predictions, including the intervals and their original time grid. [Analysis result schema](../schemas/analysis-result.schema.json)

## Upgrade an installation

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
