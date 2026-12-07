# Upgrading between versions

Check the installed package with `regimex --version`. On a running API,
`/openapi.json` reports the package version in `info.x-regimex-version`
and the API contract version in `info.version`.
Follow the [deployment procedure](deployment.md#upgrade-an-existing-deployment)
for backups, migrations and worker restarts.

## From 0.3 to 0.4

Pause new dataset and reference preparations and drain the administrative
workers. Upgrade those workers before reopening submissions through the new
API. New jobs pin `retrospective-directions/4.2` or `exchange-and-drift/2.2`.
Existing references and models retain their IDs. Both releases use database
revision `0020_benchmark_checkpoint`.

The 0.4.1 patch uses the same database revision, model formats and
reference policies as 0.4.0.

## From 0.2 to 0.3

Pause new dataset and reference preparations and drain the administrative
workers. Upgrade those workers before accepting new reference jobs, which use
`retrospective-directions/4.1` or `exchange-and-drift/2.1`. Upgrade analysis
workers before activating a routed model with the price-shape correction.
Both releases use database revision `0020_benchmark_checkpoint`. Prepare a
new reference set to train with the updated labels.
