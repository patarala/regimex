# Upgrading between versions

Check the installed package with `regimex --version`. On a running API,
`/openapi.json` reports the package version in `info.x-regimex-version`
and the API contract version in `info.version`.
Follow the [deployment procedure](deployment.md#upgrade-an-existing-deployment)
for backups, migrations and worker restarts.

## Unreleased

For installations running 0.5.0, plan a
[coordinated upgrade](deployment.md#upgrade-an-existing-deployment).
Block public traffic and drain pending preparations and jobs. Replace every
API listener and worker, update the operator image and verify an analysis
before reopening intake. A browser loading the new workspace can request a
module that a 0.5.0 listener cannot serve. Reload open tabs after the upgrade.

Administrative workers on 0.5.0 reject new reference jobs using
`retrospective-directions/4.3` or `exchange-and-drift/2.3`. Analysis workers
on 0.5.0 cannot load bundles that use the new [adaptive forest, Segment MoE
or routed model features](models.md#learned-backends) or the
`duration-viterbi/1.1` decoder.
Existing bundles and reference sets retain their settings. The database
stays at revision `0020_benchmark_checkpoint`.

## From 0.4.1 to 0.5.0

Before recreating containers on a shared host, review the installation's
[CPU and memory limits](deployment.md#configuration-and-capacity). The base
Compose file now lets each role use the resources available to Docker. Set
explicit limits in your installation if other services need reserved headroom.

Existing installations can keep building from source. To switch to published
images, use the Compose files and `images.env` from the same release on every
node. [Select the release images](deployment.md#choose-the-application-images)
before updating individual roles.

The database stays at revision `0020_benchmark_checkpoint`. Existing model
bundles and reference sets can be used as they are.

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
