# Upgrading between versions

Check the installed package with `regimex --version`. On a running API,
`/openapi.json` reports the package version in `info.x-regimex-version`
and the API contract version in `info.version`.
Follow the [deployment procedure](deployment.md#upgrade-an-existing-deployment)
for backups, migrations and worker restarts.

## From 0.12.0 to 0.13.0

The HTTP contract is **3.0**. Dataset, reference set and benchmark IDs may
contain slashes, dot segments or names such as `registry`. The API now accepts
these IDs only as query values for the lookups and actions below. The base path
remains `/api/v1`.

Switch clients to these routes before upgrading. They work on 0.12.0 as well.

| Previous request | Current request |
| --- | --- |
| `GET /datasets/{id}` | `GET /catalog/datasets?dataset_id=ID` |
| `GET /datasets/{id}/manifest` | `GET /catalog/datasets/manifest?dataset_id=ID` |
| `GET /reference-sets/{id}` | `GET /catalog/reference-sets?reference_set_id=ID` |
| `GET /reference-sets/{id}/manifest` | `GET /catalog/reference-sets/manifest?reference_set_id=ID` |
| `GET /reference-sets/{id}/annotations` | `GET /catalog/reference-sets/annotations?reference_set_id=ID` |
| `GET /benchmarks/{id}` | `GET /benchmarks?benchmark_id=ID` |
| `POST /benchmarks/{id}/{action}` | `POST /benchmarks/{action}?benchmark_id=ID` |

The actions are `selection-start`, `freeze`, `open` and `evaluations`. Keep the
same bodies and idempotency keys. Encode each identifier once. Follow the
returned `Location` and `manifest_url` links when available.

For `regimex service` commands, use an administrator token file owned by the
account running the command, with mode `0600` or `0400`. Model registration,
activation and storage cleanup now enforce the same checks as connection
management. Use the actual file path. Symbolic links are rejected.

Check the role and read-only settings in the database DSN and `PGOPTIONS`.
All service processes now preserve these [session settings](deployment.md#configuration-and-capacity).
Run `regimex service doctor` with the intended service login before switching
traffic. Readiness now checks the full table inventory and login grants.
If a table is missing despite a current migration stamp, recover it from a
verified backup before accepting traffic.

If you grant access per column, include `SELECT (owner_id)` on
`regimex_terminal_activities`. When creating a connection, Regimex checks
whether the name still belongs to the owner of a historical terminal receipt.

Use a [coordinated upgrade](deployment.md#upgrade-an-existing-deployment)
and reload open browser tabs. Upgrade readers before allowing workers to
write reports with renderer `analysis-html/3.16`. Existing reports remain
readable. Database schemas, model weights, analysis results and the simulator
integration need no conversion.

## From 0.11.1 to 0.12.0

Use a [coordinated upgrade](deployment.md#upgrade-an-existing-deployment).
Before stopping the old installation, [transfer any browser drafts](deployment.md#check-preparations-before-retiring-browser-drafts)
and finish pending publications. Run the linked read-only check after stopping
writers. The server now tracks preparation stages by operation ID. The browser
leaves old drafts alone and can no longer import them.

For S3, [switch to PostgreSQL coordination](storage.md#upgrade-an-existing-s3-installation)
and remove `REGIMEX_S3_COORDINATION` even if it was set to `postgres`. Keep
the old staging volume until the upgrade is verified. Local object storage
is unchanged. No database migration or model conversion is needed.

### Clients

The HTTP contract is **2.0**. Paths below are relative to `/api/v1`.
Update clients before resuming submissions and reload open browser tabs.

- Replace `GET /models/{id}` with `GET /model-versions/resolve?model_version_id=ID`
  and `POST /models/{id}/publish` with `POST /models/publish?model_version_id=ID`.
  [Encode the ID](api.md#choose-a-model-or-compare-results) as one query value.
- Use `segment-moe` for discovery, training and experiment plans. Saved runs
  and weights with the old `persistence` identifier still load. Omit
  `browser_seeds` from preparation requests. Retry with the same preparation UUID.
- Update strict [result readers](integration.md) to accept the optional
  `statistics_version` field. New results set it to `"1.0"`. Keep
  `result_version` at `"2.0"`. The new browser requires `GET /workspace`,
  and both the browser and CLI expect the grid on successful analysis details.

### Python callers

When fitting a new model, omit the old `legacy_prices` and `legacy_regression`
flags. To reproduce a historical TCN, pass `layout=TemporalLayout.PREFIX_MOMENTS`
for the original regression or `TemporalLayout.CENTERED_REGRESSION` for the
next revision. The baseline uses `BaselineLayout.LOG_DIFFERENCES` for version
`3.0`. Low-level feature functions take a `PriceTransform`. When rebuilding a
forest from raw training outputs, supply its recorded `feature_version`.
Use the saved bundle if that version is unknown.

## From 0.11.0 to 0.11.1

[Update all API replicas](deployment.md#update-individual-components) before
the analysis workers. New worker images embed a smaller plotting library in
offline reports. Every API replica should be able to serve that library when
the browser opens a preview. Existing reports still work.

Reload open training tabs to keep an in-flight chart download when switching
windows. No database migration or model conversion is needed. The feature
checks preserve the price calculations used by each saved model.

## From 0.10.2 to 0.11.0

Use the [coordinated upgrade](deployment.md#upgrade-an-existing-deployment)
for installations that prepare data or train models. Finish active jobs and
update the API, workers and operator tools before accepting new training
requests. Older processes cannot read the new reference policies or the
optional inference timing setting. No database migration or model conversion
is needed. Analysis-only deployments can [update individual components](deployment.md#update-individual-components).

New exchange references use `retrospective-directions/4.6`. New mixed
references use `exchange-and-drift/2.6`. Both check whether a proposed pause
leaves enough [price movement on each side](models.md#automatic-reference-labels).
Saved references keep their original rules. To compare models, use the same
validation set and reference version for both.

API contract 1.4 adds optional workspace data on session reads, training
time estimates by worker build and validation score summaries across seeds.
Reload open tabs to use the new [training controls](training.md). Warm
inference measurements are off by default.

## From 0.10.1 to 0.10.2

[Update the API and analysis workers](deployment.md#update-individual-components)
independently. No database migration or model conversion is needed. Prediction
validation now checks copied Python objects as strictly as saved results.
The JSON format is unchanged.

After switching branches, run `uv sync --locked` with the extras you need.
An editable installation reports the version of the active checkout even if
its installed metadata still belongs to the previous branch.

## From 0.10.0 to 0.10.1

[Update the admin workers](deployment.md#update-individual-components)
and any local training installations. The database, API and model formats
are unchanged. Existing models keep their predictions.

[Routed training](models.md#routed-tcn--segment-moe) now uses observation
fingerprints to select calibration groups. Moving the same training data
between accounts or running it offline preserves the split. Let active
Routed fits finish before replacing workers to avoid restarting them from
the first epoch.

Finish interrupted [offline comparisons](cli.md#compare-models-offline) with
the version that started them. For a new comparison on 0.10.1, reuse the
plan with a fresh output directory.

## From 0.9.1 to 0.10.0

Use the [coordinated upgrade](deployment.md#upgrade-an-existing-deployment).
Drain jobs, stop writers and take a backup with 0.9.1. Run migration
`0022_training_recovery` once before starting the 0.10.0 API and workers.
Update the operator image too. The new table holds the latest recovery
checkpoint for each unfinished neural fit. Existing runs, labels and model
bundles stay unchanged. To roll back, [restore the backup](storage.md#backup-and-restore)
with 0.9.1.

API contract 1.3 adds `PUT` and `GET /api/v1/training-groups/{group_id}`
and `POST /api/v1/training-estimates`. Reload open tabs to use the new
controls. In **Training**, open a previous run, choose **Reuse settings**,
then [add a second configuration](training.md#compare-several-configurations).
Check that both runs appear in the group. New validation reports can include
[interval comparisons](training.md#read-a-run) on the original price series.
Older reports keep their recorded metrics.

New references use `retrospective-directions/4.5` or `exchange-and-drift/2.5`.
A consistent slope within three price levels can now rule out a trend caused
by the two shifts between them. Saved preparations retain their policy.
Use the same validation references when comparing models.

New [Segment MoE](models.md#segment-moe) and
[Routed TCN + Segment MoE](models.md#routed-tcn--segment-moe) fits use
`segment-moe/1.7` and `routed-temporal-segment/1.4`, respectively. The segment
experts search the full step grid and exclude known trading pauses from
fitted slopes. Retrain to use the new features. Loading an existing bundle
keeps its original layout.

Segment MoE keeps uniform label weighting by default. Choose
[**Stability**](models.md#segment-moe) to reduce the influence of sensitive
automatic labels during training. For local comparisons, use
[`regimex experiment`](cli.md#compare-models-offline).

## From 0.9.0 to 0.9.1

[Update the API](deployment.md#update-individual-components), then reload open
tabs. The database schema, API contract and job formats are unchanged. Workers
on 0.9.0 can finish existing jobs and continue accepting new ones.

In **Training**, scroll the run list with the pointer over a row and open that
run. The preview should leave the row clickable. **Reuse settings** opens a new
draft with the selected run's settings.

## From 0.8.0 to 0.9.0

Use the [coordinated upgrade](deployment.md#upgrade-an-existing-deployment).
After draining jobs and stopping writers, back up with the current release.
Migration `0021_workspace_search` adds search fields to training runs and
connections. It reads existing metadata and leaves model weights, training
requests and credentials unchanged. Run the migration once before starting
the 0.9.0 API and workers. Update the operator image too. To roll back,
[restore the pre-upgrade backup](storage.md#backup-and-restore) with 0.8.0.

API contract 1.2 adds the optional `q` parameter to `GET /api/v1/training-runs`
and `GET /api/v1/admin/integrations`. Older services ignore this parameter.

Reload open tabs. As an administrator, use [**Go to**](usage.md#move-around-the-workspace)
or **Ctrl+K** (**⌘K** on Mac) to open **Search runs** and find a run created
before the upgrade. Check that a saved report opens and that a new analysis
finishes with the active model.

## From 0.7.0 to 0.8.0

Use a [coordinated upgrade](deployment.md#upgrade-an-existing-deployment).
Drain jobs and pending deletions, back up the installation and replace the
API, workers and operator together. Older workers cannot read the new
reference policies and older API listeners cannot open reports written by
the new renderer. The database stays at `0020_benchmark_checkpoint` and the
API contract stays at 1.1.

Existing models, reports and references keep their original versions. To
use the [updated automatic labels](models.md#automatic-reference-labels),
create new training and validation reference sets. The exchange policy
`retrospective-directions/4.4` handles isolated endpoint prices and temporary
changes in price level. Mixed policy `exchange-and-drift/2.4` uses that rule
for exchange data and keeps the known directions for controlled drift.

The service now rejects training requests below the worker's 128 MiB startup
minimum before queueing them. Offline fits keep their own memory budgets.

Reload open tabs. Check a saved report and run a new analysis with the
active model. The API container now [bundles the workspace](development.md)
during its build. The source checkout and Python wheel continue to serve
individual modules.

## From 0.6.0 to 0.7.0

Use a [coordinated upgrade](deployment.md#upgrade-an-existing-deployment).
Drain jobs and pending deletions, back up the installation and replace the
API, workers and operator together. Verify an analysis. Reload open tabs to
pick up the new controls in sections that were already open before the upgrade.
The database stays at `0020_benchmark_checkpoint`. Older workers cannot load
new standalone [Segment MoE](models.md#learned-backends) bundles with feature
layout `segment-moe/1.6`. Existing bundles retain their original features.

The [training form](training.md#prepare-the-data) now supports **Exact (2.3)**.
**Standard (2.2)** remains the default. Keep the same decoder across references,
training and evaluation. The API rejects incompatible validation inputs before
queueing work. Older mixed evaluations still open without a confidence interval
for the equal-source score.

API contract 1.1 adds `GET /api/v1/workspace` for the first page of Analyses.
Existing clients can keep using the individual endpoints. The API still starts
one process by default. Check the [database connection budget](deployment.md#configuration-and-capacity)
before increasing `REGIMEX_API_PROCESSES`.

## From 0.5.0 to 0.6.0

Use a [coordinated upgrade](deployment.md#upgrade-an-existing-deployment).
Block public traffic, drain pending jobs and complete pending deletions
before taking a backup. Keep the [local storage volume](storage.md#local-storage)
at the same path and preserve its extended attributes. The database stays
at revision `0020_benchmark_checkpoint`.

Replace every API listener and worker, update the operator image and verify
an analysis before reopening intake. Reload open tabs. Older listeners lack
modules the new workspace needs. Workers on 0.5.0 cannot process the new
reference policies or load bundles with the updated [segment features](models.md#learned-backends)
or the `duration-viterbi/1.1` decoder.

Existing models and reference sets retain their settings. To train with the
[updated labels](models.md#automatic-reference-labels), create new training
and validation reference sets. Automatic sets use `retrospective-directions/4.3`
for exchange data or `exchange-and-drift/2.3` for mixed data.

If your integration produces result JSON, include `"result_version": "2.0"`
explicitly. Regimex 0.5.0 already wrote this field. Update client validators
to the [result schema](../schemas/analysis-result.schema.json) before using
analysis profile `2.3`, which requires `duration-viterbi/1.1`.

The 0.6.0 workspace can run analyses with imported profile `2.3` models.
It creates references and trains with profile `2.2` and `duration-viterbi/1.0`.
For a `2.3` model trained on exchange data with automatic labels,
[evaluate offline](cli.md#compare-training-and-independent-scores) with the
original references. The evaluation worker rejects mismatched profiles.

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
