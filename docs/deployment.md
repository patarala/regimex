# Deployment

Run these commands from the checkout root on Linux with Docker Engine,
BuildKit and Docker Compose. The S3 configuration requires Compose 2.24.4 or
later. The service profile starts PostgreSQL 16, the HTTPS API and three
workers. The ops profile provides administrative commands.

The API image also runs migrations and maintenance. Analysis and training share
the CPU worker image. The operator image includes the matching PostgreSQL backup
and restore tools. For independent API and worker hosts with external PostgreSQL
and S3, follow the [multi-node guide](multi-host.md).

## Choose the application images

Use the Compose files from the same revision as the images. For a release that
includes `images.env`, download that file alongside the release archive. It pins
all three images to registry digests. Docker selects the native Linux image on
each host. With the installation settings in a separate `.env` file, run the
following from the directory containing both files. If you configure the host
entirely through exported variables, set `COMPOSE_ENV_FILES=$PWD/images.env`.

```sh
export COMPOSE_ENV_FILES="$PWD/.env,$PWD/images.env"
docker compose --profile service --profile ops pull --policy always api analysis-worker ops
```

For a source checkout or an older release without image references, build locally
with BuildKit. Use a distinct tag if several installations share the same engine.

```sh
export REGIMEX_IMAGE_TAG=$(git rev-parse --short=12 HEAD)
docker compose --profile service --profile ops build api analysis-worker ops
```

For an unpacked source archive, set `REGIMEX_IMAGE_TAG` to the release version.
Keep the chosen settings for startup, operator commands and upgrades.

## Secrets and TLS

Provision private files outside Git. Set `REGIMEX_SECRETS_DIR` to their directory,
for example `$PWD/var/secrets`. The application role owns its dedicated database
and schema but has no superuser, database-creation, role-creation or replication
privileges. Its password differs from the PostgreSQL bootstrap password.

| File | Content | Container owner / permissions |
| --- | --- | --- |
| `database-password` | PostgreSQL bootstrap password | `999:999`, `0600` |
| `application-password` | Application-role password | `999:999`, `0600` |
| `database-dsn` | `postgresql://regimex:<URL-encoded-password>@postgres:5432/regimex` | `10001:10001`, `0600` |
| `api.crt` | Server certificate and intermediate chain | Readable by `10001` |
| `api.key` | Unencrypted server private key | `10001:10001`, `0600` |
| `api-ca.crt` | Trusted CA chain for the TLS health probe | Readable by `10001` |

The server certificate must cover the hostname in `REGIMEX_PUBLIC_ORIGIN`.
Local Compose file secrets retain their host ownership and mode. The following
example is for a fresh installation on a rootful Linux engine. Set `TLS_DIR`
to the absolute directory containing your issued `api.crt`, `api.key` and
`api-ca.crt`. On a rootless engine, translate the container IDs in the table
to their mapped host IDs before assigning ownership.

```sh
export REGIMEX_SECRETS_DIR="$PWD/var/secrets"
(
  set -eu
  umask 077
  : "${TLS_DIR:?Set TLS_DIR to the directory containing the issued certificate and key}"
  for file in api.crt api.key api-ca.crt; do test -r "$TLS_DIR/$file"; done
  mkdir -p "$PWD/var"
  mkdir "$REGIMEX_SECRETS_DIR"
  cd "$REGIMEX_SECRETS_DIR"
  openssl rand -hex 32 > database-password
  openssl rand -hex 32 > application-password
  sed 's|.*|postgresql://regimex:&@postgres:5432/regimex|' application-password > database-dsn
  install -m 0644 "$TLS_DIR/api.crt" "$TLS_DIR/api-ca.crt" .
  install -m 0600 "$TLS_DIR/api.key" .
  sudo chown 999:999 database-password application-password
  sudo chown 10001:10001 database-dsn api.key
)
```

The command stops if the secrets directory already exists. For an existing
database, keep its role credentials. The PostgreSQL image runs
[`init-db.sh`](../deploy/init-db.sh) only on first initialization.

The API terminates TLS directly and supports a TCP pass-through proxy. It
ignores forwarded headers. Keep TLS intact up to the API. For a remote
PostgreSQL server, configure the DSN to verify its certificate against a trusted
CA.

Start the API with `regimex service serve`. By default, clients have 10 seconds
to finish sending headers and 30 seconds to finish sending the body. Both clocks
measure elapsed time even while bytes are arriving. An expired request closes
with HTTP `408` if a response has not started. Model and application processing
after the upload use separate budgets. An alternative ASGI host must enforce
its own header deadline because the application only sees completed headers.

## Start the service

For a new installation, provision the [secrets](#secrets-and-tls) and
[prepare the images](#choose-the-application-images). For object storage on S3,
configure the [S3 profile](#s3-profile) before starting PostgreSQL and the service.
To keep an existing registry, models and analyses, start with
[moving the installation](#move-an-existing-installation-to-compose).

```sh
export REGIMEX_SECRETS_DIR="$PWD/var/secrets"
docker compose --profile service --profile ops config --quiet
docker compose --profile service pull postgres
docker compose --profile service up --no-build --detach --wait
docker compose --profile service ps
```

The default URL is `https://localhost:8443`, bound to loopback.
`REGIMEX_HTTPS_PORT` selects a different local port. For a public deployment
set `REGIMEX_PUBLIC_ORIGIN` to the external HTTPS URL and configure
`REGIMEX_BIND_ADDRESS` and the host firewall. PostgreSQL stays on the
internal network. The database health check logs in with the application role
over TCP. Migrations run once that query succeeds, followed by the API and workers.

Check storage, then create an administrator token and a user token.

```sh
docker compose --profile ops run --rm ops service storage-check
docker compose --profile ops run --rm ops service token-create \
  --owner admin --role admin --output /operator-output/admin.token
docker compose --profile ops run --rm ops service token-create \
  --owner researcher --role user --output /operator-output/user.token
```

Only the operator container mounts the token volume. To sign in as the ordinary
user, copy the token to a new private file on the host and paste its contents
into the workspace sign-in form.

```sh
(
  umask 077
  set -C
  mkdir -p var/credentials
  docker compose --profile ops run --rm --no-deps -T --entrypoint cat ops \
    /operator-output/user.token > var/credentials/user.token
)
```

Configure browser access on the API with `REGIMEX_SESSION_TTL_SECONDS`
(default `1800`, range `60`–`28800`) and `REGIMEX_MAX_SESSIONS_PER_TOKEN`
(default `8`, range `1`–`32`). A session ends no later than its parent
token. At the session limit, sign out in another browser or wait for a
session to expire.

The installation starts with an empty model registry. An administrator can
[train and publish a model](training.md) in the workspace or
[register a verified local bundle](cli.md#choose-where-training-runs). For an
operator container, bind-mount the bundle read-only and use
`/operator-output/admin.token` as the token file.

## Move an existing installation to Compose

1. Block client and simulator traffic to the source. Drain or cancel pending jobs
   and finish pending deletions. Make a [coordinated backup](storage.md#backup-and-restore)
   of the database and its registered objects. Keep traffic blocked and the old
   API and workers stopped through cutover. Disable their automatic startup.
2. Record the printed manifest SHA-256 separately. Keep the original data,
   configuration and token files private. The backup preserves token hashes and
   model registrations. The token files are still needed to sign in.
3. Configure [Compose secrets and TLS](#secrets-and-tls) for the destination.
   The database DSN uses the new database role credentials. Choose an unused
   Compose project name so PostgreSQL and the local object store get fresh
   volumes. For S3, use a fresh prefix in a versioned bucket and the [S3 override](#s3-profile)
   on every command. Use the source schema name for all target processes.
   If it differs from the default `public`, set `REGIMEX_DATABASE_SCHEMA` in
   the destination's Compose `.env` before restoring. Prepare its images as above.
4. Set `RECOVERY_DIR` to an absolute path containing a private copy of the
   backup directory named `backup` and a [target attestation](storage.md#stop-writers-before-maintenance)
   named `target-stopped.json`. Make both readable by the container's UID 10001.
   Set `BACKUP_SHA256` to the digest recorded at backup time. Start only
   PostgreSQL, then restore before running any migrations.

```sh
export COMPOSE_PROJECT_NAME=regimex-target
docker compose --profile ops up --detach --wait postgres
docker compose --profile ops run --rm --no-deps \
  --volume "$RECOVERY_DIR:/recovery:ro" ops service restore \
  --input /recovery/backup --manifest-sha256 "$BACKUP_SHA256" \
  --attestation-file /recovery/target-stopped.json
```

After restore succeeds, keep the same project name and run the following commands.
The service profile applies migrations before starting the API and workers.

```sh
docker compose --profile service up --no-build --detach --wait
docker compose --profile ops run --rm --no-deps ops service doctor
```

Sign in with an existing user token, open a saved report and run an analysis
with the restored active model before directing clients to the new origin.
Keep the old instance offline. If restore fails, keep the source data and use
a fresh destination for the next attempt. A database that has already been
migrated or used for another install is ineligible for restore.

## Configuration and capacity

Processes started from source require one database connection setting. Set
`REGIMEX_DATABASE_DSN` or point `REGIMEX_DATABASE_DSN_FILE` at a private
UTF-8 file owned by the service user. Choose separate object and work
directories outside each other's trees. Use absolute paths when processes
have different working directories.

API, worker and migration sessions preserve the PostgreSQL role and read-only
mode set in the DSN's `options` parameter. When it is absent they use
`PGOPTIONS`. Regimex sets the schema search path, UTC and statement, lock and
idle transaction timeouts. Pooled API reads always use read-only transactions.

The base Compose file inherits the host's available CPUs and memory. Each worker
handles one task at a time. Scale analysis workers with `REGIMEX_ANALYSIS_REPLICAS`.
Set `REGIMEX_ANALYSIS_WORKER_CPUS`, `REGIMEX_ANALYSIS_CPUSET` or
`REGIMEX_ANALYSIS_WORKER_MEMORY` when you want a smaller per-worker allocation.
To limit another role, set native Compose resource fields in an installation
override. For example, on a dedicated API node:

```yaml
services:
  api:
    cpus: '2'
    mem_limit: 2g
```

The API starts one process per container or `service serve` command. If one
process saturates a CPU while other cores have capacity, try
`REGIMEX_API_PROCESSES=2` and [repeat the workspace load test](load-testing.md#can-100-people-use-the-workspace-at-once).
Processes share one listener and use PostgreSQL for browser sessions and jobs.
During a multiprocess restart, Uvicorn gives each replacement 15 seconds to
start serving. It keeps the old process if the replacement misses that deadline.
The same timeout applies to health checks between the supervisor and its processes.

Each process has its own memory, HTTP request limits and PostgreSQL read pool.
For example, two processes with `REGIMEX_DATABASE_READ_POOL_SIZE=8` can hold
16 read connections. Allow additional connections for writes, workers and
any standby API. Each standby uses the same process count. Keep the default
when scaling by adding API replicas unless you have budgeted for both.

| Per-process setting | Default | What it bounds |
| --- | ---: | --- |
| `REGIMEX_HTTP_CONCURRENCY_LIMIT` | 8 | Active API requests |
| `REGIMEX_HTTP_QUEUE_LIMIT` | 128 | Requests waiting up to two seconds for admission |
| `REGIMEX_HTTP_CONNECTION_LIMIT` | Automatic | Open connections, including idle browsers. The automatic limit is at least 800 |
| `REGIMEX_DATABASE_READ_POOL_SIZE` | 8 | Open PostgreSQL read connections |
| `REGIMEX_HTTP_HEADER_TIMEOUT_SECONDS` | 10 | Time to receive request headers |
| `REGIMEX_HTTP_BODY_TIMEOUT_SECONDS` | 30 | Time to receive the request body |

The API still enforces admission, request deadlines and per-owner quotas.
Analysis and training each have budgets for time, memory and scratch space.
Configure the `REGIMEX_ANALYSIS_*_BUDGET_*` and `REGIMEX_ADMIN_*_BUDGET_*`
settings in the deployment environment. The memory budget limits the child
process's virtual address space. Both the requested budget and the inherited
address space limit must allow at least 128 MiB to start an isolated worker.
Models and their libraries can need much more. Allow additional container
memory for the parent. `REGIMEX_WORK_TMPFS_SIZE` controls the worker and operator
scratch mount. Leave space for concurrent jobs, PostgreSQL, images and backups.
The [Compose configuration](../compose.yaml) lists forwarded settings.
Inspect the deployed combination with `docker compose --profile service config`.

For replica counts, worker CPU placement and multi-host constraints, see
[scaling Regimex](architecture.md#scaling-regimex).

## Measure analysis under load

For a test Compose deployment, run k6 against its HTTPS API as described in
the [load testing guide](load-testing.md#running-against-an-existing-test-installation).
For repeatable capacity comparisons, use the disposable stand with a writable
delegated cgroup v2 directory for the database, workers, API and load generator.

```sh
sh scripts/load_test.sh --stand --cgroup-parent "$REGIMEX_LOAD_CGROUP_PARENT" --bundle release/models/tcn
```

The [load testing guide](load-testing.md) covers prerequisites, individual
profiles, resource limits, reports and running against an existing test instance.
The [analysis timing report](analysis-timings.md) explains the queue, worker
and computation measurements.

## S3 profile

The supported provider is SeaweedFS 4.48 over verified HTTPS. Provision a private
bucket with versioning **Enabled**, a dedicated nonempty prefix and provider-issued
credentials. Another S3 implementation requires its own guarantee/integration tests.

Add `s3-credentials` to the secrets directory, owned by `10001:10001`, mode `0600`:

```ini
[regimex]
aws_access_key_id = PROVIDER_ISSUED_ACCESS_KEY
aws_secret_access_key = PROVIDER_ISSUED_SECRET_KEY
```

Add the trusted provider CA as `s3-ca.crt`. Do not include a CA private key or
provider administrator credentials. Configure only the nonsecret location:

```sh
export REGIMEX_S3_ENDPOINT_URL=https://objects.example.org
export REGIMEX_S3_REGION=us-east-1
export REGIMEX_S3_BUCKET=private-regimex
export REGIMEX_S3_PREFIX=installation-one
export COMPOSE_FILE=compose.yaml:compose.s3.yaml
```

With these variables set, follow [Start the service](#start-the-service).
Keep `COMPOSE_FILE` set for every service and operator command in this installation.
The endpoint has no credential, path or query component; the prefix has no leading
or trailing slash. PostgreSQL reserves space before each upload. The
`s3-staging` volume at `/coordination` holds temporary files on this host.
Use the same namespace, byte limits and inventory limit on all hosts.
The extra storage network permits outbound HTTPS. The
database migration needs only its DSN and schema. After rotating the credential
file, recreate the storage clients' containers to remount the file and renew
their SDK clients.
See [storage](storage.md) for S3 settings, quotas and recovery.

## Health, shutdown and maintenance

`/health/live` checks the API process. `/health/ready` requires a writable
database, the expected migration and queue revisions, all service tables
and a completed restore. It checks that the service login can read tokens,
manage browser sessions, record objects, snapshots and analyses, update
operations, and insert queue deliveries and events using their sequences.
`/health/models` checks active deployment metadata without testing inference.
`service health --component ready` and `--component models` use the host in
the public origin when it is a loopback address or `localhost`. For other
origins they connect to `127.0.0.1`. Use `--host` and `--port` to probe a
particular listener. HTTPS still checks the certificate for the public origin.
`service health --component worker --queue analysis` checks that the local
worker has a fresh database heartbeat and is registered for the selected queue.
A completed saved-model analysis verifies backend loading, prediction, report
rendering and persistence.

For a combined diagnostic report, run from the operator image with the same
configuration and storage mounts:

```sh
docker compose --profile ops run --rm ops service doctor
```

From a source checkout, use `uv run --locked --extra service --extra ml regimex
service doctor`; add `--extra s3` when configured. Checks cover connectivity,
transaction mode, schema and restore readiness, intake grants, readable storage,
the active model, fresh workers for each queue and loading the model's verified
weights and preprocessing in an isolated local process. Add `--json` for
machine-readable output. A required failed
or skipped check exits with status 1. The command does not change jobs or
publication and does not test remote worker environments or prediction quality.

### Update individual components

Check the [version-specific upgrade notes](changes.md) first. Even with the
same database schema, older workers may reject new queue payloads or model
bundles, and older API listeners may lack modules the new workspace needs.
For incompatible changes, use the [coordinated upgrade](#upgrade-an-existing-deployment).

For compatible changes, open the new checkout with the deployment's Compose
configuration. Keep the same project name (`COMPOSE_PROJECT_NAME` when set),
secrets and storage configuration.
For S3, keep the deployment's Compose overlays and provider settings. For a
published release, point `COMPOSE_ENV_FILES` at the installation settings and
the new release's `images.env`, then select the roles to update.

```sh
python3 deploy/update_components.py --pull api
```

`--pull` fetches each selected image for its configured platform before the
schema probes. Use `--no-build` for images already on the host. Without either
flag, the helper builds from the checkout.
When Compose or `DOCKER_DEFAULT_PLATFORM` selects a specific platform, inspecting
its image requires [Docker Engine API 1.49 or later](https://docs.docker.com/reference/cli/docker/image/inspect/#options).

Select any combination of `api`, `analysis-worker`, `admin-worker` and
`maintenance-worker` on a single-host deployment. For multiple nodes, use
the [per-node rollout procedure](multi-host.md#route-and-verify-traffic).
The helper checks the installed schema, queue schema and restore state using
the resolved image ID before replacing a container. After replacement it checks
the running container against that same ID. If someone retagged the image, the
rollout stops. It preserves the current replica count of each selected role,
including workers scaled with `--scale`. PostgreSQL keeps serving traffic.
Compose recreates roles whose image or configuration changed, and waits up to
three minutes for health. Before and after each replacement, the helper checks
replica counts and detects concurrent replacement of other selected containers. It also verifies that every role updated
so far is still healthy, including at the end of the rollout. Repeating
the command with the same image and configuration keeps healthy containers
running. The singleton API can briefly drop requests, and queued work can wait
while its workers restart.

The analysis worker publishes saved HTML reports. For a new report format, stage
the operator image and update the API before the analysis workers. For a new
training format, update analysis workers before the training worker. Training and maintenance
workers can keep running through a renderer change. For changes shared by multiple
queues, include each affected worker. A rebuilt image tag can be shared by several
roles. Their existing containers keep their original image. A later unscoped
`docker compose up` can bring those roles onto the rebuilt tag as well.
For secret rotation that needs a new file mount, explicitly recreate each
affected role as described in the [S3 profile](#s3-profile).

On failure, inspect `docker compose --profile service ps --all` and
`docker compose logs --tail 100 SERVICE` for the affected role. A failed pull,
build or schema probe leaves the current containers running. If a health check fails after
replacement, earlier roles can already be on the new image. Correct the failure
and repeat the command. Docker may be restarting a failed container while the
helper builds its replacement. For a role you explicitly stopped or paused,
restore its intended running state first. Rolling back a reader requires that it
can open every record the updated writer has already saved.

### Update an API behind a single-host load balancer

For compatible releases, run two API listeners on the same host behind HAProxy.
They share the database, secrets, object storage and public origin. PostgreSQL,
workers and client sessions stay available while one listener is replaced.
This uses a second API process and requires capacity for both. The public
hostname and port stay on the load balancer throughout future updates.

1. Set `REGIMEX_PUBLIC_ORIGIN` to the external HTTPS origin. Publish the primary
   API on loopback port 8443 and the standby on 8444 (or set `REGIMEX_HTTPS_PORT`
   and `REGIMEX_STANDBY_PORT` to distinct private ports). Start the second
   listener with `docker compose --profile standby up -d --no-deps --wait api-standby`
   after the ordinary service deployment is healthy.
2. Configure a host HAProxy listener on the public port with the
   [TCP pass-through example](../deploy/haproxy.cfg.example). Keep the backend
   and server names. Change the frontend to `bind :443`, or bind only the
   public interface if it also uses port 8443. Replace both example server
   lines with `server api-a 127.0.0.1:8443 check` and
   `server api-b 127.0.0.1:8444 check` for the default private ports.
   Use the public hostname and API CA for the HTTPS readiness checks. Enable
   a local Runtime API socket with `stats socket /run/haproxy/admin.sock mode 660 level admin`
   in the global section. Restrict its ownership to the deployment operators.
   Validate the configuration with `haproxy -c -f /etc/haproxy/haproxy.cfg` before
   reloading. Moving an existing direct public listener behind the balancer
   requires a one-time ingress cutover.
3. Set the socket path in the deployment shell. With the new release's image
   references configured, update both listeners from the Compose project.

```sh
export REGIMEX_HAPROXY_SOCKET=/run/haproxy/admin.sock
python3 deploy/update_components.py --pull api
```

A one-off command can pass `--haproxy-socket PATH` instead. For a source build,
omit `--pull`. Worker-only updates do not need the socket.
Keep HTTP routes and queue payloads compatible while both releases serve traffic.
An open tab can load Training for the first time hours after the update. Keep browser
module URLs, named exports, shared DOM IDs and session methods compatible with the
previous release. When renaming one, ship both names until existing tabs have refreshed.

Both listeners need positive routing weights when the rollout starts. The helper
checks the backend addresses, ports and readiness, drains the standby, waits
for its queued requests and active sessions to finish, then updates it. Before
updating the primary, the helper checks that the standby passes its HTTP probe
and has a positive routing weight. A slow connection can delay the
operation. Set `--drain-timeout SECONDS` to give it more time. If the drain
times out before replacement, the helper restores traffic to that listener.
After a failed replacement, inspect both listeners. If the final routing check
fails, the helper drains the replacement again when its peer is healthy. Repair it and verify
its HTTPS readiness. Return it to rotation with the HAProxy Runtime API
(`set server regimex_api/api-b state ready` for the standby, or `api-a` for
the primary) before repeating the update. Keep the balancer running throughout.
[HAProxy server state commands](https://www.haproxy.com/documentation/haproxy-runtime-api/reference/set-server/)

Add worker roles to the same command if their code changed. For separate hosts
use the [multi-host rollout](multi-host.md#route-and-verify-traffic).

### Check preparations before retiring browser drafts

Before upgrading a site that used browser-only drafts, close old training tabs
and check each original browser profile, site address and administrator account
on the previous release. In **Training → New run → Prepare training data**,
open **Saved preparations**. If a draft exists only in that browser, review it
and use **Import browser draft** on the previous release. This may start jobs.
Record the preparation URL and verify it in a second session with the same
account. Check the stage, operation ID and completed datasets with
[`GET /training-preparations/{uuid}`](api.md#1-create-observations-and-references).
Resolve any conflict before upgrading. The new browser code leaves local drafts
untouched and cannot transfer them. Do not clear site data or start a replacement
to recover a missing preparation.

During the [coordinated upgrade](#upgrade-an-existing-deployment), after intake
and writers have stopped, check for work an old tab could have submitted
separately. Use the new checkout, the installation's PostgreSQL connection
settings and its exact `REGIMEX_DATABASE_SCHEMA` (default `public`). The
[read-only check](../scripts/check_preparation_upgrade.sql) requires the
training preparations table from schema revision `0017_training_preparations`.

```sh
PGOPTIONS="-csearch_path=${REGIMEX_DATABASE_SCHEMA:-public} -cdefault_transaction_read_only=on" \
  psql -X -v ON_ERROR_STOP=1 -f scripts/check_preparation_upgrade.sql
```

Zero rows means no candidate jobs were found for unfinished imported stages.
The query cannot see drafts that never reached the server. For each result,
compare the tracked and unlinked operations with the administrator's receipts
and registered outputs before starting workers or retrying. An old request
key can suggest a match but cannot prove it. If work overlaps, keep the backup
and pause the upgrade until the operator reconciles the original jobs.
Do not delete results or reassign jobs based on a key. Existing server plans
continue with their recorded settings and operation IDs without a data rewrite.

### Upgrade an existing deployment

Use this coordinated procedure for schema migrations or incompatible changes to
browser modules, operation payloads or stored data.

Check the [version-specific upgrade notes](changes.md) for the required ordering
of API, workers and data migrations. Before upgrading older database revisions,
allow time to verify the existing journal and rebuild any storage indexes.

Block intake, drain pending jobs, stop all writers and take a
[coordinated backup](storage.md#backup-and-restore) with the current release
before replacing its images. Keep PostgreSQL running. Open the new checkout
with the same Compose project name, secrets directory and storage configuration.
If multiple installations share an engine, assign each its own `REGIMEX_IMAGE_TAG`
to keep their locally built images separate.

For an application upgrade on the existing PostgreSQL deployment,
[prepare the new images](#choose-the-application-images), run their migrations,
then recreate the API and workers. Record the
intended replica counts before stopping the deployment. Set
`REGIMEX_ANALYSIS_REPLICAS` to the desired analysis worker count and repeat
any other manual `--scale SERVICE=COUNT` settings on the `up` command.

```sh
(
  set -e
  docker compose --profile service run --rm --no-deps migrate
  docker compose --profile service up --detach --wait --force-recreate --no-deps \
    api analysis-worker admin-worker maintenance-worker
  docker compose --profile ops run --rm --no-deps ops service doctor
)
```

If the installation used the standby before maintenance, recreate it from the
same image with `docker compose --profile standby up --detach --wait --force-recreate --no-deps api-standby`.
Check that HAProxy sees both listeners as ready. Verify a saved-model analysis
before reopening intake.

### Worker shutdown and recovery

A worker's heartbeat can remain fresh for up to `REGIMEX_STALE_SECONDS` after
an abrupt shutdown. A busy worker can pass diagnostics while every slot is in use.

The maintenance worker and `service recover` repair queues through PostgreSQL.
Compose mounts neither the object volume nor S3 credentials in that worker.
Use the operator container for storage checks, backups and orphan cleanup.

When upgrading a cluster whose hosts had different clocks, drain the workers
first if possible. A running attempt stamped in the future by an older worker
becomes eligible for recovery once PostgreSQL reaches its last recorded
heartbeat plus `REGIMEX_STALE_SECONDS`. Deliveries already scheduled by an
older worker keep their recorded due times. New workers use the PostgreSQL
clock for both operation retries and transient queue delivery failures.

HTTP logs record the matched route and status. `headers_ms` measures time to response
headers. `duration_ms` measures through the last body chunk accepted by the HTTP
server, or through interruption. Use `response_complete` and `bytes_sent` to
distinguish a finished download from a partial HTTP 200. For files delegated
directly to the server, the byte count is unavailable. Docker rotates its local
logs. Protect logs as operational data.

Before offline maintenance on a single host, block public intake at the
balancer or direct listener, then drain or cancel queued work. Stop both API
roles and the workers. The stop command also covers installations where a
standby has never been started. Confirm their status before recording the
maintenance attestation.

```sh
docker compose --profile service --profile standby stop api api-standby analysis-worker admin-worker maintenance-worker
docker compose --profile service --profile standby ps --all
```

On SIGTERM a worker stops fetching jobs and waits for its current job. Compose
allows 180 seconds for analysis, 3,660 seconds for training and 45 seconds for
maintenance. Each worker reserves the last 15 seconds for cleanup. Use
`REGIMEX_ANALYSIS_STOP_SECONDS`, `REGIMEX_ADMIN_STOP_SECONDS` or
`REGIMEX_MAINTENANCE_STOP_SECONDS` to match a queue's longest accepted job
and available shutdown time. The value applies when that container is created.
Direct CLI workers accept `--stop-timeout-seconds` (default 45). Fencing
prevents abandoned attempts from overwriting later results. Maintenance retries
an abandoned job within its operation's attempt limit, including when the worker
dies after taking a delivery but before starting the operation. The next recovery
pass also closes abandoned maintenance jobs. Each pass clears up to 1,000
successful recovery jobs and their queue events. Run `regimex service recover`
to process another batch immediately. Failed jobs remain available for
diagnosis. Permanent data or configuration errors end the operation.
If a stored operation fails validation or disagrees with its indexed fields,
recovery leaves that row unchanged and continues with the remaining jobs.
The maintenance log records `invalid_operation` and the affected operation ID
for investigation.

Recovery leaves operations with an unsupported contract version for a compatible
release to process. Their job endpoints return `unsupported_contract`. This query
lists affected operations in the service schema for operation contract 1.2.

```sql
SELECT operation_id, state, document->'version' AS version
FROM regimex_operations
WHERE state IN ('queued', 'running', 'cancel_requested')
  AND document->'version' IS DISTINCT FROM '"1.2"'::jsonb;
```

Backups, restoration and orphan cleanup require every writer stopped, including
processes outside Compose. Follow the [storage procedure](storage.md).

## Verify a container installation

To exercise the images distributed with a release, run this from its matching
checkout or unpacked source archive. The test reads all three digests from
`images.env` and pulls any missing images on the local Docker Engine.

```sh
python3.14 tests/support/compose_service_smoke.py --images-env images.env
```

For a source build, omit `--images-env`. To test application images already
tagged locally, pass `--no-build` and set `REGIMEX_IMAGE_TAG` to their tag
(the default is `local`). The test requires OpenSSL and a local Docker Engine
with access to the checkout and its temporary directory.

The test runs an analysis with a small baseline, recreates the API and worker,
then backs up the database and objects. It restores the backup into a second
Compose project with fresh volumes. The original user token must open the
saved report, and a new analysis using the restored active model must reproduce
the predictions. The test removes both projects and their volumes. When it
builds images, it also removes the tags it created.

To check the TCN you plan to deploy, place the verified
[release asset pack](releasing.md#include-saved-models-examples-and-editable-documents)
in `release/` or pass its directory after `--release-tcn`. The test reads the
manifest digest from the pack's `SHA256SUMS`.

```sh
python3.14 tests/support/compose_service_smoke.py --release-tcn
```

For the optional S3 test, set the endpoint, bucket and test prefix in the
shell, then pass `--s3-credentials-file` and `--s3-ca-file`. The source and
restored installations each use a fresh prefix. Configure the test bucket's
lifecycle to expire their object versions.
