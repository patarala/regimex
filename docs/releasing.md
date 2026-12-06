# Building a release

Choose the [package version](#which-version-to-use) before building a release.
Use a clean Git checkout with the Python and uv versions pinned in the project.

```sh
uv run --locked python scripts/build_release.py
```

The builder puts the tracked source, documentation, wheel and source distribution
in `release/build/regimex-<version>.zip`, next to a `.zip.sha256` file. Inside
the archive, `BUILD.json` records the source commit and the checks that verified
the package files in both distributions against that source. Before packaging,
the builder runs an offline check that the captured `uv.lock` is up to date,
including the package version. It also checks Python and dependency constraints,
CLI and model entry points, the wheel installation manifest (`RECORD`), and
the description and license advertised to package installers.
`SHA256SUMS` lists the payload files and their hashes.

Concurrent builds can share a local output directory. The builder stages both
files and serializes their publication. If a build stops during replacement,
the ZIP can be left without a checksum. Rerun the build and verify the pair
before distributing it. On Unix the builder also syncs the directory between
replacements. On native Windows it flushes file data and uses a persistent
`.<archive-name>.lock` file. After a system power loss on Windows, rebuild
and verify the pair before use.

## Include saved models, examples and editable documents

Pass `--assets` to include a verified pack in the release ZIP. A pack can
contain one or more model bundles, or just examples, evaluation results and
documents in DOCX or PDF format.

```sh
uv run --locked python scripts/build_release.py --assets release
```

The builder reads `SHA256SUMS` from the supplied directory. Each line
contains a SHA-256 digest, two spaces and a relative filename. List the files
to ship under `models/`, `examples/`, `comparison/`, `evaluation/` or
`documents/`. Include each model's manifest and all of its members when
shipping weights. The builder checks that each model binary has a manifest entry
and that every listed member matches its declared size and SHA-256. If the pack
includes `models/index.json`, its versions and digests must match those bundles. The ZIP
contains the verified files under `release/`.
The Python wheel and source distribution contain the package built from the
Git checkout.

Saved models, reports and measurements describe the versions that produced
them. Rebuild the relevant assets separately if their inputs or behavior change.

### Register the routed model from a release archive

If the archive includes `models/routed-experts-20261129` under `release/`,
verify the archive and its contents, then run this command from the unpacked
project with the service database and object store configured. Supply an
administrator token for the workspace that should own the run.

```sh
uv run --locked --extra service --extra ml regimex service register-model \
  --bundle release/models/routed-experts-20261129 \
  --manifest-sha256 4ff9332da08f8218ba5ba95cd82fd690399ca7e94110b08439dad941b62913f3 \
  --direction-quality release/evaluation/routed-experts-20261129/direction-quality.json \
  --threads 1 --name "Routed TCN + Segment MoE · November calibration" \
  --token-file var/credentials/admin.token
```

Open the training run printed by the command to inspect its independent scores.
To use it for new analyses, choose **Use as default** in that run.
To fit the architecture on another population, [start a training run](training.md).

## Preview and verify

To package the current tracked changes locally, run:

```sh
uv run --locked python scripts/build_release.py --allow-dirty --output-dir release/preview
```

A preview includes working-tree edits and deletions. It also picks up changes
to executable permissions on filesystems where Git tracks them. Stage new files
that belong in the preview.

From the matching source checkout, verify the archive and its contents.

```sh
archive="regimex-$(uv version --short)"
cd release/build
sha256sum -c "$archive.zip.sha256"
unzip "$archive.zip"
cd "$archive"
sha256sum -c SHA256SUMS
```

When distributing an archive, give recipients its SHA-256 through a trusted
channel so they can verify their copy before use.

## Which version to use

Choose `MAJOR.MINOR.PATCH` once when preparing a distribution. Compare the
changes since the last distributed version and use the largest applicable bump.
The Git commit identifies individual changes between releases.

| What users receive | While on 0.x | From 1.0 onward |
| --- | --- | --- |
| An incompatible change, such as removing a CLI option or dropping support for a previously accepted export | Minor, e.g. 0.3.2 → 0.4.0 | Major, e.g. 1.3.2 → 2.0.0 |
| A compatible feature, such as adding a CLI command or an optional analysis endpoint | Minor, e.g. 0.3.2 → 0.4.0 | Minor, e.g. 1.3.2 → 1.4.0 |
| A compatible fix or a measured speedup with the same public behavior | Patch, e.g. 0.3.2 → 0.3.3 | Patch, e.g. 1.3.2 → 1.3.3 |

Use 1.0.0 when the project commits to stable public interfaces. Call out each
incompatible change and its migration in the release notes, including during
0.x development. Documentation, tests, CI and internal refactoring can
accumulate under the current version until the next release. If shipping a
corrected distribution of an existing release, give it a new patch version.

For example, prepare a compatible feature release with the following commands.
Substitute `patch` or `major` for `minor` when the table calls for it.

```sh
uv version --bump minor --no-sync
uv lock --check --offline
git diff -- pyproject.toml uv.lock
```

`uv version` updates both the project version in `pyproject.toml` and its
entry in `uv.lock`. Commit both with the [release notes](changes.md), including
any upgrade order for the API, workers and database.

### Review a candidate before publishing

The person or agent preparing the release chooses when to propose it and selects
the version. Push the candidate to `release/MAJOR.MINOR.PATCH` to run the full
CI. Build and verify its archive. Give the maintainer the proposed version,
commit, user-visible changes and check results.

Wait for the maintainer to approve that revision before updating `main` or
publishing a tag. The maintainer can defer the release or request fixes. Keep
the same unpublished version for compatible fixes, rerun the checks on the
revised candidate and present the new commit for approval.

After approval, fast-forward `main` and sign the tag `vMAJOR.MINOR.PATCH` on
the approved commit recorded in `BUILD.json`. Deployment is a separate decision.

### Package, contract and model versions

- **Installed software.** `regimex --version` prints the package version. The
  running API exposes it in `/openapi.json` under `info.x-regimex-version`.
- **HTTP and stored data.** The adjacent `info.version` identifies the HTTP
  contract. Payloads carry their own schema versions, such as experiment
  export `2.1`. Change the affected contract when its format or semantics
  change and check its consumers. [Checks by change](development.md#checks-by-change)
- **Automatic labels.** Give a change in how targets are assigned a new
  annotation policy ID. Queued work and saved reference sets retain the
  policy that defines their labels. [Automatic reference labels](models.md#automatic-reference-labels)
- **Fitted models.** A new fit receives a new model version ID. Its manifest
  binds the saved weights, preprocessing, backend implementation version and
  training build. Assign a new codec version to an incompatible weights format
  and retain readers for supported older bundles. Keep historical bundle
  identities and their benchmark evidence when releasing the package.
  [Find the score for a model](quality.md#find-the-score-for-a-model)
