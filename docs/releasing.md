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

To use weights from a verified pack, [register the bundle](cli.md#choose-where-training-runs)
and open its run in Training.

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
entry in `uv.lock`. Commit both. Record any required migrations or deployment
order in the [upgrade notes](changes.md).

### Review a candidate before publishing

The person or agent preparing the release chooses when to propose it and selects
the version. Push the candidate to `release/MAJOR.MINOR.PATCH` to run the full
CI. Build and verify its archive. Give the maintainer the proposed version,
commit, user-visible changes and check results.

Wait for the maintainer to approve that revision before updating `main` or
publishing a tag. The maintainer can defer the release or request fixes. Keep
the same unpublished version for compatible fixes, rerun the checks on the
revised candidate and present the new commit for approval.

After approval, fast-forward `main` and push a signed `vMAJOR.MINOR.PATCH` tag
on the approved commit. CI on `main` can [reuse checks](development.md#what-ci-runs)
from the candidate. The [release workflow](../.github/workflows/release.yml)
verifies the tag signature, package version and membership in the history of
`main`. It reuses a successful full CI run on the same commit from the
matching release branch, or runs the checks itself. It then tests analysis,
backup and restore on native Linux amd64 and arm64 runners.
The images tested on each runner are the ones promoted to GHCR.

A successful GitHub Release contains the source and distribution ZIP, its
checksum and `images.env` with the three multi-platform image digests. The
workflow can resume an unfinished draft. It requires package write access for
the native image jobs, and package and release write access for the publication
job. Packages must be readable by the target hosts. Protect the release tags
with the same maintainer policy as `main`.

The image publisher retries a failed registry operation twice for transient errors.
If the registry accepts an upload before its tag or manifest is readable, the publisher
retries only the read and checks the digest against the upload receipt.
If the registry remains unavailable,
use **Re-run failed jobs** once it recovers. The workflow retains successful
platform builds. If the registry returns a different digest from the push
receipt, investigate the candidate tag before retrying.

Operators choose when each host [pulls the release](deployment.md#choose-the-application-images)
and updates its roles.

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
