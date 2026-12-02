# Building a release

Use a clean Git checkout with the Python and uv versions pinned in the project.

```sh
uv run --locked python scripts/build_release.py
```

The builder puts the tracked source, documentation, wheel and source distribution
in `release/build/regimex-<version>.zip`, next to a `.zip.sha256` file. Inside
the archive, `BUILD.json` records the source commit and the checks that verified
the package files in both distributions against that source.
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
shipping weights. The ZIP contains the verified files under `release/`.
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

For version 0.1.0, verify the archive and its contents with:

```sh
cd release/build
sha256sum -c regimex-0.1.0.zip.sha256
unzip regimex-0.1.0.zip
cd regimex-0.1.0
sha256sum -c SHA256SUMS
```

When distributing an archive, give recipients its SHA-256 through a trusted
channel so they can verify their copy before use.
