# Regimex

Check `git status -sb`, `git diff` and `git diff --cached` before editing. Work on a topic branch,
preserve unrelated changes and write code, comments and docs in English.
Run commands from the repository root with the pinned Python and uv versions.

## Find the change

Use the [code and test map](docs/architecture.md#where-to-find-the-code).
Jump to [browser and reports](docs/architecture.md#browser-and-reports),
[requests and jobs](docs/architecture.md#requests-and-jobs),
[models and data](docs/architecture.md#models-and-data) or
[storage and delivery](docs/architecture.md#storage-and-delivery).

Find the actual handler, CLI callback or model factory without starting a service.

```sh
uv run --locked --extra service python scripts/locate.py GET /api/v1/workspace
uv run --locked python scripts/locate.py regimex service worker
uv run --locked python scripts/locate.py model segment-moe
```

## Boundaries

- Keep HTTP and CLI adapters thin. Put workflows in `application/`, SQL and
  object storage in `infrastructure/`, browser controls in `web/` and model
  implementations in `backends/` under `src/regimex/`. Keep CLI startup and
  discovery usable without scientific or plotting dependencies. Preserve
  the CPU PyTorch index and the `ml` and `viz` extras.
- [Simulation](docs/models.md) preserves time, missing values versus zero,
  price/time priority, partial fills and shared reserves. Keep direction,
  activity, variability and availability separate. Omit jump events.
- [Training](docs/quality.md) splits whole experiments before windowing.
  Fit preprocessing on training data only. Select on decoded validation
  interval macro-F1 with equal population weights for mixed data. Freeze
  choices before opening a fresh final benchmark. Never pass labels, seeds
  or generation settings to a predictor. Load only trusted installed
  backends and verify weights, codec, class order and preprocessing.
  Keep [offline fits and optional registration](docs/cli.md#find-a-run-started-in-the-terminal).
  Store only the submission channel and known command name as provenance.
- [Jobs](docs/architecture.md#from-upload-to-report) pin the model and commit
  intake and enqueue together. Scope retries to owner and operation, renew
  leases during I/O and verify outputs. Recheck attempt and cancellation
  in the publishing transaction.
- Preserve [ownership, source, run and session checks](docs/integration.md)
  and [storage guarantees](docs/storage.md). Keep digest-bound numbers exact.
  Reserve before S3 uploads and retain reservations on ambiguous writes. Match references
  and generations during cleanup. Block intake during partial restores.
  Keep secrets and runtime data in `var/` and generated assets in `release/`.
  Neither directory belongs in Git or the container context.

## Verify

Start with the mapped test and follow [checks by change](docs/development.md#checks-by-change).
Report skipped integrations. Give the model, population and split for scores.
For a proof-backed change check assumptions,
run the Python regression and `sh proofs/check.sh`. For API or export changes
check the simulator adapter, examples and k6. Keep CI read-only with pinned
actions. Follow [candidate review](docs/releasing.md#review-a-candidate-before-publishing)
before merging or tagging a release.
