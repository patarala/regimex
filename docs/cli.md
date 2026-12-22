# Command-line workflows

Run commands from the checkout root. For a remote service, use its HTTPS origin
and the token file for your account.

## Generate and analyze an experiment

To try a market of your own, generate one completed experiment locally. The seed,
step count and instrument count determine its contents. With the same generator
version and locked dependencies, repeating the command gives the same snapshot
ID and checksum. Choose a new output filename for each invocation.

```sh
uv run --locked --extra ml regimex generate --seed 42 --steps 512 --instruments 2 --output var/run.json
```

Generation runs offline and supports 1–4,096 steps and one or two instruments.
With Regimex running, submit the generated file and save its HTML report:

```sh
uv run --locked regimex analyze \
  --input var/run.json --output var/analysis.html
```

The default service is `http://127.0.0.1:8000` and the token file is
`var/credentials/user.token`. For a remote deployment, pass its HTTPS
`--origin` and your `--token-file`. Use `--model` to select a published
version. The default is the model active when the service accepts the job.
Choose a new output filename.

The command prints an idempotency key before submission and an analysis ID
once accepted. If the connection drops before you receive an ID, repeat the
submission with the same input, model and `--idempotency-key`. Once you have
an ID, resume the download without submitting again:

```sh
uv run --locked regimex analyze --analysis-id ANALYSIS_UUID --output var/analysis.html
```

The CLI retries a status check, download or idempotent submission up to twice
after a connection failure or a temporary HTTP response (408, 429, 502, 503 or 504). Snapshot retries reuse the exact export. Analysis and training retries
reuse the original operation key. Both commands honor `Retry-After` within
their overall time limit. By default, `analyze` allows 300 seconds for
submission, polling and download. `submit-training` allows 30 seconds for
submission and returns the run link. Use `--timeout SECONDS` to set the
limit for either command. Accepted jobs continue on the server.

To use the predictions in another program or a multi-experiment report, choose
`--format json`. You can request JSON on the initial submission or download it
later using the analysis ID printed by the command. Before saving JSON, the CLI
checks the result version and compares the source run, snapshot and model with
the job. It verifies the inference settings against the pinned policy digest
and checks the instruments and step count against the successful status.
Both download formats require that status to include the complete grid.
If an older server omits it, upgrade the API and resume with `--analysis-id`.
With `--input`, the CLI also checks the full source identity, instrument
definitions, time grid, interval availability and statistics against the
uploaded export. HTML downloads must identify the requested report attachment
without conflicting filenames.
The SHA-256 in the offline report covers the result JSON. To verify the hash
with `sha256sum` or to build a new report, use **Download JSON** on the
workspace result page or save the file with the command below. **Download
report data** inside the HTML includes the original experiment and report
metadata as well, so the complete file has a different hash.

```sh
uv run --locked regimex analyze --analysis-id ANALYSIS_UUID --format json --output var/result.json
uv run --locked --extra viz regimex report --input var/run.json --result var/result.json --output var/run-report
```

To validate an export or write JSON schemas locally:

```sh
uv run --locked regimex validate --input tests/fixtures/experiment-v2.json
uv run --locked regimex schema --output var/schemas
```

To build an offline report, supply one saved result per export, all from
the same model and inference policy. This example uses the reference TCN
pack unpacked under `release/`.

```sh
uv run --locked --extra viz regimex report \
  --input release/examples/input-1.json --result release/examples/tcn-1-result.json \
  --input release/examples/input-2.json --result release/examples/tcn-2-result.json \
  --output var/report
```

Choose a new or empty output directory. Open `var/report/index.html` and keep
the directory together when sharing it. For larger sets, `--samples` controls
how many experiments appear in the report (default 12, maximum 100). To inspect
one experiment, pass its snapshot ID or export SHA-256 with `--experiment`.
An exact export digest takes precedence if another snapshot uses it as a name.

## Choose where training runs

| How you start | Where it runs | Where to find it |
| --- | --- | --- |
| **Start training** in the browser, or `regimex submit-training` | Service worker | **Training** shows the queue, progress and outcome from submission onward. |
| [`regimex experiment`](#compare-models-offline) or a local fitting script | Your machine | The files stay in the chosen output directory. You can run offline. |
| Local fitting with bundle registration enabled | Your machine | **Training** shows the verified result under the administrator account that imported it. |

To submit the same request as the web form, save its complete configuration
as `var/training.json`, including the dataset, references and benchmark IDs.
The CLI prints the run link as soon as the service accepts it. Reuse the
printed `--idempotency-key` if the response is lost. [Request example](api.md#3-train-and-publish)

To [compare configurations](training.md#compare-several-configurations),
put the complete requests in a single JSON object with a `runs` array and
pass that file to the same command. The printed key is the group UUID.
Retry with the same file and key to recover the group link.

If the service rejects the configuration, the CLI lists up to five invalid
fields and the reason for each. Correct those fields in the JSON file and submit it again.

```sh
uv run --locked regimex submit-training --input var/training.json \
  --origin http://127.0.0.1:8000 --token-file var/credentials/admin.token
```

For a local fit, the same [training entry point](../src/regimex/application/training.py)
used by the worker accepts a training request and separate training and
validation examples. It writes the verified bundle to the chosen directory.
Scripts that register completed bundles can also add those fits to **Training**. Load the
operator environment and set `REGIMEX_TRAINING_TOKEN_FILE` to an administrator
token file for the target installation. Run the fit with both `--extra ml` and
`--extra service`, adding `--extra s3` for an S3-backed installation.
Leave the variable unset for an offline-only fit.

You can also import an existing verified bundle later. Use the manifest digest
recorded by the fit, and the token for the workspace where the run should
appear. The command prints a link to the **Imported** run.

```sh
uv run --locked --extra ml --extra service regimex service register-model \
  --bundle "$BUNDLE" --manifest-sha256 "$BUNDLE_SHA256" \
  --token-file "$REGIMEX_TRAINING_TOKEN_FILE"
```

Registering the same bundle again recovers the run. To attach final scores,
pass `--selection-file` with the frozen selection and `--native-final` or
`--controlled-final` with the corresponding evaluation JSON. Use
`--inference-latency` for saved timings. To activate an imported model, add
`--activate` and, if a default already exists, `--expected-previous` with its
current version ID.

To add a chart to a forest with only a final score in its history, measure
the original validation examples with increasing numbers of trees from the
saved bundle. Pass the resulting JSON to `regimex service register-model`
with `--forest-validation-curve PATH`, using the bundle's original manifest
digest and inference policy. The run displays these measurements as coming
from saved weights. [Curve format](models.md#adaptive-direction-forest)

## Compare models offline

Save this small example as `var/experiment.json`. Both models use the same
training and validation groups. The mixed population gives exchange and
controlled-drift validation scores equal weight. Increase the dataset and
training budget for model selection.

```json
{
  "generation": {
    "seed": 41,
    "experiment_count": 24,
    "step_count": 256,
    "population": "exchange_and_drift"
  },
  "training_runtime": {"threads": 1},
  "inference_runtime": {"threads": 1},
  "runs": [
    {"name": "linear", "architecture_id": "baseline"},
    {
      "name": "small-tcn",
      "architecture_id": "tcn",
      "parameters": {"channels": 8},
      "policy": {"optimizer": "adamw", "epochs": 3, "seeds": [11]}
    }
  ]
}
```

```sh
uv run --locked --extra ml regimex experiment --input var/experiment.json --output var/comparison
```

Give each run a unique lowercase name. Omitted settings come from the
installed architecture. `plan.json` records the resolved settings and
`inputs.json` records the generation recipe, software and data checksums.
The runner fits one model at a time and saves each verified bundle under
`runs/NAME/bundle`. The [optional registration setting](#choose-where-training-runs)
also applies to these bundles.

`summary.json` lists validation interval macro-F1 and timing for each run.
The highest score wins, with ties going to the first run in the plan.
The test partition stays sealed.

After an interruption, repeat the command with `--resume`. The runner
checks the plan, code and inputs. It verifies the original split, references
and validation protocol before reusing a score. For built-in models it also
compares the settings in each saved bundle with the resolved plan.
An unfinished fit starts over. Use a new directory for changed settings.

## Compare training and independent scores

Open a completed run in **Training**. When the run has a direction quality
report, **Interval macro-F1 by reference** shows the score and number of groups
in each measured split. **Simulator agreement** compares predictions with
automatic labels on simulator observations. **Known direction** compares them
with the drift specified when generating controlled prices. Read across one
row to compare training, validation and fresh groups using the same kind of reference.

The offline command below scores the validation split of a saved model.
It requires the original automatic references for exchange data only.
Mixed and human reference sets are unsupported. Set the paths to the files
from the fit. In the locations JSON, group exports by `source_namespace` and use
each manifest member's `snapshot_id` as the key. Paths are relative to the
locations file. A source with one snapshot in the measured split can also
point directly to its file.

```json
{
  "trade": {
    "snapshot-17": "exports/run-17.json",
    "snapshot-18": "exports/run-18.json"
  }
}
```

Add a second `--cohort` with the training references and locations to get
both scores in one report.

```sh
uv run --locked --extra ml python scripts/measure_direction_quality.py \
  --bundle "$BUNDLE" --manifest-sha256 "$BUNDLE_SHA256" --protocol "$PLAN" \
  --cohort "$DATASET" "$VALIDATION_REFERENCES" "$LOCATIONS" --output var/quality.json
```

To display the report, run the following in the service's operator environment.
For a bundle registered with a custom inference policy, also pass the original
`--runtime-file`. The measurements appear on the existing run.

```sh
uv run --locked --extra ml --extra service regimex service register-model \
  --bundle "$BUNDLE" --manifest-sha256 "$BUNDLE_SHA256" \
  --token-file "$REGIMEX_TRAINING_TOKEN_FILE" --direction-quality var/quality.json
```

Independent measurements come from an evaluator using groups reserved outside
training and selection. Keep its evaluation plan, reference manifest and full
JSON report alongside the weights. [Direction quality report format](models.md#direction-quality-reports)

## Find a run started in the terminal

Open the link printed by `regimex submit-training` or `regimex analyze`, or
sign in as the same owner and open **Training** or **Analyses**. In the
training run, open **Run details and settings → Started via**. In an analysis,
open **Details → Launch source**. The source identifies the web interface, an
API call, a simulator integration or the name of the CLI command. Opening
the job from another client keeps its original source. Older runs may have
no recorded source.

For an offline model, **Imported via** identifies the command that registered
the saved bundle. The training settings and validation score come from the
bundle. Direct local commands such as `regimex generate`, `validate`
and `report` work without a service. To use a generated experiment in the
workspace, submit its export for analysis.

Use `REGIMEX_CLI_ORIGIN` and `REGIMEX_CLI_TOKEN_FILE` to select the service
and account for analysis and training submissions in your shell.
For a service using a private certificate authority, set `REGIMEX_CLI_CA_FILE`
to its PEM certificate bundle. The corresponding `--origin`, `--token-file`
and `--ca-file` options take precedence. Both remote commands accept a total
time budget in seconds through `--timeout`.
