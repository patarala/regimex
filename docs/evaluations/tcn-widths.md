# TCN widths on direction-32/2.2

Four TCN widths were fitted to 96 synthetic training experiments with 147
instrument series. Validation used 30 separate experiments with 42 series.
Both partitions contained equal numbers of 256-step and 512-step experiments.
The generator assigned complete seed groups to partitions before simulation.
Automatic references and decoding used the service profile `direction-32/2.2`.

Every width used the same features, dilations, optimizer settings and batch
size of eight sequences. Each training seed received 96 optimizer updates.
The table shows the best decoded validation interval macro-F1 at updates
32, 64 or 96 for each seed. The mean gives each of the three repeats equal
weight.

| Hidden channels | Trainable parameters | Seed 11 | Seed 23 | Seed 47 | Mean |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 9,315 | 0.6938 | 0.6748 | 0.7138 | 0.6941 |
| 32 | 35,011 | 0.7044 | 0.7089 | 0.6862 | 0.6998 |
| 48 | 77,091 | 0.7470 | 0.7274 | 0.7396 | **0.7380** |
| 64 | 135,555 | 0.7253 | 0.7243 | 0.7297 | 0.7264 |

The 48-channel network scored highest for every seed. Its mean exceeded the
32-channel default by 0.0382, at about 2.2 times the parameter count.
Checkpoint selection and scoring used the same 30 experiments, so these
figures describe validation performance under this update budget.

The logistic baseline scored **0.5032** on the same validation partition.
It fitted 867 coefficients and intercepts using L-BFGS. Validation selected
`C = 1` from 0.1, 1 and 10.

## Independent validation

The best checkpoint across the three repeats of each width was frozen before
generating 64 further experiments, 32 at each length. Together they contained
97 instrument series. Each score below belongs to one fitted model. The
comparison above averaged three checkpoint scores per width.

| Frozen model | Selected seed | Selected setting | Independent interval macro-F1 |
| --- | ---: | --- | ---: |
| Logistic baseline | 11 | `C = 1` | 0.5097 |
| TCN, 16 channels | 47 | Update 96 | 0.7037 |
| TCN, 32 channels | 23 | Update 32 | 0.6509 |
| TCN, 48 channels | 11 | Update 96 | **0.7200** |
| TCN, 64 channels | 47 | Update 32 | 0.6893 |

The 48-channel model scored highest again. Its advantage over the 32-channel
model was 0.0691. The paired 95% bootstrap interval ranges from −0.0085 to
+0.1559 when each draw retains the design of 32 experiments per length.
The original pooled resampling gave −0.0109 to +0.1544. Both calculations
use 2,000 draws of whole experiments with seed 1729 and keep every instrument
with its experiment. The intervals describe sampling uncertainty for these
two frozen models on this simulator.

## Reproduce the comparison

At revision `8c9bb32`, these commands fit the original models with generator
4.0 and automatic reference policy 3.0, then compute the **pooled** interval.
Both calculations use two CPU threads. If your environment sets
`OMP_THREAD_LIMIT`, it must allow at least two. Use a new fit directory and
keep it for the second calculation.

```sh
uv run --locked --extra ml python scripts/compare_tcn_widths.py var/tcn-widths
uv run --locked --extra ml python scripts/confirm_tcn_widths.py var/tcn-widths
```

For the **length-stratified** interval, run the current confirmation script
against a fresh copy of the fitted bundles, validation receipts and development
manifest. Set `fit` to the absolute path of the original fit. The script
verifies the models, checks for overlap with the development data and applies
their recorded label policy to the independent cohort. If you have an additional
inventory of previously used seeds and observations, pass `--exposure-index PATH`.

```sh
fit=/path/to/original/tcn-widths
replay=var/tcn-widths-stratified
mkdir -p var
mkdir "$replay"
cp -R "$fit/dataset.json" "$fit/baseline" "$fit"/tcn-*-channels "$fit"/*-validation.json "$replay/"
uv run --locked --extra ml python scripts/confirm_tcn_widths.py "$replay"
```
