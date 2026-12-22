# Train and publish a model

You need an administrator token and a running `admin` worker. Open **Training**
and choose **New run**. Open the link in a new tab to keep another run in view.
To follow a job submitted from a terminal, open the run link printed by the
command. [Terminal workflows](cli.md#find-a-run-started-in-the-terminal)

## Prepare the data

1. Open **Prepare training data**. On a new installation, **Create a dataset**
   beside the empty **Development dataset** field opens the same form.
   Set the experiment counts and length.
   Under **Simulation data**, **Exchange simulations** uses directions inferred
   from the simulated trades. **Exchange and controlled drift** replaces about
   half of the experiments in each partition with simulated price paths whose
   underlying direction is known. Selecting it sets the suggested development
   count to 128, capped by the server, because routed models reserve part of
   training for calibration. The form keeps any count you have entered.
   Keep **Interval decoder** on **Standard (2.2)** to repeat an existing
   2.2 run. **Exact (2.3)** [sums interval costs exactly](models.md) and
   prefers fewer changes when costs tie. This can change validation scores
   and which checkpoint wins. Both profiles use the same labeling rules.
   Select **Generate datasets**. You can close the tab and
   open its URL on another device, or find it under **Saved preparations**.
   If the connection drops before you receive confirmation, **Retry request**
   reuses the same preparation ID. Editing the settings switches the button
   to **Generate datasets** and starts a separate preparation when pressed.
   Opening the matching entry in **Saved preparations** also clears the retry
   prompt. **Retry stage** resumes a failed or cancelled job and keeps the
   completed stages.
   Preparations previously imported into the service stay in **Saved preparations**.
   This version leaves browser-only drafts untouched. If you have one,
   [check it before upgrading](deployment.md#check-preparations-before-retiring-browser-drafts)
   to avoid starting the same work twice.
   Whole experiments stay together in each split. Mixed preparations need at
   least 8 development experiments and 4 final experiments to represent
   both sources in validation and the held-out test.
2. Review the inventory of previously used data. If prior uses are missing,
   [register them through the API](api.md#2-reserve-final-data-before-selection).
   Check the confirmation box, choose **Reserve benchmark**, then **Use
   prepared data**. Final test labels stay sealed during model selection.
3. For another run on the same development data, select its dataset,
   compatible training and validation references, and existing reservation.
   Use **?** beside a field to see the full ID of the selected record.
   For labels, the same control shows the labeling policy or reviewer.
   If both decoders have labels, a new form prefers one with an open
   reservation. You can switch under **Dataset and labels**. Reopening a draft
   keeps your decoder even if its labels or reservation are no longer available.
   For imported observations, follow the [API preparation steps](api.md#1-create-observations-and-references).

## Start training

Choose an architecture and review **Training policy**. A run name is optional.
The form fills in defaults for the chosen model. **Advanced settings** lets
you override model parameters and runtime limits. To enter the whole run
configuration as JSON, choose **Edit JSON** at the top of the form. **Use form**
applies your JSON edits to the controls. If a value cannot be shown in the
form, you can correct it in the editor or choose **Discard JSON edits** to
return to your previous settings. **Start training** submits from either view.

For built-in models, **Advanced settings → Measure warm inference** adds
a timing check after the worker selects, saves and verifies the model. The
option starts off. It uses the same worker and resource limits. You can
also set `"measure_warm_inference": true` in the run JSON.

If the connection drops before you see a run ID, you can retry **Start
training** with the same settings. If you have edited the form or left the
page, open **New run** in the same browser tab and account and choose **Resume
submission** to send the original settings and request key. A run the service
already accepted opens under its original ID. This also works after reloading
the page when tab storage is available.

### Compare several configurations

Choose **Add another run** to keep the current settings and edit a copy.
Change the architecture, model settings or seeds. To repeat an identical
fit, give each run a distinct name. Keep the dataset, labels, decoder and
benchmark the same. **Start 2 runs** (or the number shown) submits the
whole group. If there are too few queue slots, nothing starts.

**Estimate fit time** looks for uninterrupted fits among your last 100
successful runs on this dataset. It matches the references, decoder, model
parameters, training policy, repeat count and runtime settings. The seeds may
differ. Times exclude queueing, worker startup and bundle verification.

Each timing identifies the worker build that trained those models. After a
partial upgrade, the worker and API can run different versions. Compare the
timings for the build you expect to use. The next worker can differ, and
hardware, load and early stopping can change the duration.

Open **View group** from any member. The chart plots the selected validation
score against prediction time per 1,000 instrument steps. Higher and farther
left means better validation performance and less time. These timings come
from one validation pass on each worker. Check thread counts and repeat close
results before deciding. Circle area represents peak memory for the entire
training attempt. Select two runs to compare their settings and scores.

### Follow progress and retries

After a failed, cancelled or retried fit, **Attempt history** shows the end
reason and the recorded measurements for each attempt. Long attempts show up
to 256 samples across the curve. A successful fit retains its full saved
history. Runs completed before attempt recording was introduced can have no
diagnostics.

If a worker stops during a neural fit, the service can retry on another
worker. TCN, Segment MoE and Routed TCN + Segment MoE restore the latest
compatible [training checkpoint](architecture.md#where-to-find-the-code).
A change to the worker version or the model's input features starts the fit
from scratch, even if the network has the same number of parameters.
**Run details and settings → Restored progress** shows how many completed
epochs or updates the successful attempt reused across all repeats.
**Final attempt fit time** excludes earlier attempts. Use **With worker** for
the total. A fit that exceeds the [checkpoint size or scratch allowance](storage.md#backup-and-restore)
can still train without saving new checkpoints. Forest and logistic baseline
fits always restart. Cancelling a run discards its checkpoint.

| Architecture | What to look for during training |
| --- | --- |
| Adaptive direction forest | After fitting the trees, the worker scores forests of increasing size on validation data. The saved model uses all its trees. [Forest features and weights](models.md#adaptive-direction-forest) |
| Logistic baseline | One validation score per regularization setting. [Logistic baseline](baseline-context.md) |
| Temporal convolutional network (TCN) | Loss by epoch or optimizer update and validation scores at scheduled checks. [TCN settings and checkpoints](tcn.md) |
| Segment MoE | Training loss for the mixture of experts and decoded validation interval macro-F1 by epoch. [Experts, gate and model settings](models.md#segment-moe) |
| Routed TCN + Segment MoE | Each check scores the combined model after it learns how to weight its two branches. The loss curve averages their training losses. [Calibration and settings](models.md#routed-tcn--segment-moe) |

For **Segment MoE**, leave **Label weighting** at **Uniform** for a baseline.
**Stability** reduces the effect of automatic labels that change with price
rounding or the movement threshold. Compare the two settings with the same
seeds on the same validation split. Sensitivity can also occur during genuine
short trends, so a lower weight can make performance worse.

For **Routed TCN + Segment MoE**, prepare enough whole training groups to
reserve a labeled group for calibration while keeping growth, decline and
sideways in the remaining groups. At the default **Minimum instruments per
leaf** of 8, the router needs at least 16 labeled calibration instruments to
split them into two sets. With fewer instruments it learns one blend for
the whole dataset. The mixed default of 128 development experiments assigns
89 experiments to training, of which up to 18 groups can calibrate the router.
Missing labels and the need to keep each direction in the neural training set
can reduce the usable sample. With a lower server limit, a smaller leaf size
allows the tree to split on fewer examples.

## Read a run

The run page checks for new measurements while it is visible. If you switch
tabs, training continues and the charts catch up when you return. Hover over a
chart to inspect a measurement. Validation scores appear only for epochs or
updates where a check ran. For repeated fits, **Training repeat** selects a
curve and **used for this model** identifies the repeat that supplied the saved
weights. For each repeat, the run shows why training ended and the epoch or
update with its best validation score when the backend recorded it. Tied scores
keep the earlier checkpoint for TCN, Segment MoE and Routed TCN + Segment MoE.

For these models, **Best checkpoint per training seed** summarizes a completed
run with at least two seeds. Each seed contributes its highest validation
interval macro-F1 once, even if it stopped early. The median is the middle
score, or the average of the two middle scores. The range goes from the lowest
to the highest of these scores. The saved model uses the highest score.
Older runs need enough saved history to identify every seed's best checkpoint.

For a routed workspace fit that records calibration details, **Training
metrics** shows how many labeled instruments the selected checkpoint used
and how many trees split. If every tree kept a single leaf, the run lists
the fixed TCN and Segment MoE weights applied to all instruments.

Open the evaluation on the run page to see how closely the predicted periods
follow the reference. **Interval agreement** gives partial credit as the
predicted boundaries approach the reference. **Interval macro-F1** counts the
periods that clear the displayed overlap threshold. [Metric definitions and examples](quality.md#read-the-metrics)

Open **Run details and settings** to check the feature set, label policy and
training build recorded in the model bundle. Two runs can use the same
settings but compute different features after an upgrade. **Compare** shows
the feature sets side by side and lists other version differences.
Older runs may lack these details.

**Warm inference** reports milliseconds per prediction on the first complete
validation instrument in dataset order. The worker uses the restored model
and your inference settings. It warms up once, then times 20 predictions on
the same observations. It checks every result against the warm-up. The median
is the average of the two middle times and p95 is the 19th fastest prediction.
Compare runs on the same input, hardware and thread count. Worker load can
also affect timings.

The worker checks the budget between calls. It stops timing after five
seconds, after half of the remaining time or when only one second remains
for saving results, whichever comes first. The run's hard time limit still
applies during a prediction. A failed or incomplete check shows a status
without partial timings. **Prediction per 1,000 validation steps** still uses one verification
pass over the entire validation set. Neither timing affects model selection
or opens the reserved test data.

Choose **Reuse settings** to start a new draft with the same data and settings.
The original run stays in your history. To compare two runs, choose **Select runs**
in the history, select both runs, then choose **Compare**. The comparison
updates while either run is in progress. For workspace runs,
the score difference appears when both used the same development dataset,
validation labels and analysis profile. Imported runs can use different training
datasets and still be compared when their validation dataset, validation
partition, labels and analysis profile match.
Choose either run's name at the top of the comparison table to inspect its
checkpoints or freeze the model you selected.

**Checkpoint selection** shows the score recorded during training.
The **per training seed** row compares the medians, observed ranges and seed
counts when both runs used the same validation data and scoring rule. A dash
means the repeat summary is unavailable or the model trained only once.
Compare loads the summaries without downloading the training curves. Open a
run to inspect its full history, including after deleting its model weights.
The ranges show how training varied on the same validation experiments. They are separate
from the confidence interval for the difference between saved models.
When both models have comparable saved evaluations, **fixed weights** shows
the score of the saved models and the paired difference. To calculate the 95%
interval, each bootstrap draw uses the same whole experiments for both models.
An interval spanning zero means
the observed advantage could change sign with a different sample of experiments.
The pooled range requires at least two experiments with matching reference grids.
For equal-source scores, each source needs at least two experiments. The
[sampling rules](quality.md#read-the-metrics) apply to individual scores and
paired differences.

Choose **Compare intervals** to see a price series, the reference and both
predictions on one step axis. Start with **Only A missed** or **Only B missed**,
then check **Different boundaries** for matches with different start or stop
steps. Enter an **Interval number** to jump within the filtered list. Move the
pointer over a track, tap it or change **Step** with the arrow keys to inspect
the price and all three directions. Older evaluations may lack the price tracks.

Choose **Shared disagreements** to review spans where two different models
predict the same direction and the reference gives another. The longest spans
appear first. Each highlight covers consecutive observed steps within one
reference interval in the shared validation sample. Even a matched interval
can contain a shorter disagreement. Check the prices and labeling rules before
questioning a label. Both models can make the same mistake.

## Evaluate and publish

Under **Model evaluation → Validation**, choose **Evaluate model** to score the saved weights
against the run's validation references. Once it finishes, inspect the interval
and step scores and the results for each direction on the run page.
If both overlap thresholds are shown, compare the 50% and 75% scores to see
how much the model loses when the predicted span must fit the reference more
closely. The direction table and its **Missed** counts use 50% overlap.
Select a count in the **Missed** row to see an example on the original price
series, with the reference and predicted intervals aligned by step. New validation
reports save up to one example for each direction when the windows fit the report
size limit. The owner can also download the windows with the evaluation JSON.

**Interval review** counts matches, misses and extra predictions on the full
validation set. Its chart filters cover the displayed sample. Choose
**Sensitive labels** to inspect automatic references that change when the
annotator uses a coarser price grid, a different movement threshold or a
different minimum duration. These changes do not affect evaluation scores.
See [how to interpret the diagnostics](quality.md#read-the-metrics).

When a score has a confidence interval, the range beneath it shows sampling
uncertainty across experiments. All instruments from one experiment stay together.
**All fields** opens the evaluation details. **Download JSON** saves them.
Under **Final benchmark**, choose **Freeze this model** after training finishes
and you have selected a candidate. Confirm the version and benchmark. Freezing
closes selection for every run using that reservation. Choose **Open held-out
test** to unseal the test references, then choose **Evaluate frozen model**.
You can close the page and return to follow the job or read its report.
The report identifies the reference source used for the held-out experiments.
Further model selection requires a fresh benchmark.
[Final evaluation](api.md#4-freeze-and-evaluate-final-data) · [How scores are measured](quality.md)

After a successful **Validation** evaluation, **Use as default** publishes
the workspace model for new analyses. Its publication records that validation
evaluation, including when a final benchmark report is also available.
Accepted analyses retain their original model version.

For a model trained outside the service, open its **Imported** run. Review
its saved settings and any attached offline measurements, then choose
**Default model → Use as default** and confirm the model version. This
activates the registered weights and preserves the evidence supplied at
registration. To obtain fresh training curves and a service benchmark, start
a workspace run. [Register a terminal fit](cli.md#find-a-run-started-in-the-terminal)

## Manage saved runs

Use **Search runs** to find a name, run ID, architecture, model version or
dataset ID across all pages of the selected view. For example, `forest`
matches **Adaptive forest** and `routed-experts` matches **TCN + Segment MoE**.
On a phone, expand **Run history** first.
Choose **All runs** to include the archive. The search
updates as you type. Press Enter to apply it immediately or Escape to clear it.
To compare runs with different names, select the first, change the query,
then select the second and choose **Compare**.

**Archive run** moves a finished run out of the current history and keeps its
weights, charts and evaluations. Use **Archived runs → Restore run** to bring
it back. To free storage, open **Run details and settings → Delete model
weights**. The preview shows anything blocking deletion. You can also archive
the run when confirming. A retired version retains its recorded metrics and
cannot be used to make new predictions.
