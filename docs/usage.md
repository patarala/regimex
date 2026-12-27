# Analysis workspace

Sign in with your access token. For a first analysis, choose **Try an example**
under **New analysis**, then **Analyze**. The example is a 256-step ADA/USD
simulation with rising, falling and relatively flat stretches. The intervals
you see depend on the selected model. You can also [download the same
export](../src/regimex/web/mixed-market.json) or
[generate your own](cli.md#generate-and-analyze-an-experiment).

## Move around the workspace

Select **Go to** in the header to find a page, field or section. Outside
text fields, press **Ctrl+K** (**⌘K** on Mac) to open the same menu.
Type part of a name, use the arrow keys to move through matches and press
Enter to jump there. Escape returns focus to where you started.

Administrators can type **New run**, **Search runs**, **Add connection** or
**Search connections** from another page. **New analysis** opens the upload
form. The menu never submits a form.

Choose **Search experiments** to find a name, instrument or model in your
history. Results update as you type. Press Enter to search immediately.
Escape in the search field clears the text and keeps **Status**.
Choose **Clear** to reset both filters.

In **Training**, type `eval` while viewing a completed run to reach
**Model evaluation**. Starting an evaluation takes a separate click.

## Analyze an experiment

1. Open **Analyses → New analysis**, then drop the export or select **Choose JSON files**.
2. Check the run and instrument names. **Default** follows the active model
   until submission. Choose a specific version to pin it. Use **?** beside
   **Model** to check the full version ID, then select **Analyze**.
3. When the job finishes, the preview appears on the result page. **Download
   report** saves an interactive HTML file. **Download JSON** saves intervals,
   probabilities and statistics. Inside the report, **Download report data**
   saves a single JSON file with the experiment, result and report metadata.
   Use the workspace's **Download JSON** for the [command line](cli.md#generate-and-analyze-an-experiment).

Use **Clear input** to remove a file or experiment from the form. Your model
choice, saved experiments and submitted analyses stay intact.

The worker continues if you leave the page. Copy a result link from
**Experiments** or open it in a separate tab. On a phone, **Experiments**
above the upload form takes you to the history. Use **Back** to return to
the result's row or **New analysis** to go straight to the upload form.
**Refresh** updates the history, published model choices and storage usage.

If the connection drops during submission, choose **Retry request**.
After a reload, open **Analyses** in the same tab and account. Once the upload
has been confirmed, the tab can save a pending analysis request. Choose
**Resume analysis** under **New analysis** to resend it. If the service already
accepted it, you get the original analysis and model version. If the upload
itself was interrupted or tab storage was unavailable, check **Experiments**
first. Reopen the saved experiment or select the original export again.
To start a separate analysis with the same settings, choose **Forget request**
and submit again. If processing fails, the result page shows the cause and
what to try next. Open **Details** for the analysis ID.

To analyze several exports with one model, select the files together. The
button shows the file count, for example **Analyze 3 files**. Select it and
keep the batch open while files are waiting to be submitted. With **Default**,
the service pins the version when it accepts the first analysis and uses it
for every remaining file.

* **Resume batch** continues an interrupted submission.
* **Check status** checks an accepted analysis without resubmitting it.
  The batch keeps its place occupied until it can confirm the outcome.
* **Retry failed** starts new analyses for the failed files using their saved snapshots.

If you reload, **Resume analysis** recovers an individual batch request that
was awaiting confirmation. Find confirmed files in **Experiments**. Select
any remaining files again and choose the first analysis's model version to
continue with the same model.

## Read a report

Open an experiment from **Experiments** and choose **Instrument** in its
report. The price chart shows executions and historical quotes. The timeline
below it shows growth, decline and sideways intervals. A long stretch without
executions or with missing prices gets an availability status and no direction.
Select a timeline interval to zoom the charts. The table below lists each
interval's statistics. An interval ends just before its stop step. Open
**Observation values by step** in a saved analysis report to read exact prices,
counts, volumes and class probabilities for the selected instrument. If charts
cannot load, selecting an interval takes you to its first page of observations.

**Return standard deviation %** describes variability in adjacent log price
changes inside an interval. It requires at least two observed changes.
The missing-data plot shows fields with gaps. An empty book side means there
was no resting order on that side. An unknown side means quote history was
unavailable. [Interval definitions](models.md#observations-and-intervals)

Select **Pauses within trends** to highlight stretches where execution prices
changed little within a predicted rise or decline. A slow trend can also
trigger the overlay.

## Run again and compare

Open a result. **Model used** identifies the version that produced it. Choose
**Model for rerun** and **Run again** to analyze the same snapshot with another
version. To compare saved results, expand the experiment in the list, select
two successful analyses and choose **Compare selected**. You can select runs
on different pages or use
**Clear selection** to start again. Select a row of disagreements to zoom both
predictions to the same steps. **Download comparison** saves the comparison
for offline use.

## Delete saved work

**Details → Delete analysis** removes one result. **Manage → Delete experiment**
removes the export and its analyses. The preview lists dependencies and
anything that blocks deletion. Files awaiting cleanup still count toward your
quota. For an interrupted deletion, open **Pending deletions** and select
**Check deletion** or **Retry cleanup**.

## If something fails

| Symptom | Action |
| --- | --- |
| No model is available | Ask an administrator to [train and publish a model](training.md#evaluate-and-publish) or [activate a verified bundle](deployment.md#start-the-service). |
| Export rejected | Check the named field. A version 2.1 export supports one or two instruments, up to 4,096 steps and a 16 MiB file. [Export contract](integration.md#export-contract) |
| Job stays queued | The service accepted the analysis. Keep the job open to see when it starts. If all workers are busy, it will wait for a free slot. An operator can inspect worker availability with [service doctor](deployment.md#health-shutdown-and-maintenance). |
| The service is busy | Status updates resume automatically. When the service specifies a wait, refreshing the same item in this tab also waits until that time. To retry an analysis submission, use its retry action so the service can recognize the original request. |
| Session expired | Sign in again with the token for the same account and reopen the result. |
| Storage full | Review pending deletions or ask the operator to check the [storage quotas](storage.md#owner-and-connection-quotas). |
