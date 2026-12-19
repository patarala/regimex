"use strict";

(() => {
  const payload = JSON.parse(document.getElementById("comparison-data").textContent);
  const evaluations = payload.evaluations;
  const first = evaluations[0];
  function number(value) {
    if (value === null) return "—";
    if (value !== 0 && Math.abs(value) < 0.0005) return value.toPrecision(2);
    if (Math.abs(value) < 1 && Math.abs(value) >= 0.9995) return String(value);
    return value.toFixed(3);
  }
  function percent(value) {
    if (value === null) return "—";
    const rounded = (100 * value).toFixed(1);
    if (value > 0 && rounded === "0.0") return "<0.1%";
    if (value < 1 && rounded === "100.0") return ">99.9%";
    return `${rounded}%`;
  }
  const table = (id, headings, rows) => {
    const element = document.createElement("table");
    const region = document.getElementById(id);
    const headingId = region.closest("section").getAttribute("aria-labelledby");
    element.setAttribute("aria-labelledby", headingId);
    region.setAttribute("role", "region");
    region.setAttribute("aria-labelledby", headingId);
    region.tabIndex = 0;
    const head = element.createTHead().insertRow();
    headings.forEach(text => {
      const cell = document.createElement("th");
      cell.scope = "col";
      cell.textContent = text;
      head.append(cell);
    });
    const body = element.createTBody();
    rows.forEach(values => {
      const row = body.insertRow();
      values.forEach((value, column) => {
        const cell = document.createElement(column ? "td" : "th");
        if (!column) cell.scope = "row";
        row.append(cell);
        if (value instanceof Node) cell.append(value);
        else cell.textContent = String(value);
      });
    });
    region.replaceChildren(element);
  };
  const score = (value, interval) => {
    const element = document.createElement("span");
    element.textContent = number(value);
    if (Number.isFinite(value)) element.title = String(value);
    if (value !== null && interval && first.experiment_count > 1) {
      const range = document.createElement("span");
      range.className = "range";
      const bounds = interval.map(number);
      range.textContent = `[${(interval[0] !== interval[1] && bounds[0] === bounds[1] ? interval : bounds).join(", ")}]`;
      element.append(range);
    }
    return element;
  };
  document.getElementById("population").textContent = `${first.experiment_count} experiment${first.experiment_count === 1 ? "" : "s"} · ${first.instrument_sequence_count} instrument series · ${first.scope === "fixed_model_validation" ? "validation" : "final benchmark"}`;
  document.getElementById("reference-note").textContent = first.reference_kind === "automatic"
    ? `Agreement with automatic labels (${first.reference_policy}). These scores do not measure independent human accuracy.`
    : `Agreement with attributed human references (${first.reference_policy}).`;
  const intervalNote = first.experiment_count === 1
    ? "Sampling intervals require at least two independent experiments."
    : "Brackets show 95% whole-experiment intervals.";
  const boundaryIntervalNote = first.experiment_count === 1 ? ""
    : first.evaluation_version === "2.3"
      ? " The saved version 2.3 intervals count boundary-free draws as zero F1."
      : " A boundary interval requires a defined F1 in every bootstrap draw.";
  document.getElementById("metric-note").textContent = `Higher F1 is better. Interval IoU ≥ 0.50; boundary tolerance ${first.boundary_metrics.tolerance_steps} steps. Typed boundaries also require both directions to agree. ${intervalNote}${boundaryIntervalNote} Lag is prediction − reference among aligned typed transitions, without a distance cutoff; positive means later. Distant pairs can represent different events.`;
  const showSources = evaluations.some(item => item.mixed_interval_scores);
  const sourceHeadings = showSources ? ["Equal-source F1 ↑", "Exchange F1 ↑", "Controlled drift F1 ↑"] : [];
  const showAgreement = evaluations.some(item => item.interval_agreement);
  const strictThreshold = evaluations.find(item => item.strict_segment_metrics)?.strict_segment_metrics.iou_threshold;
  const strictHeading = strictThreshold == null ? [] : [`Interval macro-F1 · IoU ≥ ${strictThreshold} ↑`];
  const agreementHeading = showAgreement ? ["Interval agreement ↑"] : [];
  table("overview", ["Model", ...sourceHeadings, showSources ? "Pooled interval macro-F1 ↑" : "Interval macro-F1 ↑", ...strictHeading, ...agreementHeading, "Step macro-F1 ↑", "Boundary timing F1 ↑", "Typed boundary F1 ↑", "Median typed lag, steps"], evaluations.map(item => [
    item.model_version_id,
    ...(showSources ? [score(item.mixed_interval_scores?.equal_source_macro_f1 ?? null,
      item.confidence_intervals.equal_source_macro_f1_percentile_interval),
      number(item.mixed_interval_scores?.simulator?.interval_macro_f1 ?? null),
      number(item.mixed_interval_scores?.known_direction?.interval_macro_f1 ?? null)] : []),
    score(item.segment_macro_f1, item.confidence_intervals.segment_macro_f1_percentile_interval),
    ...(strictHeading.length ? [number(item.strict_segment_metrics?.macro_f1 ?? null)] : []),
    ...(showAgreement ? [number(item.interval_agreement?.defined ? item.interval_agreement.macro : null)] : []),
    score(item.coverage.reference_classified_step_count ? item.point_macro_f1 : null, item.confidence_intervals.point_macro_f1_percentile_interval),
    score(item.boundary_metrics.defined ? item.boundary_metrics.f1 : null, item.confidence_intervals.boundary_f1_percentile_interval),
    score(item.typed_boundary_metrics.defined ? item.typed_boundary_metrics.f1 : null, item.confidence_intervals.typed_boundary_f1_percentile_interval),
    number(item.typed_boundary_metrics.alignment.signed_lag_steps.median_steps)
  ]));
  const selectionNote = first.scope === "fixed_model_validation"
    ? "Reused selection data limits conclusions about unseen experiments."
    : "Models were fixed before opening this final benchmark; these data were not used for selection.";
  const pairedIntervalNote = first.experiment_count === 1 ? intervalNote
    : `95% paired intervals use the same ${first.confidence_intervals.repetitions} experiment draws for both models and require two defined scores in every draw.`;
  const measure = document.getElementById("paired-metric");
  const hasEqualSourcePair = payload.paired_comparisons.some(item => item.equal_source_difference);
  if (hasEqualSourcePair) {
    const option = document.createElement("option");
    option.value = "equal_source_macro_f1";
    option.textContent = "Equal-source interval macro-F1";
    measure.options[0].textContent = "Pooled interval macro-F1";
    measure.prepend(option);
    measure.value = option.value;
  }
  const paired = () => {
    const metric = measure.value;
    const note = document.getElementById("paired-note");
    if (metric === "equal_source_macro_f1") {
      table("paired", ["Model", "Equal-source F1 difference vs " + first.model_version_id], payload.paired_comparisons.map(item => [
        item.candidate_model_version_id,
        score(item.equal_source_difference?.delta ?? null, item.equal_source_difference?.percentile_interval),
      ]));
      note.textContent = `Each source contributes half the difference. Paired intervals resample experiments within each source. ${selectionNote}`;
      return;
    }
    note.textContent = `Candidate − ${first.model_version_id}. ${pairedIntervalNote} Counts compare individual experiment scores; overall Δ pools counts. ${selectionNote} Intervals condition on the saved models and do not include training-seed variation.`;
    const headings = ["Model", `Δ vs ${first.model_version_id}`, "Experiments ↑", "Tied", "Experiments ↓"];
    const hasUndefined = payload.paired_comparisons.some(item => item.metrics[metric].undefined_experiments > 0);
    if (hasUndefined) headings.push("Undefined");
    table("paired", headings, payload.paired_comparisons.map(item => {
      const values = item.metrics[metric];
      const row = [item.candidate_model_version_id, score(values.delta, values.percentile_interval), values.improved_experiments, values.tied_experiments, values.worse_experiments];
      if (hasUndefined) row.push(values.undefined_experiments);
      return row;
    }));
  };
  measure.addEventListener("change", paired);
  paired();
  const directions = () => {
    const metric = document.getElementById("metric-kind").value;
    table("directions", ["Model / direction", "Precision", "Recall", "F1", "Reference count", "Predicted count", "Matched"], evaluations.flatMap(item => first.segment_metrics.class_names.map(direction => {
      const values = item[metric].per_class[direction];
      return [`${item.model_version_id} / ${direction}`, number(values.predicted ? values.precision : null), number(values.support ? values.recall : null), number(values.f1), values.support, values.predicted, values.matched];
    })));
  };
  document.getElementById("metric-kind").addEventListener("change", directions);
  directions();
  const lengthRow = (label, values, ratio, coverage) => [label, values.interval_count, values.minimum_steps ?? "—", number(values.median_steps), values.maximum_steps ?? "—", number(ratio), percent(coverage)];
  table("durations", ["Model", "Intervals", "Min steps", "Median steps", "Max steps", "Count / reference", "Eligible coverage"], [
    lengthRow("Reference", first.fragmentation.reference, first.fragmentation.reference.interval_count ? 1 : null, first.coverage.reference_classified_step_count ? 1 : null),
    ...evaluations.map(item => lengthRow(item.model_version_id, item.fragmentation.predicted, item.fragmentation.predicted_to_reference_interval_ratio, item.coverage.eligible_prediction_coverage))
  ]);
  const selector = document.getElementById("experiment");
  const experiments = [...first.experiment_statistics].sort((a, b) => a.experiment_id.localeCompare(b.experiment_id));
  experiments.forEach(item => {
    const option = document.createElement("option");
    option.value = item.experiment_id;
    option.textContent = item.experiment_id;
    selector.append(option);
  });
  const byExperiment = evaluations.map(item => new Map(item.experiment_statistics.map(entry => [entry.experiment_id, entry])));
  const experiment = () => table("experiment-metrics", ["Model", "Interval macro-F1", "Step macro-F1", "Boundary timing F1", "Typed boundary F1"], evaluations.map((item, index) => {
    const entry = byExperiment[index].get(selector.value);
    const hasBoundaries = entry.boundary_counts.some(value => value > 0);
    const hasTyped = entry.typed_boundary_counts.some(value => value > 0);
    const hasLabeledSteps = entry.point_counts.some(([matched, , missed]) => matched + missed > 0);
    return [item.model_version_id, number(entry.segment_macro_f1), number(hasLabeledSteps ? entry.point_macro_f1 : null), hasBoundaries ? number(entry.boundary_f1) : "—", hasTyped ? number(entry.typed_boundary_f1) : "—"];
  }));
  selector.addEventListener("change", experiment);
  experiment();
  const provenance = document.getElementById("provenance");
  const entries = [
    ["Report", payload.version], ["Dataset SHA-256", first.dataset_sha256],
    ["References SHA-256", first.reference_sha256], ["Analysis profile SHA-256", first.analysis_profile_sha256],
    ["Decoder", first.decoder_version], ["Bootstrap seed", first.confidence_intervals.seed],
    ...evaluations.flatMap((item, index) => [
      [item.model_version_id, `Bundle ${item.bundle_sha256}`],
      ["Evaluation SHA-256", payload.evaluation_sha256[index]],
      ["Training reference", `${item.training_reference_kind} / ${item.training_reference_policy} / ${item.training_reference_sha256}`],
      ["Selection references SHA-256", item.validation_selection_reference_sha256],
      ["Inference runtime", JSON.stringify(item.inference_runtime)]
    ]),
    ["Experiments", "Every evaluated experiment is included, in sorted identity order."]
  ];
  const list = document.createElement("dl");
  entries.forEach(([name, value]) => {
    const term = document.createElement("dt");
    const description = document.createElement("dd");
    term.textContent = name;
    description.textContent = value;
    list.append(term, description);
  });
  provenance.append(list);
})();
