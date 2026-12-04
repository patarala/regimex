const MAX_BYTES = 16 * 1024 * 1024;

export async function readExportInput(file) {
  if (file.size > MAX_BYTES)
    throw new Error("The export exceeds 16 MiB. Choose an export within the supported limit.");
  if (!file.size) throw new Error("The selected file is empty.");
  const bytes = await file.arrayBuffer();
  let text;
  try {
    text = new TextDecoder("utf-8", {fatal: true}).decode(bytes);
  } catch {
    throw new Error("Save the export as UTF-8 and choose it again.");
  }
  return describeExport(text);
}

export function describeExport(text) {
  let data;
  try {
    data = JSON.parse(text);
  } catch {
    throw new Error("Choose a valid JSON export.");
  }
  if (data?.schema_version !== "2.1")
    throw new Error("This file is not a supported experiment export.");
  if (data.instruments != null && !Array.isArray(data.instruments))
    throw new Error("The instruments field must be a list of instruments.");
  return {text, digest: data.content_sha256, source: data.source, steps: data.time_grid?.step_count,
    instruments: data.instruments?.map(item => item?.instrument_id)};
}

// Keep the original text for upload. Re-encoding JSON in the browser can change digest-bound numbers.
export function checkExportReceipt(input, receipt, grid = false) {
  if ((input.digest != null && receipt?.content_sha256 !== input.digest) ||
      (input.source && (receipt?.source_id !== input.source.source_id || receipt?.run_id !== input.source.run_id ||
        receipt?.source_snapshot_id !== input.source.snapshot_id)))
    throw new Error("The service confirmed a different experiment. Retry before continuing.");
  if (grid && ((input.steps != null && receipt.step_count !== input.steps) || (input.instruments &&
      (!Array.isArray(receipt.instrument_ids) || receipt.instrument_ids.length !== input.instruments.length ||
       input.instruments.some((id, i) => receipt.instrument_ids[i] !== id)))))
    throw new Error("The confirmed grid differs from the selected export. Retry before continuing.");
}
