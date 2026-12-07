"use strict";

function reportTimeAxis(grid, lastBinFraction) {
  const count = grid.step_count;
  // On the native unit grid every edge and half-step is exactly representable.
  if (grid.origin === 0 && grid.bin_width === 1 && grid.completed_horizon === count
      && Number.isSafeInteger(count) && count > 0 && count <= 2 ** 52) {
    return {
      unit: grid.unit, relative: false, lastBinFraction,
      boundary: step => Number.isInteger(step) && step >= 0 && step <= count ? step + 0 : undefined,
      center: step => Number.isInteger(step) && step >= 0 && step < count ? step + 0.5 : NaN,
    };
  }
  function midpoint(left, right) {
    const sum = left + right;
    return Number.isFinite(sum) ? sum / 2 : left / 2 + right / 2;
  }
  const boundaries = Array.from({length: grid.step_count + 1}, (_, step) =>
    step === grid.step_count ? grid.completed_horizon : grid.origin + step * grid.bin_width);
  // Adjacent bins at large absolute times may round to the same coordinate.
  const absoluteTime = Number.isFinite(grid.completed_horizon - grid.origin)
    && boundaries.every((edge, step) => {
      if (step === 0) return true;
      const previous = boundaries[step - 1];
      const center = midpoint(previous, edge);
      return previous < center && center < edge;
    });
  let unit = grid.unit;
  if (!absoluteTime) {
    for (let step = 0; step < grid.step_count; step++) boundaries[step] = step;
    const lastStart = grid.step_count - 1;
    const lastStop = lastStart + lastBinFraction;
    const lastCenter = midpoint(lastStart, lastStop);
    // Even relative coordinates may round a tiny terminal bin to zero width.
    if (lastStart < lastCenter && lastCenter < lastStop) {
      boundaries[grid.step_count] = lastStop;
      unit = "Bins from start";
    } else {
      boundaries[grid.step_count] = grid.step_count;
      unit = "Bin index";
      lastBinFraction = 1;
    }
  }
  return {
    unit,
    relative: !absoluteTime,
    lastBinFraction,
    boundary: (step) => boundaries[step],
    center: (step) => midpoint(boundaries[step], boundaries[step + 1]),
  };
}
