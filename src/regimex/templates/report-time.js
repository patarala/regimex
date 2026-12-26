"use strict";

function timeUnitLabel(unit) {
  return unit === "simulation_step" ? "Simulation step" : unit;
}

function timeGridSummary(grid) {
  const {bin_width: width, unit, origin, completed_horizon: stop} = grid;
  const scale = unit === "simulation_step"
    ? (width === 1 ? "Simulation steps" : `Step width: ${width} simulation steps`)
    : `Step width: ${width} ${unit}`;
  return `${scale} · history [${origin}, ${stop})`;
}

function decimalTimeUnits(...values) {
  // ModelTimeGrid uses decimal coordinates. Keep two extra decimal places so
  // half-bin centers and quarter ticks stay integral until the final conversion.
  const parts = values.map(value => {
    const [digits, power = "0"] = String(value).split("e");
    const [whole, fraction = ""] = digits.split(".");
    return {coefficient: BigInt(whole + fraction), exponent: Number(power) - fraction.length};
  });
  const exponent = Math.min(...parts.map(part => part.exponent)) - 2;
  return {
    units: parts.map(part => part.coefficient * 10n ** BigInt(part.exponent - exponent)),
    fromUnits: units => Number(`${units}e${exponent}`),
  };
}

function reportTimeTicks(first, last) {
  const {units: [start, stop], fromUnits} = decimalTimeUnits(first, last);
  const quarter = (stop - start) / 4n;
  return Array.from({length: 5}, (_, index) => fromUnits(start + BigInt(index) * quarter));
}

function reportTimeAxis(grid, lastBinFraction, coordinateLimit = Number.MAX_VALUE) {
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
  const pixels = 4096;
  function fitsAxis(first, last, smallestWidth) {
    // Distinct centers can still land at visibly uneven distances when the plot
    // subtracts large offsets. Allow a pixel of rounding for a bin zoomed to 4K.
    const magnitude = Math.max(Math.abs(first), Math.abs(last));
    return magnitude <= coordinateLimit && Number.isFinite(last - first)
      && Number.isFinite(pixels / smallestWidth)
      && magnitude * Number.EPSILON * pixels <= smallestWidth;
  }
  const boundaries = [];
  const centers = [];
  const {units: [origin, width, end], fromUnits} =
    decimalTimeUnits(grid.origin, grid.bin_width, grid.completed_horizon);
  // A short final bin can still be precise near zero, even on a long history.
  const terminal = fromUnits(origin + BigInt(count - 1) * width);
  const absoluteTime = fitsAxis(grid.origin, grid.completed_horizon, grid.bin_width)
    && fitsAxis(terminal, grid.completed_horizon, grid.completed_horizon - terminal);
  let unit = grid.unit;
  if (absoluteTime) {
    let start = origin;
    for (let step = 0; step < count; step++) {
      const stop = step === count - 1 ? end : start + width;
      boundaries.push(fromUnits(start));
      centers.push(fromUnits((start + stop) / 2n));
      start = stop;
    }
    boundaries.push(grid.completed_horizon);
  } else {
    unit = "Bins from start";
    // Even relative coordinates may round a tiny terminal bin to zero width.
    const lastStart = count - 1;
    const lastCenter = lastStart + lastBinFraction / 2;
    if (!Number.isFinite(pixels / lastBinFraction) ||
        !(lastStart < lastCenter && lastCenter < lastStart + lastBinFraction)) {
      unit = "Bin index";
      lastBinFraction = 1;
    }
    for (let step = 0; step < count; step++) {
      boundaries.push(step);
      centers.push(step + (step === count - 1 ? lastBinFraction : 1) / 2);
    }
    boundaries.push(count - 1 + lastBinFraction);
  }
  return {
    unit,
    relative: !absoluteTime,
    lastBinFraction,
    boundary: (step) => boundaries[step],
    center: (step) => centers[step] ?? NaN,
  };
}
