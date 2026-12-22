export function architectureName(id, compact = false) {
  switch (id) {
    case "tcn": return compact ? "TCN" : "Temporal convolutional network (TCN)";
    case "segment-moe": return "Segment MoE";
    case "routed-experts": return compact ? "TCN + Segment MoE" : "Routed TCN + Segment MoE";
    case "adaptive": return compact ? "Adaptive forest" : "Adaptive direction forest";
    case "baseline": return compact ? "Baseline" : "Logistic baseline";
    default: return id;
  }
}

export function availableArchitectures(descriptors) {
  return new Map(descriptors.filter(item => item.executable !== false)
    .map(item => [item.architecture_id, item]));
}
