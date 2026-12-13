export function createBreathFollow() {
  let lead = 0, leadV = 0, trail = 0, trailV = 0;
  return {
    step(h, drive) {
      leadV += (64 * (drive - lead) - 12 * leadV) * h;
      lead += leadV * h;
      trailV += (25 * (lead - trail) - 7 * trailV) * h;
      trail += trailV * h;
    },
    sample(t) { return lead + (trail - lead) * t; },
    reset() { lead = leadV = trail = trailV = 0; },
  };
}
