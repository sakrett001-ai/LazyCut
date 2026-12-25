(function inspectGrip(actor, clip, time, side, V, mm, project) {
  // Dimensions from the 0.14 forged hammer, guard rod and three finger segments.
  // The game builds the mesh dimensions at .001 * actor.scale per design unit.
  const unit = .001 * actor.scale, toMM = mm * unit;
  const {weapon, hammer, guard, shield} = actor.joints;
  const released = clip.weapons.loss?.side === side &&
    Number.isFinite(clip.weapons.release) && time >= clip.weapons.release - 1e-9;
  const radii = [7.1, 5.76, 5.88, 5.70, 5.05]; // thumb to little finger
  const clamp = (v, lo, hi) => Math.max(lo, Math.min(v, hi));
  const vec = (x=0, y=0, z=0) => actor.root.position.clone().set(x,y,z);

  function measure(kind, palm, shaft, lo, hi, radius, pommel, expected, attached) {
    if (!palm || !shaft || actor.digits[kind]?.length !== 5)
      throw Error('Missing grip geometry: ' + kind);
    const world = palm.getWorldPosition(vec());
    const center = shaft.worldToLocal(world.clone()).divideScalar(unit);
    const axisY = clamp(center.y, lo - pommel, hi);
    const nearest = shaft.localToWorld(vec(0, axisY * unit, 0));
    const distance = p => Math.hypot(p.x, p.y - clamp(p.y, lo, hi), p.z);

    // Exact closest distance of the two finite centerline segments. A minimum
    // lies at an endpoint or at the unconstrained closest pair inside both.
    function segmentDistance(node) {
      const joint = z => shaft.worldToLocal(node.localToWorld(vec(0,0,z * unit))).divideScalar(unit);
      const a = joint(0), d = joint(node.userData.length).sub(a);
      const sample = t => distance(a.clone().addScaledVector(d, clamp(t, 0, 1)));
      const cap = y => sample((y*d.y - a.dot(d)) / (d.lengthSq() || 1));
      const middle = -(a.x*d.x + a.z*d.z) / (d.x*d.x + d.z*d.z || 1);
      return Math.min(sample(0), sample(1), sample(middle), cap(lo), cap(hi));
    }
    const digits = actor.digits[kind].map((segments, n) =>
      toMM * (Math.min(...segments.map(segmentDistance)) - radius - radii[n]));
    const axis = mm * world.distanceTo(nearest);
    const gap = toMM * Math.max(0, distance(center) - radius);
    const slip = -toMM * center.y;
    // Keep off-screen coordinates unclamped. The viewer decides whether to draw.
    const xy = project(world.clone()), shaftXY = project(nearest.clone());
    if (![axis, gap, slip, ...digits, ...xy, ...shaftXY].every(Number.isFinite))
      throw Error('Nonfinite grip geometry: ' + kind);
    return {expected, attached, axis, gap, slip, digits, xy, shaftXY};
  }

  // The hammer has a rounded lower end. Axial sliding does not itself imply
  // an open grip. The independent choreography clock determines release.
  const right = measure('weapon', weapon.getObjectByName('weapon-mesh'),
    hammer.getObjectByName('hammer-forged'), -107, 260, 15, 15,
    !released, hammer.parent === weapon);
  // The left glove and grip rod share a mesh. The shield can still rotate and
  // slide on its straps. Use the finger gaps, not that panel offset, for grip.
  right.guard = measure('guard', guard, guard.getObjectByName('guard-mesh'),
    -89, 89, 13, 0, true, shield.parent === guard);
  return right;
})
