(function makePlateProbe() {
  // Pinned LC07 rigs. Test vertices of the deformed suit against the curved
  // structural plate, excluding its fittings, arms, grip and boots. An overlap
  // confined to the interior of a triangle may not include a tested vertex.
  const suits = new WeakMap(), plates = new WeakMap();

  function select(mesh) {
    if (suits.has(mesh)) return suits.get(mesh);
    const a = mesh.geometry.attributes;
    const ids = a.skinIndex.array, weights = a.skinWeight.array;
    const vertices = [], zones = [];
    for (let v = 0; v < a.position.count; v++) {
      const k = v * 4;
      let major = k;
      for (let j = k + 1; j < k + 4; j++) {
        if (weights[j] > weights[major]) major = j;
      }
      const bone = ids[major];
      if (bone > 4 && bone !== 10 && bone !== 11 && bone !== 18 && bone !== 19) continue;
      vertices.push(v);
      zones.push(bone === 4 ? 'head' : bone <= 3 ? 'torso' : 'leg');
    }
    if (!vertices.length) throw Error('Missing HD collision vertices');
    const data = {
      indices: Uint32Array.from(vertices), zones,
      world: new Float64Array(vertices.length * 3),
      transforms: new Float64Array(mesh.skeleton.bones.length * 16).fill(NaN),
    };
    suits.set(mesh, data);
    return data;
  }

  function skin(mesh) {
    const data = select(mesh);
    const {world, indices, transforms} = data, {bones, boneInverses} = mesh.skeleton;
    // Same transform as SkinnedMesh.getVertexPosition(), followed by matrixWorld.
    // Cache the result only while all bone-to-world transforms are identical.
    const base = mesh.matrixWorld.clone().multiply(mesh.bindMatrixInverse);
    const matrix = base.clone();
    let changed = false;
    for (let j = 0; j < bones.length; j++) {
      const e = matrix.copy(base).multiply(bones[j].matrixWorld)
                      .multiply(boneInverses[j]).multiply(mesh.bindMatrix).elements;
      for (let i = 0; i < 16; i++) {
        if (transforms[16 * j + i] !== e[i]) changed = true;
        transforms[16 * j + i] = e[i];
      }
    }
    if (!changed) return data;
    const attrs = mesh.geometry.attributes, p = attrs.position.array;
    const ids = attrs.skinIndex.array, weights = attrs.skinWeight.array, m = transforms;
    for (let j = 0; j < indices.length; j++) {
      const v = indices[j], k = v * 3, x = p[k], y = p[k+1], z = p[k+2];
      let X = 0, Y = 0, Z = 0;
      for (let t = v * 4; t < v * 4 + 4; t++) {
        if (!weights[t]) continue;
        const b = ids[t] * 16, w = weights[t] / 255;  // LC07 normalized Uint8
        X += w * (m[b]   * x + m[b+4] * y + m[b+8]  * z + m[b+12]);
        Y += w * (m[b+1] * x + m[b+5] * y + m[b+9]  * z + m[b+13]);
        Z += w * (m[b+2] * x + m[b+6] * y + m[b+10] * z + m[b+14]);
      }
      world[j*3] = X; world[j*3+1] = Y; world[j*3+2] = Z;
    }
    return data;
  }

  function panels(mesh) {
    const geometry = mesh.geometry;
    if (plates.has(geometry)) return plates.get(geometry);
    const p = geometry.attributes.position;
    // Each of the eight forged planks starts with 28 face vertices, 4 back
    // corners and 90 wood-grain vertices. Read the actual, scaled corner data.
    const parts = [];
    for (let j = 0; j < 8; j++) {
      const k = j * 122, left = p.getX(k+28), right = p.getX(k+31);
      const lo = p.getY(k+28), hi = p.getY(k+29);
      const back = p.getZ(k+28), front = p.getZ(k+1);
      if (!(right > left && hi > lo && front > back && p.getX(k+1) === left
            && p.getX(k+14) === right && (!j || parts[j-1].right === left))) {
        throw Error('Unexpected shield mesh layout');
      }
      const dx = right - left;
      const dy0 = (p.getY(k+31) - lo) / dx, dy1 = (p.getY(k+30) - hi) / dx;
      const dz0 = (p.getZ(k+31) - back) / dx, dz1 = (p.getZ(k+14) - front) / dx;
      parts.push({left, right, lo, hi, back, front, dy0, dy1, dz0, dz1,
        sy0: Math.hypot(1,dy0), sy1: Math.hypot(1,dy1),
        sz0: Math.hypot(1,dz0), sz1: Math.hypot(1,dz1)});
    }
    plates.set(geometry, parts);
    return parts;
  }

  return function inspect(body, owner, V, mm, project) {
    // The caller updates both rigs' matrixWorld after the pose has settled.
    const mesh = owner.joints.shield.getObjectByName('shield-forged');
    if (!body.hd || !mesh || !mesh.visible) throw Error('Expected HD suit and forged shield');
    const {world, indices, zones} = skin(body.hd);
    const parts = panels(mesh), first = parts[0].left, last = parts[7].right;
    const a = mesh.matrixWorld.clone().invert().elements;
    const unit = mm / Math.hypot(a[0], a[1], a[2]);  // rigid plate, uniform scale
    let inside = 0, deep = 0, depth = 0, best = -1;
    for (let k = 0; k < world.length; k += 3) {
      const X = world[k], Y = world[k+1], Z = world[k+2];
      const x = a[0]*X + a[4]*Y + a[8]*Z + a[12];
      if (x <= first || x >= last) continue;
      const z = a[2]*X + a[6]*Y + a[10]*Z + a[14];
      let j = Math.min(7, Math.floor(8 * (x-first) / (last-first)));
      // Correct tiny discrepancies at float32 seams. Internal seams aren't edges.
      if (x < parts[j].left) j--;
      else if (x > parts[j].right) j++;
      const p = parts[j], t = x - p.left;
      const rear = z - p.back - t*p.dz0, face = p.front + t*p.dz1 - z;
      if (rear <= 0 || face <= 0) continue;
      const y = a[1]*X + a[5]*Y + a[9]*Z + a[13];
      const lower = y - p.lo - t*p.dy0, upper = p.hi + t*p.dy1 - y;
      if (lower <= 0 || upper <= 0) continue;
      inside++;
      // Local inset from the panel's exterior, not whole-body displacement.
      const d = unit * Math.min(x-first, last-x, lower/p.sy0, upper/p.sy1,
                                rear/p.sz0, face/p.sz1);
      if (d >= 2) deep++;
      if (d > depth) { depth = d; best = k; }
    }
    return {tested: indices.length, inside, deep, depth,
            zone: best < 0 ? null : zones[best/3],
            xy: best < 0 ? null : project(new V().fromArray(world,best))};
  };
})
