// Installed after the trusted scene has loaded, from local adapter code only.
(function poseProbe(makePlateProbe, inspectGrip) {
  const inspectPlate = makePlateProbe();
  const rounded = n => Math.round(n * 1e5) / 1e5;

  return function sample(frame, tick) {
    const {actors, clip, time, camera, V, legRig, read, balance, pads, metres} = window.__lcRig();
    if (actors.length !== 2 || actors[0].color !== 'w' || actors[1].color !== 'b'
        || !actors.every(a => a.hd && a.type === 'r' && a.support.length === 2)
        || Math.abs(time - tick * clip.duration / 10000) > .0006) {
      throw Error('Unexpected HD pose or scene clock');
    }
    const mm = metres * 1000;
    const point = p => p.toArray().map(x => rounded(x * mm));
    camera.updateMatrixWorld(true);
    const project = p => {
      const q = p.clone().project(camera);
      return [rounded((q.x + 1) / 2), rounded((1 - q.y) / 2)];
    };
    for (const a of actors) a.root.updateMatrixWorld(true);

    function foot(actor, support, index) {
      // Measure the boot AFTER IK, not its target. The forefoot and the bevel
      // are different material points. A roll onto the bevel starts a new run.
      const b = legRig(actor).feet[index], pad = pads[actor.color];
      const tip = (pad.tip-pad.front)*Math.sin(support.roll) > pad.raise*Math.cos(support.roll);
      const landmark = (z, y=0) => b.foot.localToWorld(new V(0, y-b.base.y, z));
      const heel = landmark(pad.back);
      const toe = tip ? landmark(pad.tip, pad.raise) : landmark(pad.front);
      return {
        plant: support.plant, load: rounded(support.load), tip,
        heel: point(heel), toe: point(toe), heelXY: project(heel), toeXY: project(toe)
      };
    }

    function pose(actor, index) {
      const g = balance(actor), joint = actor.joints, sides = ['left', 'right'];
      const anchor = n => project(joint[n].getWorldPosition(new V()));
      const skeleton = {};
      for (const s of sides) {
        for (const bone of ['Leg','Shin','Foot','Arm','Fore']) skeleton[s+bone] = anchor(s+bone);
      }
      for (const k of ['torso','head','guard','weapon','shield']) skeleton[k] = anchor(k);
      return {
        feet: actor.support.map((info, n) => foot(actor, info, n)), angles: read(actor),
        margin: g.margin === null ? null : rounded(g.margin * mm),
        centerXY: project(g.center), skeleton,
        grip: inspectGrip(actor, clip, time, index ? -1 : 1, V, mm, project),
        plates: Object.fromEntries(actors.map(owner => [
          owner.color, inspectPlate(actor, owner, V, mm, project)
        ]))
      };
    }
    return {frame, tick, sim:time, w:pose(actors[0],0), b:pose(actors[1],1)};
  };
})
