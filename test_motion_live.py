"""Run with LAZYCUT_RUNTIME=runtime python -m unittest -v test_motion_live.

These tests change real scene transforms in an isolated browser. No reference
video, synthetic skeleton or edits to the captured measurements are involved.
"""
from contextlib import ExitStack
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import lazycut_rooks as rooks


# Seek normally, modify a single rendered node after IK, and restore it before
# the next seek. The same sampler used during export sees both clean and bad poses.
SAMPLE = """([ticks, fault]) => ticks.map((tick, n) => {
  const seek = document.querySelector('#seek');
  seek.value = tick;
  seek.dispatchEvent(new Event('input'));
  const {actors: [white, black], V, metres} = window.__lcRig();
  if (!fault || n < 2) return window.__lcPose(n, tick);
  const node = fault === 'slip' ? white.joints.rightFoot :
               fault === 'grip' ? white.joints.hammer.getObjectByName('hammer-forged') :
               (fault === 'own' ? white : black).joints.shield.getObjectByName('shield-forged');
  const original = node.position.clone();
  try {
    if (fault === 'slip') {
      const p = node.getWorldPosition(new V());
      p.x += (n-1) * .03 / metres;  // 30 mm per sample, no change to foot height
      node.position.copy(node.parent.worldToLocal(p));
    } else if (fault === 'grip') {
      node.position.x += .085 / metres;  // move the handle but not the palm
    } else {
      // Centre the plate on a real skinned chest vertex of the white rook.
      white.root.updateMatrixWorld(true);
      const id = white.hd.geometry.attributes.skinIndex;
      let v = 0;
      while (v < id.count && id.getX(v) !== 2) v++;
      if (v === id.count) throw Error('Missing chest vertices');
      const p = white.hd.localToWorld(white.hd.getVertexPosition(v, new V()));
      const mid = new V(-.014, -.01, .1035).multiplyScalar(white.scale);
      node.position.copy(node.parent.worldToLocal(p)).sub(mid);
    }
    return window.__lcPose(n, tick);
  } finally {
    node.position.copy(original);
    node.updateMatrixWorld(true);
  }
})"""


@unittest.skipUnless(os.environ.get("LAZYCUT_RUNTIME"), "set LAZYCUT_RUNTIME to the pinned runtime")
class LiveMotion(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from playwright.sync_api import sync_playwright
        stack = ExitStack()
        cls.addClassCleanup(stack.close)
        runtime = Path(os.environ["LAZYCUT_RUNTIME"]).resolve(strict=True)
        work = Path(stack.enter_context(TemporaryDirectory()))
        cls.ticks = rooks.prepare(runtime, work, 1920, 4, pose_only=True)
        pw = stack.enter_context(sync_playwright())
        # SwiftShader is part of the required runtime. No optional ICD needed.
        env = rooks.environment(runtime, work, "swiftshader", 4)
        browser = rooks.launch_browser(pw, work, env)
        stack.callback(browser.close)
        cls.errors = []
        cls.page, _, _ = rooks.open_scene(browser, work, "swiftshader", 1920, 1080, cls.errors)
        rooks.install_sampler(cls.page)

    def sample(self, fault=None, start=0, count=8):
        from lazycut_motion import analyze
        poses = self.page.evaluate(SAMPLE, [self.ticks[start:start + count], fault])
        self.assertFalse(self.errors)
        result = analyze(poses, 30)
        hits = {(e["code"], e["actor"], e["side"]) for e in result["events"]}
        return poses, hits

    def test_clean_opening_and_scripted_release(self):
        _, hits = self.sample()
        self.assertFalse({h for h in hits if h[0] in ("slip", "grip", "shield")})
        poses, hits = self.sample(start=63)
        self.assertTrue(poses[2]["b"]["grip"]["expected"])
        self.assertFalse(poses[3]["b"]["grip"]["expected"])
        self.assertGreater(poses[-1]["b"]["grip"]["gap"], 100)
        self.assertNotIn(("grip", "b", "right"), hits)

    def test_full_pinned_battle(self):
        from lazycut_motion import analyze
        poses = rooks.read_poses(self.page, self.ticks)
        self.assertFalse(self.errors)
        r = analyze(poses, 30, self.ticks)
        self.assertEqual(len(poses), 277)
        self.assertEqual(r['releases'], [dict(frame=66, actor='b', side='right')])
        s = r['summary']
        self.assertEqual((s['slips'], s['contact_errors'], s['grip_errors']), (0, 0, 0))
        self.assertEqual((s['comparisons'], s['hammer_checks'], s['guard_checks']), (1466, 343, 554))
        self.assertEqual((s['shield_frames'], s['angle_events']), (40, 8))
        self.assertEqual([(e['first'], e['last']) for e in r['events'] if e['code']=='shield'],
                         [(89, 89), (91, 103), (143, 145), (149, 151), (179, 182),
                          (198, 210), (251, 253)])

    def test_planted_boot(self):
        poses, hits = self.sample("slip")
        feet = [p["w"]["feet"][1] for p in poses]
        self.assertTrue(all(f["plant"] for f in feet))
        self.assertAlmostEqual(feet[-1]["heel"][0] - feet[0]["heel"][0], 180, delta=.1)
        self.assertIn(("slip", "w", "right"), hits)

    def test_handle_separation(self):
        poses, hits = self.sample("grip")
        self.assertTrue(poses[-1]["w"]["grip"]["attached"])
        self.assertGreater(poses[-1]["w"]["grip"]["gap"], 50)
        self.assertIn(("grip", "w", "right"), hits)

    def test_shield_ownership(self):
        for fault, owner in [("own", "w"), ("opponent", "b")]:
            with self.subTest(fault=fault):
                poses, hits = self.sample(fault)
                plate = poses[-1]["w"]["plates"][owner]
                self.assertEqual(plate["zone"], "torso")
                self.assertGreater(plate["deep"], 0)
                self.assertEqual({h for h in hits if h[0] == "shield"}, {("shield", "w", owner)})

    def test_unmodified_combat_contacts(self):
        for start, owner in [(95, "b"), (141, "w")]:
            with self.subTest(start=start):
                poses, hits = self.sample(start=start)
                self.assertGreater(poses[3]["w"]["plates"][owner]["deep"], 1000)
                self.assertIn(("shield", "w", owner), hits)


@unittest.skipUnless(os.environ.get("LAZYCUT_RUNTIME"), "set LAZYCUT_RUNTIME to the pinned runtime")
class EditorSeek(unittest.TestCase):
    def test_decoded_pts(self):
        """Check the image Chromium actually decoded, not just currentTime."""
        import subprocess
        from playwright.sync_api import sync_playwright
        runtime = Path(os.environ["LAZYCUT_RUNTIME"]).resolve(strict=True)
        with TemporaryDirectory() as tmp, sync_playwright() as pw:
            clip = Path(tmp)/'pts.mp4'
            subprocess.run(['ffmpeg', '-v', 'error', '-f', 'lavfi', '-i', 'testsrc2=s=160x90:r=30',
                            '-frames:v', '277', '-c:v', 'libx264', '-threads', '2', str(clip)],
                           check=True, timeout=30)
            browser = pw.chromium.launch(executable_path=str(runtime/'browser/chromium'))
            try:
                page = browser.new_page(offline=True)
                page.goto(Path(__file__).with_name('LazyCut.html').resolve().as_uri())
                page.set_input_files('#media', str(clip))
                page.wait_for_function('v.readyState>=1 && !v.seeking')
                numbers = [1, 35, 65, 66, 68, 89, 90, 98, 144, 150, 181, 206, 254, 276]
                actual = page.evaluate("""async frames => {
                  const out=[];
                  for(const n of frames){
                    const done=new Promise((resolve,reject)=>{
                      const timer=setTimeout(()=>reject(Error('Seek timeout')),5000);
                      v.addEventListener('seeked',()=>{clearTimeout(timer);resolve()},{once:true});
                    });
                    seek(n);
                    await done;
                    const image=new VideoFrame(v);
                    out.push(Math.round(image.timestamp*30/1e6));
                    image.close();
                  }
                  return out;
                }""", numbers)
                self.assertEqual(actual, numbers)
            finally:
                browser.close()
