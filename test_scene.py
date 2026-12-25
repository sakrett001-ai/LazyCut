import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import lazycut
import lazycut_rooks as rooks
import lazycut_scene as scene

try:
    from PIL import Image
    import numpy
    import playwright.sync_api
except ImportError:
    HAS_EXTRAS = False
else:
    HAS_EXTRAS = True

CONFIG = dict(version=1, scene='rooks-0.14', width=1920, height=1080, fps=30)


class Validation(unittest.TestCase):
    def test_validation(self):
        self.assertEqual(scene.read_scene(CONFIG)['frames'], 277)
        for patch_data in (dict(scene='other'), dict(jobs=True), dict(jobs=0),
                           dict(jobs=5), dict(fps=30.), dict(width=1280),
                           dict(driver='default'), dict(runtime='bad'), dict(clips=[])):
            with self.assertRaises(ValueError):
                scene.read_scene(dict(CONFIG, **patch_data))

    def test_partition(self):
        for workers in (1, 2, 3, 4):
            seqs = scene.partition(277, workers)
            self.assertEqual(sorted(sum(seqs, [])), list(range(277)))
            self.assertLessEqual(max(map(len, seqs))-min(map(len, seqs)), 1)

    def test_unexpected_driver_and_samples(self):
        info = dict(size=[1920,1080], samples=4, renderer='ANGLE Vulkan llvmpipe')
        rooks.check_renderer(info, 'lavapipe', 1920,1080)
        with self.assertRaises(ValueError):
            rooks.check_renderer(info, 'vrooom', 1920,1080)
        with self.assertRaises(ValueError):
            rooks.check_renderer(dict(info, samples=0), 'lavapipe', 1920,1080)
        with self.assertRaises(ValueError):
            rooks.check_renderer(info, 'lavapipe', 1280,720)

    def test_scene_clock_and_integrity(self):
        data = rooks.verified(Path(__file__).parent/'assets/rooks-ticks.json', rooks.TICKS_SHA)
        ticks = json.loads(data)
        self.assertEqual(len(ticks), 277)
        self.assertEqual(sorted(set(ticks)), ticks)
        with self.assertRaises(ValueError):
            rooks.verified(Path(__file__), rooks.SOURCE_SHA)


@unittest.skipUnless(HAS_EXTRAS, "install requirements-scene.txt")
class Export(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.project = self.root / 'scene.json'
        self.project.write_text(json.dumps(CONFIG))
        self.movie = self.root / 'out.mp4'
        self.report = self.root / 'out.mp4.json'

    def test_preflight_skips_faster_broken_driver(self):
        records = [dict(driver=d, ms_per_frame=t, ok=True) for d,t in
                   [('wrong',10), ('first',40), ('last',60)]]
        records += [dict(driver='missing', ms_per_frame=None, ok=False)]
        frames = {n:[Image.new('RGB', (16,16), v)] for n,v in
                  [('wrong','white'),('first','black'),('last','#020202')]}
        self.assertEqual([v['driver'] for v in scene.select_candidates(records,frames)], ['first','last'])
        self.assertFalse(records[0]['ok'])

    def test_no_overwrite_or_reference_gaps(self):
        self.movie.write_bytes(b'original')
        with self.assertRaises(ValueError):
            lazycut.render(self.project,self.movie,runtime=self.root)
        self.assertEqual(self.movie.read_bytes(),b'original')
        self.movie.unlink()
        with self.assertRaisesRegex(ValueError, 'reference'):
            lazycut.render(self.project,self.movie,runtime=self.root,reference=self.root)
        self.report.touch()
        with self.assertRaisesRegex(ValueError, 'overwrite'):
            lazycut.render(self.project,self.movie,runtime=self.root)

    @patch.object(rooks, 'prepare', return_value=list(range(277)))
    @patch.object(rooks, 'capture', side_effect=RuntimeError("driver failed"))
    def test_unavailable(self, capture, prepare):
        with self.assertRaisesRegex(ValueError,'No usable'):
            lazycut.render(self.project, self.movie, runtime=self.root)
        self.assertFalse(self.movie.exists())
        report = json.loads(self.report.read_text())
        self.assertFalse(report['ok'])
        self.assertEqual(len(report['candidates']),3)
        self.assertTrue(all(not rec['ok'] for rec in report['candidates']))

    def test_strict_motion_blocks_without_driver_retry(self):
        from test_motion import samples
        poses = samples(277)
        poses[100]['w']['feet'][0]['heel'][2] = 50
        with patch.object(rooks, 'prepare', return_value=[p['tick'] for p in poses]), \
             patch.object(scene, 'calibrate', return_value=[dict(driver=x) for x in ('d1','d2')]), \
             patch.object(scene, 'capture_all', return_value=dict(poses=poses)) as run, \
             patch('lazycut_qc.inspect_sequence', return_value=dict(ok=True)), \
             patch.object(scene, 'encode') as encode:
            with self.assertRaisesRegex(ValueError, 'Motion QC failed'):
                lazycut.render(self.project, self.movie, runtime=self.root, strict_motion=True)
            self.assertEqual(run.call_count, 1)
            encode.assert_not_called()
            self.assertFalse(self.movie.exists())
            report = json.loads(self.report.read_text())
            self.assertFalse(report['motion_ok'])
            self.assertEqual(report['motion']['summary']['slips'], 1)

    def fake_render(self, valid_after_retry):
        from test_motion import samples
        poses = samples(277)
        def fake_encode(directory, options, work):
            out=work/'verified.mp4'
            out.write_bytes(b'verified')
            return out, dict(decoded=277)
        with patch.object(rooks, 'prepare', return_value=[p['tick'] for p in poses]), \
             patch.object(scene, 'calibrate', return_value=[dict(driver=x) for x in ('d1','d2')]), \
             patch.object(scene, 'capture_all', return_value=dict(render_s=5.0, poses=poses)) as runs, \
             patch('lazycut_qc.inspect_sequence', side_effect=[dict(ok=False),dict(ok=valid_after_retry)]), \
             patch.object(scene, 'encode', side_effect=fake_encode) as encode:
            if valid_after_retry:
                result=lazycut.render(self.project, self.movie, runtime=self.root)
                self.assertEqual(result['driver'],'d2')
                self.assertEqual(self.movie.read_bytes(),b'verified')
                self.assertEqual(encode.call_count,1)
            else:
                with self.assertRaisesRegex(ValueError,'attempts failed'):
                    lazycut.render(self.project, self.movie, runtime=self.root)
                encode.assert_not_called()
                self.assertFalse(self.movie.exists())
            self.assertEqual(runs.call_count,2)
            self.assertNotEqual(runs.call_args_list[0].args[-1],runs.call_args_list[1].args[-1])
            self.assertEqual(json.loads(self.report.read_text())['ok'],valid_after_retry)

    def test_qc_failure_blocks_encoding(self):
        self.fake_render(False)

    def test_rerender_uses_fresh_directory(self):
        self.fake_render(True)
