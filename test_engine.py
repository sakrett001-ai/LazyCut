"""Run from studio with python -m unittest -v test_engine."""
import array
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import lazycut


def ff(*arguments):
    return subprocess.check_output(['ffmpeg', '-nostdin', '-loglevel', 'error', '-n',
                                    *map(str, arguments)])


class Engine(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        cls.base = Path(folder.name)
        root = cls.base / 'edit'
        (root / 'raw').mkdir(parents=True)
        cls.project = root / 'cut.json'
        cls.first, cls.second = root / 'raw/A tone.mp4', root / 'B.mp4'
        ff('-f', 'lavfi', '-i',
           'color=red:s=96x64:r=24:d=1[a];color=green:s=96x64:r=24:d=1[b];'
           '[a][b]concat=n=2:v=1:a=0',
           '-f', 'lavfi', '-i', 'sine=f=440:r=44100:d=2',
           '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-c:a', 'aac', cls.first)
        ff('-f', 'lavfi', '-i', 'color=blue:s=64x96:r=30:d=1',
           '-c:v', 'libx264', '-pix_fmt', 'yuv420p', cls.second)

    def write(self, clips, **options):
        data = dict(version=1, width=128, height=72, fps=30, clips=clips)
        self.project.write_text(json.dumps({**data, **options}), encoding='utf-8')
        return self.project

    def cli(self, verb, *args):
        return json.loads(subprocess.check_output(
            [sys.executable, str(Path(__file__).with_name('lazycut.py').resolve()),
             verb, self.project, *args], cwd=self.base))

    def test_timing_order_pitch_silence_and_gain(self):
        before = [src.read_bytes() for src in (self.first, self.second)]
        clips = [
            dict(src='raw/A tone.mp4', start=30, end=60, speed=.5, title='Зелёный'),
            dict(src='B.mp4', start=0, end=30),
            dict(src='raw/A tone.mp4', start=0, end=30, speed=2, gain=.5)]
        self.write(clips)
        report = self.cli('check')
        self.assertEqual(report['frames'], 105)
        self.assertEqual([c['offset'] for c in report['clips']], [0, 60, 90])
        self.assertEqual([c['audio'] for c in report['clips']], [True, False, True])
        out = self.base / 'joined.mp4'
        self.assertEqual(self.cli('render', out)['frames'], 105)
        self.assertEqual(before, [src.read_bytes() for src in (self.first, self.second)])
        video, audio = lazycut.probe(out)['streams']
        self.assertEqual((video['codec_name'], video['nb_frames'], video['avg_frame_rate'],
                          video['width'], video['height']), ('h264', '105', '30/1', 128, 72))
        self.assertEqual((audio['codec_name'], audio['sample_rate']), ('aac', '48000'))
        self.assertAlmostEqual(float(audio['duration']), 3.5, delta=.022)
        pixels = ff('-i', out, '-vf', 'crop=2:2:64:36', '-pix_fmt', 'rgb24', '-an',
                    '-f', 'rawvideo', '-')
        colors = [max(range(3), key=pixels[i:i+3].__getitem__) for i in range(0, len(pixels), 12)]
        self.assertEqual(colors, [1]*60 + [2]*30 + [0]*15)
        samples = array.array('f', ff('-i', out, '-vn', '-ac', 1, '-f', 'f32le', '-'))
        rms = []
        for start in (.3, 2.25, 3.1):
            clip = samples[int(start*48000):int(start*48000)+14400]
            rms.append(math.sqrt(sum(s*s for s in clip) / len(clip)))
            if start != 2.25:
                crossings = sum(x <= 0 < y for x, y in zip(clip, clip[1:]))
                self.assertAlmostEqual(crossings/.3, 440, delta=8)
        self.assertLess(rms[1], .0001)
        self.assertAlmostEqual(rms[2]/rms[0], .5, delta=.1)

    def test_short_clips_and_round_half_up(self):
        self.write([dict(src='B.mp4', start=29, end=30, speed=.25),
                    dict(src='raw/A tone.mp4', start=1, end=11, speed=4, gain=0),
                    dict(src='B.mp4', start=0, end=1, speed=4)])
        out = self.base / 'short.mp4'
        result = self.cli('render', out)
        self.assertEqual([c['frames'] for c in result['clips']], [4, 3, 1])
        self.assertEqual(result['frames'], 8)

    def test_webm_opus_padding_does_not_add_a_frame(self):
        codecs = ff('-encoders')
        if b'libvpx-vp9' not in codecs or b'libopus' not in codecs:
            self.skipTest('Optional WebM fixture requires VP9 and Opus encoders')
        raw = self.project.parent / 'webm.webm'
        ff('-f', 'lavfi', '-i', 'testsrc2=s=96x64:r=30:d=1',
           '-f', 'lavfi', '-i', 'sine=d=1', '-c:v', 'libvpx-vp9', '-c:a', 'libopus', raw)
        clip = dict(src=raw.name, start=0, end=30)
        self.write([clip])
        self.assertEqual(self.cli('render', self.base / 'webm.mp4')['frames'], 30)
        with self.assertRaises(ValueError):
            lazycut.project(self.write([{**clip, 'end': 31}]))

    def test_no_overwrite(self):
        self.write([dict(src='B.mp4', start=0, end=20)])
        data = self.second.read_bytes()
        for out in (self.second, self.first):
            with self.assertRaisesRegex(ValueError, 'overwrite'):
                lazycut.render(self.project, out)
        self.assertEqual(data, self.second.read_bytes())

    def test_bounds_and_local_paths(self):
        base = dict(src='B.mp4', start=0, end=30)
        for invalid in [dict(start=-1), dict(start=.25), dict(start=True), dict(end=0),
                        dict(end=31), dict(speed=.24), dict(speed=float('nan')),
                        dict(speed=4.1), dict(gain=-1), dict(gain=2.1),
                        dict(src='../outside.mp4'), dict(src=str(self.first))]:
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                lazycut.project(self.write([{**base, **invalid}]))
        with self.assertRaises(ValueError):
            lazycut.project(self.write([base], width=127))
        with self.assertRaises(ValueError):
            lazycut.project(self.write([]))

    def test_symlink_cannot_escape(self):
        outside = self.base / 'outside.mp4'
        outside.write_bytes(self.second.read_bytes())
        link = self.project.parent / 'shortcut.mp4'
        try:
            link.symlink_to(outside)
        except OSError:
            self.skipTest('Symlinks unavailable')
        with self.assertRaises(ValueError):
            lazycut.project(self.write([dict(src=link.name, start=0, end=1)]))


if __name__ == '__main__':
    unittest.main()
