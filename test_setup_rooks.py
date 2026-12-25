"""Runtime packaging checks with small local fixtures, no network or browser."""
import hashlib
import io
import json
from pathlib import Path
import tarfile
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

if __package__:
    from . import setup_rooks as setup
else:
    import setup_rooks as setup


class SetupTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)

    def test_archive_links_never_extracted(self):
        archive = self.path / 'input.tar'
        dst = self.path / 'new'
        dst.mkdir()
        with tarfile.open(archive, 'w') as tar:
            escape = tarfile.TarInfo('../escape')
            escape.size = 2
            tar.addfile(escape, io.BytesIO(b'no'))
            link = tarfile.TarInfo('bin/chromium')
            link.type = tarfile.SYMTYPE
            link.linkname = '/tmp'
            tar.addfile(link)
        with self.assertRaises(ValueError):
            setup.unpack(archive, 'bin/', dst, ['chromium'])
        self.assertFalse((self.path / 'escape').exists())
        self.assertFalse(list(dst.iterdir()))

    def test_relative_lavapipe_library(self):
        driver = self.path / 'vendor/libvulkan_lvp.so'
        driver.parent.mkdir()
        driver.touch()
        manifest = self.path / 'lvp_icd.json'
        manifest.write_text(json.dumps({'ICD': {'library_path': './vendor/libvulkan_lvp.so'}}))
        installed = self.path / 'new.json'
        setup.install_lavapipe(manifest, installed)
        name = json.loads(installed.read_text())['ICD']['library_path']
        self.assertEqual(Path(name), driver.resolve())
        driver.unlink()
        with self.assertRaises(OSError):
            setup.install_lavapipe(manifest, installed)

    def test_http_redirect_blocked(self):
        with self.assertRaises(ValueError):
            setup.HTTPSOnly().redirect_request(None, None, 301, '', {}, 'http://unsafe.invalid/')

    @patch.object(setup.platform, 'machine', return_value='x86_64')
    @patch.object(setup.sys, 'platform', 'linux')
    @patch.object(setup, 'system_lavapipe', return_value=None)
    @patch.object(setup, 'download', side_effect=AssertionError('Unexpected download'))
    def test_offline_checksums_and_no_overwrite(self, *_):
        root = self.path / 'out'
        scene = self.path / 'scene' / setup.SCENE
        scene.parent.mkdir()
        scene.write_bytes(b'scene')
        browser = self.path / 'browser'
        browser.mkdir()
        for name in setup.BROWSER:
            (browser / name).write_bytes(b'demo')
        fixture = {name: hashlib.sha256(b'demo').hexdigest() for name in setup.BROWSER}
        with patch.object(setup, 'SCENE_SHA', hashlib.sha256(b'scene').hexdigest()), \
                patch.object(setup, 'BROWSER', fixture):
            (browser / 'chromium').write_bytes(b'broken')
            with self.assertRaisesRegex(ValueError, 'Checksum'):
                setup.setup(root, offline=self.path)
            self.assertFalse(root.exists())
            (browser / 'chromium').write_bytes(b'demo')
            missing = self.path / 'missing-lvp.json'
            with self.assertRaises(OSError):
                setup.setup(root, lavapipe=missing, offline=self.path)
            with patch.object(setup, 'system_lavapipe', return_value=missing), \
                    patch.object(setup.sys, 'stderr', io.StringIO()) as status:
                self.assertEqual(setup.setup(root, offline=self.path), ['swiftshader'])
                self.assertIn('Skipping', status.getvalue())
            with self.assertRaisesRegex(ValueError, 'new or empty'):
                setup.setup(root, offline=self.path)
            self.assertEqual((root / 'browser/chromium').read_bytes(), b'demo')
