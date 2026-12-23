"""Legacy importer tests, with synthetic container headers and no media decoders."""
import json
from pathlib import Path
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

if __package__:
    from . import import_04
else:
    import import_04


def envelope(raw, media):
    return struct.pack("<I", len(raw)) + raw + media


class ImportTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.src, self.dest = self.root / "film.lazycut", self.root / "NewFolder"
        self.webm = b"\x1a\x45\xdf\xa3" + b"w" * (1024**2 + 15)
        self.mp4 = b"\x00\x00\x00\x10ftypisom" + b"mp42"
        self.media = self.webm + self.mp4
        self.meta = {
            "format": "LazyCut1", "F": 16,
            "files": [{"id": 10, "name": "../../outside.py", "size": len(self.webm)},
                      {"id": 11, "name": "/bad/name", "size": len(self.mp4)}],
            "P": {"ratio": "9:16", "clips": [
                {"id": 11, "a": 2, "b": 10, "volume": 125, "speed": .5,
                 "title": "Таран", "text": "Удар", "marks": [{"at": 3, "freeze": 3}]},
                {"id": 10, "a": 0, "b": 90, "volume": 0, "step": 2},
                {"id": 11, "a": 9, "b": 10, "art": [{"points": [1, 3]}]}]}}
        self.write()

    def write(self):
        self.raw = json.dumps(self.meta, ensure_ascii=False, indent=2).encode()
        self.src.write_bytes(envelope(self.raw, self.media))

    def read(self):
        return json.loads(import_04.import_project(self.src, self.dest).read_text("utf8"))

    def test_cli(self):
        result = subprocess.run([sys.executable, "-B", import_04.__file__, self.src, self.dest],
                                check=True, capture_output=True, text=True)
        self.assertIn("Частичный импорт", result.stderr)
        self.assertEqual({p.name for p in self.dest.iterdir()},
                         {"project.json", "legacy-04.json", "source01.webm", "source02.mp4"})
        for name, content in [("legacy-04.json", self.raw), ("source01.webm", self.webm),
                              ("source02.mp4", self.mp4)]:
            self.assertEqual((self.dest / name).read_bytes(), content)
        p = json.loads((self.dest / "project.json").read_text("utf8"))
        self.assertEqual([p[k] for k in ("version", "fps", "width", "height")], [1, 30, 720, 1280])
        self.assertEqual(p["clips"][0], dict(src="source02.mp4", start=2, end=10,
                                            gain=1.25, speed=.5, title="Таран"))
        self.assertEqual(p["clips"][1]["gain"], 0)
        self.assertEqual(p["clips"][2]["src"], "source02.mp4")
        self.assertEqual(p["clips"][2]["gain"], 1)
        self.assertEqual(self.src.read_bytes(), envelope(self.raw, self.media))

    def test_square_muted(self):
        self.meta["P"].update(mute=True, ratio="1:1")
        self.write()
        p = self.read()
        self.assertEqual((p["width"], p["height"]), (720, 720))
        self.assertTrue(all(c["gain"] == 0 for c in p["clips"]))

    def test_no_overwrite(self):
        self.dest.mkdir()
        keep = self.dest / "project.json"
        keep.write_bytes(b"original")
        with self.assertRaises(FileExistsError):
            self.read()
        self.assertEqual(keep.read_bytes(), b"original")
        with self.assertRaises(FileExistsError):
            import_04.import_project(self.src, self.src)

    def test_malformed_envelopes(self):
        for bad in (b"", b"\xff"*4, envelope(b'{"a":1,"a":2}', self.media),
                    envelope(b'{"x":NaN}', self.media), envelope(b'\xff', self.media),
                    envelope(self.raw, self.media[:-1]), envelope(self.raw, self.media+b'?'),
                    envelope(self.raw, b"#!py"+self.media[4:])):
            self.src.write_bytes(bad)
            with self.assertRaises(ValueError):
                self.read()
            self.assertFalse(self.dest.exists())

    def test_invalid_fields(self):
        for obj, k, bad in [
            (self.meta, "format", "LazyCut2"), (self.meta["files"][1], "id", 10),
            (self.meta["files"][0], "size", -1), (self.meta["files"][1], "size", True),
            (self.meta["P"], "ratio", []),
            *((self.meta["P"]["clips"][0], k, v) for k, v in
              [("id", 404), ("a", True), ("a", 1.5), ("b", 2), ("speed", .1),
               ("volume", -1), ("title", "bad\x00title")])]:
            with self.subTest(key=k, bad=bad):
                prior, obj[k] = obj[k], bad
                self.write()
                with self.assertRaises(ValueError):
                    self.read()
                self.assertFalse(self.dest.exists())
                obj[k] = prior


if __name__ == "__main__":
    unittest.main()
