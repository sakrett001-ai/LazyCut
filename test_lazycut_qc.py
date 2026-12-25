"""Small deterministic fault injections, no browser or Vulkan required."""
import json
import tempfile
import unittest
from pathlib import Path

try:
    import numpy as np
    from PIL import Image
except ImportError:
    np = None
else:
    from lazycut_qc import inspect_sequence


@unittest.skipIf(np is None, "requires Pillow and NumPy")
class TestSequenceQA(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name)
        self.ref = self.out / "reference"
        self.ref.mkdir()
        self.frame = np.zeros((96, 128, 3), dtype=np.uint8)
        self.frame[:, :, :] = np.arange(128)[None, :, None] + 40
        for n in range(3):
            for directory in (self.ref, self.out):
                Image.fromarray(self.frame + n).save(directory / f"{n:04d}.png")
        self.middle = self.out / "0001.png"

    def inspect(self, reference=True):
        result = inspect_sequence(self.out, 3, 128, 96, self.ref if reference else None)
        json.dumps(result, allow_nan=False)
        return result

    def expect_failure(self, code, n=1):
        result = self.inspect()
        self.assertFalse(result["ok"])
        self.assertIn((code, n), [(e["code"], e["frame"]) for e in result["errors"]])

    def test_identical_and_lossless_reencode(self):
        result = self.inspect()
        self.assertTrue(result["ok"])
        self.assertEqual(result["warnings"], [])
        self.assertEqual(result["summary"]["png_identical"], 3)
        Image.fromarray(self.frame+1).save(self.middle, compress_level=0)
        summary = self.inspect()["summary"]
        self.assertEqual(summary["png_identical"], 2)
        self.assertEqual(summary["rgb_identical"], 3)
        self.assertEqual(summary["mean_changed_gt8_pct"], 0)
        self.assertIsNone(self.inspect(False)["summary"]["mean_mae_rgb"])

    def test_inventory(self):
        self.middle.unlink()
        self.expect_failure("missing")
        for name in ("0003.png", "00003.png", "3.PNG"):
            extra = self.out / name
            extra.touch()
            self.expect_failure("extra", 3)
            extra.unlink()
        bad = inspect_sequence(self.out / "no-directory", 3, 128, 96)
        self.assertFalse(bad["ok"])
        self.assertEqual(bad["errors"][0]["code"], "directory")
        with self.assertRaises(ValueError):
            inspect_sequence(self.out, 0, 128, 96)

    def test_validation(self):
        self.middle.write_bytes(self.middle.read_bytes()[:-20])
        self.expect_failure("corrupt")
        Image.fromarray(self.frame[:95]).save(self.middle)
        self.expect_failure("resolution")
        for color, code in (("white", "blank"), ("black", "black"), ((42, 38, 79), "blank")):
            Image.new("RGB", (128, 96), color).save(self.middle)
            self.expect_failure(code)
        Image.new("RGBA", (128, 96), (100, 150, 210, 0)).save(self.middle)
        self.expect_failure("transparency")

    def test_reference_problem(self):
        (self.ref / self.middle.name).write_bytes(b"bad PNG")
        result = self.inspect()
        self.assertFalse(result["ok"])
        self.assertEqual(result["errors"][0]["source"], "reference")
        self.assertEqual(result["summary"]["compared"], 2)

    def test_stripes_and_blocks(self):
        for region, code in ((np.s_[15, :], "stripe"), (np.s_[:, 20], "stripe"),
                             (np.s_[10:18, 22:30], "block"), (np.s_[-8:, -8:], "block")):
            bad = self.frame + 1
            bad[region] = 255
            Image.fromarray(bad).save(self.middle)
            self.expect_failure(code)

    def test_swap_two_similar_frames(self):
        first = self.out / "0000.png"
        a, b = first.read_bytes(), self.middle.read_bytes()
        first.write_bytes(b)
        self.middle.write_bytes(a)
        result = self.inspect()
        self.assertFalse(result["ok"])
        self.assertEqual([(e["code"], e["frame"], e["matches_frame"])
                          for e in result["errors"]], [("substituted", 0, 1), ("substituted", 1, 0)])

    def test_mismatch_and_tiny_difference(self):
        bad = self.frame + 1
        bad[17, 3, 1] += 20
        Image.fromarray(bad).save(self.middle)
        result = self.inspect()
        self.assertTrue(result["ok"])
        warning, = result["warnings"]
        self.assertEqual(warning["code"], "drift")
        self.assertAlmostEqual(warning["changed_gt8_pct"], 100/(96*128))
        self.assertAlmostEqual(result["summary"]["mean_mae_rgb"], 20/(3*3*96*128))
        Image.fromarray(self.frame+11).save(self.middle)
        self.expect_failure("mismatch")

    def test_temporal_warnings_without_reference(self):
        for pixels, code in ((self.frame, "repeat"), (self.frame+65, "flash")):
            Image.fromarray(pixels).save(self.middle)
            result = self.inspect(False)
            self.assertTrue(result["ok"])
            self.assertIn((code, 1), [(w["code"], w["frame"]) for w in result["warnings"]])
            (self.ref / self.middle.name).write_bytes(self.middle.read_bytes())
            self.assertEqual(self.inspect()["warnings"], [])


if __name__ == "__main__":
    unittest.main()
