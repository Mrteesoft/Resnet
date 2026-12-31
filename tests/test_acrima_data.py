import hashlib
import io
import tempfile
import unittest
import zipfile
from pathlib import Path
from PIL import Image
from acrima_data import stage_acrima

def jpeg(color):
    buf = io.BytesIO()
    Image.new("RGB", (8, 8), color).save(buf, format="JPEG")
    return buf.getvalue()

class ACRIMADataTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.archive = self.root / "data.zip"
        self.dest = self.root / "staged"
        self.dest.mkdir()
        self.a = jpeg("green")
        self.b = jpeg("blue")

    def tearDown(self):
        self.tmp.cleanup()

    def make_zip(self, members):
        with zipfile.ZipFile(self.archive, "w") as z:
            for name, b in members:
                z.writestr(name, b)

    def test_original_names_and_other_dataset_ignored(self):
        self.make_zip([("images/Im001_ACRIMA.jpg", self.a),
                       ("images/Im002_g_ACRIMA.jpg", self.b),
                       ("ORIGA/unrelated.jpg", self.a)])
        rows = stage_acrima(self.archive, self.dest, [], {"normal": 1, "glaucoma": 1})
        self.assertEqual([r["label"] for r in rows], ["normal", "glaucoma"])
        self.assertEqual((self.dest / rows[0]["destination"]).read_bytes(), self.a)

    def test_exact_overlap_file(self):
        self.make_zip([("Im001_ACRIMA.jpg", self.a)])
        with self.assertRaisesRegex(ValueError, "overlap"):
            stage_acrima(self.archive, self.dest,
                         [{"sha256": hashlib.sha256(self.a).hexdigest(), "pixel_sha256": "x"}])

    def test_exact_overlap_pixels(self):
        with Image.open(io.BytesIO(self.a)) as im:
            pixel = hashlib.sha256(str(im.size).encode() + im.convert("RGB").tobytes()).hexdigest()
        self.make_zip([("Im001_ACRIMA.jpg", self.a)])
        with self.assertRaisesRegex(ValueError, "overlap"):
            stage_acrima(self.archive, self.dest, [{"sha256": "x", "pixel_sha256": pixel}])

    def test_duplicate_ids(self):
        self.make_zip([("a/Im001_ACRIMA.jpg", self.a),
                       ("b/Im001_g_ACRIMA.jpg", self.b)])
        with self.assertRaisesRegex(ValueError, "Duplicate ACRIMA image ID"):
            stage_acrima(self.archive, self.dest, [])

    def test_duplicate_images(self):
        self.make_zip([("Im001_ACRIMA.jpg", self.a), ("Im002_g_ACRIMA.jpg", self.a)])
        with self.assertRaisesRegex(ValueError, "Exact duplicate"):
            stage_acrima(self.archive, self.dest, [])

    def test_unrecognized_label(self):
        self.make_zip([("ACRIMA/Im001_unknown_ACRIMA.jpg", self.a)])
        with self.assertRaisesRegex(ValueError, "Unrecognized"):
            stage_acrima(self.archive, self.dest, [])

    def test_wrong_counts(self):
        self.make_zip([("Im001_ACRIMA.jpg", self.a)])
        with self.assertRaisesRegex(ValueError, "counts mismatch"):
            stage_acrima(self.archive, self.dest, [])

    def test_zip_member_path_not_extracted(self):
        self.make_zip([("../../Im001_ACRIMA.jpg", self.a)])
        rows = stage_acrima(self.archive, self.dest, [], {"normal": 1})
        self.assertEqual(rows[0]["destination"], "Im001_ACRIMA.jpg")
        self.assertTrue((self.dest / "Im001_ACRIMA.jpg").is_file())

if __name__ == "__main__":
    unittest.main()
