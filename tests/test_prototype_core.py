import io
import unittest
from PIL import Image
from prototype_core import decode_image, ImageValidationError, screening_decision, file_digest, MAX_BYTES

def encode(fmt="PNG",size=(224,224),mode="RGB"):
    b=io.BytesIO()
    Image.new(mode,size).save(b,format=fmt)
    return b.getvalue()

class PrototypeCoreTests(unittest.TestCase):
    def test_valid_formats_and_metadata_strip(self):
        for f in ("JPEG","PNG"):
            image=decode_image(encode(f))
            self.assertEqual(image.mode,"RGB")
            self.assertEqual(image.size,(224,224))
            self.assertFalse(image.info)

    def test_rgb_conversion(self):
        self.assertEqual(decode_image(encode(mode="L")).mode,"RGB")

    def test_invalid_format_or_bytes(self):
        for content in (b"",b"not an image",encode("GIF")):
            with self.assertRaises(ImageValidationError):
                decode_image(content)

    def test_invalid_size(self):
        for content in (encode(size=(127,200)),b"x"*(MAX_BYTES+1)):
            with self.assertRaises(ImageValidationError):
                decode_image(content)

    def test_large_pixel_count(self):
        with self.assertRaises(ImageValidationError):
            decode_image(encode(size=(5000,4100),mode="L"))

    def test_animated_png_rejected(self):
        out=io.BytesIO()
        a=Image.new("RGB",(224,224),"black")
        b=Image.new("RGB",(224,224),"white")
        a.save(out,format="PNG",save_all=True,append_images=[b],duration=100,loop=0)
        with self.assertRaises(ImageValidationError):
            decode_image(out.getvalue())

    def test_mean_and_fixed_threshold(self):
        r=screening_decision({"resnet50":.8,"densenet121":.5,"efficientnet_b0":.65},.66)
        self.assertAlmostEqual(r["ensemble_score"],.65)
        self.assertEqual(r["target"],0)
        self.assertAlmostEqual(r["selected_class_score"],.35)
        r=screening_decision({"resnet50":.75,"densenet121":.75,"efficientnet_b0":.75},.75)
        self.assertEqual(r["target"],1)

    def test_invalid_scores(self):
        with self.assertRaises(ValueError):
            screening_decision({"resnet50":.4,"densenet121":float("nan"),"efficientnet_b0":.6},.66)

    def test_digest_changes_on_replacement(self):
        self.assertNotEqual(file_digest(encode("JPEG")),file_digest(encode("PNG")))

if __name__=="__main__":
    unittest.main()
