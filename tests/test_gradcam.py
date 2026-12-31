import unittest
import numpy as np
import torch
from train import create_model
from gradcam import gradcam, normalize_cam, image_tensor
from workflow import MODELS
from PIL import Image

class GradCAMTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_normalize_zero_and_positive(self):
        self.assertTrue(torch.equal(normalize_cam(torch.zeros(7,7)),torch.zeros(7,7)))
        self.assertTrue(torch.allclose(normalize_cam(torch.tensor([[1.,3.]])),torch.tensor([[0.,1.]])))

    def test_real_architectures_untrained_smoke_and_hook_cleanup(self):
        # No downloads and no real dataset images required.
        torch.manual_seed(27)
        x = torch.randn(1,3,224,224)
        for name in MODELS:
            with self.subTest(model=name):
                model = create_model(name,pretrained=False).eval()
                with torch.inference_mode():
                    original = float(model(x).softmax(1)[0,1])
                for target in (0,1):
                    cam, score = gradcam(model,name,x,target)
                    self.assertEqual(cam.shape,(224,224))
                    self.assertTrue(np.isfinite(cam).all())
                    self.assertGreaterEqual(float(cam.min()),0.)
                    self.assertLessEqual(float(cam.max()),1.)
                    self.assertAlmostEqual(score,original,places=6)
                self.assertTrue(all(p.grad is None for p in model.parameters()))
                self.assertTrue(all(not m._forward_hooks for m in model.modules()))
                with torch.inference_mode():
                    self.assertAlmostEqual(float(model(x).softmax(1)[0,1]),original,places=6)

    def test_image_tensor_shape(self):
        self.assertEqual(tuple(image_tensor(Image.new("RGB",(90,100))).shape), (1,3,224,224))

if __name__ == "__main__":
    unittest.main()
