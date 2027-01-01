import unittest
import numpy as np
import torch
from train import create_model
from gradcam import gradcam
from diagnose_gradcam import raw_diagnostic, compare_saved

class RawDiagnosticTorchTests(unittest.TestCase):
    def test_original_gradcam_reproduced(self):
        torch.set_num_threads(2)
        torch.manual_seed(192)
        x = torch.randn(1,3,224,224)
        for name in ("efficientnet_b0","densenet121"):
            with self.subTest(model=name):
                model = create_model(name,pretrained=False).eval()
                for target in (0,1):
                    old,prob = gradcam(model,name,x,target)
                    new,stats,alternate = raw_diagnostic(model,name,x,target)
                    self.assertLessEqual(compare_saved(new,old),5e-5)
                    self.assertAlmostEqual(stats["glaucoma_score"],prob,places=6)
                    self.assertGreaterEqual(stats["resized_dynamic_range_float32"],0)
                    if alternate is not None:
                        self.assertTrue(np.isfinite(alternate).all())
                self.assertTrue(all(p.grad is None for p in model.parameters()))
                self.assertTrue(all(not m._forward_hooks for m in model.modules()))

if __name__=="__main__":
    unittest.main()
