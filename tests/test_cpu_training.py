"""A tiny, real PyTorch resume smoke test; no data download or GPU."""
import importlib.util
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

@unittest.skipUnless(importlib.util.find_spec("torch") and importlib.util.find_spec("torchvision"),
                     "PyTorch not installed")
class CPUTrainingSmokeTests(unittest.TestCase):
    def test_resume_and_export(self):
        import torch
        from PIL import Image
        from torch import nn
        import cpu_experiment as exp
        torch.set_num_threads(1)
        def tiny_model(*args, **kwargs):
            return nn.Sequential(nn.AdaptiveAvgPool2d((1, 1)), nn.Flatten(), nn.Linear(3, 2))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fit, val = [], []
            for split, rows in (("train", fit), ("val", val)):
                for i in range(4):
                    path = f"{split}/{i}.png"
                    target = root / path
                    target.parent.mkdir(parents=True, exist_ok=True)
                    Image.new("RGB", (32, 32), (20 + (i % 2) * 200, i * 10, 100)).save(target)
                    rows.append({"path": path, "label": i % 2})
            args = SimpleNamespace(data=root, output=root / "results", max_epochs=2, patience=2, batch_size=2)
            real_save = exp.save_checkpoint
            def stop_after_save(*a, **kw):
                saved = real_save(*a, **kw)
                exp.STOP = True
                return saved
            exp.STOP = False
            try:
                with patch.object(exp, "create_model", side_effect=tiny_model):
                    with patch.object(exp, "save_checkpoint", side_effect=stop_after_save):
                        self.assertIsNone(exp.run_job(args, {"test": True}, "resnet50", "lr_1e-4",
                                                      "resnet50/final", fit, val, export=True))
                    exp.STOP = False
                    result = exp.run_job(args, {"test": True}, "resnet50", "lr_1e-4",
                                         "resnet50/final", fit, val, export=True)
                    self.assertTrue(result["complete"])
                    self.assertEqual([r["epoch"] for r in result["history"]], [1, 2])
                    weights = root / "results/exports/resnet50.pt"
                    self.assertTrue(weights.is_file())
                    reloaded = torch.load(weights, map_location="cpu", weights_only=True)
                    tiny_model().load_state_dict(reloaded)
                    with patch.object(exp, "create_model", side_effect=AssertionError("Should skip completed job")):
                        self.assertEqual(exp.run_job(args, {"test": True}, "resnet50", "lr_1e-4",
                                                     "resnet50/final", fit, val, export=True), result)
            finally:
                exp.STOP = False
