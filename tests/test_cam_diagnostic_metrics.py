import unittest
import numpy as np
from cam_diagnostic_metrics import classify_raw_cam

class RawCAMTests(unittest.TestCase):
    def test_no_positive_signal(self):
        stats, alternate = classify_raw_cam(-np.ones((7,7)),np.zeros((224,224)))
        self.assertEqual(stats["classification"],"no_positive_signal_after_relu")
        self.assertIsNone(alternate)

    def test_constant_positive(self):
        stats, alternate = classify_raw_cam(np.ones((7,7)),np.ones((224,224)))
        self.assertEqual(stats["classification"],"spatially_constant_positive")
        self.assertIsNone(alternate)

    def test_tiny_variation_vs_actual_constant(self):
        img = np.zeros((224,224),dtype=np.float32)
        img[:,112:] = 1e-15
        stats, alternate = classify_raw_cam(np.ones((7,7),dtype=np.float32)*1e-15,img)
        self.assertEqual(stats["classification"],"below_original_normalization_floor")
        self.assertGreater(stats["resized_dynamic_range_float32"],0)
        self.assertEqual(float(alternate.max()),1.)
        self.assertEqual(float(alternate.min()),0.)

    def test_nondegenerate(self):
        img = np.zeros((224,224),dtype=np.float32)
        img[20:50,20:50] = .05
        stats, alternate = classify_raw_cam(np.eye(7),img)
        self.assertEqual(stats["classification"],"original_nonconstant")
        self.assertTrue(np.isfinite(alternate).all())

    def test_reject_invalid(self):
        with self.assertRaises(ValueError):
            classify_raw_cam(np.zeros((7,7)),np.full((224,224),np.nan))
        with self.assertRaises(ValueError):
            classify_raw_cam(np.zeros((7,7)),-np.ones((224,224)))

if __name__=="__main__":
    unittest.main()
