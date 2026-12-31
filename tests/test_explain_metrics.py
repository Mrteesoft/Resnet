import unittest
import numpy as np
from PIL import Image
from explain_metrics import (NAMES, MAP_SIZE, select_cases, compare, summarize, fuse, overlay)

class ExplainMetricsTests(unittest.TestCase):
    def setUp(self):
        self.a = np.tile(np.linspace(0,1,224,dtype=np.float32), (224,1))
        self.b = 1-self.a
        self.z = np.zeros(MAP_SIZE,dtype=np.float32)

    def test_fusion_equal_weights_without_rescale(self):
        self.assertTrue(np.allclose(fuse([self.a,self.b,self.z]), 1/3))

    def test_zero_map_overlay_identity(self):
        im = Image.new("RGB", (224,224), (23,47,83))
        self.assertTrue(np.array_equal(np.asarray(im),np.asarray(overlay(im,self.z))))

    def test_identical_and_reversed(self):
        same = compare(self.a,self.a)
        self.assertAlmostEqual(same["spearman_rho"],1)
        self.assertEqual(same["mean_absolute_difference"],0)
        self.assertTrue(same["high_positive_similarity"])
        reverse = compare(self.a,self.b)
        self.assertAlmostEqual(reverse["spearman_rho"],-1,places=5)
        self.assertFalse(reverse["high_positive_similarity"])
        self.assertEqual(summarize([same,reverse])["review_flag"],"inspect")

    def test_constant_maps_not_fake_correlations(self):
        result = compare(self.a,self.z)
        self.assertIsNone(result["spearman_rho"])
        self.assertTrue(result["random_constant"])
        self.assertEqual(summarize([result])["valid_rank_correlations"],0)

    def test_invalid_map(self):
        with self.assertRaises(ValueError):
            fuse([self.a,self.b,np.full(MAP_SIZE,np.nan)])

    def test_stratified_deterministic_examples(self):
        rows = []
        for label,score,category in [(1,.9,"TP"),(0,.1,"TN"),(0,.9,"FP"),(1,.1,"FN")]:
            for i in range(5):
                rows.append({"image":f"{category}-{i}.jpg","label":label,
                             "probabilities":{k:score for k in NAMES}})
        first,counts = select_cases(rows,.5,0)
        self.assertEqual(first,select_cases(list(reversed(rows)),.5,0)[0])
        self.assertEqual(counts,{"TP":5,"TN":5,"FP":5,"FN":5})
        self.assertEqual(len(first),8)
        self.assertEqual(len({r["image"] for _,r in first}),8)

if __name__ == "__main__":
    unittest.main()
