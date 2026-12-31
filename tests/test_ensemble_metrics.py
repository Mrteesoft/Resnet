import unittest
import numpy as np
from ensemble_metrics import metrics, select_threshold, soft_vote, bootstrap_ci, roc_points

class EnsembleMetricsTests(unittest.TestCase):
    def test_equal_soft_voting(self):
        np.testing.assert_allclose(soft_vote([[.1, .9], [.4, .6], [.7, .3]]), [.4, .6])
        with self.assertRaises(ValueError):
            soft_vote([[.1], [.3]])

    def test_highest_feasible_threshold(self):
        y = [1]*10 + [0]*3
        p = [.99, .98, .97, .96, .95, .94, .93, .92, .7, .3, .1, .69, .8]
        threshold = select_threshold(y, p, .90)
        self.assertAlmostEqual(threshold, .7)
        v = metrics(y, p, threshold)
        self.assertAlmostEqual(v["sensitivity"], .9)
        self.assertAlmostEqual(v["specificity"], 2/3)
        self.assertLess(metrics(y, p, np.nextafter(threshold, 1.))["sensitivity"], .9)

    def test_tied_thresholds(self):
        y = [1, 1, 1, 0]
        p = [.8, .6, .6, .6]
        t = select_threshold(y, p, .66)
        self.assertEqual(t, .6)
        self.assertEqual(metrics(y, p, t)["sensitivity"], 1.)

    def test_confusion_metrics_and_undefined_precision(self):
        v = metrics([0, 0, 1, 1], [.1, .8, .6, .4], .5)
        self.assertEqual(v["confusion_matrix"], [[1, 1], [1, 1]])
        for key in ("accuracy", "sensitivity", "specificity", "precision", "f1"):
            self.assertEqual(v[key], .5)
        self.assertIsNone(metrics([0, 1], [.1, .2], .9)["precision"])
        with self.assertRaises(ValueError):
            metrics([0, 1], [.1, float("nan")], .5)

    def test_bootstrap_reproducible_and_finite(self):
        y = [0,0,0,1,1,1]
        p = [.1,.2,.3,.6,.7,.8]
        a = bootstrap_ci(y,p,.5,samples=30,seed=4)
        self.assertEqual(a, bootstrap_ci(y,p,.5,samples=30,seed=4))
        for v in a.values():
            self.assertEqual(v, {"lower":1., "upper":1., "valid_replicates":30})
        self.assertIsNone(bootstrap_ci(y,p,.99,samples=10)["precision"]["lower"])
        self.assertIsNone(roc_points(y,p)["thresholds"][0])
