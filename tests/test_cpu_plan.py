import unittest
from collections import Counter
from cpu_plan import CANDIDATES, FOLDS, make_folds, select_candidate

class CPUPlanTests(unittest.TestCase):
    def setUp(self):
        self.fit = [{"path": f"train/normal/{i}", "label": 0} for i in range(156)]
        self.fit += [{"path": f"train/glaucoma/{i}", "label": 1} for i in range(93)]

    def test_repeatable_disjoint_stratified_folds(self):
        folds = make_folds(self.fit)
        self.assertEqual(folds, make_folds(self.fit))
        seen = Counter()
        for fit, val in folds:
            self.assertEqual(len(fit), 166)
            self.assertEqual(len(val), 83)
            self.assertEqual(Counter(r["label"] for r in val), {0: 52, 1: 31})
            a, b = {r["path"] for r in fit}, {r["path"] for r in val}
            self.assertFalse(a & b)
            self.assertEqual(len(a | b), 249)
            seen.update(b)
        self.assertEqual(set(seen.values()), {1})
        self.assertEqual(len(seen), 249)

    def test_selection_and_tie_break(self):
        data = {a: [{"best_val_auc": .90, "best_val_loss": .3}] * FOLDS for a in CANDIDATES}
        data["lr_3e-5"] = [{"best_val_auc": .90, "best_val_loss": .2}] * FOLDS
        self.assertEqual(select_candidate(data)[0], "lr_3e-5")
        data["lr_1e-4"] = [{"best_val_auc": .92, "best_val_loss": .3}] * FOLDS
        self.assertEqual(select_candidate(data)[0], "lr_1e-4")
        data["lr_1e-4"].pop()
        with self.assertRaises(ValueError):
            select_candidate(data)
