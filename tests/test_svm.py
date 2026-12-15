import unittest

import numpy as np
from src.experiments import configurations
from src.metrics import confusion, evaluate, roc
from src.preprocessing import folds, scale_pair, split_indices
from src.svm_smo import KernelSVM
from src.validation import validate


class SMOTests(unittest.TestCase):
    def test_manual_step(self):
        x = np.array([[1.0, 1.0], [3.0, 1.0]])
        s = KernelSVM("linear", 1, 1).fit(x, np.array([-1, 1]))
        np.testing.assert_allclose(s.alpha, [0.5, 0.5])
        self.assertEqual(s.steps, 1)
        self.assertAlmostEqual(s.b, -2)
        self.assertEqual(s.predict(np.array([[4.0, 2.0]]))[0], 1)

    def test_equivalence(self):
        r = np.random.default_rng(25)
        x = r.normal(size=(100, 3))
        y = np.where(x[:, 0] * x[:, 1] > 0.1, 1, -1)
        for k in ("linear", "poly", "rbf"):
            s = KernelSVM(k, 1, 0.4).fit(x[:80], y[:80])
            self.assertLess(s.gap, 1e-4)
            self.assertAlmostEqual(s.alpha @ y[:80], 0)
            self.assertEqual(
                validate(x[:80], y[:80], x[80:], y[80:], s, s.predict(x[80:])), 1.0
            )

    def test_no_leakage(self):
        a = np.array([[0.0, 1.0], [np.nan, 1.0], [2.0, 1.0]])
        u, v = scale_pair(a, np.array([[100.0, 1.0], [np.nan, 1.0]]))
        np.testing.assert_allclose(u.mean(0), 0)
        np.testing.assert_allclose(v[1], 0)
        self.assertGreater(v[0, 0], 90)

    def test_folds(self):
        y = np.repeat([-1, 1], [60, 40])
        a, b = split_indices(y, 80)
        self.assertEqual(len(a), 80)
        self.assertFalse(set(a) & set(b))
        collected = []
        for i, j in folds(y):
            self.assertFalse(set(i) & set(j))
            collected.extend(j)
        self.assertEqual(sorted(collected), list(range(100)))
        self.assertEqual(len(set(configurations())), 21)

    def test_metrics(self):
        y = np.array([-1, -1, 1, 1])
        p = np.array([-1, 1, 1, 1])
        self.assertAlmostEqual(evaluate(y, p)["Precision"], 2 / 3)
        self.assertEqual(evaluate(y, p)["Recall"], 1)
        self.assertEqual(evaluate(y, -np.ones(4))["Precision"], 0)
        np.testing.assert_array_equal(confusion(y, p), [[1, 1], [0, 2]])
        self.assertEqual(roc(y, np.ones(4))[2], 0.5)

    def test_reject_missing(self):
        with self.assertRaises(ValueError):
            KernelSVM("linear", 1, 1).fit(
                np.array([[np.nan], [1.0]]), np.array([1, -1])
            )

    def test_class_report(self):
        from src.metrics import class_report

        y = np.array([-1, -1, -1, 1, 1])
        pred = np.array([-1, -1, 1, 1, 1])
        neg, pos = class_report(y, pred)
        self.assertEqual((neg["Support"], pos["Support"]), (3, 2))
        self.assertAlmostEqual(neg["Recall"], 2 / 3)
        self.assertAlmostEqual(pos["Precision"], 2 / 3)
        self.assertAlmostEqual(
            (neg["F1"] + pos["F1"]) / 2, evaluate(y, pred)["MacroF1"]
        )
        self.assertEqual(class_report(y, -np.ones_like(y))[1]["Precision"], 0)
