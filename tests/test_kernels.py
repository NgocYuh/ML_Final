import unittest

import numpy as np
from src.kernels import kernel_matrix


class KernelTests(unittest.TestCase):
    def test_manual(self):
        x = np.array([[1.0, 1.0], [3.0, 1.0]])
        np.testing.assert_allclose(kernel_matrix(x, x, "linear", 1), [[2, 4], [4, 10]])
        np.testing.assert_allclose(
            kernel_matrix(x, x, "poly", 1, 2), [[9, 25], [25, 121]]
        )
        self.assertAlmostEqual(kernel_matrix(x, x, "rbf", 0.25)[0, 1], np.exp(-1))

    def test_invalid(self):
        with self.assertRaises(ValueError):
            kernel_matrix(np.eye(2), np.eye(2), "other", 1)

    def test_three_manual_kernel_values(self):
        from src.boundaries import manual_examples

        examples = manual_examples()
        self.assertEqual(examples["linear"], 4)
        self.assertEqual(examples["poly"], 9)
        self.assertAlmostEqual(examples["rbf"], np.exp(-2))
