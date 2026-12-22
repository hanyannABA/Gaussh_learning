import unittest
from unittest.mock import patch

import numpy as np

from gaussh_learning.svm import SvmClassifier


class TestSvmClassifier(unittest.TestCase):
    def test_original_linear_update(self):
        model = SvmClassifier(lr=0.1, max_iter=1)
        with patch("numpy.random.random", return_value=np.array([0.6, 0.1])):
            model.fit([-2, -1, 1, 2], [-1, -1, 1, 1])
        np.testing.assert_allclose(model.w, [0.74, 0.1])
        self.assertAlmostEqual(model.loss_arr[0], 0.98)

    def test_xor(self):
        X = np.array([[-1, -1], [-1, 1], [1, -1], [1, 1]])
        Y = np.array([-1, 1, 1, -1])
        for kernel in ["poly", "rbf"]:
            with self.subTest(kernel=kernel):
                model = SvmClassifier(kernel=kernel, C=5)
                model.degree = 2
                self.assertIs(model.fit(X, Y), model)
                np.testing.assert_array_equal(model.predict(0.9 * X), Y)
                self.assertAlmostEqual(model.alpha @ Y, 0)
                self.assertTrue(np.all((model.alpha >= 0) & (model.alpha <= model.C)))

    def test_linear_smo_bias(self):
        model = SvmClassifier()
        model.solver = "smo"
        model.fit([0, 1, 3, 4], [-1, -1, 1, 1])
        np.testing.assert_allclose(model.decision_function([1, 2, 3]), [-1, 0, 1], atol=1e-6)
        self.assertEqual(len(model.support_vectors), 2)

    def test_duplicate_samples(self):
        model = SvmClassifier(kernel="rbf").fit([2, 2], [-1, 1])
        np.testing.assert_allclose(model.alpha, [1, 1])
        np.testing.assert_allclose(model.decision_function([2]), [0])

    def test_sigmoid(self):
        model = SvmClassifier(kernel="sigmoid")
        model.gamma = 0.5
        model.fit([-1, 1], [-1, 1])
        np.testing.assert_allclose(model.decision_function([-2, 2]), 2 * np.tanh([-1., 1.]))


if __name__ == "__main__":
    unittest.main()
