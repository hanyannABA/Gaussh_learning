import contextlib
import io
import unittest

import numpy as np

from gaussh_learning.linear_model.logistic_regression import (
    LogisticRegression,
    sigmoid,
)


class TestLogisticRegression(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.X = np.array([
            [-2.0],
            [-1.0],
            [0.0],
            [1.0],
            [2.0],
            [3.0],
        ])
        cls.y = np.array([0, 0, 0, 1, 1, 1])

        np.random.seed(0)
        cls.model = LogisticRegression(
            learning_rate=0.1,
            max_iter=2000,
            epsilon=1e-12,
            iters_print_gap=100000,
        )
        with contextlib.redirect_stdout(io.StringIO()):
            cls.fit_result = cls.model.fit(cls.X, cls.y)

    @staticmethod
    def _metric_model(predictions):
        model = LogisticRegression()
        # confusion_matrix currently requires the model to have been fitted.
        model.weights = np.array([0.0])
        model.y_predict = np.asarray(predictions, dtype=int)
        return model

    def test_sigmoid_handles_extreme_values(self):
        values = sigmoid(np.array([-1000.0, 0.0, 1000.0]))

        np.testing.assert_allclose(
            values,
            np.array([0.0, 0.5, 1.0]),
            atol=1e-12,
        )

    def test_fit_returns_self(self):
        self.assertIs(self.fit_result, self.model)

    def test_fit_creates_expected_weight_shape(self):
        self.assertEqual(self.model.weights.shape, (2,))

    def test_loss_decreases_during_training(self):
        self.assertGreater(len(self.model.loss_arr), 1)
        self.assertLess(self.model.loss_arr[-1], self.model.loss_arr[0])

    def test_predict_proba_shape_and_row_sums(self):
        probabilities = self.model.predict_proba(self.X)

        self.assertEqual(probabilities.shape, (6, 2))
        self.assertTrue(np.all(probabilities >= 0.0))
        self.assertTrue(np.all(probabilities <= 1.0))
        np.testing.assert_allclose(
            probabilities.sum(axis=1),
            np.ones(6),
            atol=1e-12,
        )

    def test_predict_binary_labels(self):
        predictions = self.model.predict(self.X)

        np.testing.assert_array_equal(predictions, self.y)
        self.assertTrue(np.issubdtype(predictions.dtype, np.integer))

    def test_confusion_matrix_uses_sklearn_layout(self):
        y_true = np.array([0, 0, 0, 0, 1, 1, 1, 1, 1, 1])
        y_pred = np.array([0, 0, 0, 1, 0, 0, 1, 1, 1, 1])
        model = self._metric_model(y_pred)

        matrix = model.confusion_matrix(y_true)

        expected = np.array([
            [3, 1],
            [2, 4],
        ])
        np.testing.assert_array_equal(matrix, expected)

    def test_classification_metrics(self):
        y_true = np.array([0, 0, 0, 0, 1, 1, 1, 1, 1, 1])
        y_pred = np.array([0, 0, 0, 1, 0, 0, 1, 1, 1, 1])
        model = self._metric_model(y_pred)

        self.assertAlmostEqual(model.Recall(y_true), 4 / 6)
        self.assertAlmostEqual(model.Precision(y_true), 4 / 5)
        self.assertAlmostEqual(model.Accuracy(y_true), 7 / 10)
        self.assertAlmostEqual(model.F1_Score(y_true), 8 / 11)

    def test_predict_before_fit_raises_value_error(self):
        model = LogisticRegression()

        with self.assertRaises(ValueError):
            model.predict(self.X)

    def test_invalid_method_raises_value_error(self):
        model = LogisticRegression(method="unsupported")

        with self.assertRaises(ValueError):
            model.fit(self.X, self.y)

    def test_fit_rejects_nonbinary_labels(self):
        model = LogisticRegression(max_iter=1, iters_print_gap=100000)
        invalid_y = np.array([0, 0, 2, 1, 1, 1])

        with self.assertRaises(ValueError):
            model.fit(self.X, invalid_y)

    def test_fit_rejects_mismatched_sample_counts(self):
        model = LogisticRegression(max_iter=1, iters_print_gap=100000)

        with self.assertRaises(ValueError):
            model.fit(self.X, self.y[:-1])

    def test_confusion_matrix_before_predict_raises_value_error(self):
        model = LogisticRegression(max_iter=1, iters_print_gap=100000)
        with contextlib.redirect_stdout(io.StringIO()):
            model.fit(self.X, self.y)

        with self.assertRaises(ValueError):
            model.confusion_matrix(self.y)

    def test_confusion_matrix_rejects_mismatched_lengths(self):
        model = self._metric_model(np.array([0, 1, 1]))

        with self.assertRaises(ValueError):
            model.confusion_matrix(np.array([0, 1]))

    def test_confusion_matrix_accepts_float_binary_labels(self):
        y_true = np.array([0.0, 0.0, 1.0, 1.0])
        model = self._metric_model(np.array([0, 1, 0, 1]))

        matrix = model.confusion_matrix(y_true)

        expected = np.array([
            [1, 1],
            [1, 1],
        ])
        np.testing.assert_array_equal(matrix, expected)

    def test_precision_returns_zero_when_no_positive_is_predicted(self):
        y_true = np.array([0, 0, 1, 1])
        model = self._metric_model(np.array([0, 0, 0, 0]))

        self.assertEqual(model.Precision(y_true), 0.0)


if __name__ == "__main__":
    unittest.main()
