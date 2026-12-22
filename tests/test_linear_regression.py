import unittest

import numpy as np

from gaussh_learning.linear_model.linear_regression import LinearRegression


class TestLinearRegression(unittest.TestCase):
    def setUp(self):
        """Prepare data before every test."""
        self.X = np.array([
            [0.0],
            [1.0],
            [2.0],
            [3.0],
        ])

        # y = 1 + 2x
        self.y = np.array([1.0, 3.0, 5.0, 7.0])

    def test_closed_form_weights(self):
        """Closed-form solver should recover the known weights."""
        model = LinearRegression(method="closed_form")
        model.fit(self.X, self.y)

        expected_weights = np.array([1.0, 2.0])

        np.testing.assert_allclose(
            model.weights,
            expected_weights,
            rtol=1e-7,
            atol=1e-7,
        )

    def test_closed_form_predictions(self):
        """Closed-form solver should produce correct predictions."""
        model = LinearRegression(method="closed_form")
        model.fit(self.X, self.y)

        X_test = np.array([
            [4.0],
            [5.0],
        ])
        expected = np.array([9.0, 11.0])

        predictions = model.predict(X_test)

        np.testing.assert_allclose(
            predictions,
            expected,
            rtol=1e-7,
            atol=1e-7,
        )

    def test_gradient_descent_weights(self):
        """Gradient descent should approach the known weights."""
        np.random.seed(0)

        model = LinearRegression(
            method="gradient_descent",
            learning_rate=0.1,
            max_iter=10000,
            epsilon=1e-8,
        )
        model.fit(self.X, self.y)

        expected_weights = np.array([1.0, 2.0])

        np.testing.assert_allclose(
            model.weights,
            expected_weights,
            rtol=1e-4,
            atol=1e-4,
        )

    def test_singular_matrix(self):
        """Closed-form solver should handle linearly dependent features."""
        X = np.array([
            [1.0, 2.0],
            [2.0, 4.0],
            [3.0, 6.0],
        ])
        y = np.array([3.0, 5.0, 7.0])

        model = LinearRegression(method="closed_form")
        model.fit(X, y)

        predictions = model.predict(X)

        np.testing.assert_allclose(
            predictions,
            y,
            rtol=1e-7,
            atol=1e-7,
        )

    def test_predict_before_fit(self):
        """Prediction before training should raise an exception."""
        model = LinearRegression()

        with self.assertRaises(ValueError):
            model.predict(self.X)

    def test_invalid_method(self):
        """An unsupported training method should raise an exception."""
        model = LinearRegression(method="unknown")

        with self.assertRaises(ValueError):
            model.fit(self.X, self.y)

    def test_fit_returns_self(self):
        """fit should return the fitted model itself."""
        model = LinearRegression()

        returned_model = model.fit(self.X, self.y)

        self.assertIs(returned_model, model)

    def test_column_vector_y(self):
        """One-dimensional and column-vector targets should be equivalent."""
        model_1d = LinearRegression(method="closed_form")
        model_2d = LinearRegression(method="closed_form")

        model_1d.fit(self.X, self.y)
        model_2d.fit(self.X, self.y.reshape(-1, 1))

        np.testing.assert_allclose(
            model_1d.weights,
            model_2d.weights,
            rtol=1e-7,
            atol=1e-7,
        )

    def test_mse_accepts_both_y_shapes(self):
        """The error calculation should accept both target shapes."""
        model = LinearRegression(method="closed_form")
        model.fit(self.X, self.y)

        error_1d = model.MSE(self.X, self.y)
        error_2d = model.MSE(self.X, self.y.reshape(-1, 1))

        self.assertAlmostEqual(error_1d, error_2d)


if __name__ == "__main__":
    unittest.main()