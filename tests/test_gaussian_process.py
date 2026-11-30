"""Sprawdzenia numeryczne predykcji GP przy ustalonych hiperparametrach."""

import unittest

import numpy as np
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, RBF

from src.gaussian_process import gp_posterior


class TestGaussianProcessPosterior(unittest.TestCase):
    def test_agreement_with_sklearn_in_one_and_three_dimensions(self):
        """Średnia i pełna kowariancja zgadzają się z niezależną implementacją."""
        rng = np.random.default_rng(42)
        for n_features in (1, 3):
            with self.subTest(n_features=n_features):
                X_train = rng.normal(size=(8, n_features))
                y_train = rng.normal(size=8)
                X_star = rng.normal(size=(11, n_features))
                mean, covariance = gp_posterior(
                    X_train, y_train, X_star,
                    length_scale=0.8, signal_variance=1.7,
                    noise_variance=0.04, jitter=1e-10,
                )
                reference = GaussianProcessRegressor(
                    kernel=ConstantKernel(1.7, "fixed") * RBF(0.8, "fixed"),
                    alpha=0.04 + 1e-10,
                    optimizer=None,
                    normalize_y=False,
                ).fit(X_train, y_train)
                expected_mean, expected_covariance = reference.predict(X_star, return_cov=True)

                self.assertEqual(mean.shape, (11,))
                self.assertEqual(covariance.shape, (11, 11))
                np.testing.assert_allclose(mean, expected_mean, rtol=1e-10, atol=1e-10)
                np.testing.assert_allclose(covariance, expected_covariance, rtol=1e-10, atol=1e-10)
                np.testing.assert_allclose(covariance, covariance.T, atol=1e-12)
                self.assertGreaterEqual(np.linalg.eigvalsh(covariance).min(), -1e-10)

    def test_single_observation_matches_scalar_conditioning(self):
        """Przy jednej obserwacji wynik można obliczyć ręcznie."""
        mean, covariance = gp_posterior(
            [[0.0]], [3.0], [[0.0]],
            signal_variance=2.0, noise_variance=0.5, jitter=0.0,
        )
        # E[f(0) | y=3] = (2 / 2.5) * 3; Var[f(0) | y] = 2 - 4 / 2.5.
        np.testing.assert_allclose(mean, [2.4], atol=1e-12)
        np.testing.assert_allclose(covariance, [[0.4]], atol=1e-12)

    def test_noiseless_observations_are_interpolated(self):
        """Bez szumu i jittera model odtwarza wartości w punktach treningowych."""
        X_train = np.array([[-1.0], [0.0], [1.5]])
        y_train = np.array([-0.5, 0.2, 1.0])
        mean, covariance = gp_posterior(
            X_train, y_train, X_train, noise_variance=0.0, jitter=0.0,
        )
        np.testing.assert_allclose(mean, y_train, atol=1e-12)
        np.testing.assert_allclose(covariance, np.zeros((3, 3)), atol=1e-12)

    def test_jitter_handles_duplicate_input_locations(self):
        """Dodatni jitter pozwala rozłożyć macierz z powtarzającymi się punktami."""
        mean, covariance = gp_posterior(
            [[0.0], [0.0], [1.0]], [0.5, 0.5, 1.0], [[0.0], [0.5]],
            noise_variance=0.0, jitter=1e-8,
        )
        self.assertTrue(np.all(np.isfinite(mean)))
        self.assertTrue(np.all(np.isfinite(covariance)))
        self.assertGreaterEqual(np.linalg.eigvalsh(covariance).min(), -1e-10)

    def test_invalid_target_shape_and_noise_are_rejected(self):
        """Wektor etykiet musi pasować do danych, a wariancja szumu być nieujemna."""
        with self.assertRaises(ValueError):
            gp_posterior([[0.0], [1.0]], [1.0], [[0.5]])
        with self.assertRaises(ValueError):
            gp_posterior([[0.0]], [1.0], [[0.5]], noise_variance=-0.1)


if __name__ == "__main__":
    unittest.main()
