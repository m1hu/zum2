"""Sprawdzenia gęstości marginalnej i doboru hiperparametrów GP."""

import unittest

import numpy as np
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, RBF

from src.gaussian_process import gp_log_marginal_likelihood, optimize_gp_hyperparameters


class TestLogMarginalLikelihood(unittest.TestCase):
    def test_one_observation_matches_normal_density(self):
        value, terms = gp_log_marginal_likelihood(
            [[0.0]], [1.0], signal_variance=1.0,
            noise_variance=0.25, jitter=0.0, return_terms=True,
        )
        expected = -0.5 * np.log(2 * np.pi * 1.25) - 1.0 / (2 * 1.25)
        self.assertAlmostEqual(value, expected, places=12)
        self.assertAlmostEqual(value, sum(terms.values()), places=12)

    def test_lml_matches_sklearn(self):
        rng = np.random.default_rng(42)
        for d in (1, 3):
            with self.subTest(d=d):
                X = rng.normal(size=(9, d))
                y = rng.normal(size=9)
                actual = gp_log_marginal_likelihood(
                    X, y, length_scale=0.7, signal_variance=1.8,
                    noise_variance=0.03, jitter=1e-10,
                )
                reference = GaussianProcessRegressor(
                    kernel=ConstantKernel(1.8, "fixed") * RBF(0.7, "fixed"),
                    alpha=0.03 + 1e-10, optimizer=None, normalize_y=False,
                ).fit(X, y)
                self.assertAlmostEqual(actual, reference.log_marginal_likelihood(), places=10)

    def test_optimizer_improves_lml_and_respects_bounds(self):
        X = np.linspace(-2, 2, 12)[:, None]
        y = np.sin(X[:, 0]) + 0.05 * np.random.default_rng(3).normal(size=12)
        initial = {"length_scale": 0.3, "signal_variance": 2.0, "noise_variance": 0.1}
        bounds = {"length_scale": (0.1, 4), "signal_variance": (0.01, 10), "noise_variance": (1e-5, 0.5)}
        params, result = optimize_gp_hyperparameters(X, y, initial, bounds, n_restarts=1)
        self.assertTrue(result.success)
        for name, value in params.items():
            self.assertGreaterEqual(value, bounds[name][0] * (1 - 1e-12))
            self.assertLessEqual(value, bounds[name][1] * (1 + 1e-12))
        initial_lml = gp_log_marginal_likelihood(X, y, **initial)
        final_lml = gp_log_marginal_likelihood(X, y, **params)
        self.assertGreaterEqual(final_lml, initial_lml - 1e-8)
        self.assertAlmostEqual(final_lml, -result.fun, places=9)
        reference = GaussianProcessRegressor(
            kernel=ConstantKernel(params["signal_variance"], "fixed") * RBF(params["length_scale"], "fixed"),
            alpha=params["noise_variance"] + 1e-10, optimizer=None, normalize_y=False,
        ).fit(X, y)
        self.assertAlmostEqual(final_lml, reference.log_marginal_likelihood(), places=8)

    def test_invalid_bounds_and_data_are_rejected(self):
        with self.assertRaises(ValueError):
            gp_log_marginal_likelihood([[0.0]], [np.nan])
        with self.assertRaises(ValueError):
            gp_log_marginal_likelihood([[0.0]], [1.0], noise_variance=-1)
        with self.assertRaises(ValueError):
            optimize_gp_hyperparameters(
                [[0.0]], [1.0], bounds={"length_scale": (0, 1), "signal_variance": (0.1, 2), "noise_variance": (0.1, 1)},
            )


if __name__ == "__main__":
    unittest.main()
