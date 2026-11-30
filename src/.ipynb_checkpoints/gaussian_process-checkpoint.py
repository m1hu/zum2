"""Predykcja procesu Gaussowskiego z zerową funkcją średniej i kernelem RBF."""

import numpy as np
from scipy.linalg import cholesky, solve_triangular

from .kernels import rbf_kernel


def gp_posterior(
    X_train,
    y_train,
    X_star,
    length_scale=1.0,
    signal_variance=1.0,
    noise_variance=0.01,
    jitter=1e-10,
):
    """Zwróć średnią (m,) i kowariancję (m, m) predykcji funkcji ukrytej.

    X_train ma kształt (n, d), y_train (n,), a X_star (m, d).
    Zakładamy zerową średnią przed obserwacjami i niezależny szum Gaussowski.
    noise_variance to wariancja szumu obserwacji. jitter to osobna poprawka
    numeryczna, dodawana wyłącznie do przekątnej macierzy treningowej.
    Dla przyszłych zaszumionych obserwacji do zwróconej kowariancji należy
    dodać noise_variance * I. Hiperparametry są ustalone przez użytkownika.
    """
    X_train = np.asarray(X_train, dtype=float)
    y_train = np.asarray(y_train, dtype=float)
    X_star = np.asarray(X_star, dtype=float)

    if X_train.ndim != 2 or X_star.ndim != 2:
        raise ValueError("X_train i X_star muszą być macierzami o kształcie (liczba_obserwacji, liczba_cech).")
    if X_train.shape[0] == 0:
        raise ValueError("Zbiór treningowy musi zawierać co najmniej jedną obserwację.")
    if y_train.shape != (X_train.shape[0],):
        raise ValueError("y_train musi być wektorem z jedną wartością dla każdego wiersza X_train.")
    if not np.all(np.isfinite(y_train)):
        raise ValueError("y_train musi zawierać wyłącznie skończone wartości.")
    if not np.isfinite(noise_variance) or noise_variance < 0:
        raise ValueError("noise_variance musi być skończoną i nieujemną liczbą.")
    if not np.isfinite(jitter) or jitter < 0:
        raise ValueError("jitter musi być skończoną i nieujemną liczbą.")

    K = rbf_kernel(X_train, X_train, length_scale, signal_variance)  # (n, n)
    K_star = rbf_kernel(X_train, X_star, length_scale, signal_variance)  # (n, m)
    K_ss = rbf_kernel(X_star, X_star, length_scale, signal_variance)  # (m, m)

    identity = np.eye(X_train.shape[0])
    A = K + noise_variance * identity
    A_num = A + jitter * identity
    L = cholesky(A_num, lower=True)  # L @ L.T = A_num

    # Dwa układy trójkątne dają alpha = A_num^(-1) @ y bez odwracania macierzy.
    z = solve_triangular(L, y_train, lower=True)
    alpha = solve_triangular(L.T, z, lower=False)  # (n,)
    mean = K_star.T @ alpha  # (m,)

    # B.T @ B jest równe K_star.T @ A_num^(-1) @ K_star.
    B = solve_triangular(L, K_star, lower=True)  # (n, m)
    covariance = K_ss - B.T @ B  # (m, m)
    covariance = (covariance + covariance.T) / 2.0

    # Przycinamy wyłącznie drobne ujemne wariancje wynikające z zaokrągleń.
    variances = np.diag(covariance)
    if np.any(variances < -1e-10 * signal_variance):
        raise FloatingPointError("Predykcja dała istotnie ujemne wariancje; sprawdź parametry i stabilność obliczeń.")
    covariance[np.diag_indices_from(covariance)] = np.maximum(variances, 0.0)

    return mean, covariance
