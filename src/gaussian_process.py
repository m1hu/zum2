"""Predykcja procesu Gaussowskiego z zerową funkcją średniej i kernelem RBF."""

import numpy as np
from scipy.linalg import cholesky, solve_triangular
from scipy.optimize import minimize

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


def gp_log_marginal_likelihood(
    X_train,
    y_train,
    length_scale=1.0,
    signal_variance=1.0,
    noise_variance=0.01,
    jitter=1e-10,
    return_terms=False,
):
    """Oblicz log gęstości p(y | X, theta) dla GP o zerowej średniej.

    Parametry signal_variance i noise_variance oznaczają wariancje.
    Przy return_terms=True zwróć parę (wartość, słownik trzech składników).
    Jitter jest ustaloną poprawką numeryczną macierzy treningowej.
    """
    X_train = np.asarray(X_train, dtype=float)
    y_train = np.asarray(y_train, dtype=float)
    if X_train.ndim != 2 or X_train.shape[0] == 0:
        raise ValueError("X_train musi być niepustą macierzą obserwacji.")
    if y_train.shape != (X_train.shape[0],) or not np.all(np.isfinite(y_train)):
        raise ValueError("y_train musi być skończonym wektorem pasującym do X_train.")
    if not np.isfinite(noise_variance) or noise_variance < 0:
        raise ValueError("noise_variance musi być skończoną i nieujemną liczbą.")
    if not np.isfinite(jitter) or jitter < 0:
        raise ValueError("jitter musi być skończoną i nieujemną liczbą.")

    K = rbf_kernel(X_train, X_train, length_scale, signal_variance)
    A_num = K + (noise_variance + jitter) * np.eye(len(y_train))
    L = cholesky(A_num, lower=True)
    z = solve_triangular(L, y_train, lower=True)

    # y.T @ A_num^(-1) @ y = z.T @ z; wystarcza jeden układ trójkątny.
    terms = {
        "data_fit": float(-0.5 * (z @ z)),
        "log_volume": float(-np.sum(np.log(np.diag(L)))),
        "constant": float(-0.5 * len(y_train) * np.log(2.0 * np.pi)),
    }
    value = sum(terms.values())
    if return_terms:
        return value, terms
    return value


def optimize_gp_hyperparameters(
    X_train,
    y_train,
    initial_params=None,
    bounds=None,
    n_restarts=2,
    random_state=42,
    jitter=1e-10,
):
    """Maksymalizuj LML po trzech dodatnich parametrach w skali logarytmicznej.

    initial_params i bounds to słowniki z kluczami length_scale,
    signal_variance i noise_variance. Granice bounds są w oryginalnej skali.
    n_restarts określa liczbę dodatkowych losowych punktów startowych.
    Zwróć (parametry, wynik_scipy). Pole x wyniku SciPy zawiera LOG-parametry,
    a fun ujemne LML. Nie optymalizujemy jittera ani nie korzystamy z testu.
    """
    names = ("length_scale", "signal_variance", "noise_variance")
    if initial_params is None:
        initial_params = dict(zip(names, (1.0, 1.0, 0.01)))
    if bounds is None:
        bounds = dict(zip(names, ((1e-3, 1e3), (1e-6, 1e3), (1e-8, 1e2))))
    if set(initial_params) != set(names) or set(bounds) != set(names):
        raise ValueError("Parametry i granice muszą zawierać dokładnie trzy wymagane klucze.")
    if not isinstance(n_restarts, (int, np.integer)) or n_restarts < 0:
        raise ValueError("n_restarts musi być nieujemną liczbą całkowitą.")

    initial = np.array([initial_params[name] for name in names], dtype=float)
    limits = np.array([bounds[name] for name in names], dtype=float)
    if limits.shape != (3, 2):
        raise ValueError("Każdy parametr musi mieć dolną i górną granicę.")
    if not np.all(np.isfinite(limits)) or np.any(limits <= 0) or np.any(limits[:, 0] >= limits[:, 1]):
        raise ValueError("Granice muszą być skończone, dodatnie i rosnące.")
    if not np.all(np.isfinite(initial)) or np.any(initial < limits[:, 0]) or np.any(initial > limits[:, 1]):
        raise ValueError("Początkowe parametry muszą znajdować się w dodatnich granicach.")

    # Sprawdzamy dane przed optymalizacją, aby błąd danych nie zniknął w funkcji celu.
    gp_log_marginal_likelihood(X_train, y_train, **initial_params, jitter=jitter)
    log_limits = np.log(limits)
    rng = np.random.default_rng(random_state)
    starts = [np.log(initial)]
    starts.extend(rng.uniform(log_limits[:, 0], log_limits[:, 1]) for _ in range(n_restarts))

    def objective(log_params):
        params = dict(zip(names, np.exp(log_params)))
        try:
            return -gp_log_marginal_likelihood(X_train, y_train, **params, jitter=jitter)
        except np.linalg.LinAlgError:
            # Kandydat, dla którego rozkład numeryczny się nie powiódł, jest odrzucany.
            return np.inf

    results = [
        minimize(
            objective,
            start,
            method="L-BFGS-B",
            bounds=log_limits,
            options={"maxiter": 300, "ftol": 1e-10, "maxls": 30},
        )
        for start in starts
    ]
    converged = [result for result in results if result.success and np.isfinite(result.fun)]
    if not converged:
        raise RuntimeError("Żadna próba optymalizacji nie zakończyła się zbieżnością.")
    best_result = min(converged, key=lambda result: result.fun)
    best_params = dict(zip(names, map(float, np.exp(best_result.x))))
    return best_params, best_result
