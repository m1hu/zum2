"""Funkcje kowariancji do regresji procesami Gaussowskimi."""

import numpy as np


def rbf_kernel(X1, X2, length_scale=1.0, signal_variance=1.0):
    """Zwróć macierz kowariancji RBF o kształcie (n1, n2).

    X1 i X2 muszą mieć kształty (n1, d) i (n2, d).
    length_scale jest wspólną skalą długości dla wszystkich d cech.
    signal_variance oznacza wariancję sygnału, a nie jego odchylenie standardowe.
    """
    X1 = np.asarray(X1, dtype=float)
    X2 = np.asarray(X2, dtype=float)

    if X1.ndim != 2 or X2.ndim != 2:
        raise ValueError("X1 i X2 muszą być macierzami o kształcie (liczba_obserwacji, liczba_cech).")
    if X1.shape[1] != X2.shape[1] or X1.shape[1] == 0:
        raise ValueError("X1 i X2 muszą mieć tę samą dodatnią liczbę cech.")
    if not np.all(np.isfinite(X1)) or not np.all(np.isfinite(X2)):
        raise ValueError("X1 i X2 muszą zawierać wyłącznie skończone wartości.")
    if not np.isfinite(length_scale) or length_scale <= 0:
        raise ValueError("length_scale musi być skończoną i dodatnią liczbą.")
    if not np.isfinite(signal_variance) or signal_variance <= 0:
        raise ValueError("signal_variance musi być skończoną i dodatnią liczbą.")

    # Dla każdej pary wierszy obliczamy wektor różnic cech: (n1, n2, d).
    differences = X1[:, None, :] - X2[None, :, :]
    # Sumujemy kwadraty różnic po cechach, uzyskując kwadrat odległości: (n1, n2).
    squared_distances = np.sum(differences**2, axis=2)

    return signal_variance * np.exp(-squared_distances / (2.0 * length_scale**2))
