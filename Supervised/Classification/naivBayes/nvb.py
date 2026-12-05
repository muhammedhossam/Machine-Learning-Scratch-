import numpy as np


class NaiveBayes:
    def __init__(self, var_smoothing=1e-9):
        self.var_smoothing = var_smoothing

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)

        self.classes = np.unique(y)
        self.log_priors = np.log([np.mean(y == c) for c in self.classes])
        self.means = np.array([X[y == c].mean(axis=0) for c in self.classes])

        # smoothing scaled to the data, to avoid zero variance
        eps = self.var_smoothing * X.var(axis=0).max()
        self.vars = np.array([X[y == c].var(axis=0) for c in self.classes]) + eps
        return self

    def predict(self, X):
        X = np.asarray(X, dtype=float)[:, None, :]  # (samples, 1, features)

        log_likelihood = -0.5 * np.sum(
            np.log(2 * np.pi * self.vars) + (X - self.means) ** 2 / self.vars,
            axis=2,
        )
        return self.classes[np.argmax(self.log_priors + log_likelihood, axis=1)]