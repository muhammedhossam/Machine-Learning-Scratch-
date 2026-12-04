import numpy as np


class SupportVectorMachine:
    def __init__(self, C, epochs, learning_rate):
        self.W = None
        self.b = None
        self.C = C
        self.epochs = epochs
        self.learning_rate = learning_rate

    def fit(self, X, y):
        self.W = np.random.randn(X.shape[1]) / np.sqrt(X.shape[1])
        self.b = 0.0
        costs = []
        for epoch in range(self.epochs):
            costs.append(self.loss(X, y))
            a_pred = self.predict(X)
            acc = np.mean(a_pred == y) * 100
            print(f"epoch {epoch}, cost: {costs[-1]}, accuracy: {acc}")
            self.gradient_descent(X, y)
        return costs

    def predict(self, X):
        pred = self.W @ X.T + self.b
        return np.sign(pred)

    def loss(self, X, y):
        assert self.W is not None and self.b is not None, "Model has not been fitted yet."
        reg = 0.5 * self.W @ self.W.T
        hinge = self.hinge_loss(X, y, self.W, self.b)
        return reg + self.C * np.sum(hinge)
    
    def gradient_descent(self, X, y):
        mask = (1 - y * (self.W @ X.T + self.b)) > 0

        dw = self.W - self.C * (mask * y @ X)
        db = -self.C * np.sum(mask * y)

        self.W -= self.learning_rate * dw
        self.b -= self.learning_rate * db

    @staticmethod
    def hinge_loss(x, y, w, b):
        return np.maximum(0, 1 - y * (w @ x.T + b))
