import numpy as np

def sigmoid(x):
    return 1/(1+np.exp(-x))

class LogisticRegression():

    def __init__(self, lr=0.001, n_iters=1000):
        self.lr = lr
        self.n_iters = n_iters
        self.weights = None
        self.bias = None

    def _2d(self, X):
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X.reshape(-1,1)
        return X

    def fit(self, X, y):
        X = self._2d(X)
        y = np.asarray(y, dtype = float)

        n_samples, n_features = X.shape
        self.weights = np.zeros(n_features, dtype = float)
        self.bias = 0

        for _ in range(self.n_iters):
            lin_pred = np.dot(X, self.weights) + self.bias
            pred = sigmoid(lin_pred)

            dw = (1/n_samples) * np.dot(X.T, (pred - y)) 
            db = (1/n_samples) * np.sum(pred - y)

            self.weights -= self.lr*dw
            self.bias -= self.lr*db

    def predict_proba(self, X):
        X = self._2d(X)
        return sigmoid(X @ self.weights + self.bias)

    def predict(self, X, threshold=0.5):
        p = self.predict_proba(X)
        return (p > threshold).astype(int)