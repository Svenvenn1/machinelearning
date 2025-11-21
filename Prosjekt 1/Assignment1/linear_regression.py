import numpy as np

class LinearRegression():
    
    def __init__(self, lr = 0.001, n_iters = 1000):
        self.lr = float(lr)
        self.n_iters = int(n_iters)
        self.weights = None
        self.bias = None

    def _2d(self, X):
        X = np.asarray(X, dtype = float)
        if X.ndim == 1:
            X = X.reshape(-1,1)
        return X
        
    def fit(self, X, y):
        """
        Estimates parameters for the classifier
        
        Args:
            X (array<m,n>): a matrix of floats with
                m rows (#samples) and n columns (#features)
            y (array<m>): a vector of floats
        """
        X = self._2d(X)
        y = np.asarray(y, dtype = float)

        n_samples, n_features = X.shape
        self.weights = np.zeros(n_features, dtype = float)
        self.bias = 0.0

        for _ in range(self.n_iters):

            y_pred = np.dot(X, self.weights) + self.bias
            

            dw = (1/n_samples) * np.dot(X.T, (y_pred - y))
            db = (1/n_samples) * np.sum(y_pred - y)

            self.weights -= self.lr * dw
            self.bias -= self.lr * db
        
        return self
    
    def predict(self, X):
        """
        Generates predictions
        
        Note: should be called after .fit()
        
        Args:
            X (array<m,n>): a matrix of floats with 
                m rows (#samples) and n columns (#features)
            
        Returns:
            A length m array of floats
        """
        X = self._2d(X)
        y_pred = np.dot(X, self.weights) + self.bias
        return y_pred