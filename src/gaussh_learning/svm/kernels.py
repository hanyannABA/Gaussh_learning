import numpy as np


def linear_kernel(X, Z):
    return X @ Z.T


def polynomial_kernel(X, Z, gamma=1.0, degree=3, coef0=0.0):
    return (gamma * (X @ Z.T) + coef0) ** degree


def rbf_kernel(X, Z, gamma=1.0):
    # 两组样本之间的平方距离
    dist = np.sum(X**2, axis=1)[:, None] + np.sum(Z**2, axis=1) - 2 * (X @ Z.T)
    return np.exp(-gamma * np.maximum(dist, 0))


def sigmoid_kernel(X, Z, gamma=1.0, coef0=0.0):
    return np.tanh(gamma * (X @ Z.T) + coef0)
