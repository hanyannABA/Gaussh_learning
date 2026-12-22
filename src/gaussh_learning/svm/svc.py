import numpy as np

from .kernels import linear_kernel, polynomial_kernel, rbf_kernel, sigmoid_kernel

class SvmClassifier:
    def __init__(self, C=1.0, lr=0.01, epsilon=1e-6, max_iter=1000, kernel="linear"):
        self.kernel = kernel
        self.gamma = 1.0
        self.degree = 3
        self.coef0 = 0.0
        self.solver = "auto"
        self.C=C
        self.lr=lr
        self.max_iter=max_iter
        self.epsilon=epsilon
        self.w=None
        self.iter=0
        self.loss_arr=[]

    def add_bias(self, X):
        return np.hstack([X, np.ones((X.shape[0], 1))])

    def hinge_loss(self, X, Y):
        # 兼容线性训练时已添加偏置列的输入
        X = np.asarray(X)
        if self.w is not None and X.ndim == 2 and X.shape[1] == len(self.w):
            scores = X @ self.w
        else:
            scores = self.decision_function(X)
        return np.maximum(0, 1 - np.asarray(Y).reshape(-1) * scores)

    def _compute_kernel(self, X, Z):
        if self.kernel == "linear":
            return linear_kernel(X, Z)
        if self.kernel == "poly":
            return polynomial_kernel(X, Z, self.gamma, self.degree, self.coef0)
        if self.kernel == "rbf":
            return rbf_kernel(X, Z, self.gamma)
        if self.kernel == "sigmoid":
            return sigmoid_kernel(X, Z, self.gamma, self.coef0)
        raise ValueError("Unknown kernel.")

    def fit(self, X, Y):
        X = np.array(X, dtype=float)
        Y = np.array(Y, dtype=float)
        X = X.reshape(X.shape[0], -1)
        Y = Y.reshape(-1)
        if len(X) != len(Y) or not np.array_equal(np.unique(Y), [-1, 1]):
            raise ValueError("Each sample needs a label, with both -1 and 1 present.")
        if self.C <= 0:
            raise ValueError("C must be positive.")
        self.iter = 0
        self.loss_arr = []
        self.solver_ = self.solver
        if self.solver == "auto":
            self.solver_ = "subgradient" if self.kernel == "linear" else "smo"
        if self.solver_ == "smo":
            return self._fit_smo(X, Y)
        if self.solver_ != "subgradient" or self.kernel != "linear":
            raise ValueError("Use solver='smo' for kernel SVM or 'subgradient' for linear SVM.")
        return self._fit_subgradient(X, Y)

    def _fit_subgradient(self, X, Y):
        X = self.add_bias(X)
        self.n = X.shape[0]
        self.d = X.shape[1]

        self.w = np.random.random(self.d)  
        loss_former = np.inf

        for iter in range(self.max_iter):
            self.iter +=1
            #mask作为掩码
            hinge = self.hinge_loss(X, Y)
            mask = hinge > 0
            loss = 1/2*np.sum(self.w[:-1]**2) + self.C*np.sum(hinge)

            grad = self.w.copy()
            grad[-1] = 0
            grad = grad - self.C*np.sum((Y[mask][:, np.newaxis] * X[mask]), axis=0)
            self.w = self.w - self.lr*grad

            self.loss_arr.append(loss)
            if abs(loss-loss_former) < self.epsilon:
                return self
            else:
                loss_former = loss

        return self

    def _fit_smo(self, X, Y):
        self.n, self.d = X.shape
        self.w = None
        K = self._compute_kernel(X, X)
        alpha = np.zeros(self.n)
        # F = Y - K @ (alpha * Y)，每次只更新两个样本的贡献
        F = Y.copy()
        for _ in range(self.max_iter + 1):
            # alpha_i * y_i 增加 step，alpha_j * y_j 减少相同的 step
            up = np.where(Y > 0, self.C - alpha, alpha)
            down = np.where(Y > 0, alpha, self.C - alpha)
            i = np.argmax(np.where(up > 0, F, -np.inf))
            j = np.argmin(np.where(down > 0, F, np.inf))
            self.b = (F[i] + F[j]) / 2
            gap = F[i] - F[j]
            if gap <= self.epsilon or self.iter == self.max_iter:
                break

            # 沿两个乘子的可行方向求二次函数的最大值
            eta = K[i, i] + K[j, j] - 2 * K[i, j]
            step = min(up[i], down[j])
            if eta > 0:
                step = min(step, gap / eta)
            alpha[i] = np.clip(alpha[i] + Y[i] * step, 0, self.C)
            alpha[j] = np.clip(alpha[j] - Y[j] * step, 0, self.C)
            F -= step * (K[i] - K[j])
            self.iter += 1

            # 记录负对偶目标，便于观察损失下降
            self.loss_arr.append(0.5 * ((alpha * Y) @ (Y - F)) - alpha.sum())

        mask = alpha > 0
        self.alpha = alpha
        self.support_vectors = X[mask]
        self.support_labels = Y[mask]
        self.support_alpha = alpha[mask]
        return self

    def decision_function(self, X):
        X = np.array(X, dtype=float)
        X = X.reshape(X.shape[0], -1)
        if self.solver_ == "smo":
            K = self._compute_kernel(X, self.support_vectors)
            return K @ (self.support_alpha * self.support_labels) + self.b
        X = self.add_bias(X)
        return X @ self.w

    def predict(self, X):
        return np.where(self.decision_function(X) >= 0, 1, -1)

    def score(self, X, Y):
        Y_pred = self.predict(X)
        Y = np.array(Y, dtype=float)
        Y = Y.reshape(-1)
        return np.mean(Y_pred == Y)

