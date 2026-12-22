import numpy as np

class LinearRegression:
    def __init__(self, method='closed_form', learning_rate=0.01, max_iter=1000, epsilon=1e-6):
        self.method = method
        self.learning_rate = learning_rate
        self.max_iter = max_iter
        self.epsilon = epsilon
        self.weights = None
        self.iters = 0

    def add_bias(self, X):   #将输入X最前面添加偏置项
        return np.hstack([np.ones((X.shape[0], 1)), X])

    def closed_form(self, X, Y):
        X = np.array(X, dtype=float)
        X = X.reshape(X.shape[0], -1)  # 确保X是二维数组
        Y = np.array(Y, dtype=float)
        Y = Y.reshape(-1)  # 确保Y是一维数组
        Xb = self.add_bias(X)
        self.n = X.shape[0]
        self.d = X.shape[1]

        # 一开始我直接使用闭式解求解，但由于存在矩阵不可逆以及接近不可逆的情况，采取了分情况计算矩阵逆或者伪逆的方法
        rank = np.linalg.matrix_rank(Xb)
        condition_number = np.linalg.cond(Xb)
        if rank < Xb.shape[1]:
            self.weights = np.linalg.pinv(Xb) @ Y  # 非满秩矩阵(不可逆)
        elif condition_number > 1e8:
            self.weights = np.linalg.pinv(Xb) @ Y  # 接近不可逆矩阵(条件数过大)
        else:
            self.weights = np.linalg.inv(Xb.T @ Xb) @ Xb.T @ Y  #闭式解 (Xb^T @ Xb)^-1 @ Xb^T @ Y

    def gradient_descent(self, X, Y):
        X = np.array(X, dtype=float)
        X = X.reshape(X.shape[0], -1)  # 确保X是二维数组
        Y = np.array(Y, dtype=float)
        Y = Y.reshape(-1)  # 确保Y是一维数组
        self.n = X.shape[0]
        self.d = X.shape[1]
        Xb = self.add_bias(X)
        self.weights = np.random.random(self.d + 1) #采用分布为U(0, 1)的随机初始化
        self.iters = 0
        for iter in range(self.max_iter):
            self.iters += 1
            Y_pred = Xb @ self.weights
            #MSE = 1/2 * np.mean((Y_pred - Y) ** 2)
            gradient = (1/self.n) * Xb.T @ (Y_pred - Y)  #求梯度
            self.weights = self.weights - self.learning_rate * gradient  #梯度回归
            if np.linalg.norm(gradient) < self.epsilon:  # 如果梯度的范数小于阈值，则认为迭代结束
                break

    def fit (self, X, Y): # 返回训练好的模型
        if self.method == 'closed_form':
            self.closed_form(X, Y)
        elif self.method == 'gradient_descent':
            self.gradient_descent(X, Y)
        else:
            raise ValueError("Invalid method. Choose 'closed_form' or 'gradient_descent'.")
        return self

    def predict(self, X):
        # ai 推荐增加判断权重矩阵是否训练过：
        if self.weights is None:
            raise ValueError("Model has not been trained yet. Please call fit() before predict().")
        X = np.array(X, dtype=float)
        X = X.reshape(X.shape[0], -1) 
        Xb = self.add_bias(X)
        pred = Xb @ self.weights
        return pred

    def MSE(self, X, Y): #计算MSE
        Y_pred = self.predict(X)
        Y_pred = Y_pred.reshape(-1) 
        Y = np.array(Y, dtype=float)
        Y = Y.reshape(-1) 
        mse = (1/2) * np.mean((Y_pred - Y) ** 2)
        return mse