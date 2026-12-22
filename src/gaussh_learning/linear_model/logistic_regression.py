import numpy as np


def sigmoid(x):
    x = np.clip(x, -500, 500) #防止由于x过小过大导致溢出
    return 1/(1+np.exp(-x))

class LogisticRegression:
    def __init__(self, method="binary", learning_rate=0.01, max_iter=1000, epsilon=1e-6, iters_print_gap=100):
        self.method = method
        self.learning_rate = learning_rate
        self.max_iter = max_iter
        self.epsilon = epsilon
        self.weights = None
        self.iters = 0
        self.iters_print_gap = iters_print_gap
        self.loss_arr=[]
        self.y_prob = None
        self.y_predict = None
        self.matrix = None
        

    def add_bias(self, X):
        return np.hstack([np.ones((X.shape[0], 1)), X])
        

    def fit (self, X, Y): # 返回训练好的模型
        if (self.method=="binary"):
            X = np.array(X, dtype=float)
            X = X.reshape(X.shape[0], -1)
            Y = np.array(Y, dtype=float)
            Y = Y.reshape(-1)
            if X.shape[0] != Y.shape[0]:
                raise ValueError("The number of samples in X and Y must be the same.")
            if not np.all(np.isin(Y, [0, 1])):
                raise ValueError("For binary classification, Y must contain only 0 and 1.")
            Xb = self.add_bias(X)
            self.n = X.shape[0]
            self.d = X.shape[1]
            self.weights = np.random.random(self.d+1)
            self.iters = 0
            loss_prev = np.inf
            self.loss_arr = []
            for iter in range(self.max_iter):
                self.iters += 1
                z = sigmoid(Xb @ self.weights)
                # 防止z过于极端导致log取到0
                loss = -np.mean( Y * np.log(z+1e-12)+(1-Y)*np.log(1-z+1e-12))
                self.loss_arr.append(loss)
                grad = (1/self.n)*(Xb.T @ (z-Y))
                self.weights = self.weights - self.learning_rate*grad

                if abs(loss-loss_prev) >= self.epsilon:
                    if (self.iters%self.iters_print_gap==0):
                        print(f"迭代到第{self.iters}轮, loss={loss}\n")
                    loss_prev = loss
                    continue
                else:
                    print(f"终止于第{self.iters}轮, loss={loss}\n")
                    break
        else:
            raise ValueError("There is no other method except 'binary'")

        return self


    def predict_proba(self, X):
        if self.weights is None:
            raise ValueError("Model has not been trained yet. Please call fit() before predict.")
        X = np.array(X, dtype = float)
        X = X.reshape(X.shape[0], -1)
        Xb = self.add_bias(X)
        z = sigmoid(Xb @ self.weights)
        self.y_prob = np.column_stack([1-z, z])
        return self.y_prob

    def predict(self, X):
        if self.weights is None:
            raise ValueError("Model has not been trained yet. Please call fit() before predict.")
        proba = self.predict_proba(X)
        proba_as_1 = proba[:, 1]
        self.y_predict = (proba_as_1 >= 0.5).astype(int)

        return self.y_predict
        
    #实现混淆矩阵
    def confusion_matrix(self, Y):
        if self.weights is None:
            raise ValueError("Model has not been trained yet. Please call fit() before predict.")
        if self.y_predict is None:
            raise ValueError("Predictions have not been made yet. Please call predict() before confusion_matrix().")
        Y = np.asarray(Y).reshape(-1)
        if Y.shape[0] != self.y_predict.shape[0]:
            raise ValueError("The number of samples in Y and y_predict must be the same.")
        if not np.all(np.isin(Y, [0, 1])):
            raise ValueError("For binary classification, Y must contain only 0 and 1.")
        confusion_matrix = np.zeros((2, 2), dtype=int)
        Y = Y.astype(int)
        for true_label, predict_label in zip(Y, self.y_predict):
            confusion_matrix[true_label, predict_label] += 1

        self.matrix = confusion_matrix
        return self.matrix


    def Recall(self, Y):
        M = self.confusion_matrix(Y)
        if (M[1, 1]+M[1, 0])==0:
            return 0
        return (M[1, 1])/(M[1, 1]+M[1, 0])
        

    def Precision(self, Y):
        M = self.confusion_matrix(Y)
        if (M[1, 1]+M[0, 1])==0:
            return 0
        return (M[1, 1])/(M[1, 1]+M[0, 1])
        

    def Accuracy(self, Y):
        M = self.confusion_matrix(Y)
        return (M[0, 0]+M[1, 1])/(M[0, 0]+M[0, 1]+M[1, 0]+M[1, 1])


    def F1_Score(self, Y):
        r = self.Recall(Y)
        p = self.Precision(Y)
        if (r+p)==0:
            return 0
        return 2*r*p/(r+p)