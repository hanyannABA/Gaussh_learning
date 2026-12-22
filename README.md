# Gaussh Learning

这个项目的灵感来自于统计机器学习课程的大作业（当然最终是在大作业基础上改的），于是就有了这么一泡 gaussh。

目前我用 NumPy (为什么只用numpy你别问) 写了线性回归、逻辑回归和支持向量机。用法上尽量往 sklearn 靠(没怎么用过sklearn，只能不段查资料，问ai)，不过有些地方还是夹带了一点自己的习惯。比方说，我写的 `MSE` 算出来只有 sklearn 的一半，董得都董。

## 功能列表

| 模型 | 求解方法 | 目标值或标签 | 源码 |
| --- | --- | --- | --- |
| `LinearRegression` | 闭式解、梯度下降 | 连续数值 | [线性回归](src/gaussh_learning/linear_model/linear_regression.py) |
| `LogisticRegression` | 梯度下降 | 0 和 1 | [逻辑回归](src/gaussh_learning/linear_model/logistic_regression.py) |
| `SvmClassifier` | 次梯度下降、序列最小优化（SMO） | −1 和 +1 | [分类器](src/gaussh_learning/svm/svc.py) · [核函数](src/gaussh_learning/svm/kernels.py) |

## 环境配置

Python 3.10 及以上

```bash
git clone https://github.com/hanyannABA/Gaussh_learning.git
cd Gaussh_learning
python -m pip install -e .
```


## 怎么用

下面三段代码都可以单独跑。把样本按行放进 `X`，一列对应一个特征，`y` 用一维数组就行。偏置项我在模型里处理了，大家就不用再往 `X` 里塞一列 1 了。

### 线性回归

先来一道用不上机器学习的题。已知 $y = 2x + 1$，当 $x = 4$ 时，$y$ 等于多少？

答案是 9。下面分别用闭式解和梯度下降算一遍，看看折腾了这么久，能不能也算出个 9 来。

```python
import numpy as np
from gaussh_learning.linear_model.linear_regression import LinearRegression

np.random.seed(42)
X = np.array([[0.], [1.], [2.], [3.]])
y = np.array([1., 3., 5., 7.])
X_new = np.array([[4.]])

for method in ["closed_form", "gradient_descent"]:
    model = LinearRegression(method=method, learning_rate=0.1, max_iter=1000)
    model.fit(X, y)
    print(method, model.predict(X_new).round(3))  # 均接近 [9.]
```

默认用闭式解（`closed_form`）。如果想看梯度下降是怎么一步步逼近这个结果的，可以把 `gradient_descent` 的迭代上限 `max_iter` 从 1000 改成 10，再试试不同的学习率 `learning_rate`。训练完打印一下 `model.weights`，第一个数是截距，第二个数就是这条直线的斜率。

至于开头说的那一半，原因很简单。我写损失函数的时候，为了求导时能把平方项带下来的 2 约掉，在均方误差前面乘了个 1/2。所以要和 sklearn 的 `mean_squared_error` 对比，记得用 `2 * model.MSE(X, y)`。要不然光看数字，还以为我写的模型把误差降了一半。

### 逻辑回归

这次让模型猜一个数是正的还是负的。负数记作 0，正数记作 1。除了看看它猜得对不对，还可以用 `predict_proba` 看看它有多大把握。

```python
import numpy as np
from gaussh_learning.linear_model.logistic_regression import LogisticRegression

np.random.seed(42)
X_train = np.array([[-3.], [-2.], [-1.], [1.], [2.], [3.]])
y_train = np.array([0, 0, 0, 1, 1, 1])
X_test = np.array([[-1.5], [1.5]])
y_test = np.array([0, 1])

model = LogisticRegression(learning_rate=0.1, max_iter=500)
model.fit(X_train, y_train)
print(model.predict_proba(X_test)[:, 1])  # 每个样本属于类别 1 的概率
print(model.predict(X_test))              # [0 1]
print(model.confusion_matrix(y_test))
print(model.F1_Score(y_test))             # 1.0
```

这里我把 1 当作正类。`predict_proba` 返回两列，分别是模型给类别 0 和 1 的概率，所以取第二列用的是 `[:, 1]`。

混淆矩阵里，行是真实标签，列是预测标签，顺序都是先 0 后 1。左上角是判对的负类（TN），右下角才是判对的正类（TP）。

还有个容易忘的地方。上面的 `F1_Score` 只传了 `y_test`，那预测值从哪儿来？我把最近一次 `predict` 的结果存在模型里了。`confusion_matrix`、`Accuracy`、`Precision` 和 `Recall` 也都用这份结果。换了测试集，记得先重新跑一遍 `predict`。

### 支持向量机（SVM）

前面让模型判断正负，拿 0 当分界点就够了。这次稍微为难它一下，把四个点放在正方形的四个角上，同一条对角线上的两个点分为一类。这就是经典的异或（XOR）问题。

拿一条直线怎么画都分不开，正好试试 RBF 核。训练完以后，把四个点往中心挪一点，再让模型分一次。

```python
import numpy as np
from gaussh_learning.svm import SvmClassifier

X = np.array([[-1., -1.], [-1., 1.], [1., -1.], [1., 1.]])
y = np.array([-1, 1, 1, -1])

model = SvmClassifier(kernel="rbf", C=5)
model.gamma = 1.0
model.fit(X, y)
print(model.predict(0.9 * X))  # [-1  1  1 -1]
print(model.solver_)           # smo
```

除了 RBF，我还提供了另外三种核函数。

| `kernel` | 核函数 | 默认求解方法 | 可调核参数 |
| --- | --- | --- | --- |
| `linear`（默认） | 线性核 | 次梯度下降 | 无 |
| `poly` | 多项式核 | SMO | `gamma`、`degree`、`coef0` |
| `rbf` | 高斯径向基核 | SMO | `gamma` |
| `sigmoid` | Sigmoid 核 | SMO | `gamma`、`coef0` |

从逻辑回归换到这里，有两个地方要留意。

- **标签**得用 `-1` 和 `1`。从前面的逻辑回归切换过来，可以用 `y_svm = np.where(y_train == 1, 1, -1)` 转换一下。
- **核参数**得在创建模型之后、调用 `fit` 之前设置。比如上面的 `model.gamma = 1.0`，直接把 `gamma` 塞进 `SvmClassifier(...)` 里是会报错的。

目前构造函数接收 `kernel`、`C`、`lr`、`epsilon` 和 `max_iter`。核参数默认是 `gamma=1.0`、`degree=3`、`coef0=0.0`。想看看同一个线性 SVM 换种方法求解会怎么样，也可以在训练前设置 `model.solver = "smo"`。

最后分享一下我自己做实验时踩过的坑。用 RBF 核跑乳腺癌数据集时，同一份标准化后的数据，`gamma` 取 1，测试准确率只有 63.158%，改成 0.04 就到了 98.246%。换个数据集，0.04 也未必好用。建议先用训练集的均值和标准差把训练集和测试集都标准化，再拿验证集选 `gamma`。

## 测试

给这几个模型写了些 [单元测试](tests/)。

```bash
python -m unittest discover -s tests -v
```

## 未来计划

如果有时间的话，还想再写几个统计机器学习算法，包括但不限于

- GBDT
- PCA
- KNN

等等。已经写好的这几个模型，也打算慢慢补一补功能。

但如果没时间的话，这个项目就真成一滩 gaussh 了。反正我喜欢上传些奇奇怪怪的东西，永远都不嫌多。不过我还是会祈祷自己能有闲心继续搞下去的。

## 许可证

本项目采用 [MIT License](LICENSE)。
