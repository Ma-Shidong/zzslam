import numpy as np
from scipy.optimize import curve_fit
import matplotlib.pyplot as plt

# 准备数据
x = np.array([20, 50, 80, 100])
y = np.array([10, 0.2, 0.12, 0.1])

# 定义指数函数模型
def exponential_model(x, a, b):
    return a * np.exp(b * x)

# 使用 curve_fit 进行拟合
params, covariance = curve_fit(exponential_model, x, y)

# 提取拟合后的参数
a_fit, b_fit = params

# 绘制原始数据和拟合曲线
plt.scatter(x, y, label='Original Data')
plt.plot(x, exponential_model(x, a_fit, b_fit), 'r-', label='Fitted Exponential Curve')
plt.xlabel('x')
plt.ylabel('y')
plt.legend()
plt.show()

# 输出拟合后的参数
print(f"拟合后的参数 a: {a_fit}, b: {b_fit}")