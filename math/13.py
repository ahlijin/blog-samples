import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import CubicSpline, interp1d

# 1) Runge 现象：等距节点高次差值
def runge(x):
    return 1.0 / (1.0 + 25.0 * x**2)

x_fine = np.linspace(-1, 1, 500)
fig, axes = plt.subplots(2, 2, figsize=(10, 8))
for ax, n in zip(axes.flat, [5, 10, 15, 20]):
    x_nodes = np.linspace(-1, 1, n)
    y_nodes = runge(x_nodes)

    # 用范德蒙构造多项式插值
    coeffs = np.polyfit(x_nodes, y_nodes, n - 1) # 计算系数
    y_poly = np.polyval(coeffs, x_fine)

    ax.plot(x_fine, runge(x_fine), 'k-', label='true')
    ax.plot(x_fine, y_poly, 'r--', label=f'poly n={n}')
    ax.plot(x_nodes, y_nodes, 'bo', markersize=4)
    ax.set_title(f'n={n}')
    ax.set_ylim(-0.5, 1.5)
    ax.legend()
plt.tight_layout()
plt.savefig("runge.png", dpi=120)
print("saved runge.png")

# 2) 三次样条插值
x_nodes = np.linspace(-1, 1, 15)
y_nodes = runge(x_nodes)

cs = CubicSpline(x_nodes, y_nodes) # 三次样条插值
y_cs = cs(x_fine)

print("\nRunge 现象误差比较（节点数 15）：")
coeffs = np.polyfit(x_nodes, y_nodes, len(x_nodes) - 1)
y_poly = np.polyval(coeffs, x_fine)
print(f"  polynomial max err = {np.max(np.abs(y_poly - runge(x_fine))):.4f}")
print(f"  cubic spline max err = {np.max(np.abs(y_cs - runge(x_fine))):.4f}")

# 3) 分段线性插值
f_linear = interp1d(x_nodes, y_nodes, kind='linear')
y_linear = f_linear(x_fine)
print(f"  piecewise linear max err = {np.max(np.abs(y_linear - runge(x_fine))):.4f}")

# 4) 多项式拟合：欠拟合与过拟合
rng = np.random.default_rng(0)
x_data = np.linspace(0, 1, 20)
y_true = 2.0 * x_data + 1.0
y_data = y_true + 0.1 * rng.normal(size=20)

x_test = np.linspace(0, 1, 100)
y_test_true = 2.0 * x_test + 1.0

print("\npolynomial fitting on linear data with noise:")
for d in [1, 3, 10, 19]:
    coeffs = np.polyfit(x_data, y_data, d)  # 训练
    y_train_fit = np.polyval(coeffs, x_data)    # 使用训练数据评估
    y_test_fit = np.polyval(coeffs, x_test) # 使用测试数据评估

    train_err = np.sqrt(np.mean((y_train_fit - y_data) ** 2))
    test_err = np.sqrt(np.mean((y_test_fit - y_test_true) ** 2))
    print(f"  degree={d:2d}: train RMSE={train_err:.4f}, "
          f"test RMSE={test_err:.4f}")

# 5) 交叉验证选择多项式次数
k = 5
fold_size = len(x_data) // k
print(f"\n{k}-fold cross validation:")
for d in [1, 2, 3, 5, 10]:
    fold_errors = []
    for fold in range(k):
        val_idx = np.arange(fold * fold_size, (fold + 1) * fold_size)
        train_idx = np.setdiff1d(np.arange(len(x_data)), val_idx)

        coeffs = np.polyfit(x_data[train_idx], y_data[train_idx], d)
        y_val_pred = np.polyval(coeffs, x_data[val_idx])
        fold_errors.append(np.sqrt(np.mean((y_val_pred - y_data[val_idx]) ** 2)))
    print(f"  degree={d:2d}: CV RMSE={np.mean(fold_errors):.4f}")

# 6) Vandermonde 矩阵：行列式公式与条件数
print("\nVandermonde determinant and condition number:")
for m in [5, 10, 15]:
    xv = np.linspace(-1, 1, m)
    Vm = np.vander(xv, increasing=True)          # 列依次为 1, x, x^2, ...
    prod = np.prod([xv[j] - xv[i] for i in range(m) for j in range(i + 1, m)]) # 理论公式计算结果
    print(f"  m={m:2d}: det={np.linalg.det(Vm):.3e}  公式={prod:.3e}  cond={np.linalg.cond(Vm):.2e}")