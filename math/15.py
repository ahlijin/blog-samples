import numpy as np
import matplotlib.pyplot as plt

# 1) 学习率对一维二次函数的影响
def grad_1d(x):
    return 2.0 * x  # f(x) = x^2

def run_gd_1d(lr, n_steps=20):
    x = 2.0
    path = [x]
    for _ in range(n_steps):
        x = x - lr * grad_1d(x)
        path.append(x)
    return np.array(path)

print("1D quadratic f(x)=x^2, start x=2.0:")
for lr in [0.01, 0.1, 0.5, 0.9, 1.0, 1.1]:
    path = run_gd_1d(lr, 10)
    print(f"  lr={lr:.2f}: x after 10 steps = {path[-1]:.6e}, "
          f"converged={abs(path[-1]) < 1e-6}")

# 2) 条件数对二维梯度下降的影响
def run_gd_2d(cond, lr, n_steps=200):
    # f(x,y) = 0.5 * (cond * x^2 + y^2)
    x, y = 1.0, 1.0
    path = [(x, y)]
    for _ in range(n_steps):
        gx = cond * x
        gy = y
        x = x - lr * gx
        y = y - lr * gy
        path.append((x, y))
    return np.array(path)

print("\n2D quadratic with different condition numbers:")
for cond in [1, 5, 20, 100]:
    lr = 1.0 / cond  # 保证稳定的学习率
    path = run_gd_2d(cond, lr, 200)
    dist = np.linalg.norm(path[-1])
    print(f"  cond={cond:3d}, lr={lr:.4f}: "
          f"distance after 200 steps = {dist:.4e}")

# 3) 动量对狭长山谷的加速
def run_momentum(cond, lr, beta, n_steps=200):
    x, y = 1.0, 1.0
    vx, vy = 0.0, 0.0
    path = [(x, y)]
    for _ in range(n_steps):
        gx = cond * x
        gy = y
        vx = beta * vx + gx
        vy = beta * vy + gy
        x = x - lr * vx
        y = y - lr * vy
        path.append((x, y))
    return np.array(path)

print("\nmomentum on elongated valley (cond=20):")
for beta in [0.0, 0.5, 0.9, 0.95]:
    path = run_momentum(20, 0.01, beta, 200)
    dist = np.linalg.norm(path[-1])
    print(f"  beta={beta:.2f}: distance after 200 steps = {dist:.4e}")

# 4) 随机梯度下降的噪声
rng = np.random.default_rng(0)
n_data = 100
x_data = rng.normal(size=n_data)
y_data = 2.0 * x_data + 1.0 + 0.5 * rng.normal(size=n_data)

def loss(w, b):
    pred = w * x_data + b
    return np.mean((pred - y_data) ** 2)

def grad(w, b):
    pred = w * x_data + b
    dw = 2 * np.mean((pred - y_data) * x_data)
    db = 2 * np.mean(pred - y_data)
    return dw, db

# 批量梯度下降
w, b = 0.0, 0.0
lr = 0.01
batch_path = [(w, b)]
for _ in range(100):
    dw, db = grad(w, b)
    w -= lr * dw
    b -= lr * db
    batch_path.append((w, b))
batch_path = np.array(batch_path)

# 随机梯度下降
w, b = 0.0, 0.0
sgd_path = [(w, b)]
for _ in range(100):
    idx = rng.integers(0, n_data)
    xi, yi = x_data[idx], y_data[idx]
    pred = w * xi + b
    dw = 2 * (pred - yi) * xi
    db = 2 * (pred - yi)
    w -= lr * dw
    b -= lr * db
    sgd_path.append((w, b))
sgd_path = np.array(sgd_path)

print(f"\nbatch GD final: w={batch_path[-1, 0]:.4f}, b={batch_path[-1, 1]:.4f}")
print(f"SGD final:      w={sgd_path[-1, 0]:.4f}, b={sgd_path[-1, 1]:.4f}")
print(f"SGD path std:   w={sgd_path[:, 0].std():.4f}, b={sgd_path[:, 1].std():.4f}") # 轨迹的标准差-抖动大小

# 5) 可视化条件数与动量
fig, axes = plt.subplots(1, 2, figsize=(10, 4))

# 等高线
xg = np.linspace(-1.2, 1.2, 200)
yg = np.linspace(-1.2, 1.2, 200)
X, Y = np.meshgrid(xg, yg)
Z = 0.5 * (20 * X**2 + Y**2)

path_no_mom = run_momentum(20, 0.01, 0.0, 200)
axes[0].contour(X, Y, Z, levels=20)
axes[0].plot(path_no_mom[:, 0], path_no_mom[:, 1], 'r.-', markersize=2)
axes[0].set_title("no momentum")
axes[0].set_xlabel("x")
axes[0].set_ylabel("y")

path_mom = run_momentum(20, 0.01, 0.9, 200)
axes[1].contour(X, Y, Z, levels=20)
axes[1].plot(path_mom[:, 0], path_mom[:, 1], 'r.-', markersize=2)
axes[1].set_title("momentum beta=0.9")
axes[1].set_xlabel("x")
axes[1].set_ylabel("y")

plt.tight_layout()
plt.savefig("gd_momentum.png", dpi=120)
print("saved gd_momentum.png")

# 最终位置
print("Final positions after 200 steps:")
print(f"  no momentum:  x={path_no_mom[-1,0]:.3e}, y={path_no_mom[-1,1]:.3e}, "
      f"dist={np.linalg.norm(path_no_mom[-1]):.3e}")
print(f"  momentum β=0.9: x={path_mom[-1,0]:.3e}, y={path_mom[-1,1]:.3e}, "
      f"dist={np.linalg.norm(path_mom[-1]):.3e}")