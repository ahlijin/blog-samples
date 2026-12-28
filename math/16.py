import numpy as np
import matplotlib.pyplot as plt

# 1) 凸函数：二次函数，不同初始点收敛到同一全局最优
def f_convex(x):
    return (x - 2.0) ** 2 + 1.0

def grad_convex(x):
    return 2.0 * (x - 2.0)

def gd(f_grad, x0, lr=0.1, n_steps=100):
    x = x0
    path = [x]
    for _ in range(n_steps):
        x = x - lr * f_grad(x)
        path.append(x)
    return np.array(path)

print("convex function f(x)=(x-2)^2+1:")
for x0 in [-5.0, 0.0, 3.0, 10.0]: # 从多个不同起点
    path = gd(grad_convex, x0, lr=0.1, n_steps=100)
    print(f"  x0={x0:5.1f} -> x*={path[-1]:.6f}, f(x*)={f_convex(path[-1]):.6f}")

# 2) 非凸函数：多局部极小
def f_nonconvex(x):
    return np.sin(x) + 0.1 * x**2

def grad_nonconvex(x):
    return np.cos(x) + 0.2 * x

print("\nnon-convex function f(x)=sin(x)+0.1x^2:")
for x0 in [-8.0, -4.0, 0.0, 4.0, 8.0]:
    path = gd(grad_nonconvex, x0, lr=0.1, n_steps=500)
    print(f"  x0={x0:5.1f} -> x*={path[-1]:.6f}, f(x*)={f_nonconvex(path[-1]):.6f}")

# 3) 二维凸与非凸的等高线对比
xg = np.linspace(-3, 3, 200)
yg = np.linspace(-3, 3, 200)
X, Y = np.meshgrid(xg, yg)

Z_convex = X**2 + Y**2
Z_nonconvex = X**2 - Y**2  # 鞍点

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
axes[0].contour(X, Y, Z_convex, levels=20)
axes[0].set_title("convex: x^2 + y^2")
axes[0].set_xlabel("x")
axes[0].set_ylabel("y")

axes[1].contour(X, Y, Z_nonconvex, levels=20)
axes[1].set_title("non-convex: x^2 - y^2 (saddle)")
axes[1].set_xlabel("x")
axes[1].set_ylabel("y")

plt.tight_layout()
plt.savefig("convexity.png", dpi=120)
print("\nsaved convexity.png")

# 4) 海森矩阵判断凸性
def hessian_2d(f, x, y, eps=1e-5):
    fxx = (f(x + eps, y) - 2 * f(x, y) + f(x - eps, y)) / eps**2 # 二阶偏导 ∂²f/∂x²
    fyy = (f(x, y + eps) - 2 * f(x, y) + f(x, y - eps)) / eps**2 # 二阶偏导 ∂²f/∂y²
    fxy = (f(x + eps, y + eps) - f(x + eps, y - eps)
           - f(x - eps, y + eps) + f(x - eps, y - eps)) / (4 * eps**2) # 混合偏导 ∂²f/∂x∂y
    return np.array([[fxx, fxy], [fxy, fyy]])

def f1(x, y):
    return x**2 + y**2

def f2(x, y):
    return x**2 - y**2

print("\nHessian eigenvalues:")
for name, f in [("convex x^2+y^2", f1), ("non-convex x^2-y^2", f2)]:
    H = hessian_2d(f, 1.0, 1.0)
    eigvals = np.linalg.eigvalsh(H)
    print(f"  {name}: eigenvalues = {eigvals}, "
          f"PSD={np.all(eigvals >= -1e-8)}")

