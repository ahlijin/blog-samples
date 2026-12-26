import numpy as np

# 1) 数值积分：梯形 vs 辛普森
def f(x):
    return np.exp(-x**2)

a, b = 0.0, 2.0
exact = 0.8820813907620422  # ∫_0^2 e^(-x^2) dx

print("integration errors:")
for n in [10, 20, 40, 80, 160]:
    h = (b - a) / n
    x = np.linspace(a, b, n + 1)
    y = f(x)

    # 梯形法则
    trap = h * (0.5 * y[0] + y[1:-1].sum() + 0.5 * y[-1])

    # 辛普森法则（n 必须为偶数）
    simp = h / 3 * (y[0] + 4 * y[1:-1:2].sum() + 2 * y[2:-2:2].sum() + y[-1])

    print(f"  n={n:3d}: trap err={abs(trap - exact):.2e}, "
          f"simp err={abs(simp - exact):.2e}")

# 2) 数值微分：中心差分误差随步长变化，截断误差 vs 舍入误差的竞争
def g(x):
    return np.sin(x)

x0 = 1.0
exact_deriv = np.cos(x0)

print("\ndifferentiation errors (central difference):")
for h in [1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8, 1e-10, 1e-12]:
    deriv = (g(x0 + h) - g(x0 - h)) / (2 * h)
    err = abs(deriv - exact_deriv)
    print(f"  h={h:.0e}: err={err:.2e}")

# 3) 前向差分 vs 中心差分
print("\nforward vs central difference (h=1e-5):")
h = 1e-5
fwd = (g(x0 + h) - g(x0)) / h
cen = (g(x0 + h) - g(x0 - h)) / (2 * h)
print(f"  forward err = {abs(fwd - exact_deriv):.2e}")
print(f"  central err = {abs(cen - exact_deriv):.2e}")

# 4) 二阶导数
def h_func(x):
    return x**3

x0 = 1.0
exact_second = 6 * x0
print("\nsecond derivative errors:")
for h in [1e-1, 1e-2, 1e-3, 1e-4, 1e-5]:
    second = (h_func(x0 + h) - 2 * h_func(x0) + h_func(x0 - h)) / h**2
    err = abs(second - exact_second)
    print(f"  h={h:.0e}: err={err:.2e}")

# 5) 积分精度阶验证：误差 vs h 的斜率
print("\nconvergence order check:")
hs = []
trap_errs = []
simp_errs = []
for n in [10, 20, 40, 80, 160, 320]:
    h = (b - a) / n
    x = np.linspace(a, b, n + 1)
    y = f(x)
    trap = h * (0.5 * y[0] + y[1:-1].sum() + 0.5 * y[-1]) # 梯形法则
    simp = h / 3 * (y[0] + 4 * y[1:-1:2].sum() + 2 * y[2:-2:2].sum() + y[-1]) # 辛普森法则（n 必须为偶数）
    hs.append(h)
    trap_errs.append(abs(trap - exact))
    simp_errs.append(abs(simp - exact))

# 阶数估计
for i in range(1, len(hs)):
    trap_order = np.log(trap_errs[i] / trap_errs[i - 1]) / np.log(hs[i] / hs[i - 1])
    simp_order = np.log(simp_errs[i] / simp_errs[i - 1]) / np.log(hs[i] / hs[i - 1])
    print(f"  h={hs[i]:.4f}: trap order={trap_order:.2f}, simp order={simp_order:.2f}")

# 6) 离散采样积分：梯形法则用于传感器数据
rng = np.random.default_rng(0)
t = np.linspace(0, 1, 1000)
accel = 2.0 + 0.1 * rng.normal(size=1000)  # 带噪声的加速度
dt = t[1] - t[0]
velocity = np.concatenate(([0.0], np.cumsum(0.5 * (accel[1:] + accel[:-1]) * dt)))  # 逐段梯形
print(f"\ndiscrete integration: final velocity ≈ {velocity[-1]:.4f} "
      f"(expected ≈ {2.0 * 1.0:.4f})")