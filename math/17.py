import numpy as np
from scipy.optimize import minimize

# 1) 牛顿法 vs 梯度下降：二次收敛
def f(x):
    return np.exp(x) + x**2

def grad(x):
    return np.exp(x) + 2 * x

def hess(x):
    return np.exp(x) + 2

x_gd = 0.0
x_nt = 0.0
lr = 0.1

print("1D f(x)=exp(x)+x^2, start x=0:")
print(f"{'step':>4} {'GD x':>12} {'GD f':>12} {'NT x':>12} {'NT f':>12}")
for k in range(10):
    print(f"{k:4d} {x_gd:12.6f} {f(x_gd):12.6f} {x_nt:12.6f} {f(x_nt):12.6f}")
    x_gd = x_gd - lr * grad(x_gd) # GD：沿负梯度、固定步长 0.1
    x_nt = x_nt - grad(x_nt) / hess(x_nt) # 牛顿：-f'/f''（曲率加权）

# 2) 等式约束：拉格朗日乘子
# min x^2 + y^2 s.t. x + y = 2
# 解析解：x=y=1, lambda=-2
def f_eq(v):
    return v[0]**2 + v[1]**2

cons_eq = {'type': 'eq', 'fun': lambda v: v[0] + v[1] - 2}
res = minimize(f_eq, [0.0, 0.0], constraints=cons_eq) # 把约束带进拉格朗日/KKT 求解，[0.0,0.0]为初始猜测
print("\nequality constraint x+y=2, min x^2+y^2:")
print(f"  solution: x={res.x[0]:.6f}, y={res.x[1]:.6f}")
print(f"  f={res.fun:.6f}")
print(f"  constraint value={cons_eq['fun'](res.x):.6e}")

# 3) 不等式约束：KKT 互补松弛
# min x^2 + y^2 s.t. x + y >= 1, x >= 0, y >= 0
# 解：x=y=0.5，约束 x+y>=1 活跃
def f_ineq(v):
    return v[0]**2 + v[1]**2

cons_ineq = [
    {'type': 'ineq', 'fun': lambda v: v[0] + v[1] - 1},
    {'type': 'ineq', 'fun': lambda v: v[0]},
    {'type': 'ineq', 'fun': lambda v: v[1]},
]
res2 = minimize(f_ineq, [0.1, 0.1], constraints=cons_ineq)
print("\ninequality constraint x+y>=1, x>=0, y>=0:")
print(f"  solution: x={res2.x[0]:.6f}, y={res2.x[1]:.6f}")
print(f"  f={res2.fun:.6f}")
for i, c in enumerate(cons_ineq):
    print(f"  constraint {i}: value={c['fun'](res2.x):.6f}")

# 4) 非活跃约束：约束不紧，乘子应为 0
# min x^2 + y^2 s.t. x + y >= -0.5, x >= 0, y >= 0
# 解：x=y=0，约束 x+y>=-0.5 不活跃（松弛量 0.5）- “恒成立”
cons_ineq2 = [
    {'type': 'ineq', 'fun': lambda v: v[0] + v[1] + 0.5},
    {'type': 'ineq', 'fun': lambda v: v[0]},
    {'type': 'ineq', 'fun': lambda v: v[1]},
]
res3 = minimize(f_ineq, [1.0, 1.0], constraints=cons_ineq2)
print("\ninequality constraint x+y>=-0.5, x>=0, y>=0:")
print(f"  solution: x={res3.x[0]:.6f}, y={res3.x[1]:.6f}")
print(f"  f={res3.fun:.6f}")
for i, c in enumerate(cons_ineq2):
    print(f"  constraint {i}: value={c['fun'](res3.x):.6f}")

# 5) 拉格朗日对偶：弱对偶与强对偶
# min x^2 s.t. x >= 1
# 原问题最优：x=1, f=1
# 对偶函数：L(x, lambda) = x^2 - lambda(x - 1)
# 对 x 求导：2x - lambda = 0 -> x = lambda/2
# 对偶函数：g(lambda) = lambda^2/4 - lambda^2/2 + lambda = lambda - lambda^2/4
# 对偶最优：lambda=2, g=1
print("\nweak and strong duality example:")
lambdas = np.linspace(0, 4, 101)
dual_vals = lambdas - lambdas**2 / 4
print(f"  primal optimal = 1.0")
print(f"  dual optimal = {dual_vals.max():.6f} at lambda={lambdas[np.argmax(dual_vals)]:.4f}")
print(f"  strong duality holds: {abs(dual_vals.max() - 1.0) < 1e-6}") # 强对偶时最优值相等