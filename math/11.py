import numpy as np

# 1) 0.1+0.2的表示误差
a = 0.1
b = 0.2
c = a + b
print(f"0.1 + 0.2 = {c:.20f}")
print(f"c - 0.3   = {c - 0.3:.3e}")
print(f"c == 0.3 ? {c == 0.3}")

# 2) 机器精度
eps = np.finfo(np.float64).eps
print(f"\nmachine epsilon (float64) = {eps:.3e}")
print(f"1 + eps/2 == 1 ? {1 + eps / 2 == 1}")
print(f"1 + eps   == 1 ? {1 + eps == 1}")

# 3) 大数吃小数
big = 1e16
small = 1.0
print(f"\n1e16 + 1.0 = {big + small:.1f}")
print(f"(1e16 + 1.0) - 1e16 = {(big + small) - big:.1f}")

# 4) 求和顺序：大量小数相加
n = 1000000
values = np.full(n, 1e-6, dtype=np.float64)
sum_forward = 0.0
for v in values:
    sum_forward += v

sum_reverse = 0.0
for v in values[::-1]:
    sum_reverse += v

print(f"\nforward sum: {sum_forward:.15f}")
print(f"reverse sum: {sum_reverse:.15f}")
print(f"expected   : {n * 1e-6:.15f}")

# 5) Kahan 求和
def kahan_sum(arr):
    total = 0.0
    comp = 0.0
    for x in arr:
        y = x - comp
        t = total + y
        comp = (t - total) - y
        total = t
    return total

print(f"kahan sum  : {kahan_sum(values):.15f}")

# 6) 灾难性抵消：E[X^2] - E[X]^2 计算方差
rng = np.random.default_rng(0)
x = 1e8 + rng.normal(0, 1, 100000)
var_naive = np.mean(x**2) - np.mean(x)**2
var_two_pass = np.mean((x - np.mean(x))**2) # 先减均值再平方
print(f"\nnaive variance    : {var_naive:.6f}")
print(f"two-pass variance : {var_two_pass:.6f}")

# 7) 二次方程：稳定公式 vs 直接公式
a_coef, b_coef, c_coef = 1.0, -1e8, 1.0
disc = b_coef**2 - 4 * a_coef * c_coef
root1_direct = (-b_coef + np.sqrt(disc)) / (2 * a_coef)
root2_direct = (-b_coef - np.sqrt(disc)) / (2 * a_coef) # 几乎相等的两数相减，灾难性抵消

root1_stable = (-b_coef + np.sqrt(disc)) / (2 * a_coef)
root2_stable = c_coef / (a_coef * root1_stable)

print(f"\ndirect roots: {root1_direct:.10e}, {root2_direct:.10e}")
print(f"stable roots: {root1_stable:.10e}, {root2_stable:.10e}")