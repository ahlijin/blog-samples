import numpy as np

# 1) Hilbert 矩阵条件数
print("Hilbert matrix condition numbers:")
for n in [5, 8, 10, 12]:
    H = np.array([[1.0 / (i + j + 1) for j in range(n)] for i in range(n)])
    print(f" n={n:2d}: cond(H) = {np.linalg.cond(H):.3e}") # 损失位数log10(k)

# 2) 条件数对求解的影响
for n in [5, 8, 10]:
    H = np.array([[1.0 / (i + j + 1) for j in range(n)] for i in range(n)])
    x_true = np.ones(n)
    b = H @ x_true
    x_solved = np.linalg.solve(H, b)
    err = np.linalg.norm(x_solved - x_true)
    print(f"n={n:2d}: cond={np.linalg.cond(H):.2e}, solve error={err:.2e}")

# 3) 正规方程 vs QR：条件数平方的影响
rng = np.random.default_rng(0)
for cond_target in [1e2, 1e4, 1e6]:
    # 构造指定条件数的矩阵
    U, _ = np.linalg.qr(rng.normal(size=(20, 10)))  # 20×10 列正交
    V, _ = np.linalg.qr(rng.normal(size=(10, 10)))  # 10×10 正交
    s = np.logspace(0, -np.log10(cond_target), 10)  # 奇异值：从 1 到 1/cond
    A = U @ np.diag(s) @ V.T    # A = U·diag(s)·Vᵀ

    b = rng.normal(size=20)
    x_ne = np.linalg.solve(A.T @ A, A.T @ b)
    Q, R = np.linalg.qr(A)
    x_qr = np.linalg.solve(R, Q.T @ b)

    x_lstsq = np.linalg.lstsq(A, b, rcond=None)[0] # SVD求解
    err_ne = np.linalg.norm(x_ne - x_lstsq)
    err_qr = np.linalg.norm(x_qr - x_lstsq)
    print(f"cond(A)={cond_target:.0e}: "
          f"cond(A^TA)={cond_target**2:.0e}, "
          f"err_normal={err_ne:.2e}, err_QR={err_qr:.2e}")

# 4) 二次方程：直接公式 vs 稳定公式
a, b, c = 1.0, -1e8, 1.0
disc = b**2 - 4 * a * c

# 直接公式
x1_direct = (-b + np.sqrt(disc)) / (2 * a)
x2_direct = (-b - np.sqrt(disc)) / (2 * a)

# 稳定公式
x1_stable = (-b + np.sqrt(disc)) / (2 * a)
x2_stable = c / (a * x1_stable)

print(f"\nquadratic roots (a=1, b=-1e8, c=1):")
print(f"  direct: x1={x1_direct:.10e}, x2={x2_direct:.10e}")
print(f"  stable: x1={x1_stable:.10e}, x2={x2_stable:.10e}")

# 5) 递推稳定性：积分递推
print("\nintegral recursion I_n = ∫_0^1 x^n e^(x-1) dx")
# 正向递推：I_n = 1 - n * I_{n-1}，不稳定
I = 0.3678794411714423  # I_0 = 1/e
forward = [I]
for n in range(1, 15):
    I = 1 - n * I
    forward.append(I)

# 反向递推：I_{n-1} = (1 - I_n) / n，稳定
# 从 I_20 ≈ 0 开始反向
I_rev = 0.0
reverse = [0.0] * 21
for n in range(20, 0, -1):
    I_rev = (1 - I_rev) / n
    reverse[n - 1] = I_rev

for n in [5, 10, 14]:
    print(f"  n={n:2d}: forward={forward[n]:.6f}, reverse={reverse[n]:.6f}")