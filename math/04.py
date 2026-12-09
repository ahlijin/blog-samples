import numpy as np

rng = np.random.default_rng(0)
A = rng.normal(size=(6, 4))

# 1) SVD分解和重构
U, s, Vt = np.linalg.svd(A, full_matrices=False)
print("奇异值 =", np.round(s, 3))
print("重构误差 =", np.abs(U @ np.diag(s) @ Vt - A).max())

# 2) 奇异值与特征值的关系：s^2 是 A^T A 的特征值
print("s^2 =", np.round(s ** 2, 3))
print("eig(A^T A) =", np.round(np.linalg.eigvalsh(A.T @ A)[::-1], 3)) # linalg.eigvalsh() 对实对称矩阵求特征值，返回升序

# 3) 条件数与数值秩
B = np.array([[1., 1.], [1., 1. + 1e-16]])
print("cond(B) =", f"{np.linalg.cond(B):.2e}", " 数值秩 =", np.linalg.matrix_rank(B)) # linalg.cond() 2-范数条件数

# 4) 伪逆：超定方程的最小二乘解，与正规方程对比
m, n = 50, 3
X = rng.normal(size=(m, n))
y = X @ np.array([1., -2., 0.5]) + rng.normal(scale=0.01, size=m)
print("pinv 解 =", np.round(np.linalg.pinv(X) @ y, 3))
print("正规方程解 =", np.round(np.linalg.solve(X.T @ X, X.T @ y), 3))
print("条件数 X / X'X =", f"{np.linalg.cond(X):.1f} / {np.linalg.cond(X.T @ X):.1f}")