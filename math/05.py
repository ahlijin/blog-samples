import numpy as np

rng = np.random.default_rng(0)

# 1) 直线拟合：正规方程 / QR / lstsq(SVD) 三种解法
x = np.linspace(0, 1, 200)  # 在 [0,1] 上均匀取 200 个点
y = 2.5 * x + 1.0 + rng.normal(scale=0.05, size=x.size) # y=2.5x+1.0+N(0, 0,05^2)
A = np.c_[x, np.ones_like(x)] # 按列拼接

print("正规方程 =", np.round(np.linalg.solve(A.T @ A, A.T @ y), 4))
Q, R = np.linalg.qr(A)
print("QR       =", np.round(np.linalg.solve(R, Q.T @ y), 4))
print("SVD      =", np.round(np.linalg.pinv(A) @ y, 4))
print("cond(A)  =", f"{np.linalg.cond(A):.1f}", " cond(A'A) =", f"{np.linalg.cond(A.T @ A):.1f}")

# 2) 病态例子：高次多项式拟合
xp = np.linspace(0, 1, 50)
yp = np.sin(4 * xp) + rng.normal(scale=0.01, size=xp.size)
V = np.vander(xp, 8) # 范德蒙矩阵，默认高次在前
c_normal = np.linalg.solve(V.T @ V, V.T @ yp)
# 最小二乘解c, 残差平方和residuals, 数值秩rank, 奇异值数组s = np.linalg.lstsq(V, yp, rcond=None)
c_qr = np.linalg.lstsq(V, yp, rcond=None)[0]
print("cond(V) =", f"{np.linalg.cond(V):.2e}")
print("系数差异（正规方程 vs QR） =", np.abs(c_normal - c_qr).max())

# 3) 秩亏：两列相同
Ar = np.array([[1., 1.], [2., 2.], [3., 3.]])
b = np.array([1., 2., 3.])
print("rank =", np.linalg.matrix_rank(Ar), " pinv 解 =", np.round(np.linalg.pinv(Ar) @ b, 4))

# 4) 加权最小二乘： 第二观测更可信
A2 = np.array([[1., 0.], [0., 1.], [0., 1.]])
b2 = np.array([1., 1., 3.]) # x1≈1 x2≈1 x3≈3 后两行冲突
W = np.diag([1., 1., 100.]) # 权重矩阵
# min(A2x - b2)^T W (A2x - b2) -> 正规方程 A2^T W A2x = A2^T W b2
print("加权解（更信第二组观测） =", np.round(np.linalg.solve(A2.T @ W @ A2, A2.T @ W @ b2), 4))
